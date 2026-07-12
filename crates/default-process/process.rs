#![feature(allocator_api)]
#![cfg_attr(target_os = "linux", feature(linux_pidfd))]
//! `default-process` — child processes with async stdio over the [`default_system`]
//! capability traits. A thin layer over `std::process` for spawning; the child's pipes
//! are read and written through [`Pipe`](default_system::Pipe) (so no OS thread blocks under
//! a runtime), and exit is awaited by polling between [`Time::sleep`](default_system::Time)s.

#[cfg(target_os = "linux")]
use std::os::fd::AsRawFd;
pub use std::process::{ExitStatus, Stdio};
use std::{ffi::OsStr, io::Result, process as sp, time::Duration};

use default_system::System;

/// Poll cadence for [`Child::wait`] / [`Child::wait_timeout`] between `try_wait`s.
const WAIT_POLL: Duration = Duration::from_millis(5);

/// A process builder — the impl-agnostic subset of [`std::process::Command`] the daemon
/// needs. Configure, then [`spawn`](Self::spawn).
pub struct Command {
    inner: sp::Command,
}

impl Command {
    /// A command that runs `program`.
    pub fn new(program: impl AsRef<OsStr>) -> Self {
        Self {
            inner: sp::Command::new(program),
        }
    }

    /// Adds one argument.
    pub fn arg(&mut self, arg: impl AsRef<OsStr>) -> &mut Self {
        self.inner.arg(arg);
        self
    }

    /// Adds several arguments.
    pub fn args<I, S>(&mut self, args: I) -> &mut Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<OsStr>,
    {
        self.inner.args(args);
        self
    }

    /// Sets an environment variable.
    pub fn env(&mut self, key: impl AsRef<OsStr>, value: impl AsRef<OsStr>) -> &mut Self {
        self.inner.env(key, value);
        self
    }

    /// Sets several environment variables.
    pub fn envs<I, K, V>(&mut self, vars: I) -> &mut Self
    where
        I: IntoIterator<Item = (K, V)>,
        K: AsRef<OsStr>,
        V: AsRef<OsStr>,
    {
        self.inner.envs(vars);
        self
    }

    /// Sets the working directory.
    pub fn current_dir(&mut self, dir: impl AsRef<std::path::Path>) -> &mut Self {
        self.inner.current_dir(dir);
        self
    }

    /// Configures stdin (e.g. [`Stdio::piped`]).
    pub fn stdin(&mut self, cfg: impl Into<Stdio>) -> &mut Self {
        self.inner.stdin(cfg);
        self
    }

    /// Configures stdout.
    pub fn stdout(&mut self, cfg: impl Into<Stdio>) -> &mut Self {
        self.inner.stdout(cfg);
        self
    }

    /// Configures stderr.
    pub fn stderr(&mut self, cfg: impl Into<Stdio>) -> &mut Self {
        self.inner.stderr(cfg);
        self
    }

    /// Spawns the child. The piped streams (if any) come back as async-IO handles.
    pub fn spawn(&mut self) -> Result<Child> {
        Ok(Child::from_std(self.inner.spawn()?))
    }
}

/// A spawned child process: its (optional) piped streams plus exit control.
pub struct Child {
    inner: sp::Child,
    /// The child's stdin, if it was piped — write to it via [`ChildStdin::write`].
    pub stdin: Option<ChildStdin>,
    /// The child's stdout, if it was piped — read it via [`ChildStdout::read`].
    pub stdout: Option<ChildStdout>,
    /// The child's stderr, if it was piped.
    pub stderr: Option<ChildStderr>,
}

impl Child {
    fn from_std(mut child: sp::Child) -> Self {
        let stdin = child.stdin.take().map(ChildStdin);
        let stdout = child.stdout.take().map(ChildStdout);
        let stderr = child.stderr.take().map(ChildStderr);
        Self {
            inner: child,
            stdin,
            stdout,
            stderr,
        }
    }

    /// The OS process id.
    pub fn id(&self) -> u32 {
        self.inner.id()
    }

    /// Kills the child (sends `SIGKILL` on unix).
    pub fn kill(&mut self) -> Result<()> {
        self.inner.kill()
    }

    /// Waits for the child to exit, parking the frame between non-blocking polls (so no
    /// OS thread blocks under a runtime). Drop the stdin handle first if the child waits
    /// on EOF.
    pub fn wait(&mut self, system: &dyn System) -> Result<ExitStatus> {
        #[cfg(target_os = "linux")]
        {
            use std::os::linux::process::ChildExt;
            if let Some(raw_fd) = self.inner.pidfd().ok().map(|p| p.as_raw_fd()) {
                loop {
                    if let Some(status) = self.inner.try_wait()? {
                        return Ok(status);
                    }
                    // SAFETY: the pidfd is owned by self.inner, which outlives the loop and every
                    // wait performed with the resulting copyable stream token.
                    let fd = unsafe { std::os::fd::BorrowedFd::borrow_raw(raw_fd) };
                    let stream = unsafe { default_system::Stream::from_borrowed_fd(fd) };
                    if let Err(err) = system.wait_readable(stream, Duration::from_secs(3600 * 24)) {
                        if err.kind() == std::io::ErrorKind::Unsupported {
                            break;
                        }
                        return Err(err);
                    }
                }
            }
        }

        loop {
            if let Some(status) = self.inner.try_wait()? {
                return Ok(status);
            }
            system.sleep(WAIT_POLL);
        }
    }

    /// Like [`wait`](Self::wait) but gives up after `timeout` (`None` = it did not exit
    /// in time — the caller typically [`kill`](Self::kill)s then `wait`s to reap).
    pub fn wait_timeout(
        &mut self,
        system: &dyn System,
        timeout: Duration,
    ) -> Result<Option<ExitStatus>> {
        #[cfg(target_os = "linux")]
        {
            use std::os::linux::process::ChildExt;
            if let Some(raw_fd) = self.inner.pidfd().ok().map(|p| p.as_raw_fd()) {
                let deadline = system.now() + timeout;
                loop {
                    if let Some(status) = self.inner.try_wait()? {
                        return Ok(Some(status));
                    }
                    let now = system.now();
                    if now >= deadline {
                        return Ok(None);
                    }
                    // SAFETY: the pidfd is owned by self.inner, which outlives the loop and every
                    // wait performed with the resulting copyable stream token.
                    let fd = unsafe { std::os::fd::BorrowedFd::borrow_raw(raw_fd) };
                    let stream = unsafe { default_system::Stream::from_borrowed_fd(fd) };
                    let remaining = deadline - now;
                    match system.wait_readable(stream, remaining) {
                        Ok(_) => {}
                        Err(err) => {
                            if err.kind() == std::io::ErrorKind::Unsupported {
                                break;
                            }
                            return Err(err);
                        }
                    }
                }
            }
        }

        let deadline = system.now() + timeout;
        loop {
            if let Some(status) = self.inner.try_wait()? {
                return Ok(Some(status));
            }
            if system.now() >= deadline {
                return Ok(None);
            }
            system.sleep(WAIT_POLL);
        }
    }
}

/// The write end of a child's stdin.
pub struct ChildStdin(sp::ChildStdin);

/// The read end of a child's stdout.
pub struct ChildStdout(sp::ChildStdout);

/// The read end of a child's stderr.
pub struct ChildStderr(sp::ChildStderr);

/// Async stdio for the child's piped streams: [`Pipe`](default_system::Pipe)-driven read/write
/// over the neutral [`Stream`](default_system::Stream) handle. A child pipe is an `fd` on unix
/// and a `HANDLE` on Windows — the only platform-specific line is [`stream`](child_io::stream).
#[cfg(any(target_os = "linux", target_os = "windows"))]
mod child_io {
    use std::io::Result;

    use default_system::{Pipe, Stream};

    use crate::{ChildStderr, ChildStdin, ChildStdout};

    /// A child pipe's OS handle as a neutral [`Stream`] — `fd` on unix, `HANDLE` on Windows.
    #[cfg(target_os = "linux")]
    fn stream<T: std::os::fd::AsFd>(pipe: &T) -> Stream {
        // SAFETY: every caller uses the token for one synchronous Pipe operation while `pipe`
        // remains borrowed and therefore keeps the descriptor open.
        unsafe { Stream::from_borrowed_fd(pipe.as_fd()) }
    }
    #[cfg(windows)]
    fn stream<T: std::os::windows::io::AsHandle>(pipe: &T) -> Stream {
        // SAFETY: every caller uses the token for one synchronous Pipe operation while `pipe`
        // remains borrowed and therefore keeps the handle open.
        unsafe { Stream::from_borrowed_handle(pipe.as_handle()) }
    }

    impl ChildStdin {
        /// Writes some of `buf` to the child's stdin; returns the count written.
        pub fn write(&self, system: &dyn Pipe, buf: &[u8]) -> Result<usize> {
            system.write_stream(stream(&self.0), buf)
        }

        /// Writes all of `buf`.
        pub fn write_all(&self, system: &dyn Pipe, mut buf: &[u8]) -> Result<()> {
            while !buf.is_empty() {
                let n = self.write(system, buf)?;
                if n == 0 {
                    return Err(std::io::Error::from(std::io::ErrorKind::WriteZero));
                }
                buf = &buf[n..];
            }
            Ok(())
        }
    }

    /// `read`/`read_to_end` for the two readable child streams (stdout, stderr).
    macro_rules! readable {
        ($ty:ty) => {
            impl $ty {
                /// The underlying `Stream` handle.
                pub fn stream(&self) -> Stream {
                    stream(&self.0)
                }

                /// Reads some bytes from the stream; `0` = EOF.
                pub fn read(&self, system: &dyn Pipe, buf: &mut [u8]) -> Result<usize> {
                    system.read_stream(stream(&self.0), buf)
                }

                /// Reads the stream to EOF into a `Vec` using `alloc`.
                pub fn read_to_end_in<A: std::alloc::Allocator>(
                    &self,
                    system: &dyn Pipe,
                    alloc: A,
                ) -> Result<Vec<u8, A>> {
                    let mut out = Vec::new_in(alloc);
                    let mut chunk = [0u8; 8192];
                    loop {
                        let n = self.read(system, &mut chunk)?;
                        if n == 0 {
                            return Ok(out);
                        }
                        out.extend_from_slice(&chunk[..n]);
                    }
                }
            }
        };
    }

    readable!(ChildStdout);
    readable!(ChildStderr);
}

#[cfg(all(test, target_os = "linux"))]
mod process_test;
