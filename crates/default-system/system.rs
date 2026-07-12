//! `default-system` — re-exports `default-contract`, binds platform File/Socket/Stream,
//! and buffered I/O helpers. OS-thread sync is re-exported as [`sync`].

#![feature(allocator_api, trait_alias)]

#[cfg(test)]
mod system_test;

use std::{
    alloc::Allocator as StdAllocator,
    io::{Error, ErrorKind, Result},
};

pub use default_contract::{
    Deadline, DeliveryState, FrameId, FrameLifecycle, FrameRegistration, Future, OpenOptions,
    Pages, RuntimeConfig, SessionDisposition, String, TerminalState, Time, WriteProgress,
    format_in, spawn, stack_pool_budget,
};
#[cfg(target_os = "linux")]
use default_runner_linux as platform;
#[cfg(target_os = "windows")]
use default_runner_windows as platform;
pub use platform::{File, Socket, Stream};

/// Platform OS-thread mutex/condvar (futex / SRWLOCK).
///
/// Prefer over `std::sync::Mutex` near the cooperative runtime: never hold a guard across park/I/O.
///
/// This is **not** a cooperative (frame-yielding) mutex; contention parks the OS thread.
///
/// Re-exports use the platform crate path directly (no `super::` imports).
#[cfg(target_os = "linux")]
pub mod sync {
    pub use default_runner_linux::sync::{Condvar, Mutex, MutexGuard};
}

/// Platform OS-thread synchronization primitives (see Linux module docs).
#[cfg(target_os = "windows")]
pub mod sync {
    pub use default_runner_windows::sync::{Condvar, Mutex, MutexGuard};
}

// Trait aliases binding platform-specific concrete types:
pub trait FileSystem = default_contract::FileSystem<File>;
pub trait Network = default_contract::Network<Socket>;
pub trait Pipe = default_contract::Pipe<Stream>;
pub trait Task = default_contract::Task<File, Socket, Stream>;
pub trait System = default_contract::System<File, Socket, Stream>;

pub type FrameBody = default_contract::FrameBody<File, Socket, Stream>;

/// Default maximum line retained by [`StreamReader`].
pub const DEFAULT_MAX_STREAM_LINE: usize = 64 * 1024;

fn allocation_error() -> Error {
    Error::new(
        ErrorKind::OutOfMemory,
        "allocator could not grow the buffer",
    )
}

fn line_too_long() -> Error {
    Error::new(
        ErrorKind::InvalidData,
        "stream line exceeds configured limit",
    )
}

/// A buffered sequential reader over a `File`.
#[must_use = "a buffered reader does nothing until it is read"]
pub struct Reader<'a> {
    system: &'a dyn FileSystem,
    file: &'a File,
    offset: u64,
    buf: Box<[u8], &'a dyn StdAllocator>,
    filled: usize,
    cursor: usize,
}

impl<'a> Reader<'a> {
    /// A reader over `file` with a `capacity`-byte buffer and a custom allocator.
    /// Returns `OutOfMemory` if the initial buffer cannot be reserved.
    pub fn new_in(
        system: &'a dyn FileSystem,
        file: &'a File,
        capacity: usize,
        allocator: &'a dyn StdAllocator,
    ) -> Result<Self> {
        let capacity = capacity.max(1);
        let mut buf = Vec::new_in(allocator);
        buf.try_reserve_exact(capacity)
            .map_err(|_| allocation_error())?;
        buf.resize(capacity, 0);
        Ok(Self {
            system,
            file,
            offset: 0,
            buf: buf.into_boxed_slice(),
            filled: 0,
            cursor: 0,
        })
    }

    /// Reads up to `out.len()` bytes.
    pub fn read(&mut self, out: &mut [u8]) -> Result<usize> {
        if self.cursor == self.filled {
            self.filled = self.system.read_at(self.file, self.offset, &mut self.buf)?;
            self.offset += self.filled as u64;
            self.cursor = 0;
            if self.filled == 0 {
                return Ok(0);
            }
        }
        let n = (self.filled - self.cursor).min(out.len());
        out[..n].copy_from_slice(&self.buf[self.cursor..self.cursor + n]);
        self.cursor += n;
        Ok(n)
    }

    /// Reads exactly `out.len()` bytes.
    pub fn read_exact(&mut self, mut out: &mut [u8]) -> Result<()> {
        while !out.is_empty() {
            let n = self.read(out)?;
            if n == 0 {
                return Err(Error::from(ErrorKind::UnexpectedEof));
            }
            out = &mut out[n..];
        }
        Ok(())
    }
}

/// A buffered sequential writer over a `File`.
#[must_use = "buffered file writes are lost unless the writer is flushed"]
pub struct Writer<'a> {
    system: &'a dyn FileSystem,
    file: &'a File,
    offset: u64,
    buf: Vec<u8, &'a dyn StdAllocator>,
    capacity: usize,
}

impl<'a> Writer<'a> {
    /// A writer over `file` buffering up to `capacity` bytes with a custom allocator.
    /// Returns `OutOfMemory` if the initial buffer cannot be reserved.
    pub fn new_in(
        system: &'a dyn FileSystem,
        file: &'a File,
        capacity: usize,
        allocator: &'a dyn StdAllocator,
    ) -> Result<Self> {
        let capacity = capacity.max(1);
        let mut buf = Vec::new_in(allocator);
        buf.try_reserve_exact(capacity)
            .map_err(|_| allocation_error())?;
        Ok(Self {
            system,
            file,
            offset: 0,
            buf,
            capacity,
        })
    }

    /// Buffers `data`, flushing once the buffer reaches its capacity.
    pub fn write(&mut self, data: &[u8]) -> Result<usize> {
        let buffered = self
            .buf
            .len()
            .checked_add(data.len())
            .ok_or_else(allocation_error)?;
        if buffered >= self.capacity {
            self.flush()?;
            if data.len() >= self.capacity {
                let mut written = 0;
                while written < data.len() {
                    let n = self
                        .system
                        .write_at(self.file, self.offset, &data[written..])?;
                    if n == 0 {
                        return Err(Error::from(ErrorKind::WriteZero));
                    }
                    written += n;
                    self.offset += n as u64;
                }
                return Ok(data.len());
            }
        }
        self.buf.extend_from_slice(data);
        Ok(data.len())
    }

    /// Writes any buffered bytes through to the file.
    pub fn flush(&mut self) -> Result<()> {
        let mut written = 0;
        while written < self.buf.len() {
            let n = self
                .system
                .write_at(self.file, self.offset, &self.buf[written..])?;
            if n == 0 {
                return Err(Error::from(ErrorKind::WriteZero));
            }
            written += n;
            self.offset += n as u64;
        }
        self.buf.clear();
        Ok(())
    }
}

/// A platform-bound adapter over the generic [`default_contract::SocketReader`].
///
/// Keeping this public struct preserves the original `default-system` API while
/// protocol-core tests use the generic implementation with scripted sockets.
#[must_use = "a socket reader does nothing until it is read"]
pub struct SocketReader<'a> {
    inner: default_contract::SocketReader<'a, Socket>,
}

impl<'a> SocketReader<'a> {
    /// A reader over `socket` receiving into the caller-provided `buf`.
    #[inline]
    pub fn new(system: &'a dyn Network, socket: &'a Socket, buf: &'a mut [u8]) -> Self {
        Self {
            inner: default_contract::SocketReader::new(system, socket, buf),
        }
    }

    /// Returns the internal state `(filled, cursor)`.
    #[inline]
    pub fn state(&self) -> (usize, usize) {
        self.inner.state()
    }

    /// Restores state previously returned by [`state`](Self::state).
    #[inline]
    pub fn restore_state(&mut self, filled: usize, cursor: usize) {
        self.inner.restore_state(filled, cursor);
    }

    /// Every received-but-unconsumed byte, contiguous.
    #[inline]
    pub fn buffered(&self) -> &[u8] {
        self.inner.buffered()
    }

    /// Whether unconsumed bytes fill the complete backing buffer.
    #[inline]
    pub fn is_full(&self) -> bool {
        self.inner.is_full()
    }

    /// The backing buffer's length.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.inner.capacity()
    }

    /// Marks the first `n` buffered bytes consumed.
    #[inline]
    pub fn consume(&mut self, n: usize) {
        self.inner.consume(n);
    }

    /// Receives more bytes onto the buffer.
    #[inline]
    pub fn fill(&mut self) -> Result<usize> {
        self.inner.fill()
    }

    /// Reads up to `out.len()` bytes.
    #[inline]
    pub fn read(&mut self, out: &mut [u8]) -> Result<usize> {
        self.inner.read(out)
    }

    /// Reads exactly `out.len()` bytes or reports `UnexpectedEof`.
    #[inline]
    pub fn read_exact(&mut self, out: &mut [u8]) -> Result<()> {
        self.inner.read_exact(out)
    }
}

/// A platform-bound adapter over the generic [`default_contract::SocketWriter`].
#[must_use = "buffered socket writes are lost unless the writer is flushed"]
pub struct SocketWriter<'a> {
    inner: default_contract::SocketWriter<'a, Socket>,
}

impl<'a> SocketWriter<'a> {
    /// A writer over `socket` buffering into caller-owned `buf`.
    #[inline]
    pub fn new(system: &'a dyn Network, socket: &'a Socket, buf: &'a mut [u8]) -> Self {
        Self {
            inner: default_contract::SocketWriter::new(system, socket, buf),
        }
    }

    /// Progress of the current logical batch.
    #[inline]
    pub fn progress(&self) -> WriteProgress {
        self.inner.progress()
    }

    /// Bytes buffered but not yet sent.
    #[inline]
    pub fn buffered_len(&self) -> usize {
        self.inner.buffered_len()
    }

    /// Buffers `data`, sending complete buffer-sized spans as needed.
    #[inline]
    pub fn write(&mut self, data: &[u8]) -> Result<usize> {
        self.inner.write(data)
    }

    /// Sends every buffered byte and commits this logical batch.
    #[inline]
    pub fn flush(&mut self) -> Result<()> {
        self.inner.flush()
    }
}

/// A buffered reader over a neutral `Stream`.
#[must_use = "a stream reader does nothing until a line is read"]
pub struct StreamReader<'a> {
    stream: Stream,
    buf: Vec<u8, &'a dyn StdAllocator>,
    max_line: usize,
}

impl<'a> StreamReader<'a> {
    /// Wraps `stream` with an internal buffer and a custom allocator.
    pub fn new_in(stream: Stream, allocator: &'a dyn StdAllocator) -> Self {
        Self::with_max_line_in(stream, DEFAULT_MAX_STREAM_LINE, allocator)
    }

    /// Wraps `stream` and rejects lines longer than `max_line` bytes.
    pub fn with_max_line_in(
        stream: Stream,
        max_line: usize,
        allocator: &'a dyn StdAllocator,
    ) -> Self {
        Self {
            stream,
            buf: Vec::new_in(allocator),
            max_line,
        }
    }

    fn validate_line_length(&self) -> Result<()> {
        match self.buf.iter().position(|&byte| byte == b'\n') {
            Some(position) if position + 1 > self.max_line => Err(line_too_long()),
            None if self.buf.len() > self.max_line => Err(line_too_long()),
            _ => Ok(()),
        }
    }

    fn append(&mut self, bytes: &[u8]) -> Result<()> {
        self.buf
            .try_reserve(bytes.len())
            .map_err(|_| allocation_error())?;
        self.buf.extend_from_slice(bytes);
        self.validate_line_length()
    }

    /// Reads only as much as can still belong to the current line. When the buffer is
    /// exactly full, a one-byte stack probe distinguishes EOF from an over-limit line
    /// without ever retaining `max_line + read_chunk` bytes.
    fn read_more(&mut self, system: &dyn Pipe, chunk: &mut [u8]) -> Result<usize> {
        let remaining = self.max_line.saturating_sub(self.buf.len());
        if remaining == 0 {
            let mut probe = [0u8; 1];
            let n = system.read_stream(self.stream, &mut probe)?;
            return if n == 0 { Ok(0) } else { Err(line_too_long()) };
        }

        let read_len = chunk.len().min(remaining);
        let n = system.read_stream(self.stream, &mut chunk[..read_len])?;
        self.append(&chunk[..n])?;
        Ok(n)
    }

    /// Reads bytes until a newline (`\n`) is found and appends lossy UTF-8 to an
    /// allocator-aware string. The output keeps the allocator chosen by its caller.
    pub fn read_line<A2: StdAllocator + Clone>(
        &mut self,
        system: &dyn Pipe,
        out: &mut default_contract::String<A2>,
    ) -> Result<usize> {
        let mut chunk = [0u8; 4096];
        loop {
            if let Some(pos) = self.buf.iter().position(|&b| b == b'\n') {
                self.validate_line_length()?;
                out.try_push_utf8_lossy(&self.buf[..=pos])
                    .map_err(|_| allocation_error())?;
                self.buf.drain(..=pos);
                return Ok(pos + 1);
            }

            let n = self.read_more(system, &mut chunk)?;
            if n == 0 {
                let len = self.buf.len();
                if len != 0 {
                    self.validate_line_length()?;
                    out.try_push_utf8_lossy(&self.buf)
                        .map_err(|_| allocation_error())?;
                    self.buf.clear();
                }
                return Ok(len);
            }
        }
    }

    /// Reads bytes until a newline (`\n`) is found, returning the line as a custom-allocated vector.
    pub fn read_line_in<A2: StdAllocator + Clone>(
        &mut self,
        system: &dyn Pipe,
        out: &mut Vec<u8, A2>,
    ) -> Result<usize> {
        let mut chunk = [0u8; 4096];
        loop {
            if let Some(pos) = self.buf.iter().position(|&b| b == b'\n') {
                self.validate_line_length()?;
                out.try_reserve(pos + 1).map_err(|_| allocation_error())?;
                let drained = self.buf.drain(..=pos);
                out.extend(drained);
                return Ok(pos + 1);
            }

            let n = self.read_more(system, &mut chunk)?;
            if n == 0 {
                if !self.buf.is_empty() {
                    let len = self.buf.len();
                    self.validate_line_length()?;
                    out.try_reserve(len).map_err(|_| allocation_error())?;
                    let drained = self.buf.drain(..);
                    out.extend(drained);
                    return Ok(len);
                }
                return Ok(0);
            }
        }
    }
}
