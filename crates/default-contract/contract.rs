//! `default-contract` — the common types, interfaces, and traits for the default framework.
//! This includes standard I/O capability traits (FileSystem, Network, Pipe, Time, Task)
//! and allocator-aware helper types like `String`.

#![feature(allocator_api)]

mod protocol;
mod socket_io;

use std::{
    alloc::{AllocError, Allocator as StdAllocator},
    cell::RefCell,
    io::{Error, ErrorKind, Result},
    net::SocketAddr,
    path::Path,
    rc::{Rc, Weak},
    sync::atomic::AtomicU32,
    time::{Duration, Instant},
};

pub use protocol::{Deadline, DeliveryState, SessionDisposition, TerminalState, WriteProgress};
pub use socket_io::{SocketReader, SocketWriter};

/// How to open a file — an impl-agnostic subset of `std::fs::OpenOptions`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
#[must_use = "open options must be passed to FileSystem::open"]
pub struct OpenOptions {
    read: bool,
    write: bool,
    create: bool,
    truncate: bool,
    append: bool,
}

impl OpenOptions {
    /// Open an existing file read-only.
    pub fn read() -> Self {
        Self {
            read: true,
            ..Self::default()
        }
    }

    /// Create (or truncate) a file for writing.
    pub fn create() -> Self {
        Self {
            write: true,
            create: true,
            truncate: true,
            ..Self::default()
        }
    }

    /// Also allow reading.
    pub fn with_read(mut self, read: bool) -> Self {
        self.read = read;
        self
    }

    /// Also allow writing.
    pub fn with_write(mut self, write: bool) -> Self {
        self.write = write;
        self
    }

    /// Create the file when it does not exist.
    pub fn with_create(mut self, create: bool) -> Self {
        self.create = create;
        self
    }

    /// Truncate the file when it is opened for writing.
    pub fn with_truncate(mut self, truncate: bool) -> Self {
        self.truncate = truncate;
        self
    }

    /// Append instead of truncating (implies write).
    pub fn with_append(mut self, append: bool) -> Self {
        self.append = append;
        self.write |= append;
        self.truncate &= !append;
        self
    }

    /// Whether reads are enabled.
    pub fn is_read(self) -> bool {
        self.read
    }

    /// Whether writes are enabled.
    pub fn is_write(self) -> bool {
        self.write
    }

    /// Whether a missing file should be created.
    pub fn should_create(self) -> bool {
        self.create
    }

    /// Whether an existing file should be truncated.
    pub fn should_truncate(self) -> bool {
        self.truncate
    }

    /// Whether writes append to the file.
    pub fn is_append(self) -> bool {
        self.append
    }
}

/// File I/O interfaces.
pub trait FileSystem<File> {
    /// Opens `path` per `options`.
    fn open(&self, path: &Path, options: OpenOptions) -> Result<File>;

    /// Reads into `buf` starting at byte `offset`.
    fn read_at(&self, file: &File, offset: u64, buf: &mut [u8]) -> Result<usize>;

    /// Writes `buf` starting at byte `offset`.
    fn write_at(&self, file: &File, offset: u64, buf: &[u8]) -> Result<usize>;
}

/// Socket I/O interfaces.
pub trait Network<Socket> {
    /// Accepts a connection on the `listener` socket.
    fn accept(&self, listener: &Socket) -> Result<Socket>;

    /// Connects a new TCP socket to `addr`.
    fn connect(&self, addr: SocketAddr) -> Result<Socket>;

    /// Connects a new TCP socket to `addr`, waiting for at most `timeout`.
    ///
    /// A zero timeout must fail with [`ErrorKind::TimedOut`]
    /// without starting a connection attempt.
    fn connect_timeout(&self, addr: SocketAddr, timeout: Duration) -> Result<Socket>;

    /// Connects a new Unix-domain stream socket to `path`.
    fn connect_unix(&self, path: &Path) -> Result<Socket>;

    /// Connects a new Unix-domain stream socket to a Linux abstract address `name`.
    fn connect_unix_abstract(&self, name: &[u8]) -> Result<Socket> {
        let _ = name;
        Err(Error::from(ErrorKind::Unsupported))
    }

    /// Sends from `buf` on `socket`.
    fn send(&self, socket: &Socket, buf: &[u8]) -> Result<usize>;

    /// Sends from `buf`, waiting for at most `timeout`.
    fn send_timeout(&self, socket: &Socket, buf: &[u8], timeout: Duration) -> Result<usize>;

    /// Sends from `buf` on `socket` zero-copy.
    fn send_zc(&self, socket: &Socket, buf: &[u8]) -> Result<usize> {
        self.send(socket, buf)
    }

    /// Receives into `buf` from `socket`.
    fn recv(&self, socket: &Socket, buf: &mut [u8]) -> Result<usize>;

    /// Receives into `buf`, waiting for at most `timeout`.
    fn recv_timeout(&self, socket: &Socket, buf: &mut [u8], timeout: Duration) -> Result<usize>;

    /// Resolves `host`:`port` to socket addresses.
    fn resolve(&self, host: &str, port: u16, cb: &mut dyn FnMut(SocketAddr)) -> Result<()>;

    /// Resolves `host`:`port`, waiting for at most `timeout`.
    ///
    /// A zero timeout must fail with [`ErrorKind::TimedOut`]
    /// without starting resolution or invoking `cb`. Implementations may be unable to cancel an
    /// operating-system resolver call which has already begun, but must stop waiting at the
    /// timeout and must not invoke `cb` later.
    fn resolve_timeout(
        &self,
        host: &str,
        port: u16,
        cb: &mut dyn FnMut(SocketAddr),
        timeout: Duration,
    ) -> Result<()>;

    /// Accepts the next connection on `listener` (multishot).
    fn accept_multishot(&self, listener: &Socket) -> Result<Socket> {
        self.accept(listener)
    }

    /// Receives the next bytes from `socket` (multishot + provided buffers).
    fn recv_multishot(&self, socket: &Socket, buf: &mut [u8]) -> Result<usize> {
        self.recv(socket, buf)
    }

    /// Sets TCP socket options on `socket`.
    fn set_tcp_options(
        &self,
        socket: &Socket,
        nodelay: bool,
        sndbuf: Option<usize>,
        rcvbuf: Option<usize>,
    ) -> Result<()> {
        let _ = (socket, nodelay, sndbuf, rcvbuf);
        Ok(())
    }
}

/// Byte-stream IO over a borrowed `Stream` handle.
pub trait Pipe<Stream> {
    /// Waits until `stream` is readable or `timeout` elapses.
    fn wait_readable(&self, stream: Stream, timeout: Duration) -> Result<bool>;

    /// Reads from a non-seekable byte `Stream`.
    fn read_stream(&self, stream: Stream, buf: &mut [u8]) -> Result<usize>;

    /// Writes to a non-seekable byte `Stream`.
    fn write_stream(&self, stream: Stream, buf: &[u8]) -> Result<usize>;
}

/// The clock + timers.
pub trait Time {
    /// A monotonic instant.
    fn now(&self) -> Instant;

    /// Waits for `duration` cooperatives.
    fn sleep(&self, duration: Duration);
}

/// Structured concurrency interfaces.
pub trait Task<File, Socket, Stream> {
    /// Spawns `body` as a joinable frame.
    ///
    /// Dropping the returned registration detaches the frame. Implementations must
    /// then stop retaining completion metadata once the frame finishes.
    fn spawn_erased(
        &self,
        stack_size: usize,
        body: FrameBody<File, Socket, Stream>,
    ) -> FrameRegistration;

    /// Parks the caller until frame `frame` completes.
    fn join_frame(&self, frame: FrameId);

    /// Requests cancellation of `frame`.
    fn cancel_frame(&self, frame: FrameId);

    /// Whether the currently running frame has been cancelled.
    fn frame_cancelled(&self) -> bool;

    /// Parks the caller until the shared atomic `word` differs from `expected`.
    fn park_until_changed(&self, word: &AtomicU32, expected: u32);

    /// Parks the caller until `word` differs from `expected` or `timeout` elapses.
    ///
    /// Returns `true` only after observing a different value and `false` on timeout or frame
    /// cancellation. A zero timeout performs no park. Implementations absorb spurious wakes and
    /// preserve one absolute budget across any required re-arming.
    fn park_until_changed_timeout(
        &self,
        word: &AtomicU32,
        expected: u32,
        timeout: Duration,
    ) -> bool;
}

/// Frame-boundary I/O: filesystem, network, pipes, time, tasks, and [`Pages`].
///
/// Not a general-purpose byte allocator — pass allocators explicitly (`*_in`).
pub trait System<File, Socket, Stream>:
    FileSystem<File> + Network<Socket> + Pipe<Stream> + Time + Task<File, Socket, Stream> + Pages
{
}

impl<
    T: FileSystem<File> + Network<Socket> + Pipe<Stream> + Time + Task<File, Socket, Stream> + Pages,
    File,
    Socket,
    Stream,
> System<File, Socket, Stream> for T
{
}

/// A type-erased frame body.
pub type FrameBody<File, Socket, Stream> = Box<dyn FnOnce(&dyn System<File, Socket, Stream>)>;

/// Identifies a spawned frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FrameId(pub u64);

/// Runtime-side lifecycle operation held by a joinable frame registration.
///
/// Detaching is local, infallible bookkeeping. Implementations must not block,
/// perform I/O, cancel the frame, or panic from [`detach_frame`](Self::detach_frame).
pub trait FrameLifecycle {
    /// Releases the right to join `frame` and any retained completion metadata.
    /// A live detached frame continues running.
    fn detach_frame(&self, frame: FrameId);
}

/// Runtime registration proving that a frame may still be joined.
///
/// It is primarily the erased seam between [`Task::spawn_erased`] and [`Future`].
/// Dropping it is equivalent to [`detach`](Self::detach): the frame keeps running,
/// but its eventual completion is not retained by the scheduler.
#[must_use = "a frame registration must be joined or explicitly detached"]
pub struct FrameRegistration {
    frame: FrameId,
    lifecycle: Option<Weak<dyn FrameLifecycle>>,
}

impl FrameRegistration {
    /// Creates a joinable registration for a runtime implementation.
    ///
    /// The registration stores only a weak reference; the runtime remains the
    /// independent owner of `lifecycle` while any of its frames are live.
    pub fn new<L>(frame: FrameId, lifecycle: &Rc<L>) -> Self
    where
        L: FrameLifecycle + 'static,
    {
        let lifecycle = Rc::downgrade(lifecycle);
        let lifecycle: Weak<dyn FrameLifecycle> = lifecycle;
        Self {
            frame,
            lifecycle: Some(lifecycle),
        }
    }

    /// The registered frame's identifier.
    pub fn id(&self) -> FrameId {
        self.frame
    }

    /// Detaches the frame and returns its identifier for optional later cancellation.
    pub fn detach(mut self) -> FrameId {
        self.detach_now();
        self.frame
    }

    fn joined(&mut self) {
        self.lifecycle = None;
    }

    fn detach_now(&mut self) {
        if let Some(lifecycle) = self.lifecycle.take().and_then(|weak| weak.upgrade()) {
            lifecycle.detach_frame(self.frame);
        }
    }
}

impl Drop for FrameRegistration {
    fn drop(&mut self) {
        self.detach_now();
    }
}

/// A handle to a spawned frame's eventual `T`.
#[must_use = "a future must be joined or explicitly detached"]
pub struct Future<T> {
    frame: FrameRegistration,
    slot: Rc<RefCell<Option<T>>>,
}

impl<T> Future<T> {
    /// The spawned frame's id.
    pub fn id(&self) -> FrameId {
        self.frame.id()
    }

    /// Parks the caller until the frame completes, then returns its value.
    pub fn join<File, Socket, Stream>(mut self, system: &dyn Task<File, Socket, Stream>) -> T {
        system.join_frame(self.frame.id());
        self.frame.joined();
        self.slot
            .borrow_mut()
            .take()
            .expect("a joined frame leaves its result")
    }

    /// Lets the frame continue independently and discards its eventual value.
    ///
    /// Detaching performs only local scheduler bookkeeping; it does not park or
    /// cancel the frame. The returned id may still be passed to [`Task::cancel_frame`].
    pub fn detach(self) -> FrameId {
        self.frame.detach()
    }
}

/// Spawns `f` as a joinable frame.
///
/// Join the returned [`Future`] for its value or call [`Future::detach`] for an
/// intentional background frame. Dropping it also detaches as a non-blocking fallback.
pub fn spawn<File, Socket, Stream, T: 'static>(
    system: &dyn Task<File, Socket, Stream>,
    stack_size: usize,
    f: impl FnOnce(&dyn System<File, Socket, Stream>) -> T + 'static,
) -> Future<T> {
    let slot = Rc::new(RefCell::new(None));
    let write = slot.clone();
    let frame = system.spawn_erased(
        stack_size,
        Box::new(move |system| *write.borrow_mut() = Some(f(system))),
    );
    Future { frame, slot }
}

/// The per-runtime coroutine-stack pool budget.
pub fn stack_pool_budget(total_ram: u64, cpus: usize) -> usize {
    const RAM_DIVISOR: u64 = 64;
    const MIN: u64 = 8 * 1024 * 1024;
    const MAX: u64 = 256 * 1024 * 1024;
    let cpus = cpus.max(1) as u64;
    ((total_ram / RAM_DIVISOR / cpus).clamp(MIN, MAX)) as usize
}

pub const DEFAULT_DECAY_IDLE_THRESHOLD: Duration = Duration::from_secs(5);
pub const DEFAULT_DECAY_SWEEP_INTERVAL: Duration = Duration::from_secs(1);

/// Construction-time tunables for one runtime's coroutine-stack pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
#[must_use = "a runtime configuration must be passed to a runtime or cluster"]
pub struct RuntimeConfig {
    idle_pool_budget: usize,
    decay_idle_threshold: Duration,
    decay_sweep_interval: Duration,
}

impl RuntimeConfig {
    /// Creates an explicit stack-pool policy.
    pub const fn new(
        idle_pool_budget: usize,
        decay_idle_threshold: Duration,
        decay_sweep_interval: Duration,
    ) -> Self {
        Self {
            idle_pool_budget,
            decay_idle_threshold,
            decay_sweep_interval,
        }
    }

    /// Derives the default policy from total RAM and the worker count.
    pub fn for_machine(total_ram: u64, cpus: usize) -> Self {
        Self::new(
            stack_pool_budget(total_ram, cpus),
            DEFAULT_DECAY_IDLE_THRESHOLD,
            DEFAULT_DECAY_SWEEP_INTERVAL,
        )
    }

    /// Maximum bytes retained by the idle coroutine-stack pool.
    pub const fn idle_pool_budget(self) -> usize {
        self.idle_pool_budget
    }

    /// Minimum idle age before a stack becomes eligible for decay.
    pub const fn decay_idle_threshold(self) -> Duration {
        self.decay_idle_threshold
    }

    /// Minimum time between stack-pool decay sweeps.
    pub const fn decay_sweep_interval(self) -> Duration {
        self.decay_sweep_interval
    }

    /// Replaces the idle stack-pool byte budget.
    pub const fn with_idle_pool_budget(mut self, budget: usize) -> Self {
        self.idle_pool_budget = budget;
        self
    }

    /// Replaces the minimum idle age used by decay.
    pub const fn with_decay_idle_threshold(mut self, threshold: Duration) -> Self {
        self.decay_idle_threshold = threshold;
        self
    }

    /// Replaces the minimum interval between decay sweeps.
    pub const fn with_decay_sweep_interval(mut self, interval: Duration) -> Self {
        self.decay_sweep_interval = interval;
        self
    }
}

/// OS virtual memory: map and unmap page-granular regions.
///
/// Part of [`System`]. Not a general-purpose byte allocator.
///
/// # Safety
///
/// [`map`](Self::map) / [`map_prefer_huge`](Self::map_prefer_huge) must return live,
/// page-aligned mappings of at least the requested size. A mapping stays valid until the same
/// region is passed to [`unmap`](Self::unmap).
pub unsafe trait Pages {
    /// Hardware / OS page size in bytes.
    fn page_size(&self) -> usize;

    /// Map `pages` anonymous pages (read+write). Returns a page-aligned pointer.
    fn map(&self, pages: usize) -> std::result::Result<*mut u8, AllocError>;

    /// Hard-unmap a region previously returned by [`map`](Self::map).
    /// `pages` must match the original mapping size.
    ///
    /// # Safety
    ///
    /// `ptr` must be a live mapping returned by this instance and `pages` must
    /// match the original mapping size. No references into the region may remain.
    unsafe fn unmap(&self, ptr: *mut u8, pages: usize);

    /// Soft-release committed pages (RSS), keeping the virtual reservation when the
    /// OS supports it (`madvise(MADV_DONTNEED)` / `DiscardVirtualMemory`). Default:
    /// falls back to [`unmap`](Self::unmap).
    ///
    /// # Safety
    ///
    /// `ptr..ptr + pages * page_size()` must be a live, exclusively disposable
    /// portion of a mapping owned by this instance. Callers must tolerate its
    /// contents being discarded.
    unsafe fn release(&self, ptr: *mut u8, pages: usize) {
        unsafe { self.unmap(ptr, pages) };
    }

    /// Best-effort map preferring huge pages (Linux `MADV_HUGEPAGE` / large pages).
    /// Default: same as [`map`](Self::map). Failure of the huge hint must not fail the map.
    fn map_prefer_huge(&self, pages: usize) -> std::result::Result<*mut u8, AllocError> {
        self.map(pages)
    }
}

/// A UTF-8 encoded, growable string. Always requires an allocator (`new_in` / `from_str_in` /
/// [`format_in!`]); there is no ambient default. Methods prefixed with `try_` propagate
/// allocation failure. Their convenience counterparts make the panic policy explicit.
#[derive(Clone)]
pub struct String<A: StdAllocator + Clone> {
    buf: Vec<u8, A>,
}

impl<A: StdAllocator + Clone> String<A> {
    /// Create a new empty String using the given allocator.
    pub fn new_in(alloc: A) -> Self {
        Self {
            buf: Vec::new_in(alloc),
        }
    }

    /// Create a String from a string slice using the given allocator.
    ///
    /// # Panics
    ///
    /// Panics if `alloc` cannot reserve the result. Use [`try_from_str_in`](Self::try_from_str_in)
    /// when allocation failure must be propagated.
    #[track_caller]
    pub fn from_str_in(s: &str, alloc: A) -> Self {
        Self::try_from_str_in(s, alloc).expect("allocate String::from_str_in")
    }

    /// Fallibly creates a string from `s` using `alloc`.
    pub fn try_from_str_in(
        s: &str,
        alloc: A,
    ) -> std::result::Result<Self, std::collections::TryReserveError> {
        let mut buf = Vec::new_in(alloc);
        buf.try_reserve_exact(s.len())?;
        buf.extend_from_slice(s.as_bytes());
        Ok(Self { buf })
    }

    /// Try to create a String from raw bytes. Returns standard Utf8Error on invalid UTF-8.
    pub fn from_utf8_in(vec: Vec<u8, A>) -> std::result::Result<Self, std::str::Utf8Error> {
        std::str::from_utf8(&vec)?;
        Ok(Self { buf: vec })
    }

    /// Create a string from possibly-invalid UTF-8 using `alloc` for the owned result.
    ///
    /// Invalid byte sequences are replaced with `U+FFFD`, matching
    /// [`std::string::String::from_utf8_lossy`] without constructing an ambient
    /// globally-allocated intermediate string.
    ///
    /// # Panics
    ///
    /// Panics if `alloc` cannot reserve the result. Use
    /// [`try_from_utf8_lossy_in`](Self::try_from_utf8_lossy_in) to propagate failure.
    #[track_caller]
    pub fn from_utf8_lossy_in(bytes: &[u8], alloc: A) -> Self {
        Self::try_from_utf8_lossy_in(bytes, alloc).expect("allocate String::from_utf8_lossy_in")
    }

    /// Fallibly creates a lossy UTF-8 string using `alloc` for all storage.
    pub fn try_from_utf8_lossy_in(
        bytes: &[u8],
        alloc: A,
    ) -> std::result::Result<Self, std::collections::TryReserveError> {
        let mut out = Self::new_in(alloc);
        out.try_push_utf8_lossy(bytes)?;
        Ok(out)
    }

    /// Fallibly reserves space for at least `additional` more UTF-8 bytes.
    pub fn try_reserve(
        &mut self,
        additional: usize,
    ) -> std::result::Result<(), std::collections::TryReserveError> {
        self.buf.try_reserve(additional)
    }

    /// Fallibly appends `s` without using an ambient allocator.
    pub fn try_push_str(
        &mut self,
        s: &str,
    ) -> std::result::Result<(), std::collections::TryReserveError> {
        self.buf.try_reserve(s.len())?;
        self.buf.extend_from_slice(s.as_bytes());
        Ok(())
    }

    /// Fallibly appends `c` without using an ambient allocator.
    pub fn try_push(
        &mut self,
        c: char,
    ) -> std::result::Result<(), std::collections::TryReserveError> {
        self.buf.try_reserve(c.len_utf8())?;
        let mut bytes = [0u8; 4];
        self.buf
            .extend_from_slice(c.encode_utf8(&mut bytes).as_bytes());
        Ok(())
    }

    /// Fallibly appends lossy UTF-8. Capacity is reserved before mutation, so
    /// an allocation failure leaves the string unchanged.
    pub fn try_push_utf8_lossy(
        &mut self,
        bytes: &[u8],
    ) -> std::result::Result<(), std::collections::TryReserveError> {
        let mut required = 0usize;
        let mut remaining = bytes;
        while !remaining.is_empty() {
            match std::str::from_utf8(remaining) {
                Ok(valid) => {
                    required = match required.checked_add(valid.len()) {
                        Some(required) => required,
                        None => {
                            self.buf.try_reserve(usize::MAX)?;
                            unreachable!("an overflowing reserve must fail")
                        }
                    };
                    break;
                }
                Err(error) => {
                    required = match required
                        .checked_add(error.valid_up_to())
                        .and_then(|len| len.checked_add('\u{fffd}'.len_utf8()))
                    {
                        Some(required) => required,
                        None => {
                            self.buf.try_reserve(usize::MAX)?;
                            unreachable!("an overflowing reserve must fail")
                        }
                    };
                    remaining = match error.error_len() {
                        Some(invalid) => &remaining[error.valid_up_to() + invalid..],
                        None => break,
                    };
                }
            }
        }
        self.buf.try_reserve(required)?;

        let mut remaining = bytes;
        while !remaining.is_empty() {
            match std::str::from_utf8(remaining) {
                Ok(valid) => {
                    self.push_str(valid);
                    break;
                }
                Err(error) => {
                    let valid = error.valid_up_to();
                    // SAFETY: `Utf8Error::valid_up_to` identifies a valid UTF-8 prefix.
                    self.push_str(unsafe { std::str::from_utf8_unchecked(&remaining[..valid]) });
                    self.push('\u{fffd}');
                    remaining = match error.error_len() {
                        Some(invalid) => &remaining[valid + invalid..],
                        None => break,
                    };
                }
            }
        }
        Ok(())
    }

    /// Push a string slice onto the end of this string.
    ///
    /// # Panics
    ///
    /// Panics on allocation failure. Use [`try_push_str`](Self::try_push_str) to propagate it.
    #[track_caller]
    pub fn push_str(&mut self, s: &str) {
        self.try_push_str(s).expect("allocate String::push_str");
    }

    /// Push a character onto the end of this string.
    ///
    /// # Panics
    ///
    /// Panics on allocation failure. Use [`try_push`](Self::try_push) to propagate it.
    #[track_caller]
    pub fn push(&mut self, c: char) {
        self.try_push(c).expect("allocate String::push");
    }

    /// Clear the string contents.
    pub fn clear(&mut self) {
        self.buf.clear();
    }

    /// Borrow the string as a string slice.
    pub fn as_str(&self) -> &str {
        // SAFETY: we validate UTF-8 on creation and manipulation
        unsafe { std::str::from_utf8_unchecked(&self.buf) }
    }

    /// Borrow the string as a mutable string slice.
    pub fn as_mut_str(&mut self) -> &mut str {
        // SAFETY: we validate UTF-8 on creation and manipulation
        unsafe { std::str::from_utf8_unchecked_mut(&mut self.buf) }
    }

    /// Extract the underlying vector.
    pub fn into_bytes(self) -> Vec<u8, A> {
        self.buf
    }

    /// Formats arguments into a new `String` using the given allocator.
    pub fn format_in(alloc: A, args: std::fmt::Arguments<'_>) -> Self {
        use std::fmt::Write;
        let mut s = Self::new_in(alloc);
        let _ = s.write_fmt(args);
        s
    }
}

impl<A: StdAllocator + Clone> std::fmt::Write for String<A> {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        self.push_str(s);
        Ok(())
    }
}

impl<A: StdAllocator + Clone> std::ops::Deref for String<A> {
    type Target = str;

    fn deref(&self) -> &Self::Target {
        self.as_str()
    }
}

impl<A: StdAllocator + Clone> std::ops::DerefMut for String<A> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_mut_str()
    }
}

impl<A: StdAllocator + Clone> AsRef<str> for String<A> {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl<A: StdAllocator + Clone> std::borrow::Borrow<str> for String<A> {
    fn borrow(&self) -> &str {
        self.as_str()
    }
}

impl<A: StdAllocator + Clone> std::fmt::Display for String<A> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.as_str())
    }
}

impl<A: StdAllocator + Clone> std::fmt::Debug for String<A> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self.as_str())
    }
}

impl<A: StdAllocator + Clone, B: StdAllocator + Clone> PartialEq<String<B>> for String<A> {
    fn eq(&self, other: &String<B>) -> bool {
        self.as_str() == other.as_str()
    }
}

impl<A: StdAllocator + Clone> PartialEq<str> for String<A> {
    fn eq(&self, other: &str) -> bool {
        self.as_str() == other
    }
}

impl<A: StdAllocator + Clone> PartialEq<&str> for String<A> {
    fn eq(&self, other: &&str) -> bool {
        self.as_str() == *other
    }
}

impl<A: StdAllocator + Clone> Eq for String<A> {}

impl<A: StdAllocator + Clone> std::hash::Hash for String<A> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.as_str().hash(state);
    }
}

#[macro_export]
macro_rules! format_in {
    ($alloc:expr, $($arg:tt)*) => {
        $crate::String::format_in($alloc, format_args!($($arg)*))
    };
}

#[cfg(test)]
mod contract_test;
