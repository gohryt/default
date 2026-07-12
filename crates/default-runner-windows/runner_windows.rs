//! Windows backend: a per-thread [`Runtime`] driving stackful coroutines ("frames",
//! via `corosensei`) over an I/O completion port (IOCP). A frame calls
//! blocking-*looking* `default_system::System` operations; file reads/writes are issued as
//! overlapped ops associated with the port and the frame is parked until the
//! completion packet arrives; timers ride the port's wait timeout. Frames
//! use `default_system::spawn` to create children and join them (structured concurrency).
//!
//! Timer (`sleep`), file IO (`open`/`read_at`/`write_at`), `spawn`/`join`, and the
//! cross-thread mailbox: a send posts to the port (`PostQueuedCompletionStatus`), which
//! resumes the parked *frame* — so a sibling frame keeps running while the receiver waits.

#![cfg(target_os = "windows")]
#![feature(allocator_api)]

#[cfg(test)]
mod runner_windows_test;

use std::{
    cell::{Cell, RefCell},
    collections::{BTreeMap, HashMap, HashSet, VecDeque},
    ffi::c_void,
    hash::{BuildHasherDefault, Hasher},
    net::SocketAddr,
    os::windows::{
        fs::OpenOptionsExt,
        io::{
            AsRawHandle, AsRawSocket, BorrowedHandle, FromRawHandle, FromRawSocket, OwnedSocket,
            RawSocket,
        },
    },
    path::Path,
    ptr,
    rc::Rc,
    sync::atomic::{AtomicU32, Ordering},
    time::{Duration, Instant},
};

/// Hasher for runtime-owned integer identifiers.
///
/// Every key used through these aliases is allocated by this runtime or by the OS; none is
/// attacker-controlled HTTP/PostgreSQL input. Avoiding `RandomState` therefore removes needless
/// SipHash keying from the scheduler hot path without weakening a public hash table. The final
/// SplitMix64 avalanche still gives hashbrown well-distributed control bytes for monotonic ids.
#[derive(Default)]
struct TrustedIntegerHasher(u64);

impl Hasher for TrustedIntegerHasher {
    fn finish(&self) -> u64 {
        let mut value = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }

    fn write(&mut self, bytes: &[u8]) {
        // Fallback for accidental non-integer use. The aliases below deliberately only carry
        // primitive integer keys and `FrameId`, whose derived `Hash` calls `write_u64`.
        let mut value = 0xcbf2_9ce4_8422_2325;
        for &byte in bytes {
            value ^= u64::from(byte);
            value = value.wrapping_mul(0x0000_0100_0000_01b3);
        }
        self.0 = value;
    }

    fn write_u64(&mut self, value: u64) {
        self.0 = value;
    }

    fn write_usize(&mut self, value: usize) {
        self.0 = value as u64;
    }

    fn write_i32(&mut self, value: i32) {
        self.0 = value as u32 as u64;
    }
}

type IntegerMap<K, V> = HashMap<K, V, BuildHasherDefault<TrustedIntegerHasher>>;
type IntegerSet<K> = HashSet<K, BuildHasherDefault<TrustedIntegerHasher>>;

use corosensei::{
    Coroutine, CoroutineResult, Yielder,
    stack::{DefaultStack, Stack, StackTebFields},
};
use default_contract::{
    FileSystem, FrameId, FrameLifecycle, FrameRegistration, Network, OpenOptions, Pipe,
    RuntimeConfig, System, Task, Time,
};
use default_runner::FrameCompletionInterest as CompletionInterest;

pub struct File(std::fs::File);

impl File {
    pub fn from_std(file: std::fs::File) -> Self {
        File(file)
    }

    pub fn as_std(&self) -> &std::fs::File {
        &self.0
    }
}

pub struct Socket {
    inner: OwnedSocket,
    associated: std::sync::atomic::AtomicBool,
}

impl Socket {
    pub fn from_owned(socket: OwnedSocket) -> Self {
        Socket {
            inner: socket,
            associated: std::sync::atomic::AtomicBool::new(false),
        }
    }

    pub fn as_raw_socket(&self) -> RawSocket {
        self.inner.as_raw_socket()
    }

    pub fn from_std_stream(stream: std::net::TcpStream) -> Self {
        Socket {
            inner: OwnedSocket::from(stream),
            associated: std::sync::atomic::AtomicBool::new(false),
        }
    }

    pub fn bind(addr: SocketAddr) -> std::io::Result<(Socket, SocketAddr)> {
        let listener = std::net::TcpListener::bind(addr)?;
        let local = listener.local_addr()?;
        Ok((
            Socket {
                inner: OwnedSocket::from(listener),
                associated: std::sync::atomic::AtomicBool::new(false),
            },
            local,
        ))
    }

    fn swap_associated(&self, value: bool) -> bool {
        self.associated
            .swap(value, std::sync::atomic::Ordering::SeqCst)
    }
}

#[derive(Clone, Copy)]
pub struct Stream(std::os::windows::io::RawHandle);

impl Stream {
    /// Creates a copyable stream token from a borrowed handle.
    ///
    /// # Safety
    ///
    /// The handle must remain open and refer to the same stream for every use of the returned
    /// token and any copies made from it.
    pub unsafe fn from_borrowed_handle(handle: BorrowedHandle<'_>) -> Self {
        Stream(handle.as_raw_handle())
    }

    pub fn as_handle(&self) -> BorrowedHandle<'_> {
        unsafe { BorrowedHandle::borrow_raw(self.0) }
    }
}

pub type FrameBody = default_contract::FrameBody<File, Socket, Stream>;
// `DiscardVirtualMemory` drops an idle pooled stack's committed pages (RSS) while
// keeping the mapping — the Win8.1+ `MADV_DONTNEED` twin (stack decay).
use windows::{
    Win32::{
        Foundation::{
            ERROR_HANDLE_EOF, ERROR_IO_PENDING, ERROR_OPERATION_ABORTED, HANDLE,
            INVALID_HANDLE_VALUE,
        },
        Networking::WinSock::{
            AF_INET, AF_INET6, AcceptEx, IPPROTO_TCP, LPFN_CONNECTEX,
            SIO_GET_EXTENSION_FUNCTION_POINTER, SO_RCVBUF, SO_SNDBUF, SO_UPDATE_ACCEPT_CONTEXT,
            SOCK_STREAM, SOCKADDR, SOCKET, SOL_SOCKET, TCP_NODELAY, WSA_FLAG_OVERLAPPED, WSABUF,
            WSACleanup, WSADATA, WSAGetLastError, WSAID_CONNECTEX, WSAIoctl, WSARecv, WSASend,
            WSASocketW, WSAStartup, bind, getsockname, setsockopt,
        },
        Storage::FileSystem::{FILE_FLAG_OVERLAPPED, ReadFile, WriteFile},
        System::{
            IO::{
                CancelIoEx, CreateIoCompletionPort, GetQueuedCompletionStatus, OVERLAPPED,
                PostQueuedCompletionStatus,
            },
            Memory::DiscardVirtualMemory,
            SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX},
            Threading::{GetCurrentThread, INFINITE, SetThreadAffinityMask},
        },
    },
    core::PSTR,
};

use crate::sync::Mutex;

/// Completion key marking a [`wake`] post (vs `0` for a file-op completion).
const WAKE_KEY: usize = 1;
/// Internal resume value used when a deadline cancelled an overlapped operation.
const TIMED_OUT_RESULT: i32 = i32::MIN + 1;

/// Where a frame parked on a futex `word` can be woken: its runtime's port + token.
#[derive(Clone, Copy)]
struct WakeTarget {
    iocp: usize,
    token: u64,
}

/// Maps a parked `word` address → its [`WakeTarget`]s, so a cross-thread [`wake`] (which
/// only has the word) can post the token to the right ports. The IOCP analog of the
/// kernel matching a futex address.
static PARKED: Mutex<BTreeMap<usize, Vec<WakeTarget>>> = Mutex::new(BTreeMap::new());

/// A frame coroutine: resumed with the `i32` result of the op it parked on (a byte
/// count, or `< 0` for an error; timers resume with `0`), yields [`Yielded`] to park.
pub(crate) struct CancelUnwind;

type FrameCoroutine = Coroutine<i32, Yielded, (), PooledStack>;

struct Frame {
    coroutine: FrameCoroutine,
    completion: CompletionInterest,
}

/// Why a running frame suspended.
enum Yielded {
    /// Parked on a completion (or timer) with this token.
    System(u64),
    /// Parked until this child frame completes.
    Join(FrameId),
}

/// An overlapped operation's state, kept alive at a stable address until its IOCP
/// completion. The `OVERLAPPED` is first so the completion's `lpOverlapped` casts back
/// to this struct to recover the `token`. `accept_buf` pins the AcceptEx address output
/// buffer (the kernel writes local+remote sockaddrs there) until the accept completes.
#[repr(C)]
struct Op {
    overlapped: OVERLAPPED,
    token: u64,
    handle: HANDLE,
    accept_buf: Option<Box<[u8]>>,
}

impl Op {
    fn new(token: u64, handle: HANDLE) -> Box<Self> {
        Box::new(Op {
            overlapped: OVERLAPPED::default(),
            token,
            handle,
            accept_buf: None,
        })
    }
}

/// The cooperative scheduler (identical in shape to the Linux backend's).
#[derive(Default)]
struct Scheduler {
    frames: IntegerMap<FrameId, Frame>,
    ready: VecDeque<(FrameId, i32)>,
    /// token → the frame waiting on that completion or timer.
    io_parked: IntegerMap<u64, FrameId>,
    join_parked: IntegerMap<FrameId, FrameId>,
    completed: IntegerSet<FrameId>,
    /// Frames asked to cancel: [`RunnerIo::cancel_frame`] `CancelIoEx`s the frame's
    /// in-flight overlapped op (if it is parked on one) so the op completes promptly,
    /// and [`RunnerIo::frame_cancelled`] reports true until the frame unwinds.
    cancelled: IntegerSet<FrameId>,
}

/// Per-thread state shared (single-threaded `Rc`) between the loop and the running
/// frame's [`RunnerIo`].
struct RuntimeInner {
    iocp: HANDLE,
    next_token: Cell<u64>,
    next_frame: Cell<u64>,
    /// In-flight overlapped ops, by token — kept alive until the completion drops them.
    pending: RefCell<IntegerMap<u64, Box<Op>>>,
    /// Pending timers ordered by `(deadline, token)`. A tree permits removing an I/O timeout
    /// immediately when its operation completes, so successful hot-path writes do not retain
    /// one stale heap entry until the original deadline.
    timers: RefCell<BTreeMap<(Instant, u64), ()>>,
    /// Deadline timer token -> overlapped operation token.
    timeout_ops: RefCell<IntegerMap<u64, u64>>,
    /// Overlapped operation token -> `(deadline, timer token)` for prompt disarming.
    op_timeouts: RefCell<IntegerMap<u64, (Instant, u64)>>,
    /// Operations currently completing because their own deadline fired.
    timed_out_ops: RefCell<IntegerSet<u64>>,
    sched: RefCell<Scheduler>,
    /// This runtime's coroutine-stack free list — an owned resource, created with the
    /// runtime and freed with it (not a thread-global).
    stacks: Rc<StackPool>,
    /// This runtime's blocking-work thread pool (DNS, file IO) — an owned resource, created
    /// with the runtime and freed with it (not a process-global). Workers start lazily.
    blocking: blocking::BlockingPool,
    /// Balances this runtime's successful `WSAStartup`; declared last so every socket-owning
    /// field is destroyed before the matching `WSACleanup`.
    _winsock: Winsock,
}

/// One process reference to Winsock 2.2, owned by a runtime and balanced on final drop.
struct Winsock;

impl Winsock {
    fn start() -> std::io::Result<Self> {
        let mut data = WSADATA::default();
        // MAKEWORD(2, 2). WSAStartup returns its error directly rather than through
        // WSAGetLastError, and every successful call requires one matching WSACleanup.
        let error = unsafe { WSAStartup(0x0202, &mut data) };
        if error != 0 {
            return Err(std::io::Error::from_raw_os_error(error));
        }
        Ok(Self)
    }
}

impl Drop for Winsock {
    fn drop(&mut self) {
        // SAFETY: `Winsock` exists only after one successful WSAStartup and drops exactly once.
        unsafe {
            let _ = WSACleanup();
        }
    }
}

impl RuntimeInner {
    fn token(&self) -> u64 {
        let token = self.next_token.get();
        self.next_token.set(token + 1);
        token
    }

    fn arm_op_timeout(&self, operation: u64, deadline: Instant) {
        let timer = self.token();
        self.timers.borrow_mut().insert((deadline, timer), ());
        self.timeout_ops.borrow_mut().insert(timer, operation);
        self.op_timeouts
            .borrow_mut()
            .insert(operation, (deadline, timer));
    }

    fn disarm_op_timeout(&self, operation: u64) {
        let Some((deadline, timer)) = self.op_timeouts.borrow_mut().remove(&operation) else {
            return;
        };
        self.timeout_ops.borrow_mut().remove(&timer);
        self.timers.borrow_mut().remove(&(deadline, timer));
    }

    /// Creates a frame running `body` on a `stack_size`-byte stack and queues it.
    fn schedule_frame(
        self: &Rc<Self>,
        stack_size: usize,
        body: FrameBody,
        completion: CompletionInterest,
    ) -> FrameId {
        let id = FrameId(self.next_frame.get());
        self.next_frame.set(id.0 + 1);
        let inner = self.clone();
        let stack = self.stacks.acquire(stack_size);
        let coroutine = Coroutine::with_stack(stack, move |yielder, _initial| {
            let system = RunnerIo {
                inner: &inner,
                yielder,
                frame_id: id,
            };
            body(&system);
        });
        let frame = Frame {
            coroutine,
            completion,
        };
        let mut sched = self.sched.borrow_mut();
        sched.frames.insert(id, frame);
        sched.ready.push_back((id, 0));
        id
    }

    /// Moves the frame parked on `token` (if any) to the ready queue with `result`.
    fn wake_token(&self, token: u64, result: i32) {
        let mut sched = self.sched.borrow_mut();
        if let Some(id) = sched.io_parked.remove(&token) {
            sched.ready.push_back((id, result));
        }
    }
}

impl FrameLifecycle for RuntimeInner {
    fn detach_frame(&self, frame: FrameId) {
        let mut sched = self.sched.borrow_mut();
        if let Some(frame) = sched.frames.get_mut(&frame) {
            frame.completion.detach();
        }
        sched.completed.remove(&frame);
    }
}

/// A per-thread coroutine + IOCP runtime. Construct it, then
/// [`block_on`](Self::block_on) an entry frame, or [`enter`](Self::enter) +
/// [`pump`](Self::pump) it from an external event loop (the Win32 windowing loop).
#[derive(Clone)]
pub struct Runtime {
    inner: Rc<RuntimeInner>,
}

impl Runtime {
    /// Creates a runtime with its own completion port, using [`RuntimeConfig::for_machine`]
    /// defaults.
    pub fn new() -> std::io::Result<Self> {
        Self::with_config(machine_config())
    }

    /// Creates a runtime with its own completion port, balanced Winsock 2.2 process reference,
    /// and an explicit [`RuntimeConfig`] (the stack-pool budget + decay schedule) — the no-global
    /// entry point: the host passes the config it wants rather than the runtime reading
    /// process-wide state.
    pub fn with_config(config: RuntimeConfig) -> std::io::Result<Self> {
        let winsock = Winsock::start()?;
        // A fresh IOCP (no file associated yet), single concurrent thread.
        let iocp = unsafe { CreateIoCompletionPort(INVALID_HANDLE_VALUE, None, 0, 1) }?;
        Ok(Self {
            inner: Rc::new(RuntimeInner {
                iocp,
                next_token: Cell::new(1),
                next_frame: Cell::new(0),
                pending: RefCell::new(IntegerMap::default()),
                timers: RefCell::new(BTreeMap::new()),
                timeout_ops: RefCell::new(IntegerMap::default()),
                op_timeouts: RefCell::new(IntegerMap::default()),
                timed_out_ops: RefCell::new(IntegerSet::default()),
                sched: RefCell::new(Scheduler::default()),
                stacks: Rc::new(StackPool::new(config)),
                blocking: blocking::BlockingPool::new(),
                _winsock: winsock,
            }),
        })
    }

    /// Runs `entry` as the root frame on a fresh coroutine stack of `stack_size` bytes,
    /// driving the loop until no frame can make progress.
    pub fn block_on<F>(&self, stack_size: usize, entry: F)
    where
        F: FnOnce(&dyn System<File, Socket, Stream>) + 'static,
    {
        let _guard = self.enter();
        let entry =
            self.inner
                .schedule_frame(stack_size, Box::new(entry), CompletionInterest::Joinable);

        loop {
            self.drain_ready();
            // Return once the entry frame completes — frames it left running are abandoned
            // (a daemon's entry is an infinite accept loop, so there it runs forever).
            if self.inner.sched.borrow().completed.contains(&entry) {
                break;
            }
            if self.inner.sched.borrow().io_parked.is_empty() {
                break;
            }
            // Decay idle pooled stacks before we block, and while un-decayed stacks
            // remain, bound the wait to one sweep interval so a burst-then-idle runtime
            // keeps waking to reclaim (else it parks here forever on a quiet accept and
            // never sweeps — the pool has no sweeper thread). Once the pool is swept
            // clean the wait falls back to the timer-bounded one, so a steady-idle server
            // pays no extra wakeups. Mirrors the Linux backend.
            let timeout = self
                .next_timeout()
                .map(|delay| delay.as_millis().min(INFINITE as u128) as u32)
                .unwrap_or(INFINITE);
            self.inner.stacks.maybe_decay();
            let timeout = if self.inner.stacks.pending_decay() {
                timeout.min(self.inner.stacks.decay_sweep_interval().as_millis() as u32)
            } else {
                timeout
            };
            let mut bytes: u32 = 0;
            let mut key: usize = 0;
            let mut overlapped: *mut OVERLAPPED = ptr::null_mut();
            let status = unsafe {
                GetQueuedCompletionStatus(
                    self.inner.iocp,
                    &mut bytes,
                    &mut key,
                    &mut overlapped,
                    timeout,
                )
            };
            if status.is_err() && overlapped.is_null() {
                self.fire_expired_timers(); // timed out
            } else {
                self.reap(status, bytes, key, overlapped);
            }
        }

        // The root is observed by this call rather than a `Future`. Do not retain
        // its completion across repeated `block_on` invocations.
        self.inner.detach_frame(entry);
    }

    /// Schedules `body` as a detached frame on this runtime (the next [`pump`](Self::pump) /
    /// [`block_on`](Self::block_on) runs it). The returned id can cancel it; no completion
    /// metadata is retained. The free [`spawn`] uses this via [`enter`](Self::enter).
    pub fn spawn<F>(&self, stack_size: usize, body: F) -> FrameId
    where
        F: FnOnce(&dyn System<File, Socket, Stream>) + 'static,
    {
        self.inner
            .schedule_frame(stack_size, Box::new(body), CompletionInterest::Detached)
    }

    /// The completion-port handle, for an external loop to wait on: it signals when a
    /// packet is queued (verified via `WaitForSingleObject`/`MsgWaitForMultipleObjects`),
    /// and the wait does not consume the packet — [`pump`](Self::pump) still dequeues it.
    pub fn iocp(&self) -> HANDLE {
        self.inner.iocp
    }

    /// The delay until the nearest pending timer fires (`None` = no timers) — an external
    /// loop folds this into its own wait timeout so runtime sleeps still elapse.
    pub fn next_timeout(&self) -> Option<Duration> {
        let now = Instant::now();
        self.inner
            .timers
            .borrow()
            .first_key_value()
            .map(|(&(deadline, _), _)| deadline.saturating_duration_since(now))
    }

    /// Advances the runtime without blocking: run ready frames, drain every completion
    /// currently queued on the port, fire expired timers, then run the frames that woke.
    /// For an event loop that owns the waiting itself (the Win32 message loop waits on
    /// [`iocp`](Self::iocp) via `MsgWaitForMultipleObjects`, then calls this).
    pub fn pump(&self) {
        // Idle-point decay hook: the external loop pumps each turn, so this rides its
        // cadence; the interval throttle keeps it cheap.
        self.inner.stacks.maybe_decay();
        self.drain_ready();
        loop {
            let mut bytes: u32 = 0;
            let mut key: usize = 0;
            let mut overlapped: *mut OVERLAPPED = ptr::null_mut();
            let status = unsafe {
                GetQueuedCompletionStatus(self.inner.iocp, &mut bytes, &mut key, &mut overlapped, 0)
            };
            if status.is_err() && overlapped.is_null() {
                break; // no more packets queued (WAIT_TIMEOUT)
            }
            self.reap(status, bytes, key, overlapped);
        }
        self.fire_expired_timers();
        self.drain_ready();
    }

    /// Runs every ready frame until each parks or returns.
    fn drain_ready(&self) {
        loop {
            let Some((id, input)) = self.inner.sched.borrow_mut().ready.pop_front() else {
                break;
            };
            let mut frame = self
                .inner
                .sched
                .borrow_mut()
                .frames
                .remove(&id)
                .expect("a ready frame is live");
            let resume_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                frame.coroutine.resume(input)
            }));
            let resume_result = match resume_result {
                Ok(res) => res,
                Err(payload) => {
                    if payload.is::<crate::CancelUnwind>() {
                        corosensei::CoroutineResult::Return(())
                    } else {
                        let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                            *s
                        } else if let Some(s) = payload.downcast_ref::<String>() {
                            s.as_str()
                        } else {
                            "Box<dyn Any>"
                        };
                        eprintln!("default frame panicked: {msg}");
                        corosensei::CoroutineResult::Return(())
                    }
                }
            };
            match resume_result {
                CoroutineResult::Yield(Yielded::System(token)) => {
                    let mut sched = self.inner.sched.borrow_mut();
                    sched.io_parked.insert(token, id);
                    sched.frames.insert(id, frame);
                }
                CoroutineResult::Yield(Yielded::Join(child)) => {
                    let mut sched = self.inner.sched.borrow_mut();
                    sched.join_parked.insert(child, id);
                    sched.frames.insert(id, frame);
                }
                CoroutineResult::Return(()) => {
                    let mut sched = self.inner.sched.borrow_mut();
                    sched.cancelled.remove(&id);
                    if let Some(parent) = sched.join_parked.remove(&id) {
                        sched.ready.push_back((parent, 0));
                    } else if frame.completion.retain_after_return() {
                        sched.completed.insert(id);
                    }
                }
            }
        }
    }

    /// Wakes every frame whose timer deadline has passed.
    fn fire_expired_timers(&self) {
        let now = Instant::now();
        let mut expired = Vec::new();
        {
            let mut timers = self.inner.timers.borrow_mut();
            while let Some((&(deadline, token), _)) = timers.first_key_value() {
                if deadline <= now {
                    timers.remove(&(deadline, token));
                    expired.push(token);
                } else {
                    break;
                }
            }
        }
        for token in expired {
            let operation = self.inner.timeout_ops.borrow_mut().remove(&token);
            if let Some(operation) = operation {
                self.inner.op_timeouts.borrow_mut().remove(&operation);
                self.inner.timed_out_ops.borrow_mut().insert(operation);
                if let Some(op) = self.inner.pending.borrow().get(&operation) {
                    unsafe {
                        let _ = CancelIoEx(op.handle, Some(&op.overlapped));
                    }
                } else {
                    self.inner.timed_out_ops.borrow_mut().remove(&operation);
                }
            } else {
                self.inner.wake_token(token, 0);
            }
        }
    }

    /// Dispatches one dequeued completion packet: a mailbox wake, a finished op (wake the
    /// parked frame with its byte count), or a failed op (surface the error). A bare
    /// timeout (null overlapped) fires expired timers.
    fn reap(
        &self,
        status: windows::core::Result<()>,
        bytes: u32,
        key: usize,
        overlapped: *mut OVERLAPPED,
    ) {
        match status {
            Ok(()) if key == WAKE_KEY => {
                // A cross-thread mailbox wake; the token rides in the overlapped slot.
                let token = overlapped as usize as u64;
                self.inner.wake_token(token, 0);
            }
            Ok(()) => {
                // A file/socket op completed. Recover the token from the OVERLAPPED.
                let token = unsafe { (*overlapped.cast::<Op>()).token };
                self.inner.disarm_op_timeout(token);
                self.inner.pending.borrow_mut().remove(&token);
                let timed_out = self.inner.timed_out_ops.borrow_mut().remove(&token);
                self.inner.wake_token(
                    token,
                    if timed_out {
                        TIMED_OUT_RESULT
                    } else {
                        bytes as i32
                    },
                );
            }
            Err(error) if overlapped.is_null() => {
                let _ = error;
                self.fire_expired_timers();
            }
            Err(error) => {
                // A failed op: surface the error to the parked frame.
                let token = unsafe { (*overlapped.cast::<Op>()).token };
                self.inner.disarm_op_timeout(token);
                self.inner.pending.borrow_mut().remove(&token);
                let timed_out = self.inner.timed_out_ops.borrow_mut().remove(&token);
                let wake_result = if timed_out {
                    TIMED_OUT_RESULT
                } else {
                    let win32_code = win32_error_code(&error);
                    if win32_code >= 0 {
                        -win32_code
                    } else {
                        win32_code
                    }
                };
                self.inner.wake_token(token, wake_result);
            }
        }
    }

    pub fn blocking<T, F>(&self, task: &dyn Task<File, Socket, Stream>, f: F) -> T
    where
        T: Send + 'static,
        F: FnOnce() -> T + Send + 'static,
    {
        self.inner.blocking.run(task, wake, f)
    }
}

thread_local! {
    static CURRENT: RefCell<Option<Runtime>> = const { RefCell::new(None) };
}

pub fn with_current<R, F: FnOnce(&Runtime) -> R>(f: F) -> R {
    CURRENT.with(|current| {
        let borrow = current.borrow();
        let rt = borrow.as_ref().expect("no ambient runtime");
        f(rt)
    })
}

impl Runtime {
    /// Installs this runtime as the thread's ambient runtime (for the free [`spawn`])
    /// until the returned guard drops — the windowing loop wraps its loop in this.
    pub fn enter(&self) -> EnterGuard {
        let previous = CURRENT.with(|current| current.borrow_mut().replace(self.clone()));
        EnterGuard { previous }
    }
}

/// Restores the previous ambient runtime when dropped (see [`Runtime::enter`]).
pub struct EnterGuard {
    previous: Option<Runtime>,
}

impl Drop for EnterGuard {
    fn drop(&mut self) {
        CURRENT.with(|current| *current.borrow_mut() = self.previous.take());
    }
}

/// Spawns `body` as a detached frame on the thread's ambient runtime (see
/// [`Runtime::enter`]). The returned id can cancel it; it cannot be joined. Panics if
/// called outside an `enter` scope.
pub fn spawn<F>(stack_size: usize, body: F) -> FrameId
where
    F: FnOnce(&dyn System<File, Socket, Stream>) + 'static,
{
    CURRENT.with(|current| {
        current
            .borrow()
            .as_ref()
            .expect("default_runner_windows::spawn called outside a Runtime::enter scope")
            .spawn(stack_size, body)
    })
}

impl Drop for RuntimeInner {
    fn drop(&mut self) {
        // SAFETY: the port is owned by this runtime and dropped exactly once.
        unsafe {
            let _ = windows::Win32::Foundation::CloseHandle(self.iocp);
        }
    }
}

/// The [`System`] a frame sees on Windows: it issues overlapped ops / spawns child frames
/// and parks the frame through its `yielder`. Lives only for one frame.
struct RunnerIo<'y> {
    inner: &'y Rc<RuntimeInner>,
    yielder: &'y Yielder<i32, Yielded>,
    /// The id of the frame this `System` belongs to — for [`frame_cancelled`](System::frame_cancelled).
    frame_id: FrameId,
}

impl RunnerIo<'_> {
    /// Associates a **listener** `handle` (keyed by raw `key`) with this runtime's IOCP at
    /// most once — a server's accept loop hands the same listener in repeatedly, and
    /// `CreateIoCompletionPort` errors on a double association. The `associated` set stays
    /// bounded (one entry per listener); accepted sockets are associated directly in
    /// `accept`, since they bind exactly once and would otherwise leak a set entry each.
    fn associate(&self, socket: &Socket) -> std::io::Result<()> {
        if !socket.swap_associated(true) {
            let handle = socket.as_raw_socket() as *mut c_void;
            unsafe { CreateIoCompletionPort(HANDLE(handle), Some(self.inner.iocp), 0, 0) }?;
        }
        Ok(())
    }

    fn do_connect(&self, addr: SocketAddr, deadline: Option<Instant>) -> std::io::Result<Socket> {
        self.check_cancelled()?;
        let v6 = addr.is_ipv6();
        let family = if v6 { AF_INET6 } else { AF_INET };
        let raw = unsafe {
            WSASocketW(
                family.0 as i32,
                SOCK_STREAM.0,
                IPPROTO_TCP.0,
                None,
                0,
                WSA_FLAG_OVERLAPPED,
            )
        }?;
        // Own it now so every early return below closes the socket.
        let socket =
            Socket::from_owned(unsafe { OwnedSocket::from_raw_socket(raw.0 as RawSocket) });

        let mut local = [0u8; 28];
        let local_len = wildcard_sockaddr(&mut local, v6);
        if unsafe { bind(raw, local.as_ptr() as *const SOCKADDR, local_len) } != 0 {
            return Err(last_wsa_error());
        }
        unsafe {
            CreateIoCompletionPort(HANDLE(raw.0 as *mut c_void), Some(self.inner.iocp), 0, 0)
        }?;

        let connectex = load_connectex(raw)?.expect("ConnectEx pointer present");
        let token = self.inner.token();
        let handle = HANDLE(raw.0 as *mut c_void);
        let mut op = Op::new(token, handle);
        let mut target = [0u8; 28];
        let target_len = write_sockaddr(&mut target, addr);
        let mut sent = 0u32;
        // SAFETY: `op` is held in `pending` until the completion; ConnectEx copies the
        // sockaddr synchronously, so `target` need not outlive this call.
        let ok = unsafe {
            connectex(
                raw,
                target.as_ptr() as *const SOCKADDR,
                target_len,
                ptr::null(),
                0,
                &mut sent,
                &mut op.overlapped,
            )
        };
        match deadline {
            Some(deadline) => {
                finish_overlapped_until(self, token, op, bool_result(ok.as_bool()), deadline)?;
            }
            None => {
                finish_overlapped(self, token, op, bool_result(ok.as_bool()))?;
            }
        }

        // Required after ConnectEx so the socket behaves like a normal connected socket
        // (SOL_SOCKET = 0xffff, SO_UPDATE_CONNECT_CONTEXT = 0x7010).
        let _ = unsafe { setsockopt(raw, 0xffff, 0x7010, None) };
        Ok(socket)
    }

    fn check_cancelled(&self) -> std::io::Result<()> {
        if self.frame_cancelled() {
            Err(std::io::Error::from_raw_os_error(
                ERROR_OPERATION_ABORTED.0 as i32,
            ))
        } else {
            Ok(())
        }
    }
}

impl FileSystem<File> for RunnerIo<'_> {
    fn open(&self, path: &Path, options: OpenOptions) -> std::io::Result<File> {
        self.check_cancelled()?;
        // Open synchronously (opening doesn't block on IOCP), with FILE_FLAG_OVERLAPPED
        // so reads/writes can be issued asynchronously, then associate with the port.
        let file = std::fs::OpenOptions::new()
            .read(options.is_read())
            .write(options.is_write())
            .create(options.should_create())
            .truncate(options.should_truncate())
            .append(options.is_append())
            .custom_flags(FILE_FLAG_OVERLAPPED.0)
            .open(path)?;
        let handle = HANDLE(file.as_raw_handle());
        unsafe { CreateIoCompletionPort(handle, Some(self.inner.iocp), 0, 0) }?;
        Ok(File::from_std(file))
    }

    fn read_at(&self, file: &File, offset: u64, buf: &mut [u8]) -> std::io::Result<usize> {
        self.check_cancelled()?;
        let token = self.inner.token();
        let handle = HANDLE(file.as_std().as_raw_handle());
        let mut op = Op::new(token, handle);
        op.overlapped.Anonymous.Anonymous.Offset = offset as u32;
        op.overlapped.Anonymous.Anonymous.OffsetHigh = (offset >> 32) as u32;
        let handle = HANDLE(file.as_std().as_raw_handle());
        let overlapped = &mut op.overlapped as *mut OVERLAPPED;
        // SAFETY: `buf` is borrowed exclusively across the suspend (alive on the parked
        // frame's stack) and `op` is held in `pending` until the completion.
        let result = unsafe { ReadFile(handle, Some(buf), None, Some(overlapped)) };
        match finish_overlapped(self, token, op, result) {
            // Win32 may report an overlapped positional read at or beyond EOF as
            // ERROR_HANDLE_EOF instead of a successful zero-byte completion. The
            // portable FileSystem contract uses `Ok(0)` for EOF on every platform.
            Err(error) if error.raw_os_error() == Some(ERROR_HANDLE_EOF.0 as i32) => Ok(0),
            result => result,
        }
    }

    fn write_at(&self, file: &File, offset: u64, buf: &[u8]) -> std::io::Result<usize> {
        self.check_cancelled()?;
        let token = self.inner.token();
        let handle = HANDLE(file.as_std().as_raw_handle());
        let mut op = Op::new(token, handle);
        op.overlapped.Anonymous.Anonymous.Offset = offset as u32;
        op.overlapped.Anonymous.Anonymous.OffsetHigh = (offset >> 32) as u32;
        let handle = HANDLE(file.as_std().as_raw_handle());
        let overlapped = &mut op.overlapped as *mut OVERLAPPED;
        // SAFETY: as `read_at`, with a shared borrow of `buf`.
        let result = unsafe { WriteFile(handle, Some(buf), None, Some(overlapped)) };
        finish_overlapped(self, token, op, result)
    }
}

impl Network<Socket> for RunnerIo<'_> {
    fn connect(&self, addr: SocketAddr) -> std::io::Result<Socket> {
        self.do_connect(addr, None)
    }

    fn connect_timeout(&self, addr: SocketAddr, timeout: Duration) -> std::io::Result<Socket> {
        if timeout.is_zero() {
            return Err(std::io::Error::from(std::io::ErrorKind::TimedOut));
        }
        self.do_connect(addr, Instant::now().checked_add(timeout))
    }

    fn accept(&self, listener: &Socket) -> std::io::Result<Socket> {
        self.check_cancelled()?;
        // Associate the listener with the port once (a server's accept loop reuses it),
        // so its AcceptEx completion lands on our IOCP.
        let listener_raw = SOCKET(listener.as_raw_socket() as usize);
        self.associate(listener)?;

        // AcceptEx requires a pre-created accept socket of the listener's address family.
        let family = socket_family(listener_raw)?;
        let raw = unsafe {
            WSASocketW(
                family as i32,
                SOCK_STREAM.0,
                IPPROTO_TCP.0,
                None,
                0,
                WSA_FLAG_OVERLAPPED,
            )
        }?;
        // Own it now so every early return below closes the socket.
        let socket =
            Socket::from_owned(unsafe { OwnedSocket::from_raw_socket(raw.0 as RawSocket) });

        let token = self.inner.token();
        let mut op = Op::new(token, HANDLE(raw.0 as *mut c_void));
        // Output buffer for the local+remote sockaddrs: each needs sizeof(sockaddr)+16;
        // 256 is generous for IPv6. Pinned in `op` (held in `pending`) until completion.
        op.accept_buf = Some(vec![0u8; ACCEPT_ADDR_BUF].into_boxed_slice());
        let buf_ptr = op.accept_buf.as_mut().unwrap().as_mut_ptr();
        let addr_len = (ACCEPT_ADDR_BUF / 2) as u32;
        let overlapped = &mut op.overlapped as *mut OVERLAPPED;
        let mut received = 0u32;
        // `dwReceiveDataLength` 0: complete as soon as a connection arrives, don't wait
        // for data. SAFETY: `op` (with its buffer) is held in `pending` until completion;
        // `socket` lives on the parked frame's stack meanwhile.
        let ok = unsafe {
            AcceptEx(
                listener_raw,
                raw,
                buf_ptr as *mut c_void,
                0,
                addr_len,
                addr_len,
                &mut received,
                overlapped,
            )
        };
        finish_overlapped(self, token, op, bool_result(ok.as_bool()))?;

        // After AcceptEx the socket needs SO_UPDATE_ACCEPT_CONTEXT (passing the listener)
        // to inherit its properties and behave like a normal accepted socket.
        let listener_bytes = listener_raw.0.to_ne_bytes();
        let _ = unsafe {
            setsockopt(
                raw,
                SOL_SOCKET,
                SO_UPDATE_ACCEPT_CONTEXT,
                Some(&listener_bytes),
            )
        };
        // The accepted socket's own recv/send completions must also reach our port.
        // Associate it directly (not via the `associated` set): it's a fresh handle bound
        // exactly once, so set-based dedup would only leak an entry per connection.
        unsafe {
            CreateIoCompletionPort(HANDLE(raw.0 as *mut c_void), Some(self.inner.iocp), 0, 0)
        }?;
        Ok(socket)
    }

    fn connect_unix(&self, _path: &Path) -> std::io::Result<Socket> {
        // AF_UNIX exists on modern Windows but is not wired through ConnectEx here.
        Err(std::io::Error::from(std::io::ErrorKind::Unsupported))
    }

    fn send(&self, socket: &Socket, buf: &[u8]) -> std::io::Result<usize> {
        self.check_cancelled()?;
        let token = self.inner.token();
        let handle = HANDLE(socket.as_raw_socket() as *mut c_void);
        let mut op = Op::new(token, handle);
        let wsabuf = [WSABUF {
            len: buf.len() as u32,
            buf: PSTR(buf.as_ptr() as *mut u8),
        }];
        let raw = SOCKET(socket.as_raw_socket() as usize);
        let overlapped = &mut op.overlapped as *mut OVERLAPPED;
        // SAFETY: `buf` is borrowed across the suspend (alive on the parked frame's
        // stack) and `op` is held in `pending` until the completion.
        let ret = unsafe { WSASend(raw, &wsabuf, None, 0, Some(overlapped), None) };
        finish_overlapped(self, token, op, wsa_result(ret))
    }

    fn send_timeout(
        &self,
        socket: &Socket,
        buf: &[u8],
        timeout: Duration,
    ) -> std::io::Result<usize> {
        self.check_cancelled()?;
        if timeout.is_zero() {
            return Err(std::io::Error::from(std::io::ErrorKind::TimedOut));
        }
        let Some(deadline) = Instant::now().checked_add(timeout) else {
            return self.send(socket, buf);
        };
        let token = self.inner.token();
        let handle = HANDLE(socket.as_raw_socket() as *mut c_void);
        let mut op = Op::new(token, handle);
        let wsabuf = [WSABUF {
            len: buf.len() as u32,
            buf: PSTR(buf.as_ptr() as *mut u8),
        }];
        let raw = SOCKET(socket.as_raw_socket() as usize);
        let overlapped = &mut op.overlapped as *mut OVERLAPPED;
        let ret = unsafe { WSASend(raw, &wsabuf, None, 0, Some(overlapped), None) };
        finish_overlapped_until(self, token, op, wsa_result(ret), deadline)
    }

    fn recv(&self, socket: &Socket, buf: &mut [u8]) -> std::io::Result<usize> {
        self.check_cancelled()?;
        let token = self.inner.token();
        let handle = HANDLE(socket.as_raw_socket() as *mut c_void);
        let mut op = Op::new(token, handle);
        let wsabuf = [WSABUF {
            len: buf.len() as u32,
            buf: PSTR(buf.as_mut_ptr()),
        }];
        let raw = SOCKET(socket.as_raw_socket() as usize);
        let mut flags = 0u32;
        let overlapped = &mut op.overlapped as *mut OVERLAPPED;
        // SAFETY: as `send`, with an exclusive borrow of `buf`.
        let ret = unsafe { WSARecv(raw, &wsabuf, None, &mut flags, Some(overlapped), None) };
        finish_overlapped(self, token, op, wsa_result(ret))
    }

    fn recv_timeout(
        &self,
        socket: &Socket,
        buf: &mut [u8],
        timeout: Duration,
    ) -> std::io::Result<usize> {
        self.check_cancelled()?;
        if timeout.is_zero() {
            return Err(std::io::Error::from(std::io::ErrorKind::TimedOut));
        }
        let Some(deadline) = Instant::now().checked_add(timeout) else {
            return self.recv(socket, buf);
        };
        let token = self.inner.token();
        let handle = HANDLE(socket.as_raw_socket() as *mut c_void);
        let mut op = Op::new(token, handle);
        let wsabuf = [WSABUF {
            len: buf.len() as u32,
            buf: PSTR(buf.as_mut_ptr()),
        }];
        let raw = SOCKET(socket.as_raw_socket() as usize);
        let mut flags = 0u32;
        let overlapped = &mut op.overlapped as *mut OVERLAPPED;
        let ret = unsafe { WSARecv(raw, &wsabuf, None, &mut flags, Some(overlapped), None) };
        finish_overlapped_until(self, token, op, wsa_result(ret), deadline)
    }

    fn resolve(
        &self,
        host: &str,
        port: u16,
        cb: &mut dyn FnMut(SocketAddr),
    ) -> std::io::Result<()> {
        self.check_cancelled()?;
        // `getaddrinfo` is blocking: run it on the blocking pool and park the frame.
        // Cap the address list so a pathological DNS reply cannot grow unbounded.
        const MAX_ADDRS: usize = 32;
        const MAX_HOST_LEN: usize = 255;
        if host.len() > MAX_HOST_LEN {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "DNS host exceeds 255 bytes",
            ));
        }
        let mut host_bytes = [0u8; MAX_HOST_LEN];
        host_bytes[..host.len()].copy_from_slice(host.as_bytes());
        let host_len = host.len();
        let addrs = self
            .inner
            .blocking
            .run(self, wake, move || -> std::io::Result<_> {
                use std::net::ToSocketAddrs;
                // SAFETY: bytes were copied from an `&str` above.
                let host = unsafe { std::str::from_utf8_unchecked(&host_bytes[..host_len]) };
                let mut out = std::vec::Vec::with_capacity(8);
                for addr in (host, port).to_socket_addrs()? {
                    out.push(addr);
                    if out.len() >= MAX_ADDRS {
                        break;
                    }
                }
                Ok(out)
            })?;
        for addr in addrs {
            cb(addr);
        }
        Ok(())
    }

    fn resolve_timeout(
        &self,
        host: &str,
        port: u16,
        cb: &mut dyn FnMut(SocketAddr),
        timeout: Duration,
    ) -> std::io::Result<()> {
        if timeout.is_zero() {
            return Err(std::io::Error::from(std::io::ErrorKind::TimedOut));
        }
        self.check_cancelled()?;
        const MAX_ADDRS: usize = 32;
        const MAX_HOST_LEN: usize = 255;
        if host.len() > MAX_HOST_LEN {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "DNS host exceeds 255 bytes",
            ));
        }
        let mut host_bytes = [0u8; MAX_HOST_LEN];
        host_bytes[..host.len()].copy_from_slice(host.as_bytes());
        let host_len = host.len();
        let result = self
            .inner
            .blocking
            .run_timeout(self, wake, timeout, move || {
                use std::net::ToSocketAddrs;
                // SAFETY: bytes were copied from an `&str` above.
                let host = unsafe { std::str::from_utf8_unchecked(&host_bytes[..host_len]) };
                let mut out = std::vec::Vec::with_capacity(8);
                for addr in (host, port).to_socket_addrs()? {
                    out.push(addr);
                    if out.len() >= MAX_ADDRS {
                        break;
                    }
                }
                Ok::<_, std::io::Error>(out)
            });
        let Some(addrs) = result else {
            return if self.frame_cancelled() {
                Err(std::io::Error::from_raw_os_error(
                    ERROR_OPERATION_ABORTED.0 as i32,
                ))
            } else {
                Err(std::io::Error::from(std::io::ErrorKind::TimedOut))
            };
        };
        for addr in addrs? {
            cb(addr);
        }
        Ok(())
    }

    fn set_tcp_options(
        &self,
        socket: &Socket,
        nodelay: bool,
        sndbuf: Option<usize>,
        rcvbuf: Option<usize>,
    ) -> std::io::Result<()> {
        let raw = SOCKET(socket.as_raw_socket() as usize);
        let nodelay_val = if nodelay { 1i32 } else { 0i32 };
        let nodelay_bytes = nodelay_val.to_ne_bytes();
        let ret = unsafe { setsockopt(raw, IPPROTO_TCP.0, TCP_NODELAY, Some(&nodelay_bytes)) };
        if ret != 0 {
            return Err(last_wsa_error());
        }
        if let Some(size) = sndbuf {
            let size_val = size as i32;
            let size_bytes = size_val.to_ne_bytes();
            let ret = unsafe { setsockopt(raw, SOL_SOCKET, SO_SNDBUF, Some(&size_bytes)) };
            if ret != 0 {
                return Err(last_wsa_error());
            }
        }
        if let Some(size) = rcvbuf {
            let size_val = size as i32;
            let size_bytes = size_val.to_ne_bytes();
            let ret = unsafe { setsockopt(raw, SOL_SOCKET, SO_RCVBUF, Some(&size_bytes)) };
            if ret != 0 {
                return Err(last_wsa_error());
            }
        }
        Ok(())
    }
}

impl Pipe<Stream> for RunnerIo<'_> {
    fn read_stream(&self, stream: Stream, buf: &mut [u8]) -> std::io::Result<usize> {
        self.check_cancelled()?;
        // std's child pipes aren't `FILE_FLAG_OVERLAPPED`, so a `ReadFile` on them blocks the
        // calling thread — it cannot ride the IOCP. Run it on the blocking pool and park the
        // frame instead (as `resolve` does for `getaddrinfo`), keeping the runtime thread free.
        // A pool worker owns the blocking read; the frame resumes on completion. `buf` can't
        // cross to the worker (it's a borrow), so the worker fills an owned buffer we copy back.
        let handle = stream.as_handle().as_raw_handle() as usize;
        let len = buf.len();
        let data = self.inner.blocking.run(self, wake, move || {
            use std::io::Read;
            let mut pipe = std::mem::ManuallyDrop::new(unsafe {
                std::fs::File::from_raw_handle(handle as std::os::windows::io::RawHandle)
            });
            let mut tmp = vec![0u8; len];
            pipe.read(&mut tmp).map(|n| {
                tmp.truncate(n);
                tmp
            })
        })?;
        buf[..data.len()].copy_from_slice(&data);
        Ok(data.len())
    }

    fn write_stream(&self, stream: Stream, buf: &[u8]) -> std::io::Result<usize> {
        self.check_cancelled()?;
        // As `read_stream`: the non-overlapped pipe write blocks, so run it on the pool.
        let handle = stream.as_handle().as_raw_handle() as usize;
        let data = buf.to_vec();
        self.inner.blocking.run(self, wake, move || {
            use std::io::Write;
            let mut pipe = std::mem::ManuallyDrop::new(unsafe {
                std::fs::File::from_raw_handle(handle as std::os::windows::io::RawHandle)
            });
            pipe.write(&data)
        })
    }

    fn wait_readable(&self, _stream: Stream, _timeout: Duration) -> std::io::Result<bool> {
        self.check_cancelled()?;
        // IOCP is completion-based, not readiness-based; no `wait_readable` primitive.
        Err(std::io::Error::from(std::io::ErrorKind::Unsupported))
    }
}

impl Time for RunnerIo<'_> {
    fn now(&self) -> Instant {
        Instant::now()
    }

    fn sleep(&self, duration: Duration) {
        if self.frame_cancelled() {
            return;
        }
        let token = self.inner.token();
        let deadline = Instant::now() + duration;
        self.inner.timers.borrow_mut().insert((deadline, token), ());
        self.yielder.suspend(Yielded::System(token));
    }
}

impl Task<File, Socket, Stream> for RunnerIo<'_> {
    fn spawn_erased(&self, stack_size: usize, body: FrameBody) -> FrameRegistration {
        let frame = self
            .inner
            .schedule_frame(stack_size, body, CompletionInterest::Joinable);
        FrameRegistration::new(frame, self.inner)
    }

    fn join_frame(&self, frame: FrameId) {
        {
            let mut sched = self.inner.sched.borrow_mut();
            if sched.completed.remove(&frame) {
                return;
            }
            let child = sched
                .frames
                .get_mut(&frame)
                .expect("cannot join a completed, detached, or unknown frame");
            assert!(
                child.completion.begin_join(),
                "cannot join a detached or already-awaited frame"
            );
        }
        self.yielder.suspend(Yielded::Join(frame));
        if self.frame_cancelled() {
            std::panic::resume_unwind(Box::new(crate::CancelUnwind));
        }
    }

    fn cancel_frame(&self, frame: FrameId) {
        let token = {
            let mut sched = self.inner.sched.borrow_mut();
            if frame != self.frame_id && !sched.frames.contains_key(&frame) {
                return;
            }
            sched.cancelled.insert(frame);

            let mut child_to_remove = None;
            for (&child, &parent) in sched.join_parked.iter() {
                if parent == frame {
                    child_to_remove = Some(child);
                    break;
                }
            }
            if let Some(child) = child_to_remove {
                sched.join_parked.remove(&child);
                sched.ready.push_back((frame, 0));
                return;
            }

            sched
                .io_parked
                .iter()
                .find_map(|(token, parked)| (*parked == frame).then_some(*token))
        };
        if let Some(token) = token {
            if let Some(op) = self.inner.pending.borrow().get(&token) {
                unsafe {
                    let _ = CancelIoEx(op.handle, Some(&op.overlapped));
                }
            } else {
                self.inner.wake_token(token, 0);
            }
        }
    }

    fn frame_cancelled(&self) -> bool {
        self.inner.sched.borrow().cancelled.contains(&self.frame_id)
    }

    fn park_until_changed(&self, word: &AtomicU32, expected: u32) {
        // Park the *frame* (not the thread): register so a cross-thread `wake` posts our
        // token to the port, then re-check the word — if a send already bumped it, don't
        // park (its post may have found no registration). Mirrors the Linux futex
        // value-compare. The loop resumes us when the `WAKE_KEY` post arrives.
        let token = self.inner.token();
        let addr = word.as_ptr() as usize;
        let target = WakeTarget {
            iocp: self.inner.iocp.0 as usize,
            token,
        };
        PARKED.lock().entry(addr).or_default().push(target);
        if word.load(Ordering::Acquire) != expected {
            let mut parked = PARKED.lock();
            if let Some(targets) = parked.get_mut(&addr) {
                if let Some(idx) = targets.iter().position(|t| t.token == token) {
                    targets.remove(idx);
                }
                if targets.is_empty() {
                    parked.remove(&addr);
                }
            }
            return;
        }
        self.yielder.suspend(Yielded::System(token));
        let mut parked = PARKED.lock();
        if let Some(targets) = parked.get_mut(&addr) {
            if let Some(idx) = targets.iter().position(|t| t.token == token) {
                targets.remove(idx);
            }
            if targets.is_empty() {
                parked.remove(&addr);
            }
        }
    }

    fn park_until_changed_timeout(
        &self,
        word: &AtomicU32,
        expected: u32,
        timeout: Duration,
    ) -> bool {
        if word.load(Ordering::Acquire) != expected {
            return true;
        }
        if timeout.is_zero() || self.frame_cancelled() {
            return false;
        }
        let Some(deadline) = Instant::now().checked_add(timeout) else {
            loop {
                self.park_until_changed(word, expected);
                if word.load(Ordering::Acquire) != expected {
                    return true;
                }
                if self.frame_cancelled() {
                    return false;
                }
            }
        };
        let addr = word.as_ptr() as usize;
        loop {
            if Instant::now() >= deadline {
                return word.load(Ordering::Acquire) != expected;
            }
            let token = self.inner.token();
            let target = WakeTarget {
                iocp: self.inner.iocp.0 as usize,
                token,
            };
            PARKED.lock().entry(addr).or_default().push(target);
            self.inner.timers.borrow_mut().insert((deadline, token), ());
            if word.load(Ordering::Acquire) == expected {
                self.yielder.suspend(Yielded::System(token));
            }
            self.inner.timers.borrow_mut().remove(&(deadline, token));
            let mut parked = PARKED.lock();
            if let Some(targets) = parked.get_mut(&addr) {
                if let Some(index) = targets.iter().position(|target| target.token == token) {
                    targets.remove(index);
                }
                if targets.is_empty() {
                    parked.remove(&addr);
                }
            }
            drop(parked);
            if word.load(Ordering::Acquire) != expected {
                return true;
            }
            if self.frame_cancelled() || Instant::now() >= deadline {
                return false;
            }
            // Preserve the original deadline if a stale or spurious port wake resumes us.
        }
    }
}

// SAFETY: `map` returns page-aligned VirtualAlloc regions and the unsafe
// release methods operate on regions whose ownership is guaranteed by callers.
unsafe impl default_contract::Pages for RunnerIo<'_> {
    fn page_size(&self) -> usize {
        4096
    }

    fn map(&self, pages: usize) -> std::result::Result<*mut u8, std::alloc::AllocError> {
        use windows::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
        };
        let pages = pages.max(1);
        let size = pages
            .checked_mul(self.page_size())
            .ok_or(std::alloc::AllocError)?;
        unsafe {
            let addr = VirtualAlloc(None, size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
            if addr.is_null() {
                return Err(std::alloc::AllocError);
            }
            Ok(addr as *mut u8)
        }
    }

    unsafe fn unmap(&self, ptr: *mut u8, _pages: usize) {
        use windows::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
        unsafe {
            let _ = VirtualFree(ptr as *mut std::ffi::c_void, 0, MEM_RELEASE);
        }
    }

    unsafe fn release(&self, ptr: *mut u8, pages: usize) {
        let pages = pages.max(1);
        let size = pages
            .checked_mul(self.page_size())
            .expect("a mapped page count cannot overflow on release");
        unsafe {
            let region = std::slice::from_raw_parts_mut(ptr, size);
            let _ = DiscardVirtualMemory(region);
        }
    }
}

/// After issuing an overlapped read/write, park until its completion and return the
/// byte count. A non-pending error means no completion will arrive, so return it now.
fn finish_overlapped(
    system: &RunnerIo<'_>,
    token: u64,
    op: Box<Op>,
    result: windows::core::Result<()>,
) -> std::io::Result<usize> {
    finish_overlapped_inner(system, token, op, result, None)
}

fn finish_overlapped_until(
    system: &RunnerIo<'_>,
    token: u64,
    op: Box<Op>,
    result: windows::core::Result<()>,
    deadline: Instant,
) -> std::io::Result<usize> {
    finish_overlapped_inner(system, token, op, result, Some(deadline))
}

fn finish_overlapped_inner(
    system: &RunnerIo<'_>,
    token: u64,
    op: Box<Op>,
    result: windows::core::Result<()>,
    deadline: Option<Instant>,
) -> std::io::Result<usize> {
    match result {
        Ok(()) => {}
        Err(error) if error.code() == ERROR_IO_PENDING.to_hresult() => {}
        Err(error) => return Err(std::io::Error::from_raw_os_error(win32_error_code(&error))),
    }
    system.inner.pending.borrow_mut().insert(token, op);
    if let Some(deadline) = deadline {
        system.inner.arm_op_timeout(token, deadline);
    }
    let count = system.yielder.suspend(Yielded::System(token));
    if count == TIMED_OUT_RESULT {
        Err(std::io::Error::from(std::io::ErrorKind::TimedOut))
    } else if count < 0 {
        let err_code = if count >= -65535 { -count } else { count };
        Err(std::io::Error::from_raw_os_error(err_code))
    } else {
        Ok(count as usize)
    }
}

fn win32_error_code(error: &windows::core::Error) -> i32 {
    let code = error.code().0 as u32;
    if (code & 0xFFFF0000) == 0x80070000 {
        (code & 0xFFFF) as i32
    } else {
        code as i32
    }
}
/// Maps a Winsock call's `i32` return into the `Result` [`finish_overlapped`] expects: a
/// `SOCKET_ERROR` carries the `WSAGetLastError` code (and `WSA_IO_PENDING == ERROR_IO_PENDING`,
/// so a queued overlapped op lands in the "pending" branch just like a file op).
fn wsa_result(ret: i32) -> windows::core::Result<()> {
    if ret == 0 {
        Ok(())
    } else {
        let code = unsafe { WSAGetLastError() };
        Err(windows::core::Error::from_hresult(
            windows::core::HRESULT::from_win32(code.0 as u32),
        ))
    }
}

/// `WSAGetLastError` as an `io::Error` — for the synchronous setup steps around ConnectEx.
fn last_wsa_error() -> std::io::Error {
    std::io::Error::from_raw_os_error(unsafe { WSAGetLastError() }.0)
}

/// Maps a Winsock `BOOL` (e.g. `ConnectEx`'s return) into the `Result`
/// [`finish_overlapped`] expects (`WSA_IO_PENDING == ERROR_IO_PENDING`, so a queued
/// connect lands in the pending branch like a file op).
fn bool_result(ok: bool) -> windows::core::Result<()> {
    if ok {
        Ok(())
    } else {
        let code = unsafe { WSAGetLastError() };
        Err(windows::core::Error::from_hresult(
            windows::core::HRESULT::from_win32(code.0 as u32),
        ))
    }
}

/// Size of the AcceptEx address output buffer (local + remote sockaddr, each needs
/// `sizeof(sockaddr) + 16`); 256 is generous for IPv6. Split in half per address.
const ACCEPT_ADDR_BUF: usize = 256;

/// The address family (`AF_INET`/`AF_INET6` as a `u16`) of a bound socket, via
/// `getsockname` — AcceptEx needs the accept socket created in the listener's family.
fn socket_family(socket: SOCKET) -> std::io::Result<u16> {
    let mut addr = [0u8; 28];
    let mut len = addr.len() as i32;
    let result = unsafe { getsockname(socket, addr.as_mut_ptr() as *mut SOCKADDR, &mut len) };
    if result != 0 {
        return Err(last_wsa_error());
    }
    Ok(u16::from_ne_bytes([addr[0], addr[1]]))
}

/// Loads a socket's `ConnectEx` extension function pointer (it has no direct export).
fn load_connectex(socket: SOCKET) -> std::io::Result<LPFN_CONNECTEX> {
    let guid = WSAID_CONNECTEX;
    let mut func: LPFN_CONNECTEX = None;
    let mut returned = 0u32;
    let result = unsafe {
        WSAIoctl(
            socket,
            SIO_GET_EXTENSION_FUNCTION_POINTER,
            Some(&guid as *const _ as *const c_void),
            size_of_val(&guid) as u32,
            Some(&mut func as *mut _ as *mut c_void),
            size_of::<LPFN_CONNECTEX>() as u32,
            &mut returned,
            None,
            None,
        )
    };
    if result != 0 {
        return Err(last_wsa_error());
    }
    if func.is_none() {
        return Err(std::io::Error::other("ConnectEx pointer was null"));
    }
    Ok(func)
}

/// Writes `addr` into `buf` as a `sockaddr_in`/`sockaddr_in6`, returning the length.
fn write_sockaddr(buf: &mut [u8; 28], addr: SocketAddr) -> i32 {
    *buf = [0; 28];
    match addr {
        SocketAddr::V4(v4) => {
            buf[0..2].copy_from_slice(&AF_INET.0.to_ne_bytes());
            buf[2..4].copy_from_slice(&v4.port().to_be_bytes());
            buf[4..8].copy_from_slice(&v4.ip().octets());
            16
        }
        SocketAddr::V6(v6) => {
            buf[0..2].copy_from_slice(&AF_INET6.0.to_ne_bytes());
            buf[2..4].copy_from_slice(&v6.port().to_be_bytes());
            buf[8..24].copy_from_slice(&v6.ip().octets());
            buf[24..28].copy_from_slice(&v6.scope_id().to_ne_bytes());
            28
        }
    }
}

/// Writes a wildcard local address (any address, port 0) into `buf`, returning the
/// length — the bind ConnectEx requires before connecting.
fn wildcard_sockaddr(buf: &mut [u8; 28], v6: bool) -> i32 {
    *buf = [0; 28];
    if v6 {
        buf[0..2].copy_from_slice(&AF_INET6.0.to_ne_bytes());
        28
    } else {
        buf[0..2].copy_from_slice(&AF_INET.0.to_ne_bytes());
        16
    }
}

/// Wakes a runtime parked on `word` by posting its token to that runtime's completion
/// port (looked up in `PARKED`) — pairs with `RunnerIo::park_until_changed`.
pub fn wake(word: &AtomicU32) {
    let addr = word.as_ptr() as usize;
    let targets = PARKED.lock().remove(&addr);
    if let Some(targets) = targets {
        for target in targets {
            // SAFETY: `iocp` names a live completion port (the parked runtime owns it); the
            // token rides in the overlapped slot purely as a tagged value (never read as a
            // pointer — the loop's `WAKE_KEY` post arrives).
            unsafe {
                while let Err(e) = PostQueuedCompletionStatus(
                    HANDLE(target.iocp as *mut c_void),
                    0,
                    WAKE_KEY,
                    Some(target.token as usize as *const OVERLAPPED),
                ) {
                    if e.code()
                        == windows::core::HRESULT::from_win32(
                            windows::Win32::Foundation::ERROR_OUTOFMEMORY.0,
                        )
                    {
                        std::thread::yield_now();
                        continue;
                    }
                    break;
                }
            }
        }
    }
}

/// Pins the *current* thread to CPU `core` (`SetThreadAffinityMask`), the Windows
/// counterpart of the Linux backend's helper — the thread-per-core
/// [`Cluster`](default_runner) calls it so one runner owns one core. `core` must be
/// `< 64` (a single affinity-mask word); the cluster maps worker index → core.
pub fn pin_thread_to_core(core: usize) -> std::io::Result<()> {
    // SAFETY: `GetCurrentThread` returns a pseudo-handle valid for this call; the mask
    // is a plain bitset. A `0` return means failure.
    let previous = unsafe { SetThreadAffinityMask(GetCurrentThread(), 1usize << core) };
    if previous == 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

/// Windows creates an independent IOCP per worker, so the common cluster token
/// deliberately carries no platform state.
#[derive(Clone, Copy)]
pub struct AttachToken;

pub fn attach_token(_runtime: &Runtime) -> AttachToken {
    AttachToken
}

pub fn attached_runtime(
    _token: AttachToken,
    config: Option<RuntimeConfig>,
) -> std::io::Result<Runtime> {
    match config {
        Some(config) => Runtime::with_config(config),
        None => Runtime::new(),
    }
}

/// Adapter binding the platform-neutral runner algorithms to IOCP.
pub struct Backend;

impl default_runner::Backend for Backend {
    type File = File;
    type Socket = Socket;
    type Stream = Stream;
    type Runtime = Runtime;
    type AttachToken = AttachToken;

    fn runtime(config: Option<RuntimeConfig>) -> std::io::Result<Runtime> {
        match config {
            Some(config) => Runtime::with_config(config),
            None => Runtime::new(),
        }
    }

    fn attach_token(runtime: &Runtime) -> AttachToken {
        attach_token(runtime)
    }

    fn attached_runtime(
        token: AttachToken,
        config: Option<RuntimeConfig>,
    ) -> std::io::Result<Runtime> {
        attached_runtime(token, config)
    }

    fn pin_thread_to_core(core: usize) -> std::io::Result<()> {
        pin_thread_to_core(core)
    }

    fn wake(word: &AtomicU32) {
        wake(word)
    }

    fn block_on(
        runtime: &Runtime,
        stack_size: usize,
        entry: Box<dyn FnOnce(&dyn System<File, Socket, Stream>) + 'static>,
    ) {
        runtime.block_on(stack_size, entry);
    }

    fn blocking<T, F>(task: &dyn Task<File, Socket, Stream>, f: F) -> T
    where
        T: Send + 'static,
        F: FnOnce() -> T + Send + 'static,
    {
        with_current(|runtime| runtime.blocking(task, f))
    }
}

pub type Cluster = default_runner::Cluster<Backend>;
pub use default_runner::{ClusterHandle, Receiver, Sender, Worker, with_context, with_context_raw};

pub fn channel<M>() -> (Sender<M>, Receiver<M>) {
    default_runner::channel::<Backend, M>()
}

pub fn blocking<T, F>(task: &dyn Task<File, Socket, Stream>, f: F) -> T
where
    T: Send + 'static,
    F: FnOnce() -> T + Send + 'static,
{
    default_runner::blocking::<Backend, T, F>(task, f)
}

/// This machine's default [`RuntimeConfig`]: total physical RAM (`GlobalMemoryStatusEx`) and the
/// cgroup-aware core count ([`available_parallelism`](std::thread::available_parallelism)) fed to
/// [`RuntimeConfig::for_machine`] (budget + calibrated decay schedule). A failed RAM query falls
/// back to a conservative 4 GiB estimate so the pool is always bounded. Used by the no-arg
/// constructor; [`with_config`](Runtime::with_config) takes an explicit config instead.
pub fn machine_config() -> RuntimeConfig {
    let mut status = MEMORYSTATUSEX {
        dwLength: size_of::<MEMORYSTATUSEX>() as u32,
        ..Default::default()
    };
    // SAFETY: `status.dwLength` is set per the API contract; the struct outlives the call.
    let total_ram = match unsafe { GlobalMemoryStatusEx(&mut status) } {
        Ok(()) => status.ullTotalPhys,
        Err(_) => 4 * 1024 * 1024 * 1024,
    };
    let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
    RuntimeConfig::for_machine(total_ram, cpus)
}

/// A [`DefaultStack`] parked in the [`StackPool`] free list, plus the decay bookkeeping.
/// `DefaultStack` is corosensei's, so its metadata rides here in a wrapper rather than in
/// the stack (the Linux `MmapStack` carries the fields itself).
struct Idle {
    stack: DefaultStack,
    /// When this stack was last returned to the pool — the decay sweep ages it from here.
    returned_at: std::time::Instant,
    /// Whether its committed pages were already discarded while idle, so a repeated sweep
    /// skips it. Cleared when it is returned again.
    decayed: bool,
}

impl Idle {
    /// Wraps a freshly returned `stack` (resident again, decay clock reset).
    fn new(stack: DefaultStack) -> Self {
        Self {
            stack,
            returned_at: std::time::Instant::now(),
            decayed: false,
        }
    }
}

/// A free list of [`DefaultStack`]s keyed by requested size, so a finished frame's stack is
/// reused by the next same-sized frame instead of a fresh allocation. Owned by
/// [`RuntimeInner`] (an `Rc<StackPool>`), not a thread-global: created with the [`Runtime`]
/// and freed with it. Each [`PooledStack`] holds its own `Rc` clone, so a stack returns
/// here as its frame drops regardless of field-drop order.
///
/// The idle pool is **bounded** by `budget` bytes ([`default_system::stack_pool_budget`]): a
/// returning stack that would push `pooled` past the cap is dropped (its `DefaultStack`
/// frees the VirtualAlloc'd region) instead of kept, so a burst of concurrent frames that
/// later subsides cannot leave its stacks parked until the runtime drops (the glibc
/// `stack_cache_size` bound). A live frame still always gets a stack. `DefaultStack` does
/// not expose its mapped length, so the budget is counted in the **requested** size — the
/// consistent, slightly-under proxy (the real allocation adds a guard page + rounding).
struct StackPool {
    free: RefCell<IntegerMap<usize, Vec<Idle>>>,
    /// Cap on `pooled` — total requested bytes of idle stacks kept for reuse.
    budget: usize,
    /// Requested bytes of every stack currently in `free`.
    pooled: Cell<usize>,
    /// When the last decay sweep ran — throttles [`maybe_decay`](Self::maybe_decay) to one pass
    /// per `sweep_interval`.
    last_sweep: Cell<std::time::Instant>,
    /// A stack idle at least this long is decayed (from [`RuntimeConfig`]).
    idle_threshold: std::time::Duration,
    /// Minimum gap between sweeps + the loop self-wake cadence (from [`RuntimeConfig`]).
    sweep_interval: std::time::Duration,
}

impl StackPool {
    /// A pool bounded by `config.idle_pool_budget`, decaying on `config`'s schedule.
    /// Takes the whole [`RuntimeConfig`] so the budget and decay knobs arrive
    /// together, explicitly, from one place.
    fn new(config: RuntimeConfig) -> Self {
        Self {
            free: RefCell::new(IntegerMap::default()),
            budget: config.idle_pool_budget(),
            pooled: Cell::new(0),
            last_sweep: Cell::new(std::time::Instant::now()),
            idle_threshold: config.decay_idle_threshold(),
            sweep_interval: config.decay_sweep_interval(),
        }
    }

    /// Takes a pooled stack of `size` bytes, or allocates a fresh one. A reused stack
    /// leaves the idle set, so its bytes come off `pooled`.
    fn acquire(self: &Rc<Self>, size: usize) -> PooledStack {
        let idle = self.free.borrow_mut().get_mut(&size).and_then(Vec::pop);
        if idle.is_some() {
            self.pooled.set(self.pooled.get() - size);
        }
        let stack = idle
            .map(|idle| idle.stack)
            .unwrap_or_else(|| DefaultStack::new(size).expect("coroutine stack"));
        PooledStack {
            stack: Some(stack),
            pool: self.clone(),
            requested: size,
        }
    }

    /// The decay sweep interval this pool was configured with ([`RuntimeConfig`]) — the loop
    /// reads it to bound its self-wake wait while [`pending_decay`](Self::pending_decay).
    fn decay_sweep_interval(&self) -> std::time::Duration {
        self.sweep_interval
    }

    /// Loop-hook entry: at most once per `sweep_interval`,
    /// `DiscardVirtualMemory` the committed pages of stacks idle ≥ `idle_threshold` (both from
    /// [`RuntimeConfig`]), dropping their RSS while keeping the reservation (reuse re-faults).
    /// The Win8.1+ `MADV_DONTNEED` twin of the Linux hook — the runtime loops call it right
    /// before they block. Cheap on the common turn: one `Instant` compare.
    fn maybe_decay(&self) {
        let now = std::time::Instant::now();
        if now.duration_since(self.last_sweep.get()) < self.sweep_interval {
            return;
        }
        self.last_sweep.set(now);
        self.decay(now, self.idle_threshold);
    }

    /// Whether any pooled stack still holds committed pages a future sweep would discard
    /// — an idle stack not yet `decayed`. `block_on` bounds its
    /// wait to a sweep interval while this is `true`, then waits timer-bounded once it is
    /// `false` (a swept-clean or empty pool costs no idle wakeups). Mirrors Linux.
    fn pending_decay(&self) -> bool {
        self.free
            .borrow()
            .values()
            .flatten()
            .any(|idle| !idle.decayed)
    }

    /// Discards the committed pages of idle stacks unused ≥ `threshold`, via
    /// `DiscardVirtualMemory` over the writable region `[StackLimit, StackBase)` (the guard
    /// page sits strictly below `StackLimit`, so it is untouched). Returns bytes discarded;
    /// already-decayed stacks are skipped.
    fn decay(&self, now: std::time::Instant, threshold: std::time::Duration) -> usize {
        let mut discarded = 0;
        for stacks in self.free.borrow_mut().values_mut() {
            for idle in stacks.iter_mut() {
                if idle.decayed || now.duration_since(idle.returned_at) < threshold {
                    continue;
                }
                let teb = idle.stack.teb_fields();
                let (limit, base) = (teb.StackLimit, teb.StackBase);
                if base <= limit {
                    continue;
                }
                let len = base - limit;
                // SAFETY: `[limit, base)` is the committed read/write region of an idle
                // stack no coroutine runs on; `DiscardVirtualMemory` only drops its physical
                // pages (they re-fault zero-filled on reuse), keeping the guard page below
                // `limit` and the reservation intact. The `windows` binding takes a `&mut [u8]`
                // over that range (it reads only the pointer + length, never the bytes).
                let region = unsafe { std::slice::from_raw_parts_mut(limit as *mut u8, len) };
                let ok = unsafe { DiscardVirtualMemory(region) };
                idle.decayed = true;
                if ok == 0 {
                    discarded += len;
                }
            }
        }
        discarded
    }
}

/// A pooled coroutine stack: a [`DefaultStack`] that returns to its [`StackPool`] on drop.
/// `requested` is the original size argument (the pool key) — banking by `base - limit`
/// (the rounded allocation length) would key inserts and lookups differently and the pool
/// would never reuse.
struct PooledStack {
    stack: Option<DefaultStack>,
    pool: Rc<StackPool>,
    requested: usize,
}

unsafe impl Stack for PooledStack {
    fn base(&self) -> core::num::NonZero<usize> {
        self.stack.as_ref().unwrap().base()
    }

    fn limit(&self) -> core::num::NonZero<usize> {
        self.stack.as_ref().unwrap().limit()
    }

    // Windows needs the coroutine's stack to keep the thread's TEB stack fields in sync;
    // delegate to the inner `DefaultStack`, which owns the real VirtualAlloc'd stack.
    fn teb_fields(&self) -> StackTebFields {
        self.stack.as_ref().unwrap().teb_fields()
    }

    fn update_teb_fields(&mut self, stack_limit: usize, guaranteed_stack_bytes: usize) {
        self.stack
            .as_mut()
            .unwrap()
            .update_teb_fields(stack_limit, guaranteed_stack_bytes)
    }
}

impl Drop for PooledStack {
    fn drop(&mut self) {
        if let Some(stack) = self.stack.take() {
            // Keep it for reuse only while the idle pool stays under budget; past the cap
            // let it drop here (its `DefaultStack` `Drop` frees the VirtualAlloc'd region).
            let footprint = self.requested;
            if self.pool.pooled.get() + footprint <= self.pool.budget {
                self.pool.pooled.set(self.pool.pooled.get() + footprint);
                self.pool
                    .free
                    .borrow_mut()
                    .entry(self.requested)
                    .or_default()
                    .push(Idle::new(stack));
            }
            // else: `stack` drops → the region is freed.
        }
    }
}

pub mod sync {
    use core::{
        cell::UnsafeCell,
        ops::{Deref, DerefMut},
    };

    use windows::Win32::System::Threading::{
        AcquireSRWLockExclusive, CONDITION_VARIABLE, ReleaseSRWLockExclusive, SRWLOCK,
        SleepConditionVariableSRW, TryAcquireSRWLockExclusive, WakeAllConditionVariable,
        WakeConditionVariable,
    };

    pub struct Mutex<T> {
        srwlock: UnsafeCell<SRWLOCK>,
        value: UnsafeCell<T>,
    }

    unsafe impl<T: Send> Send for Mutex<T> {}
    unsafe impl<T: Send> Sync for Mutex<T> {}

    impl<T> Mutex<T> {
        pub const fn new(value: T) -> Self {
            Self {
                srwlock: UnsafeCell::new(SRWLOCK {
                    Ptr: core::ptr::null_mut(),
                }),
                value: UnsafeCell::new(value),
            }
        }

        pub fn lock(&self) -> MutexGuard<'_, T> {
            unsafe {
                AcquireSRWLockExclusive(self.srwlock.get());
            }
            MutexGuard { mutex: self }
        }

        pub fn try_lock(&self) -> Option<MutexGuard<'_, T>> {
            let ok = unsafe { TryAcquireSRWLockExclusive(self.srwlock.get()) };
            if ok {
                Some(MutexGuard { mutex: self })
            } else {
                None
            }
        }

        fn unlock(&self) {
            unsafe {
                ReleaseSRWLockExclusive(self.srwlock.get());
            }
        }
    }

    pub struct MutexGuard<'a, T> {
        pub(crate) mutex: &'a Mutex<T>,
    }

    impl<'a, T> Deref for MutexGuard<'a, T> {
        type Target = T;
        fn deref(&self) -> &T {
            unsafe { &*self.mutex.value.get() }
        }
    }

    impl<'a, T> DerefMut for MutexGuard<'a, T> {
        fn deref_mut(&mut self) -> &mut T {
            unsafe { &mut *self.mutex.value.get() }
        }
    }

    impl<'a, T> Drop for MutexGuard<'a, T> {
        fn drop(&mut self) {
            self.mutex.unlock();
        }
    }

    pub struct Condvar {
        cv: UnsafeCell<CONDITION_VARIABLE>,
    }

    unsafe impl Send for Condvar {}
    unsafe impl Sync for Condvar {}

    impl Default for Condvar {
        fn default() -> Self {
            Self::new()
        }
    }

    impl Condvar {
        pub const fn new() -> Self {
            Self {
                cv: UnsafeCell::new(CONDITION_VARIABLE {
                    Ptr: core::ptr::null_mut(),
                }),
            }
        }

        pub fn wait<'a, T>(&self, guard: MutexGuard<'a, T>) -> MutexGuard<'a, T> {
            let mutex = guard.mutex;
            unsafe {
                let res = SleepConditionVariableSRW(
                    self.cv.get(),
                    mutex.srwlock.get(),
                    windows::Win32::System::Threading::INFINITE,
                    0,
                );
                if res.is_err() {
                    std::process::abort();
                }
            }
            core::mem::forget(guard);
            MutexGuard { mutex }
        }

        pub fn notify_one(&self) {
            unsafe {
                WakeConditionVariable(self.cv.get());
            }
        }

        pub fn notify_all(&self) {
            unsafe {
                WakeAllConditionVariable(self.cv.get());
            }
        }
    }
}

pub mod blocking {
    use std::{
        collections::VecDeque,
        sync::{
            Arc,
            atomic::{AtomicBool, AtomicU32, Ordering},
        },
        thread::{self, JoinHandle},
        time::{Duration, Instant},
    };

    use default_contract::Task;

    use crate::{
        File, Socket, Stream,
        sync::{Condvar, Mutex},
    };

    type Job = Box<dyn FnOnce() + Send>;

    struct Shared {
        queue: Mutex<VecDeque<Job>>,
        ready: Condvar,
        shutdown: AtomicBool,
    }

    impl Shared {
        fn dispatch(&self, job: Job) {
            self.queue.lock().push_back(job);
            self.ready.notify_one();
        }
    }

    pub(super) struct BlockingPool {
        shared: Arc<Shared>,
        workers: std::cell::RefCell<Vec<JoinHandle<()>>>,
    }

    impl BlockingPool {
        pub fn new() -> Self {
            Self {
                shared: Arc::new(Shared {
                    queue: Mutex::new(VecDeque::new()),
                    ready: Condvar::new(),
                    shutdown: AtomicBool::new(false),
                }),
                workers: std::cell::RefCell::new(Vec::new()),
            }
        }

        fn ensure_started(&self) {
            let mut workers = self.workers.borrow_mut();
            if !workers.is_empty() {
                return;
            }
            let count = thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4);
            for _ in 0..count {
                let shared = self.shared.clone();
                let handle = thread::Builder::new()
                    .name("default-blocking".into())
                    .spawn(move || worker(&shared))
                    .expect("spawn blocking worker");
                workers.push(handle);
            }
        }

        pub fn run<T, F>(
            &self,
            task: &dyn Task<File, Socket, Stream>,
            wake: fn(&AtomicU32),
            f: F,
        ) -> T
        where
            T: Send + 'static,
            F: FnOnce() -> T + Send + 'static,
        {
            self.ensure_started();
            let word = Arc::new(AtomicU32::new(0));
            let slot: Arc<Mutex<Option<T>>> = Arc::new(Mutex::new(None));
            {
                let (word, slot) = (word.clone(), slot.clone());
                self.shared.dispatch(Box::new(move || {
                    let value = f();
                    let mut guard = slot.lock();
                    *guard = Some(value);
                    word.fetch_add(1, Ordering::Release);
                    drop(guard);
                    wake(&word);
                }));
            }
            loop {
                let expected = {
                    let mut guard = slot.lock();
                    if let Some(value) = guard.take() {
                        return value;
                    }
                    word.load(Ordering::Acquire)
                };
                task.park_until_changed(&word, expected);
            }
        }

        /// Runs blocking work while bounding only the caller's wait. The platform call may keep
        /// running on its worker; a late result remains owned by the slot and is dropped safely.
        pub fn run_timeout<T, F>(
            &self,
            task: &dyn Task<File, Socket, Stream>,
            wake: fn(&AtomicU32),
            timeout: Duration,
            f: F,
        ) -> Option<T>
        where
            T: Send + 'static,
            F: FnOnce() -> T + Send + 'static,
        {
            if timeout.is_zero() || task.frame_cancelled() {
                return None;
            }
            let Some(deadline) = Instant::now().checked_add(timeout) else {
                return Some(self.run(task, wake, f));
            };
            self.ensure_started();
            let word = Arc::new(AtomicU32::new(0));
            let slot: Arc<Mutex<Option<T>>> = Arc::new(Mutex::new(None));
            {
                let (word, slot) = (word.clone(), slot.clone());
                self.shared.dispatch(Box::new(move || {
                    let value = f();
                    let mut guard = slot.lock();
                    *guard = Some(value);
                    word.fetch_add(1, Ordering::Release);
                    drop(guard);
                    wake(&word);
                }));
            }
            loop {
                let expected = {
                    let mut guard = slot.lock();
                    if let Some(value) = guard.take() {
                        return Some(value);
                    }
                    word.load(Ordering::Acquire)
                };
                if task.frame_cancelled() {
                    return None;
                }
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero()
                    || !task.park_until_changed_timeout(&word, expected, remaining)
                {
                    if task.frame_cancelled() {
                        return None;
                    }
                    // Completion and timeout can race; a value already published wins.
                    return slot.lock().take();
                }
            }
        }
    }

    impl Default for BlockingPool {
        fn default() -> Self {
            Self::new()
        }
    }

    impl Drop for BlockingPool {
        fn drop(&mut self) {
            self.shared.shutdown.store(true, Ordering::Release);
            self.shared.ready.notify_all();
            for handle in self.workers.borrow_mut().drain(..) {
                let _ = handle.join();
            }
        }
    }

    fn worker(shared: &Shared) {
        loop {
            let job = {
                let mut queue = shared.queue.lock();
                loop {
                    if let Some(job) = queue.pop_front() {
                        break job;
                    }
                    if shared.shutdown.load(Ordering::Acquire) {
                        return;
                    }
                    queue = shared.ready.wait(queue);
                }
            };
            job();
        }
    }
}
