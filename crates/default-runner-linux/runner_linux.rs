//! Linux backend: a per-thread [`Runtime`] driving stackful coroutines ("frames", via
//! `corosensei`) over io_uring. A frame calls blocking-*looking* `default_system::System`
//! operations; each submits an io_uring request, parks the frame, and the runtime
//! resumes it (with the completion result) when the CQE lands — no OS thread blocks.
//! Frames use `default_system::spawn` to create children and join them (structured concurrency).
//! Cross-thread wakeups arrive as a futex completion.

#![cfg(target_os = "linux")]
#![feature(allocator_api)]
#![feature(vec_fallible_shrink)]

#[cfg(test)]
mod runner_linux_test;

use std::{
    any::Any,
    cell::{Cell, RefCell},
    collections::{HashMap, HashSet, VecDeque},
    ffi::{CString, c_void},
    hash::{BuildHasherDefault, Hasher},
    io::{IoSlice, IoSliceMut},
    mem::MaybeUninit,
    net::{SocketAddr, SocketAddrV4, SocketAddrV6},
    os::{
        fd::{AsFd, AsRawFd, BorrowedFd, FromRawFd, OwnedFd, RawFd},
        unix::ffi::OsStrExt,
    },
    path::Path,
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
    stack::{MIN_STACK_SIZE, Stack, StackPointer},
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
    inner: OwnedFd,
    reset: std::sync::atomic::AtomicBool,
}

impl Socket {
    pub fn from_owned(fd: OwnedFd) -> Self {
        Socket {
            inner: fd,
            reset: std::sync::atomic::AtomicBool::new(false),
        }
    }

    pub fn as_fd(&self) -> BorrowedFd<'_> {
        self.inner.as_fd()
    }

    pub fn as_raw_fd(&self) -> RawFd {
        self.inner.as_raw_fd()
    }

    pub fn from_std_stream(stream: std::net::TcpStream) -> Self {
        Socket {
            inner: OwnedFd::from(stream),
            reset: std::sync::atomic::AtomicBool::new(false),
        }
    }

    pub fn bind(addr: SocketAddr) -> std::io::Result<(Socket, SocketAddr)> {
        let listener = std::net::TcpListener::bind(addr)?;
        let local = listener.local_addr()?;
        Ok((
            Socket {
                inner: OwnedFd::from(listener),
                reset: std::sync::atomic::AtomicBool::new(false),
            },
            local,
        ))
    }

    fn ensure_reset(&self) -> bool {
        self.reset.swap(true, std::sync::atomic::Ordering::SeqCst)
    }
}

#[derive(Clone, Copy)]
pub struct Stream(RawFd);

impl Stream {
    /// Creates a copyable stream token from a borrowed descriptor.
    ///
    /// # Safety
    ///
    /// The descriptor must remain open and refer to the same stream for every use of the
    /// returned token and any copies made from it.
    pub unsafe fn from_borrowed_fd(fd: BorrowedFd<'_>) -> Self {
        Stream(fd.as_raw_fd())
    }

    pub fn as_fd(&self) -> BorrowedFd<'_> {
        unsafe { BorrowedFd::borrow_raw(self.0) }
    }
}

pub type FrameBody = default_contract::FrameBody<File, Socket, Stream>;
use rustix::{
    fs::{CWD, Mode, OFlags},
    mm,
    net::{
        AddressFamily, RecvAncillaryBuffer, RecvAncillaryMessage, RecvFlags, ReturnFlags,
        SendAncillaryBuffer, SendAncillaryMessage, SendFlags, SocketType, bind, listen, recvmsg,
        sendmsg, socket,
        sockopt::{
            set_socket_recv_buffer_size, set_socket_reuseaddr, set_socket_reuseport,
            set_socket_send_buffer_size, set_tcp_nodelay,
        },
    },
    param::page_size,
    thread::futex,
};
use rustix_uring::{IoUring, cqueue, opcode, squeue, types};

/// io_uring submission/completion queue depth.
const RING_ENTRIES: u32 = 256;

/// Pushes `entry` into the submission queue of `ring`. If the queue is full,
/// submits all pending entries to the kernel to clear it, and retries the push.
/// Returns `Err` if the submit fails with `EBUSY` (completion queue is full).
unsafe fn push_sqes(ring: &mut IoUring, entries: &[squeue::Entry]) -> std::io::Result<()> {
    let enough_space = {
        let sq = ring.submission();
        sq.capacity() - sq.len() >= entries.len()
    };
    if !enough_space && let Err(e) = ring.submit() {
        if e == rustix_uring::Errno::BUSY {
            return Err(e.into());
        }
        panic!("io_uring submit failed: {}", e);
    }
    unsafe {
        let mut sq = ring.submission();
        for entry in entries {
            sq.push(entry)
                .expect("io_uring submission queue full after successful submit");
        }
    }
    Ok(())
}

/// Builds the io_uring for one runtime thread, applying the flags that match our
/// **strictly one-ring-per-thread, single-submitter** invariant:
/// - `SINGLE_ISSUER` (6.0): promises the kernel only one task ever submits, dropping
///   internal submitter synchronization. Exactly our model — each `Runtime` is `!Send`
///   and lives on its creating thread.
/// - `COOP_TASKRUN` (5.19): the kernel runs completion task-work when the thread next
///   enters io_uring (our loop always does), instead of firing an IPI to force it —
///   fewer interrupts, no change to when we reap.
/// - `DEFER_TASKRUN` (6.1, needs `SINGLE_ISSUER`): completion task-work is deferred
///   until the thread explicitly waits for completions (`submit_and_wait`) rather than
///   run on every kernel entry — less overhead under our one-`submit_and_wait`-per-turn
///   loop.
///
/// `attach_fd` shares another ring's kernel work-queue (`ATTACH_WQ`) when `Some` (the
/// [`Cluster`](default_runner) attaches every non-primary worker to the primary).
///
/// These flags need kernel 6+ (`DEFER_TASKRUN` is 6.1); our users run 6+ and the loop's
/// one-`submit_and_wait`-per-turn shape is built around them, so they are **required** — a
/// kernel or sandbox that rejects them fails `build` here rather than silently degrading to a
/// plain ring (the uring subsystem takes no capability fallbacks).
fn build_ring(attach_fd: Option<std::os::fd::RawFd>) -> std::io::Result<IoUring> {
    let mut builder = IoUring::builder();
    builder
        .setup_single_issuer()
        .setup_coop_taskrun()
        .setup_defer_taskrun();
    // SAFETY: `attach_fd`, when set, is the primary runtime's live ring fd
    // ([`Runtime::ring_fd`]); it outlives this call (the primary thread owns it).
    if let Some(fd) = attach_fd {
        unsafe { builder.setup_attach_wq(fd) };
    }
    builder.build(RING_ENTRIES).map_err(std::io::Error::from)
}

/// Match any waiter (we don't use the futex bitset to discriminate).
const FUTEX_BITSET_MATCH_ANY: u64 = 0xffff_ffff;

/// `POLLIN` — readable, for [`Runtime::select_readable`]'s `PollAdd`.
const POLLIN: u32 = 0x0001;
/// `ECANCELED` — a `LinkTimeout` fired, cancelling its linked poll (`wait_readable`).
const ECANCELED: i32 = 125;
/// `ETIME` — a bounded `submit_with_args` wait elapsed with no completion (the
/// idle-sweep wakeup); not an error, just "loop back and sweep".
const ETIME: i32 = 62;
/// `ENOBUFS` — a `RecvMulti` fired with the provided-buffer pool momentarily exhausted
/// (arrivals outran their frames draining + re-providing buffers). The op disarms;
/// `recv_multishot` re-arms it and parks until a buffer frees — the data waits in the
/// socket meanwhile, so nothing is lost (backpressure, never a one-shot `recv` fallback).
const ENOBUFS: i32 = 105;

/// The shared provided-buffer pool [`recv_multishot`](Network::recv_multishot) draws from:
/// `RECV_POOL_BUFFERS` buffers of `RECV_POOL_BUF_SIZE` bytes in one buffer group. Allocated
/// lazily on the first `recv_multishot`, so a UI runtime that never calls it pays nothing; a
/// server pays one `RECV_POOL_BYTES` block per thread. An idle keep-alive connection pins
/// **no** buffer — the kernel takes one from the pool only when data arrives (the point of
/// multishot recv over one-shot `recv`).
const RECV_POOL_BUFFERS: u16 = 64;
const RECV_POOL_BUF_SIZE: usize = 16 * 1024;
const RECV_POOL_BYTES: usize = RECV_POOL_BUFFERS as usize * RECV_POOL_BUF_SIZE;
/// The buffer-group id the recv pool registers under. Buffer-group ids are a namespace
/// separate from `user_data` tokens, so a fixed `0` is fine (one pool per runtime).
const RECV_BGID: u16 = 0;

/// A frame coroutine: resumed with the `i32` result of the op it parked on (the
/// initial resume passes a dummy the frame ignores), yields [`Yielded`] to park,
/// returns nothing.
pub(crate) struct CancelUnwind;

type FrameCoroutine = Coroutine<i32, Yielded, (), PooledStack>;

struct Frame {
    coroutine: FrameCoroutine,
    completion: CompletionInterest,
}

/// Why a running frame suspended.
enum Yielded {
    /// Parked on a one-shot io_uring completion with this `user_data` token.
    System(u64),
    /// Parked on a **multishot** op (this `user_data` token): the SQE stays armed and
    /// posts many CQEs over time. The frame is re-resumed (with a dummy `0`) when a CQE
    /// for the token arrives; it then drains the slot's queue via [`RunnerIo::next_multishot`].
    Multishot(u64),
    /// Parked until this child frame completes.
    Join(FrameId),
    /// Parked waiting for a provided buffer to free in the pool.
    BufferPool,
}

/// A multishot op's slot: io_uring results the kernel posted but no frame has drained
/// yet (each `>= 0` an fd/byte-count, `< 0` a negated errno), the frame parked waiting
/// for the next one (if any), whether the SQE is still armed (the last CQE carried
/// `IORING_CQE_F_MORE`), plus the `owner` frame and `fd` it was armed on — so a returning
/// frame tears down the slots it armed (A3) and a reaper clears the `multishot_fd` entry.
struct Multishot {
    queue: VecDeque<(i32, Option<u16>)>,
    parked: Option<FrameId>,
    armed: bool,
    /// The frame that armed this slot — its completion drops the slot (A3).
    owner: FrameId,
    /// The socket/listener fd this op is armed on — the key into `multishot_fd`.
    fd: RawFd,
}

/// The shared provided-buffer pool backing [`recv_multishot`](Network::recv_multishot):
/// one pinned byte block the kernel selects buffers out of per arrival (via
/// [`opcode::ProvideBuffers`] → buffer group [`RECV_BGID`]), reused as each consumed buffer
/// is re-provided. Lazily allocated on the first `recv_multishot`.
struct RecvPool {
    /// `RECV_POOL_BYTES` of storage, addressed by buffer id `bid` at `bid * RECV_POOL_BUF_SIZE`.
    /// A `Box<[u8]>` keeps a stable heap address as the `Box` itself moves, so the addresses
    /// the kernel fills stay valid for the runtime's life.
    storage: Box<[u8]>,
    available: u16,
    reserved: u16,
}

/// Bytes a `recv_multishot` CQE delivered past the caller's buffer, kept for the next call
/// on that socket. The kernel buffer is re-provided at once, so the overflow is copied out
/// and owned here; `cursor` tracks how much has since been drained.
///
/// **Free policy (runtime I/O tier):** process-heap `Vec` bounded by
/// [`RECV_LEFTOVER_MAX`]; not an app Arena. Capacity is shrunk when drained so a
/// rare burst does not pin RSS on a long-lived socket (Phase 4).
#[derive(Default)]
struct RecvLeftover {
    data: Vec<u8>,
    cursor: usize,
}

/// Cap on copied multishot leftover per fd (one provide-buffer worth is the common case).
const RECV_LEFTOVER_MAX: usize = RECV_POOL_BUF_SIZE;

/// The cooperative scheduler: every live frame except the one currently being
/// resumed lives in `frames`; the other maps say why each is parked / what to run.
#[derive(Default)]
struct Scheduler {
    /// All parked or about-to-run frames, by id.
    frames: IntegerMap<FrameId, Frame>,
    /// Frames to (re)run, with the value to resume each with.
    ready: VecDeque<(FrameId, i32)>,
    /// io_uring token → the frame waiting on that one-shot completion.
    io_parked: IntegerMap<u64, FrameId>,
    /// child frame → the parent waiting to join it.
    join_parked: IntegerMap<FrameId, FrameId>,
    /// Frames that completed before anyone joined them (so a later join is instant).
    completed: IntegerSet<FrameId>,
    /// Frames asked to cancel: their in-flight op is `AsyncCancel`led and
    /// [`RunnerIo::frame_cancelled`] reports true until the frame unwinds.
    cancelled: IntegerSet<FrameId>,
    /// Armed multishot ops by token. **Empty unless a frame armed a multishot**, so the
    /// reap path's multishot branch is inert for every one-shot consumer.
    multishot: IntegerMap<u64, Multishot>,
    /// listener/socket raw fd → its current multishot token (so a re-entrant
    /// `accept_multishot`/`recv_multishot` on the same fd finds its armed op).
    multishot_fd: IntegerMap<RawFd, u64>,
    /// Zero-copy sends in flight, by token: `None` until the send-completion CQE records
    /// the byte count, then `Some(bytes)` until the buffer-release notification resumes the
    /// frame. **Empty unless a frame called `send_zc`**, so the reap path's branch is inert
    /// for every other consumer.
    zc_sends: IntegerMap<u64, Option<i32>>,
    /// Linked operation pairs whose primary frame must stay parked until both CQEs arrive.
    /// This keeps stack-resident SQE input (notably `Timespec`) alive without one `Box` per
    /// timed socket operation.
    linked: IntegerMap<u64, LinkedCompletion>,
    /// Secondary link token -> primary token, for O(1) completion routing.
    linked_secondary: IntegerMap<u64, u64>,
}

struct LinkedCompletion {
    secondary: u64,
    primary_result: Option<i32>,
    secondary_done: bool,
}

/// Per-thread state shared (single-threaded `Rc`) between the loop and the running
/// frame's [`RunnerIo`].
struct RuntimeInner {
    ring: RefCell<IoUring>,
    /// Monotonic io_uring token allocator (`user_data`); starts at 1 (0 reserved).
    next_token: Cell<u64>,
    /// Monotonic frame-id allocator.
    next_frame: Cell<u64>,
    /// Memory an in-flight SQE points at and the runtime must keep alive — a
    /// `Timespec` (sleep) or a path `CString` (open) — held at a stable address until
    /// the completion drops it. (User read/write buffers are *not* here: the caller
    /// owns them and the parked frame keeps them alive.)
    pending: RefCell<IntegerMap<u64, Box<dyn Any>>>,
    sched: RefCell<Scheduler>,
    /// The shared provided-buffer pool `recv_multishot` selects buffers from — allocated
    /// lazily on the first call, so a runtime that never uses it pays nothing.
    recv_pool: RefCell<Option<RecvPool>>,
    waiting_for_buffer: RefCell<VecDeque<FrameId>>,
    /// Per-socket bytes a `recv_multishot` CQE delivered past the caller's buffer, served on
    /// the next call before pulling a fresh CQE (the kernel buffer is re-provided at once).
    recv_leftover: RefCell<IntegerMap<RawFd, RecvLeftover>>,
    /// This runtime's coroutine-stack free list — an owned resource, created with the
    /// runtime and freed with it (not a thread-global).
    stacks: Rc<StackPool>,
    /// This runtime's blocking-work thread pool (DNS, file IO) — an owned resource, created
    /// with the runtime and freed with it (not a process-global). Workers start lazily.
    blocking: blocking::BlockingPool,
}

impl RuntimeInner {
    fn token(&self) -> u64 {
        let token = self.next_token.get();
        self.next_token.set(token + 1);
        token
    }

    /// Creates a frame running `body` on a `stack_size`-byte stack and queues it to
    /// run; returns its id.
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

    /// Routes one reaped CQE `(token, result, flags)` to its waiter. **Multishot first**:
    /// if `token` names an armed multishot slot, queue the `result`, clear `armed` when the
    /// CQE lacks `F_MORE`, and ready the parked frame. Otherwise it's a one-shot op — ready
    /// the frame in `io_parked` (the unchanged path every existing consumer takes; the
    /// multishot map is empty for them).
    fn wake_completion(&self, token: u64, result: i32, flags: cqueue::Flags) {
        let mut sched = self.sched.borrow_mut();
        if let Some(slot) = sched.multishot.get_mut(&token) {
            let bid = cqueue::buffer_select(flags);
            slot.queue.push_back((result, bid));
            if bid.is_some()
                && let Some(pool) = &mut *self.recv_pool.borrow_mut()
            {
                pool.available = pool.available.saturating_sub(1);
            }
            if !cqueue::more(flags) {
                slot.armed = false;
            }
            if let Some(id) = slot.parked.take() {
                sched.ready.push_back((id, 0));
            }
            return;
        }
        // A linked operation (socket/poll + LinkTimeout) has two CQEs. The timeout SQE points at
        // data on the parked coroutine stack, so resume the frame only after both the primary and
        // secondary CQEs prove that the kernel is finished with the pair.
        if sched.linked.contains_key(&token) {
            let complete = {
                let linked = sched
                    .linked
                    .get_mut(&token)
                    .expect("linked primary was just found");
                linked.primary_result = Some(result);
                linked.secondary_done
            };
            if complete {
                let linked = sched
                    .linked
                    .remove(&token)
                    .expect("completed linked primary exists");
                sched.linked_secondary.remove(&linked.secondary);
                if let Some(id) = sched.io_parked.remove(&token) {
                    sched.ready.push_back((
                        id,
                        linked
                            .primary_result
                            .expect("the primary CQE completed before resume"),
                    ));
                }
            }
            return;
        }
        if let Some(primary) = sched.linked_secondary.get(&token).copied() {
            let (complete, primary_result) = {
                let linked = sched
                    .linked
                    .get_mut(&primary)
                    .expect("linked secondary names a live primary");
                linked.secondary_done = true;
                (linked.primary_result.is_some(), linked.primary_result)
            };
            if complete {
                let linked = sched
                    .linked
                    .remove(&primary)
                    .expect("completed linked primary exists");
                sched.linked_secondary.remove(&token);
                if let Some(id) = sched.io_parked.remove(&primary) {
                    sched.ready.push_back((
                        id,
                        primary_result.expect("the primary CQE completed before resume"),
                    ));
                }
                debug_assert_eq!(linked.secondary, token);
            }
            return;
        }
        // A zero-copy send (`send_zc`) posts two CQEs: the send-completion (bytes sent,
        // `F_MORE` set — a notification follows) and the buffer-release notification
        // (`F_NOTIF`, the kernel no longer references `buf`). The frame stays parked across
        // both — its `buf` is live only until the notification. The completion records the
        // count; the notification resumes the frame with it. A terminal completion with
        // neither flag (an error, or the kernel copied a small buffer inline) resumes now.
        if let Some(recorded) = sched.zc_sends.get_mut(&token) {
            if !cqueue::notif(flags) && cqueue::more(flags) {
                // The send-completion: record the byte count and stay parked for the
                // buffer-release notification (its `buf` is still referenced by the kernel).
                *recorded = Some(result);
                return;
            }
            // Either the buffer-release notification (resume with the recorded count) or a
            // terminal completion with neither flag — an error, or the kernel copied a small
            // buffer inline (no notification follows), resumed with this result.
            let value = (*recorded).unwrap_or(result);
            sched.zc_sends.remove(&token);
            if let Some(id) = sched.io_parked.remove(&token) {
                sched.ready.push_back((id, value));
            }
            return;
        }
        if let Some(id) = sched.io_parked.remove(&token) {
            sched.ready.push_back((id, result));
        }
    }

    /// Whether any multishot slot could still wake a frame — armed (more CQEs may come)
    /// or holding a parked frame with queued CQEs. Keeps `block_on` from declaring the
    /// loop idle while a server's accept multishot is live.
    fn multishot_active(&self) -> bool {
        self.sched
            .borrow()
            .multishot
            .values()
            .any(|slot| slot.armed || slot.parked.is_some())
    }

    /// Pushes an SQE to the ring. If the completion queue is full (`EBUSY`), inline-reaps
    /// completions to clear space, guaranteeing success eventually without panicking or
    /// dropping entries. Safe to call from anywhere (even inside the event loop) because
    /// `wake_completion` only modifies the scheduler's ready queue, not the currently
    /// running frame.
    fn push_sqes(&self, entries: &[squeue::Entry]) {
        loop {
            let res = unsafe { push_sqes(&mut self.ring.borrow_mut(), entries) };
            if res.is_ok() {
                break;
            }
            // EBUSY: CQ is full. Drain it inline to relieve backpressure!
            let mut completed = Vec::new();
            {
                let mut ring = self.ring.borrow_mut();
                for cqe in ring.completion() {
                    completed.push((cqe.user_data_u64(), cqe.raw_result(), cqe.flags()));
                }
            }
            for (token, result, flags) in completed {
                self.pending.borrow_mut().remove(&token);
                self.wake_completion(token, result, flags);
            }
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

/// A per-thread coroutine + io_uring runtime. Construct it, then
/// [`block_on`](Self::block_on) an entry frame: it runs to completion, parking on IO
/// rather than blocking the thread. `Clone` shares the one runtime (an `Rc` handle) —
/// e.g. an event-loop driver and the code that [`spawn`](Self::spawn)s onto it.
#[derive(Clone)]
pub struct Runtime {
    inner: Rc<RuntimeInner>,
}

impl Runtime {
    /// Creates a runtime with its own io_uring, using [`RuntimeConfig::for_machine`] defaults.
    pub fn new() -> std::io::Result<Self> {
        Self::with_config(machine_config())
    }

    /// Creates a runtime with its own io_uring and an explicit [`RuntimeConfig`] (the stack-pool
    /// budget + decay schedule) — the no-global entry point: the host passes the config it wants
    /// rather than the runtime reading process-wide state.
    pub fn with_config(config: RuntimeConfig) -> std::io::Result<Self> {
        Ok(Self {
            inner: Rc::new(RuntimeInner {
                ring: RefCell::new(build_ring(None)?),
                next_token: Cell::new(1),
                next_frame: Cell::new(0),
                pending: RefCell::new(IntegerMap::default()),
                sched: RefCell::new(Scheduler::default()),
                recv_pool: RefCell::new(None),
                waiting_for_buffer: RefCell::new(VecDeque::new()),
                recv_leftover: RefCell::new(IntegerMap::default()),
                stacks: Rc::new(StackPool::new(config)),
                blocking: blocking::BlockingPool::new(),
            }),
        })
    }

    /// Creates a runtime that shares the kernel asynchronous work queue of the `primary`
    /// runtime (`IORING_SETUP_ATTACH_WQ`), avoiding a duplicate kernel worker pool per
    /// thread — the thread-per-core sharing the [`Cluster`](default_runner) builds on.
    pub fn attached(primary: &Self) -> std::io::Result<Self> {
        Self::attached_fd(primary.ring_fd())
    }

    /// Like [`attached`](Self::attached) but keyed by the primary ring's raw fd
    /// ([`ring_fd`](Self::ring_fd)) rather than a `&Runtime` — so a worker thread can
    /// attach to a primary that lives on another thread (the fd is all that crosses,
    /// and a `Runtime` is `!Send`). Uses [`RuntimeConfig::for_machine`] defaults.
    pub fn attached_fd(primary_fd: std::os::fd::RawFd) -> std::io::Result<Self> {
        Self::attached_fd_with_config(primary_fd, machine_config())
    }

    /// Like [`attached_fd`](Self::attached_fd) with an explicit [`RuntimeConfig`].
    pub fn attached_fd_with_config(
        primary_fd: std::os::fd::RawFd,
        config: RuntimeConfig,
    ) -> std::io::Result<Self> {
        Ok(Self {
            inner: Rc::new(RuntimeInner {
                ring: RefCell::new(build_ring(Some(primary_fd))?),
                next_token: Cell::new(1),
                next_frame: Cell::new(0),
                pending: RefCell::new(IntegerMap::default()),
                sched: RefCell::new(Scheduler::default()),
                recv_pool: RefCell::new(None),
                waiting_for_buffer: RefCell::new(VecDeque::new()),
                recv_leftover: RefCell::new(IntegerMap::default()),
                stacks: Rc::new(StackPool::new(config)),
                blocking: blocking::BlockingPool::new(),
            }),
        })
    }

    /// Returns the raw file descriptor of the underlying io_uring.
    pub fn ring_fd(&self) -> std::os::fd::RawFd {
        use std::os::fd::AsRawFd;
        self.inner.ring.borrow().as_raw_fd()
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
            // Return once the entry frame completes — any frames it left running (an
            // event forwarder, a daemon's connection loops) are abandoned. (A daemon's
            // entry is an infinite accept loop, so there it runs until the process ends.)
            if self.inner.sched.borrow().completed.contains(&entry) {
                break;
            }
            // Ready is drained. Only system completions can wake a frame now; if none are
            // in flight (no one-shot parks, no live multishot), nothing more can happen.
            if self.inner.sched.borrow().io_parked.is_empty() && !self.inner.multishot_active() {
                break;
            }
            // Submit queued SQEs and wait for a completion. Normally an unbounded wait
            // (`submit_and_wait`): only IO can wake a frame. While un-decayed stacks sit
            // in the pool we instead bound the wait to one sweep interval and run
            // `maybe_decay` each turn — else a burst-then-idle runtime parks here forever
            // and never reclaims (the pool has no sweeper thread). Once the pool is swept
            // clean (`pending_decay` false), the wait is unbounded again, so a steady-idle
            // server pays no wakeups.
            self.inner.stacks.maybe_decay();
            let result = if self.inner.stacks.pending_decay() {
                let sweep = self.inner.stacks.decay_sweep_interval();
                let ts = types::Timespec::new()
                    .sec(sweep.as_secs())
                    .nsec(sweep.subsec_nanos());
                let args = types::SubmitArgs::new().timespec(&ts);
                self.inner
                    .ring
                    .borrow_mut()
                    .submitter()
                    .submit_with_args(1, &args)
            } else {
                self.inner.ring.borrow_mut().submit_and_wait(1)
            };
            // ETIME = the bounded wait elapsed with no completion; loop back to sweep.
            // (`submit*` returns `rustix::io::Errno`, whose `raw_os_error` is a bare i32.)
            if let Err(error) = result {
                assert!(error.raw_os_error() == ETIME, "io_uring submit: {error}");
            }
            let mut completed: Vec<(u64, i32, cqueue::Flags)> = Vec::new();
            {
                let mut ring = self.inner.ring.borrow_mut();
                for cqe in ring.completion() {
                    // `raw_result` keeps the C-style i32 (`< 0` = `-errno`); the
                    // per-op wrappers turn that into a `Result` (`result_to_count`).
                    completed.push((cqe.user_data_u64(), cqe.raw_result(), cqe.flags()));
                }
            }
            for (token, result, flags) in completed {
                // A multishot op keeps no `pending` memory (its buffers live in the buf
                // ring), so this remove is a no-op for it and frees one-shot op memory.
                self.inner.pending.borrow_mut().remove(&token);
                self.inner.wake_completion(token, result, flags);
            }
        }

        // The root is observed by this call rather than a `Future`. Do not retain
        // its completion across repeated `block_on` invocations.
        self.inner.detach_frame(entry);
    }

    pub fn blocking<T, F>(&self, task: &dyn Task<File, Socket, Stream>, f: F) -> T
    where
        T: Send + 'static,
        F: FnOnce() -> T + Send + 'static,
    {
        self.inner.blocking.run(task, wake, f)
    }

    /// Resumes every ready frame until none remain, parking each as it suspends. (A
    /// frame is removed from `frames` while it runs, so it can freely mutate the
    /// scheduler — e.g. spawn a child — then is re-inserted if it parks.)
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
                CoroutineResult::Yield(Yielded::Multishot(token)) => {
                    // The frame parked for the next CQE of its armed multishot op. Record
                    // it on the slot (not `io_parked`) so `wake_completion` re-readies it.
                    let mut sched = self.inner.sched.borrow_mut();
                    if let Some(slot) = sched.multishot.get_mut(&token) {
                        slot.parked = Some(id);
                    }
                    sched.frames.insert(id, frame);
                }
                CoroutineResult::Yield(Yielded::Join(child)) => {
                    let mut sched = self.inner.sched.borrow_mut();
                    sched.join_parked.insert(child, id);
                    sched.frames.insert(id, frame);
                }
                CoroutineResult::Yield(Yielded::BufferPool) => {
                    let mut sched = self.inner.sched.borrow_mut();
                    sched.frames.insert(id, frame);
                }
                CoroutineResult::Return(()) => {
                    // `frame` drops here. First tear down any multishot op it armed but never
                    // drained to disarm (A3): else the kernel keeps accepting / buffering into a
                    // slot no one will read, and `multishot_active` stays true forever.
                    let mut sched = self.inner.sched.borrow_mut();
                    let orphans: Vec<(u64, RawFd, Option<FrameId>)> = sched
                        .multishot
                        .iter()
                        .filter(|(_, slot)| slot.owner == id)
                        .map(|(&token, slot)| (token, slot.fd, slot.parked))
                        .collect();
                    for (token, fd, parked) in orphans {
                        sched.multishot.remove(&token);
                        sched.multishot_fd.remove(&fd);
                        // Cancel the armed SQE so the kernel stops feeding the dead slot.
                        let entry = opcode::AsyncCancel::new(token.into()).build().user_data(0);
                        // SAFETY: `AsyncCancel` references no external memory.
                        self.inner.push_sqes(&[entry]);
                        // A *different* frame parked on this shared slot (two frames accepting
                        // one listener): wake it so it re-arms instead of hanging.
                        if let Some(waiter) = parked
                            && waiter != id
                        {
                            sched.ready.push_back((waiter, 0));
                        }
                    }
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

    /// Spawns `body` as a detached independent frame (an entry point for an event-loop
    /// *driver* that owns the loop via [`select_readable`](Self::select_readable) rather
    /// than [`block_on`](Self::block_on)); returns its id for optional cancellation. The
    /// body runs when the runtime is next pumped and no completion metadata is retained.
    pub fn spawn<F>(&self, stack_size: usize, body: F) -> FrameId
    where
        F: FnOnce(&dyn System<File, Socket, Stream>) + 'static,
    {
        self.inner
            .schedule_frame(stack_size, Box::new(body), CompletionInterest::Detached)
    }

    /// The event-loop primitive: pump spawned frames, then block until one of `fds` is
    /// readable (returns its index) or `timeout` elapses (`None`). A driver — e.g. the
    /// Wayland loop — calls this each iteration; dbus/clipboard frames ride along on the
    /// same ring. Submits a one-shot poll per fd plus an optional timeout, and cancels
    /// the losers once one fires.
    pub fn select_readable(
        &self,
        fds: &[BorrowedFd<'_>],
        timeout: Option<Duration>,
    ) -> std::io::Result<Option<usize>> {
        // Submit a one-shot poll per fd (+ an optional timeout), tagged with loop-owned
        // tokens (`mine`: token → the fd index, or `None` for the timeout).
        let mut mine: IntegerMap<u64, Option<usize>> = IntegerMap::default();
        {
            for (index, fd) in fds.iter().enumerate() {
                let token = self.inner.token();
                mine.insert(token, Some(index));
                let entry = opcode::PollAdd::new(types::Fd(fd.as_raw_fd()), POLLIN)
                    .build()
                    .user_data(token);
                // SAFETY: `fd` outlives the call (and the op is cancelled before return).
                self.inner.push_sqes(&[entry]);
            }
            if let Some(duration) = timeout {
                let token = self.inner.token();
                mine.insert(token, None);
                let timespec = Box::new(
                    types::Timespec::new()
                        .sec(duration.as_secs())
                        .nsec(duration.subsec_nanos()),
                );
                let ptr = &*timespec as *const types::Timespec;
                self.inner
                    .pending
                    .borrow_mut()
                    .insert(token, timespec as Box<dyn Any>);
                let entry = opcode::Timeout::new(ptr).build().user_data(token);
                // SAFETY: the timespec is pinned in `pending` until the op resolves.
                self.inner.push_sqes(&[entry]);
            }
        }

        let outcome = loop {
            self.drain_ready();
            // Decay hook, matching `block_on`: while un-decayed stacks sit in the pool, bound
            // the wait to one sweep interval and re-sweep each turn (else a fully-idle driver —
            // `timeout: None`, no input — never reclaims until the next fd event). The caller's
            // timeout SQE and the fd polls stay armed; whichever fires first wins, and an ETIME
            // (no completion) just loops back with `winner` still `None`. Once the pool is swept
            // clean the wait is unbounded again, so a steady-idle driver pays no extra wakeups.
            self.inner.stacks.maybe_decay();
            let result = if self.inner.stacks.pending_decay() {
                let sweep = self.inner.stacks.decay_sweep_interval();
                let ts = types::Timespec::new()
                    .sec(sweep.as_secs())
                    .nsec(sweep.subsec_nanos());
                let args = types::SubmitArgs::new().timespec(&ts);
                self.inner
                    .ring
                    .borrow_mut()
                    .submitter()
                    .submit_with_args(1, &args)
            } else {
                self.inner.ring.borrow_mut().submit_and_wait(1)
            };
            if let Err(error) = result {
                assert!(error.raw_os_error() == ETIME, "io_uring submit: {error}");
            }
            let mut completed: Vec<(u64, i32, cqueue::Flags)> = Vec::new();
            {
                let mut ring = self.inner.ring.borrow_mut();
                for cqe in ring.completion() {
                    completed.push((cqe.user_data_u64(), cqe.raw_result(), cqe.flags()));
                }
            }
            let mut winner: Option<Option<usize>> = None;
            for (token, result, flags) in completed {
                self.inner.pending.borrow_mut().remove(&token);
                if let Some(which) = mine.remove(&token) {
                    // First of my ops to fire wins; `which` is the fd index (`None` =
                    // the timeout). We treat any completion as "ready" — the caller
                    // reads and handles a poll error itself.
                    let _ = result;
                    winner.get_or_insert(which);
                } else {
                    // A frame's op (one-shot or multishot) — route it the same way the
                    // main loop does.
                    self.inner.wake_completion(token, result, flags);
                }
            }
            if let Some(winner) = winner {
                break winner;
            }
        };

        // Cancel the losers so they don't linger on the ring (their cancelled
        // completions carry tokens no longer tracked, and are dropped when reaped).
        {
            for &token in mine.keys() {
                let entry = opcode::AsyncCancel::new(token.into()).build().user_data(0);
                self.inner.push_sqes(&[entry]);
            }
        }
        let _ = self.inner.ring.borrow_mut().submit();
        Ok(outcome)
    }
}

thread_local! {
    /// The thread's ambient runtime, set by [`Runtime::enter`]; the free [`spawn`] uses
    /// it so code an event-loop driver dispatches (e.g. a file-dialog fulfiller) can
    /// spawn frames without being handed a runtime.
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
    /// until the returned guard drops — an event-loop driver wraps its loop in this.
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
            .expect("default_runner_linux::spawn called outside a Runtime::enter scope")
            .spawn(stack_size, body)
    })
}

/// Max fds carried in one `SCM_RIGHTS` control message — generous for Wayland (a message
/// carries a handful: the keymap, dmabuf planes, a sync fd).
const MAX_FDS: usize = 28;

/// Sends `data` on `socket` with `fds` attached as an `SCM_RIGHTS` ancillary message — the
/// Wayland fd-passing primitive. **Synchronous** (does not park the frame): the socket is
/// expected non-blocking and readiness driven via [`Runtime::select_readable`], so a send
/// of small data does not block. `fds.len()` must be `<= MAX_FDS` (28).
pub fn send_with_fds(
    socket: &Socket,
    data: &[u8],
    fds: &[BorrowedFd<'_>],
) -> std::io::Result<usize> {
    let mut space = [MaybeUninit::<u8>::uninit(); rustix::cmsg_space!(ScmRights(MAX_FDS))];
    let mut control = SendAncillaryBuffer::new(&mut space);
    if !fds.is_empty() && !control.push(SendAncillaryMessage::ScmRights(fds)) {
        // The control buffer holds at most MAX_FDS; pushing more would silently drop the excess (the
        // guard used to be a release-stripped `debug_assert`) and desync the compositor's fd queue.
        return Err(std::io::Error::other(
            "too many fds in one message; flush more often",
        ));
    }
    let iov = [IoSlice::new(data)];
    Ok(sendmsg(
        socket.as_fd(),
        &iov,
        &mut control,
        SendFlags::empty(),
    )?)
}

/// Receives into `buf` on `socket`, appending any `SCM_RIGHTS` fds to `fds`; returns the
/// byte count (`0` = peer closed). **Synchronous** like [`send_with_fds`] — pair it with a
/// readiness wait; on a non-blocking socket a not-ready read returns `WouldBlock`.
pub fn recv_with_fds(
    socket: &Socket,
    buf: &mut [u8],
    fds: &mut Vec<OwnedFd>,
) -> std::io::Result<usize> {
    let mut space = [MaybeUninit::<u8>::uninit(); rustix::cmsg_space!(ScmRights(MAX_FDS))];
    let mut control = RecvAncillaryBuffer::new(&mut space);
    let mut iov = [IoSliceMut::new(buf)];
    // `CMSG_CLOEXEC`: received fds (xkb keymap, dmabuf planes, clipboard pipes) must not leak into a
    // child if a consumer forks+execs — libwayland sets this too.
    let received = recvmsg(
        socket.as_fd(),
        &mut iov,
        &mut control,
        RecvFlags::CMSG_CLOEXEC,
    )?;
    for message in control.drain() {
        if let RecvAncillaryMessage::ScmRights(scm_fds) = message {
            fds.extend(scm_fds);
        }
    }
    if received.flags.contains(ReturnFlags::CTRUNC) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "control data was truncated (ancillary data buffer too small)",
        ));
    }
    Ok(received.bytes)
}

/// `listen(2)` backlog for a [`bind_reuseport`] listener — deep enough that a burst of
/// connections isn't dropped before the accept loop drains it.
const LISTEN_BACKLOG: i32 = 1024;

/// Binds a TCP listener with `SO_REUSEPORT` (+ `SO_REUSEADDR`) set, then `listen`s — the
/// thread-per-core server primitive. Every [`Cluster`](default_runner) worker calls this
/// with the *same* `addr`, so each core gets its **own** kernel accept queue on the shared
/// port and the kernel load-balances incoming connections across them — no shared listener
/// fd, no cross-core contention on the accept path (the TechEmpower/may model). Pair with
/// [`Network::accept`] on the returned [`Socket`]. Linux-only.
pub fn bind_reuseport(addr: SocketAddr) -> std::io::Result<Socket> {
    let family = match addr {
        SocketAddr::V4(_) => AddressFamily::INET,
        SocketAddr::V6(_) => AddressFamily::INET6,
    };
    let sock = socket(family, SocketType::STREAM, None)?;
    // Both must be set *before* bind: REUSEPORT gives each worker its own queue on the
    // port; REUSEADDR allows immediate rebind across restarts.
    set_socket_reuseaddr(&sock, true)?;
    set_socket_reuseport(&sock, true)?;

    bind(&sock, &addr)?;

    listen(&sock, LISTEN_BACKLOG)?;
    Ok(Socket::from_owned(sock))
}

/// The [`System`] a frame sees: it submits io_uring work / spawns child frames and parks
/// the frame through its `yielder`. Lives only for one frame.
struct RunnerIo<'y> {
    inner: &'y Rc<RuntimeInner>,
    yielder: &'y Yielder<i32, Yielded>,
    /// The id of the frame this `System` belongs to — for [`frame_cancelled`](System::frame_cancelled).
    frame_id: FrameId,
}

impl RunnerIo<'_> {
    fn submit_and_park_linked(&self, build: impl FnOnce(u64, u64) -> [squeue::Entry; 2]) -> i32 {
        if self.frame_cancelled() {
            return -ECANCELED;
        }
        let token1 = self.inner.token();
        let token2 = self.inner.token();
        let entries = build(token1, token2);
        {
            let mut sched = self.inner.sched.borrow_mut();
            sched.linked.insert(
                token1,
                LinkedCompletion {
                    secondary: token2,
                    primary_result: None,
                    secondary_done: false,
                },
            );
            sched.linked_secondary.insert(token2, token1);
        }
        self.inner.push_sqes(&entries);
        self.yielder.suspend(Yielded::System(token1))
    }

    /// Submits the SQE `build` produces (tagged with a fresh token), keeps `pinned`
    /// memory alive until completion, parks the frame, and returns the io_uring result
    /// the loop resumes it with.
    fn submit_and_park(
        &self,
        pinned: Option<Box<dyn Any>>,
        build: impl FnOnce(u64) -> squeue::Entry,
    ) -> i32 {
        if self.frame_cancelled() {
            return -ECANCELED;
        }
        let token = self.inner.token();
        let entry = build(token);
        // SAFETY: the SQE references either a user buffer borrowed exclusively across
        // the suspend (so alive on the parked frame's stack) or a `pinned` allocation
        // held in `pending` until completion — valid for the whole operation.
        self.inner.push_sqes(&[entry]);
        if let Some(pinned) = pinned {
            self.inner.pending.borrow_mut().insert(token, pinned);
        }
        self.yielder.suspend(Yielded::System(token))
    }

    /// Creates a `family` stream socket and connects it to the `sockaddr` (`ptr`/`len`),
    /// parking until the connect completes. `sockaddr` is pinned until then.
    fn do_connect(
        &self,
        family: AddressFamily,
        sockaddr: Box<dyn Any>,
        ptr: *const c_void,
        len: u32,
    ) -> std::io::Result<Socket> {
        let sock = socket(family, SocketType::STREAM, None)?;
        let raw = sock.as_raw_fd();
        // SAFETY: `*sockaddr` is pinned in `pending` until the connect completes; `sock`
        // lives on the parked frame's stack meanwhile.
        let result = self.submit_and_park(Some(sockaddr), |token| {
            opcode::Connect::new(types::Fd(raw), ptr.cast(), len)
                .build()
                .user_data(token)
        });
        if result < 0 {
            return Err(std::io::Error::from_raw_os_error(-result));
        }
        self.reset_socket_state(raw);
        Ok(Socket::from_owned(sock))
    }

    /// As [`do_connect`](Self::do_connect), but links the connect to one native timeout. The
    /// boxed address remains owned by the parked frame until both CQEs have been reaped.
    fn do_connect_timeout(
        &self,
        family: AddressFamily,
        sockaddr: Box<dyn Any>,
        ptr: *const c_void,
        len: u32,
        timeout: Duration,
    ) -> std::io::Result<Socket> {
        if timeout.is_zero() {
            return Err(std::io::Error::from(std::io::ErrorKind::TimedOut));
        }
        let sock = socket(family, SocketType::STREAM, None)?;
        let raw = sock.as_raw_fd();
        let timespec = types::Timespec::new()
            .sec(timeout.as_secs())
            .nsec(timeout.subsec_nanos());
        let timeout_ptr = &timespec as *const types::Timespec;
        let result = self.submit_and_park_linked(|token, timeout_token| {
            let connect = opcode::Connect::new(types::Fd(raw), ptr.cast(), len)
                .build()
                .flags(squeue::Flags::IO_LINK)
                .user_data(token);
            let timeout = opcode::LinkTimeout::new(timeout_ptr)
                .build()
                .user_data(timeout_token);
            [connect, timeout]
        });
        drop(sockaddr);
        if result == -ECANCELED && !self.frame_cancelled() {
            return Err(std::io::Error::from(std::io::ErrorKind::TimedOut));
        }
        if result < 0 {
            return Err(std::io::Error::from_raw_os_error(-result));
        }
        self.reset_socket_state(raw);
        Ok(Socket::from_owned(sock))
    }

    /// Drains the next completion of the multishot op on `token`, parking the frame until
    /// one arrives. Returns `None` once the slot is **disarmed and drained** (its terminal
    /// CQE consumed) — the caller then re-arms. The slot must already exist.
    fn next_multishot(&self, token: u64) -> Option<(i32, Option<u16>)> {
        loop {
            if self.frame_cancelled() {
                return Some((-ECANCELED, None));
            }
            {
                let mut sched = self.inner.sched.borrow_mut();
                let slot = sched.multishot.get_mut(&token)?;
                if let Some(entry) = slot.queue.pop_front() {
                    // The terminal CQE (disarmed, nothing left queued) drops the slot AND its
                    // `multishot_fd` entry now, so a re-arm — or a reused fd number — starts
                    // fresh with no orphan lingering (also closes the recv-EOF path, which
                    // returns without an explicit clear).
                    if !slot.armed && slot.queue.is_empty() {
                        let fd = slot.fd;
                        sched.multishot.remove(&token);
                        sched.multishot_fd.remove(&fd);
                    }
                    return Some(entry);
                }
                if !slot.armed {
                    // Disarmed and drained: drop the slot + its fd entry, signal re-arm.
                    let fd = slot.fd;
                    sched.multishot.remove(&token);
                    sched.multishot_fd.remove(&fd);
                    return None;
                }
            }
            // Armed but nothing queued yet: park until `wake_completion` enqueues a CQE.
            self.yielder.suspend(Yielded::Multishot(token));
        }
    }

    /// Arms a multishot SQE on `fd` if one isn't already armed for it (via `build`, given the
    /// fresh token), recording the slot. Returns the token of the (existing or new) armed op.
    /// Shared by [`arm_accept_multishot`](Self::arm_accept_multishot) (AcceptMulti) and
    /// [`arm_recv_multishot`](Self::arm_recv_multishot) (RecvMulti); a socket is either a
    /// listener or a connection, so the one `multishot_fd` map never collides.
    fn arm_multishot(&self, fd: RawFd, build: impl FnOnce(u64) -> squeue::Entry) -> u64 {
        if let Some(&token) = self.inner.sched.borrow().multishot_fd.get(&fd) {
            return token;
        }
        let token = self.inner.token();
        {
            let mut sched = self.inner.sched.borrow_mut();
            sched.multishot.insert(
                token,
                Multishot {
                    queue: VecDeque::new(),
                    parked: None,
                    armed: true,
                    owner: self.frame_id,
                    fd,
                },
            );
            sched.multishot_fd.insert(fd, token);
        }
        let entry = build(token);
        // SAFETY: the multishot SQE references no caller memory — `AcceptMulti` none;
        // `RecvMulti` only the runtime-owned provided-buffer pool (pinned for the runtime's
        // life) — and `fd` outlives the armed op (the caller holds the `&Socket`).
        self.inner.push_sqes(&[entry]);
        token
    }

    /// Arms an `AcceptMulti` SQE on `listener_fd` (one per fd) — see [`arm_multishot`](Self::arm_multishot).
    fn arm_accept_multishot(&self, listener_fd: RawFd) -> u64 {
        self.arm_multishot(listener_fd, |token| {
            opcode::AcceptMulti::new(types::Fd(listener_fd))
                .build()
                .user_data(token)
        })
    }

    /// Arms a `RecvMulti` SQE on `socket_fd` over the shared buffer group [`RECV_BGID`] (one
    /// per fd) — see [`arm_multishot`](Self::arm_multishot). The caller must have run
    /// [`ensure_recv_pool`](Self::ensure_recv_pool) first.
    fn arm_recv_multishot(&self, socket_fd: RawFd) -> u64 {
        self.arm_multishot(socket_fd, |token| {
            opcode::RecvMulti::new(types::Fd(socket_fd), RECV_BGID)
                .build()
                .user_data(token)
        })
    }

    /// Lazily allocates the shared recv buffer pool and registers every buffer with the
    /// kernel (one `ProvideBuffers` into group [`RECV_BGID`]), submitting it now so the
    /// buffers are live before the first `RecvMulti` selects one. A no-op after the first call.
    fn ensure_recv_pool(&self) {
        if self.inner.recv_pool.borrow().is_some() {
            return;
        }
        let mut storage = vec![0u8; RECV_POOL_BYTES].into_boxed_slice();
        let addr = storage.as_mut_ptr();
        let entry = opcode::ProvideBuffers::new(
            addr,
            RECV_POOL_BUF_SIZE as i32,
            RECV_POOL_BUFFERS,
            RECV_BGID,
            0,
        )
        .build()
        .user_data(0);
        // SAFETY: `storage` is moved into `recv_pool` below and pinned there for the
        // runtime's life, so the heap addresses the kernel fills stay valid; `ProvideBuffers`
        // reads only the `(addr, len, count)`. `user_data(0)` — its completion carries nothing
        // and is dropped by the loop like an `AsyncCancel`'s.
        {
            self.inner.push_sqes(&[entry]);
            let _ = self.inner.ring.borrow_mut().submit();
        }
        *self.inner.recv_pool.borrow_mut() = Some(RecvPool {
            storage,
            available: RECV_POOL_BUFFERS,
            reserved: 0,
        });
    }
    /// Returns buffer `bid` to the pool (a fresh one-buffer `ProvideBuffers`) after its bytes
    /// have been copied out, so the kernel may hand it to a later arrival.
    fn reprovide_recv_buffer(&self, bid: u16) {
        let mut waiter_to_wake = None;
        let addr = {
            let mut pool = self.inner.recv_pool.borrow_mut();
            let pool = pool.as_mut().expect("recv pool provided before reprovide");
            pool.available += 1;
            if let Some(waiter) = self.inner.waiting_for_buffer.borrow_mut().pop_front() {
                pool.reserved += 1;
                waiter_to_wake = Some(waiter);
            }
            pool.storage[bid as usize * RECV_POOL_BUF_SIZE..].as_mut_ptr()
        };
        let entry = opcode::ProvideBuffers::new(addr, RECV_POOL_BUF_SIZE as i32, 1, RECV_BGID, bid)
            .build()
            .user_data(0);
        // SAFETY: `addr` is inside the pinned pool storage; `ProvideBuffers` reads only the
        // `(addr, len)`. `user_data(0)` — its completion carries nothing and is dropped.
        {
            self.inner.push_sqes(&[entry]);
            let _ = self.inner.ring.borrow_mut().submit();
        }
        if let Some(waiter) = waiter_to_wake {
            self.inner.sched.borrow_mut().ready.push_back((waiter, 0));
        }
    }

    /// Copies buffer `bid`'s first `len` received bytes into `out`, returning how many landed.
    /// Any overflow (a burst larger than `out`) is kept as `fd`'s leftover for the next call.
    fn take_recv_buffer(&self, fd: RawFd, bid: u16, len: usize, out: &mut [u8]) -> usize {
        let (n, overflow) = {
            let pool = self.inner.recv_pool.borrow();
            let pool = pool
                .as_ref()
                .expect("recv pool exists once a buffer was selected");
            let start = bid as usize * RECV_POOL_BUF_SIZE;
            let src = &pool.storage[start..start + len];
            let n = len.min(out.len());
            out[..n].copy_from_slice(&src[..n]);
            let overflow = if n < len {
                // Bound leftover so a pathological burst cannot grow unbounded.
                let rest = &src[n..];
                let take = rest.len().min(RECV_LEFTOVER_MAX);
                Some(rest[..take].to_vec())
            } else {
                None
            };
            (n, overflow)
        };
        if let Some(data) = overflow {
            self.inner
                .recv_leftover
                .borrow_mut()
                .insert(fd, RecvLeftover { data, cursor: 0 });
        }
        n
    }

    /// Drains `fd`'s leftover bytes (from a prior oversized CQE) into `out`, returning the
    /// count, or `None` when there is none. Removes the entry once fully drained.
    fn take_recv_leftover(&self, fd: RawFd, out: &mut [u8]) -> Option<usize> {
        let mut map = self.inner.recv_leftover.borrow_mut();
        let leftover = map.get_mut(&fd)?;
        let remaining = &leftover.data[leftover.cursor..];
        let n = remaining.len().min(out.len());
        out[..n].copy_from_slice(&remaining[..n]);
        leftover.cursor += n;
        if leftover.cursor >= leftover.data.len() {
            map.remove(&fd);
        } else if leftover.cursor > 0 && leftover.data.capacity() > RECV_LEFTOVER_MAX {
            // Compact after partial drain if capacity stuck high (defensive).
            let rest = leftover.data[leftover.cursor..].to_vec();
            leftover.data = rest;
            leftover.cursor = 0;
            let _ = leftover.data.try_shrink_to(RECV_LEFTOVER_MAX);
        }
        Some(n)
    }

    /// Purges any stale per-fd multishot state (the armed slot + its `multishot_fd` entry) and
    /// buffered `recv_multishot` leftover for `fd` — called when the runtime hands out a freshly
    /// created socket (accept / connect), whose fd number the kernel may have recycled from a
    /// just-closed socket that left an armed multishot or an undrained leftover behind (A1). A
    /// fresh fd cannot have valid prior state, so dropping it is always correct; the old socket's
    /// close already terminated its kernel op, so no `AsyncCancel` is needed.
    fn reset_socket_state(&self, fd: RawFd) {
        {
            let mut sched = self.inner.sched.borrow_mut();
            if let Some(token) = sched.multishot_fd.remove(&fd) {
                sched.multishot.remove(&token);
            }
        }
        self.inner.recv_leftover.borrow_mut().remove(&fd);
    }
}

impl FileSystem<File> for RunnerIo<'_> {
    fn open(&self, path: &Path, options: OpenOptions) -> std::io::Result<File> {
        let cpath = CString::new(path.as_os_str().as_bytes()).map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "path contains a NUL byte")
        })?;
        let ptr = cpath.as_ptr();
        let flags = open_flags(&options);
        let dirfd = types::Fd(CWD.as_raw_fd());
        let result = self.submit_and_park(Some(Box::new(cpath) as Box<dyn Any>), |token| {
            opcode::OpenAt::new(dirfd, ptr)
                .flags(flags)
                .mode(Mode::from_bits_retain(0o644))
                .build()
                .user_data(token)
        });
        if result < 0 {
            return Err(std::io::Error::from_raw_os_error(-result));
        }
        // SAFETY: `result` is a fresh descriptor the kernel handed us and no longer owns.
        Ok(File::from_std(unsafe {
            std::fs::File::from_raw_fd(result)
        }))
    }

    fn read_at(&self, file: &File, offset: u64, buf: &mut [u8]) -> std::io::Result<usize> {
        let fd = types::Fd(file.as_std().as_raw_fd());
        let (ptr, len) = (buf.as_mut_ptr(), buf.len() as u32);
        let result = self.submit_and_park(None, |token| {
            opcode::Read::new(fd, ptr, len)
                .offset(offset)
                .build()
                .user_data(token)
        });
        result_to_count(result)
    }

    fn write_at(&self, file: &File, offset: u64, buf: &[u8]) -> std::io::Result<usize> {
        let fd = types::Fd(file.as_std().as_raw_fd());
        let (ptr, len) = (buf.as_ptr(), buf.len() as u32);
        let result = self.submit_and_park(None, |token| {
            opcode::Write::new(fd, ptr, len)
                .offset(offset)
                .build()
                .user_data(token)
        });
        result_to_count(result)
    }
}

impl Time for RunnerIo<'_> {
    fn now(&self) -> Instant {
        Instant::now()
    }

    fn sleep(&self, duration: Duration) {
        let timespec = Box::new(
            types::Timespec::new()
                .sec(duration.as_secs())
                .nsec(duration.subsec_nanos()),
        );
        let ptr = &*timespec as *const types::Timespec;
        self.submit_and_park(Some(timespec as Box<dyn Any>), |token| {
            opcode::Timeout::new(ptr).build().user_data(token)
        });
    }
}

impl Pipe<Stream> for RunnerIo<'_> {
    fn wait_readable(&self, stream: Stream, timeout: Duration) -> std::io::Result<bool> {
        if self.frame_cancelled() {
            return Err(std::io::Error::from_raw_os_error(ECANCELED));
        }
        // A one-shot `PollAdd` linked to a `LinkTimeout`: if the poll doesn't fire within
        // the timeout, the kernel cancels it (the poll CQE returns `-ECANCELED`); if it
        // does, the link timeout is cancelled. The frame parks on the poll's token; its
        // result distinguishes readable (>= 0, the poll mask) from timed-out.
        let timespec = types::Timespec::new()
            .sec(timeout.as_secs())
            .nsec(timeout.subsec_nanos());
        let ptr = &timespec as *const types::Timespec;
        let result = self.submit_and_park_linked(|token, timeout_token| {
            let poll = opcode::PollAdd::new(types::Fd(stream.as_fd().as_raw_fd()), POLLIN)
                .build()
                .flags(squeue::Flags::IO_LINK)
                .user_data(token);
            let link = opcode::LinkTimeout::new(ptr)
                .build()
                .user_data(timeout_token);
            [poll, link]
        });
        if result >= 0 {
            Ok(true)
        } else if result == -ECANCELED {
            if self.frame_cancelled() {
                Err(std::io::Error::from_raw_os_error(ECANCELED))
            } else {
                Ok(false)
            }
        } else {
            Err(std::io::Error::from_raw_os_error(-result))
        }
    }

    fn read_stream(&self, stream: Stream, buf: &mut [u8]) -> std::io::Result<usize> {
        let raw = types::Fd(stream.as_fd().as_raw_fd());
        let (ptr, len) = (buf.as_mut_ptr(), buf.len() as u32);
        // Offset -1 (`u64::MAX`): read at the file's current position — pipes are not
        // seekable, so this is the no-offset form.
        let result = self.submit_and_park(None, |token| {
            opcode::Read::new(raw, ptr, len)
                .offset(u64::MAX)
                .build()
                .user_data(token)
        });
        result_to_count(result)
    }

    fn write_stream(&self, stream: Stream, buf: &[u8]) -> std::io::Result<usize> {
        let raw = types::Fd(stream.as_fd().as_raw_fd());
        let (ptr, len) = (buf.as_ptr(), buf.len() as u32);
        let result = self.submit_and_park(None, |token| {
            opcode::Write::new(raw, ptr, len)
                .offset(u64::MAX)
                .build()
                .user_data(token)
        });
        result_to_count(result)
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
        // Already finished? Don't park — the loop would never re-wake us.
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
        // Mark it cancelled, and if it is parked on an io_uring op, cancel that op so
        // it resumes now with `-ECANCELED` (its `recv`/`read`/`sleep` returns an error).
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

            let mut waiting = self.inner.waiting_for_buffer.borrow_mut();
            if let Some(pos) = waiting.iter().position(|&waiter| waiter == frame) {
                waiting.remove(pos);
                sched.ready.push_back((frame, 0));
                return;
            }

            // The frame's in-flight op: a one-shot in `io_parked`, or a multishot it is parked
            // on (its id sits in the slot's `parked`, not `io_parked`). Cancelling either posts
            // a terminal `-ECANCELED` CQE that resumes the frame (A2).
            let one_shot = sched
                .io_parked
                .iter()
                .find_map(|(token, parked)| (*parked == frame).then_some(*token));
            one_shot.or_else(|| {
                sched
                    .multishot
                    .iter()
                    .find_map(|(token, slot)| (slot.parked == Some(frame)).then_some(*token))
            })
        };
        if let Some(token) = token {
            let entry = opcode::AsyncCancel::new(token.into()).build().user_data(0);
            // SAFETY: `AsyncCancel` references no external memory.
            self.inner.push_sqes(&[entry]);
            let _ = self.inner.ring.borrow_mut().submit();
        }
    }

    fn frame_cancelled(&self) -> bool {
        self.inner.sched.borrow().cancelled.contains(&self.frame_id)
    }

    fn park_until_changed(&self, word: &AtomicU32, expected: u32) {
        let ptr = word.as_ptr().cast_const();
        // FUTEX_WAIT returns immediately if `*word != expected` (a send that landed
        // before we armed), else parks until a cross-thread `wake` futex-wakes us. The
        // caller (`Receiver::recv`) re-checks its queue either way, so the result is
        // ignored.
        self.submit_and_park(None, |token| {
            opcode::FutexWait::new(
                ptr,
                u64::from(expected),
                FUTEX_BITSET_MATCH_ANY,
                futex::WaitFlags::SIZE_U32 | futex::WaitFlags::PRIVATE,
            )
            .build()
            .user_data(token)
        });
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
        let ptr = word.as_ptr().cast_const();
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return word.load(Ordering::Acquire) != expected;
            }
            let timespec = types::Timespec::new()
                .sec(remaining.as_secs())
                .nsec(remaining.subsec_nanos());
            let timeout_ptr = &timespec as *const types::Timespec;
            let _ = self.submit_and_park_linked(|token, timeout_token| {
                let wait = opcode::FutexWait::new(
                    ptr,
                    u64::from(expected),
                    FUTEX_BITSET_MATCH_ANY,
                    futex::WaitFlags::SIZE_U32 | futex::WaitFlags::PRIVATE,
                )
                .build()
                .flags(squeue::Flags::IO_LINK)
                .user_data(token);
                let timeout = opcode::LinkTimeout::new(timeout_ptr)
                    .build()
                    .user_data(timeout_token);
                [wait, timeout]
            });
            if word.load(Ordering::Acquire) != expected {
                return true;
            }
            if self.frame_cancelled() || Instant::now() >= deadline {
                return false;
            }
            // A spurious futex wake keeps the same absolute deadline and re-arms.
        }
    }
}

// SAFETY: `map` returns page-aligned anonymous mappings and the unsafe release
// methods operate on regions whose ownership is guaranteed by their callers.
unsafe impl default_contract::Pages for RunnerIo<'_> {
    fn page_size(&self) -> usize {
        page_size()
    }

    fn map(&self, pages: usize) -> std::result::Result<*mut u8, std::alloc::AllocError> {
        let pages = pages.max(1);
        let size = pages
            .checked_mul(page_size())
            .ok_or(std::alloc::AllocError)?;
        unsafe {
            let addr = mm::mmap_anonymous(
                std::ptr::null_mut(),
                size,
                mm::ProtFlags::READ | mm::ProtFlags::WRITE,
                mm::MapFlags::PRIVATE,
            )
            .map_err(|_| std::alloc::AllocError)?;
            Ok(addr as *mut u8)
        }
    }

    unsafe fn unmap(&self, ptr: *mut u8, pages: usize) {
        let pages = pages.max(1);
        let size = pages
            .checked_mul(page_size())
            .expect("a mapped page count cannot overflow on unmap");
        unsafe {
            let _ = mm::munmap(ptr as *mut std::ffi::c_void, size);
        }
    }

    unsafe fn release(&self, ptr: *mut u8, pages: usize) {
        let pages = pages.max(1);
        let size = pages
            .checked_mul(page_size())
            .expect("a mapped page count cannot overflow on release");
        unsafe {
            let _ = mm::madvise(
                ptr as *mut std::ffi::c_void,
                size,
                mm::Advice::LinuxDontNeed,
            );
        }
    }

    fn map_prefer_huge(
        &self,
        pages: usize,
    ) -> std::result::Result<*mut u8, std::alloc::AllocError> {
        let ptr = self.map(pages)?;
        let pages = pages.max(1);
        let size = pages
            .checked_mul(page_size())
            .ok_or(std::alloc::AllocError)?;
        // Best-effort transparent huge pages; ignore failure (THP may be disabled).
        unsafe {
            let _ = mm::madvise(
                ptr as *mut std::ffi::c_void,
                size,
                mm::Advice::LinuxHugepage,
            );
        }
        Ok(ptr)
    }
}

impl Network<Socket> for RunnerIo<'_> {
    fn accept(&self, listener: &Socket) -> std::io::Result<Socket> {
        let fd = types::Fd(listener.as_raw_fd());
        let result = self.submit_and_park(None, |token| {
            opcode::Accept::new(fd, core::ptr::null_mut(), core::ptr::null_mut())
                .build()
                .user_data(token)
        });
        if result < 0 {
            return Err(std::io::Error::from_raw_os_error(-result));
        }
        // A fresh accepted descriptor: purge any stale per-fd state a prior socket with this
        // now-recycled fd number left behind (A1).
        self.reset_socket_state(result);
        // SAFETY: a fresh accepted descriptor the kernel handed us and no longer owns.
        Ok(Socket::from_owned(unsafe { OwnedFd::from_raw_fd(result) }))
    }

    fn accept_multishot(&self, listener: &Socket) -> std::io::Result<Socket> {
        if self.frame_cancelled() {
            return Err(std::io::Error::from_raw_os_error(ECANCELED));
        }
        if !listener.ensure_reset() {
            self.reset_socket_state(listener.as_raw_fd());
        }
        let listener_fd = listener.as_raw_fd();
        loop {
            if self.frame_cancelled() {
                return Err(std::io::Error::from_raw_os_error(ECANCELED));
            }
            let token = self.arm_accept_multishot(listener_fd);
            let Some((result, _bid)) = self.next_multishot(token) else {
                // The op disarmed (drained) — `next_multishot` already dropped the slot + fd
                // entry; re-arm on the next turn.
                continue;
            };
            if result >= 0 {
                // A fresh accepted descriptor: purge any stale per-fd state a prior socket with
                // this now-recycled fd number left behind (A1), then hand it over.
                self.reset_socket_state(result);
                // SAFETY: a fresh accepted descriptor the kernel handed us and no longer owns.
                return Ok(Socket::from_owned(unsafe { OwnedFd::from_raw_fd(result) }));
            }
            // A real accept error (e.g. the listener closed) — the terminal CQE already dropped
            // the slot + fd entry; surface the error.
            return Err(std::io::Error::from_raw_os_error(-result));
        }
    }

    fn connect(&self, addr: SocketAddr) -> std::io::Result<Socket> {
        match addr {
            SocketAddr::V4(v4) => {
                let sockaddr = Box::new(encode_v4(&v4));
                let ptr = (&*sockaddr as *const SockaddrIn).cast::<c_void>();
                let len = core::mem::size_of::<SockaddrIn>() as u32;
                self.do_connect(AddressFamily::INET, sockaddr, ptr, len)
            }
            SocketAddr::V6(v6) => {
                let sockaddr = Box::new(encode_v6(&v6));
                let ptr = (&*sockaddr as *const SockaddrIn6).cast::<c_void>();
                let len = core::mem::size_of::<SockaddrIn6>() as u32;
                self.do_connect(AddressFamily::INET6, sockaddr, ptr, len)
            }
        }
    }

    fn connect_timeout(&self, addr: SocketAddr, timeout: Duration) -> std::io::Result<Socket> {
        if timeout.is_zero() {
            return Err(std::io::Error::from(std::io::ErrorKind::TimedOut));
        }
        match addr {
            SocketAddr::V4(v4) => {
                let sockaddr = Box::new(encode_v4(&v4));
                let ptr = (&*sockaddr as *const SockaddrIn).cast::<c_void>();
                let len = core::mem::size_of::<SockaddrIn>() as u32;
                self.do_connect_timeout(AddressFamily::INET, sockaddr, ptr, len, timeout)
            }
            SocketAddr::V6(v6) => {
                let sockaddr = Box::new(encode_v6(&v6));
                let ptr = (&*sockaddr as *const SockaddrIn6).cast::<c_void>();
                let len = core::mem::size_of::<SockaddrIn6>() as u32;
                self.do_connect_timeout(AddressFamily::INET6, sockaddr, ptr, len, timeout)
            }
        }
    }

    fn connect_unix(&self, path: &Path) -> std::io::Result<Socket> {
        let sock = socket(AddressFamily::UNIX, SocketType::STREAM, None)?;
        let raw = sock.as_raw_fd();
        let (sockaddr, len) = encode_unix(path)?;
        let sockaddr = Box::new(sockaddr);
        let ptr: *const SockaddrUn = &*sockaddr;
        // SAFETY: `*sockaddr` is pinned in `pending` until the connect completes;
        // `sock` lives on the parked frame's stack meanwhile.
        let result = self.submit_and_park(Some(sockaddr as Box<dyn Any>), |token| {
            opcode::Connect::new(types::Fd(raw), ptr.cast(), len)
                .build()
                .user_data(token)
        });
        if result < 0 {
            return Err(std::io::Error::from_raw_os_error(-result));
        }
        self.reset_socket_state(raw);
        Ok(Socket::from_owned(sock))
    }

    fn connect_unix_abstract(&self, name: &[u8]) -> std::io::Result<Socket> {
        let sock = socket(AddressFamily::UNIX, SocketType::STREAM, None)?;
        let raw = sock.as_raw_fd();
        let (sockaddr, len) = encode_unix_abstract(name)?;
        let sockaddr = Box::new(sockaddr);
        let ptr: *const SockaddrUn = &*sockaddr;
        // SAFETY: `*sockaddr` is pinned in `pending` until the connect completes;
        // `sock` lives on the parked frame's stack meanwhile.
        let result = self.submit_and_park(Some(sockaddr as Box<dyn Any>), |token| {
            opcode::Connect::new(types::Fd(raw), ptr.cast(), len)
                .build()
                .user_data(token)
        });
        if result < 0 {
            return Err(std::io::Error::from_raw_os_error(-result));
        }
        self.reset_socket_state(raw);
        Ok(Socket::from_owned(sock))
    }

    fn send(&self, socket: &Socket, buf: &[u8]) -> std::io::Result<usize> {
        let fd = types::Fd(socket.as_raw_fd());
        let (ptr, len) = (buf.as_ptr(), buf.len() as u32);
        let result = self.submit_and_park(None, |token| {
            opcode::Send::new(fd, ptr, len).build().user_data(token)
        });
        result_to_count(result)
    }

    fn send_timeout(
        &self,
        socket: &Socket,
        buf: &[u8],
        timeout: Duration,
    ) -> std::io::Result<usize> {
        if timeout.is_zero() {
            return Err(std::io::Error::from(std::io::ErrorKind::TimedOut));
        }
        let fd = types::Fd(socket.as_raw_fd());
        let (ptr, len) = (buf.as_ptr(), buf.len() as u32);
        let timespec = types::Timespec::new()
            .sec(timeout.as_secs())
            .nsec(timeout.subsec_nanos());
        let timeout_ptr = &timespec as *const types::Timespec;
        let result = self.submit_and_park_linked(|token, timeout_token| {
            let send = opcode::Send::new(fd, ptr, len)
                .build()
                .flags(squeue::Flags::IO_LINK)
                .user_data(token);
            let timeout = opcode::LinkTimeout::new(timeout_ptr)
                .build()
                .user_data(timeout_token);
            [send, timeout]
        });
        if result == -ECANCELED && !self.frame_cancelled() {
            Err(std::io::Error::from(std::io::ErrorKind::TimedOut))
        } else {
            result_to_count(result)
        }
    }

    fn send_zc(&self, socket: &Socket, buf: &[u8]) -> std::io::Result<usize> {
        if self.frame_cancelled() {
            return Err(std::io::Error::from_raw_os_error(ECANCELED));
        }
        let fd = types::Fd(socket.as_raw_fd());
        let (ptr, len) = (buf.as_ptr(), buf.len() as u32);
        let token = self.inner.token();
        // Mark the token a zero-copy send so `wake_completion` holds the frame across BOTH
        // CQEs (send-completion then buffer-release notification) — `buf` must stay borrowed
        // until the kernel is done with its pages.
        self.inner.sched.borrow_mut().zc_sends.insert(token, None);
        let entry = opcode::SendZc::new(fd, ptr, len).build().user_data(token);
        // SAFETY: `buf` is borrowed exclusively across the suspend (alive on the parked
        // frame's stack) and stays borrowed until the notification resumes us — the kernel
        // references its pages until then, which is exactly the zero-copy contract.
        self.inner.push_sqes(&[entry]);
        let result = self.yielder.suspend(Yielded::System(token));
        result_to_count(result)
    }

    fn recv(&self, socket: &Socket, buf: &mut [u8]) -> std::io::Result<usize> {
        if !socket.ensure_reset() {
            self.reset_socket_state(socket.as_raw_fd());
        }
        let fd = types::Fd(socket.as_raw_fd());
        let (ptr, len) = (buf.as_mut_ptr(), buf.len() as u32);
        let result = self.submit_and_park(None, |token| {
            opcode::Recv::new(fd, ptr, len).build().user_data(token)
        });
        result_to_count(result)
    }

    fn recv_timeout(
        &self,
        socket: &Socket,
        buf: &mut [u8],
        timeout: Duration,
    ) -> std::io::Result<usize> {
        if timeout.is_zero() {
            return Err(std::io::Error::from(std::io::ErrorKind::TimedOut));
        }
        if !socket.ensure_reset() {
            self.reset_socket_state(socket.as_raw_fd());
        }
        let fd = types::Fd(socket.as_raw_fd());
        let (ptr, len) = (buf.as_mut_ptr(), buf.len() as u32);
        let timespec = types::Timespec::new()
            .sec(timeout.as_secs())
            .nsec(timeout.subsec_nanos());
        let timeout_ptr = &timespec as *const types::Timespec;
        let result = self.submit_and_park_linked(|token, timeout_token| {
            let recv = opcode::Recv::new(fd, ptr, len)
                .build()
                .flags(squeue::Flags::IO_LINK)
                .user_data(token);
            let timeout = opcode::LinkTimeout::new(timeout_ptr)
                .build()
                .user_data(timeout_token);
            [recv, timeout]
        });
        if result == -ECANCELED && !self.frame_cancelled() {
            Err(std::io::Error::from(std::io::ErrorKind::TimedOut))
        } else {
            result_to_count(result)
        }
    }

    fn recv_multishot(&self, socket: &Socket, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.frame_cancelled() {
            return Err(std::io::Error::from_raw_os_error(ECANCELED));
        }
        if !socket.ensure_reset() {
            self.reset_socket_state(socket.as_raw_fd());
        }
        let socket_fd = socket.as_raw_fd();
        // Bytes a prior CQE delivered past the caller's buffer come first.
        if let Some(n) = self.take_recv_leftover(socket_fd, buf) {
            return Ok(n);
        }
        self.ensure_recv_pool();
        loop {
            if self.frame_cancelled() {
                return Err(std::io::Error::from_raw_os_error(ECANCELED));
            }
            let armed = self
                .inner
                .sched
                .borrow()
                .multishot_fd
                .contains_key(&socket_fd);
            if !armed {
                let pool_empty = {
                    let pool = self.inner.recv_pool.borrow();
                    let pool = pool.as_ref().unwrap();
                    pool.available <= pool.reserved
                };
                if pool_empty {
                    {
                        let mut waiting = self.inner.waiting_for_buffer.borrow_mut();
                        waiting.push_back(self.frame_id);
                    }
                    self.yielder.suspend(Yielded::BufferPool);
                    if self.frame_cancelled() {
                        if let Some(pool) = &mut *self.inner.recv_pool.borrow_mut() {
                            pool.reserved = pool.reserved.saturating_sub(1);
                        }
                        return Err(std::io::Error::from_raw_os_error(ECANCELED));
                    }
                    if let Some(pool) = &mut *self.inner.recv_pool.borrow_mut() {
                        pool.reserved = pool.reserved.saturating_sub(1);
                    }
                    continue;
                }
            }

            let token = self.arm_recv_multishot(socket_fd);
            let Some((result, bid)) = self.next_multishot(token) else {
                // The op disarmed (drained) — `next_multishot` already dropped the slot + fd
                // entry; re-arm on the next turn.
                continue;
            };
            if result > 0 {
                // A buffer was selected: copy its bytes out and return it to the pool. Under
                // BUFFER_SELECT a positive result always carries a selected buffer.
                let bid = bid.expect("a positive RecvMulti result carries a selected buffer");
                let n = self.take_recv_buffer(socket_fd, bid, result as usize, buf);
                self.reprovide_recv_buffer(bid);
                return Ok(n);
            }
            if result == 0 {
                // Clean peer close. A terminating recv carries no buffer, but return one to the
                // pool if the kernel selected it, so the pool is never silently drained.
                if let Some(bid) = bid {
                    self.reprovide_recv_buffer(bid);
                }
                return Ok(0);
            }
            if -result == ENOBUFS {
                // The pool was momentarily exhausted. Park the frame until a buffer is reprovided.
                {
                    let mut waiting = self.inner.waiting_for_buffer.borrow_mut();
                    waiting.push_back(self.frame_id);
                }
                self.yielder.suspend(Yielded::BufferPool);
                if self.frame_cancelled() {
                    if let Some(pool) = &mut *self.inner.recv_pool.borrow_mut() {
                        pool.reserved = pool.reserved.saturating_sub(1);
                    }
                    return Err(std::io::Error::from_raw_os_error(ECANCELED));
                }
                if let Some(pool) = &mut *self.inner.recv_pool.borrow_mut() {
                    pool.reserved = pool.reserved.saturating_sub(1);
                }
                continue;
            }

            // A real recv error — the terminal CQE already dropped the slot + fd entry; surface it.
            return Err(std::io::Error::from_raw_os_error(-result));
        }
    }

    fn resolve(
        &self,
        host: &str,
        port: u16,
        cb: &mut dyn FnMut(SocketAddr),
    ) -> std::io::Result<()> {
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
                Err(std::io::Error::from_raw_os_error(ECANCELED))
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
        let fd = socket.as_fd();
        set_tcp_nodelay(fd, nodelay)?;
        if let Some(size) = sndbuf {
            set_socket_send_buffer_size(fd, size)?;
        }
        if let Some(size) = rcvbuf {
            set_socket_recv_buffer_size(fd, size)?;
        }
        Ok(())
    }
}

/// Wakes a runtime parked on `word` (a private futex; all waiters). Classic
/// `FUTEX_WAKE`, which interoperates with io_uring `FutexWait` on the same address.
pub fn wake(word: &AtomicU32) {
    // Best-effort: a failure just means no one was waiting.
    let _ = futex::wake(word, futex::Flags::PRIVATE, u32::MAX);
}

/// Pins the *current* thread to CPU `core` (`sched_setaffinity`), for the thread-per-core
/// [`Cluster`](default_runner): one runner per core gives cache locality and predictable
/// tail latency. `core` wrapping past the CPU count is the caller's concern (the cluster
/// maps worker index → core directly).
pub fn pin_thread_to_core(core: usize) -> std::io::Result<()> {
    let mut set = rustix::thread::CpuSet::new();
    set.set(core);
    rustix::thread::sched_setaffinity(None, &set).map_err(std::io::Error::from)
}

/// Cross-worker token used by the shared cluster to attach another runtime to this
/// backend's kernel work queue.
pub type AttachToken = std::os::fd::RawFd;

pub fn attach_token(runtime: &Runtime) -> AttachToken {
    runtime.ring_fd()
}

pub fn attached_runtime(
    token: AttachToken,
    config: Option<RuntimeConfig>,
) -> std::io::Result<Runtime> {
    match config {
        Some(config) => Runtime::attached_fd_with_config(token, config),
        None => Runtime::attached_fd(token),
    }
}

/// Adapter binding the platform-neutral runner algorithms to io_uring.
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

/// An io_uring result (`>= 0` a byte count, `< 0` a negated errno) as a `Result`.
fn result_to_count(result: i32) -> std::io::Result<usize> {
    if result < 0 {
        Err(std::io::Error::from_raw_os_error(-result))
    } else {
        Ok(result as usize)
    }
}

/// `open(2)` flags for an [`OpenOptions`] (rustix-uring's `OpenAt` takes `OFlags`).
fn open_flags(options: &OpenOptions) -> OFlags {
    let mut flags = if options.is_read() && options.is_write() {
        OFlags::RDWR
    } else if options.is_write() {
        OFlags::WRONLY
    } else {
        OFlags::RDONLY
    };
    flags.set(OFlags::CREATE, options.should_create());
    flags.set(OFlags::TRUNC, options.should_truncate());
    flags.set(OFlags::APPEND, options.is_append());
    flags
}

/// `AF_INET` on Linux.
const AF_INET: u16 = 2;

/// A `sockaddr_in` (IPv4) — the bytes io_uring `Connect` points at. `port`/`addr` are
/// network byte order.
#[repr(C)]
struct SockaddrIn {
    family: u16,
    port: u16,
    addr: u32,
    zero: [u8; 8],
}

fn encode_v4(addr: &SocketAddrV4) -> SockaddrIn {
    SockaddrIn {
        family: AF_INET,
        port: addr.port().to_be(),
        addr: u32::from(*addr.ip()).to_be(),
        zero: [0; 8],
    }
}

/// `AF_INET6` on Linux.
const AF_INET6: u16 = 10;

/// A `sockaddr_in6` (IPv6) — `port`/`flowinfo`/`addr` are network byte order;
/// `scope_id` is host order.
#[repr(C)]
struct SockaddrIn6 {
    family: u16,
    port: u16,
    flowinfo: u32,
    addr: [u8; 16],
    scope_id: u32,
}

fn encode_v6(addr: &SocketAddrV6) -> SockaddrIn6 {
    SockaddrIn6 {
        family: AF_INET6,
        port: addr.port().to_be(),
        flowinfo: addr.flowinfo().to_be(),
        addr: addr.ip().octets(),
        scope_id: addr.scope_id(),
    }
}

/// `AF_UNIX` on Linux.
const AF_UNIX: u16 = 1;

/// A `sockaddr_un` (Unix domain) — the bytes io_uring `Connect` points at.
#[repr(C)]
struct SockaddrUn {
    family: u16,
    path: [u8; 108],
}

/// Encodes a filesystem path into a `sockaddr_un` plus its `addrlen` (`offsetof(path)
/// + len + NUL`). Errors if the path doesn't fit `sun_path`.
fn encode_unix(path: &Path) -> std::io::Result<(SockaddrUn, u32)> {
    let bytes = path.as_os_str().as_bytes();
    if bytes.len() >= 108 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "unix socket path too long",
        ));
    }
    let mut sun = SockaddrUn {
        family: AF_UNIX,
        path: [0; 108],
    };
    sun.path[..bytes.len()].copy_from_slice(bytes);
    let len = (core::mem::size_of::<u16>() + bytes.len() + 1) as u32;
    Ok((sun, len))
}

/// Encodes a Linux **abstract** socket `name` into a `sockaddr_un` plus its `addrlen`. An
/// abstract address is a leading NUL byte then `name` (no trailing NUL); its `addrlen` is
/// `offsetof(path) + 1 + name.len()` **exactly** — an embedded NUL in `name` is significant,
/// so the length is not derived from a C string. Errors if `name` doesn't fit `sun_path`.
fn encode_unix_abstract(name: &[u8]) -> std::io::Result<(SockaddrUn, u32)> {
    // The leading NUL takes path[0] (the abstract-namespace marker); `name` follows at path[1..].
    if name.len() + 1 > 108 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "abstract socket name too long",
        ));
    }
    let mut sun = SockaddrUn {
        family: AF_UNIX,
        path: [0; 108],
    };
    sun.path[1..1 + name.len()].copy_from_slice(name);
    let len = (core::mem::size_of::<u16>() + 1 + name.len()) as u32;
    Ok((sun, len))
}

/// A coroutine stack backed by an anonymous `mmap` with a no-access guard page at its
/// low end — corosensei's `DefaultStack` reimplemented over `rustix` instead of libc, so
/// the runtime path stays libc-free (the `default-stack` feature is off in the workspace).
/// The region is `mmap`ed `PROT_NONE`, then everything above the guard page is made
/// read/write; a stack overflow runs into the guard page and faults (SIGSEGV) instead of
/// silently scribbling past the allocation.
struct MmapStack {
    /// Highest address (stacks grow down) — corosensei's [`Stack::base`].
    base: StackPointer,
    /// Total mapped length, including the guard page; what `munmap` frees.
    mmap_len: usize,
    /// The size originally requested (the [`StackPool`] key) — kept so a stack returns to
    /// the same bucket it was drawn from. (Banking by `base - limit`, the *rounded* mapped
    /// length, would key inserts and lookups differently and the pool would never reuse.)
    requested: usize,
    /// When this stack was last returned to the pool — the decay sweep ages it from
    /// here.
    returned_at: std::time::Instant,
    /// Whether its pages have already been `madvise`d away while idle, so a repeated
    /// sweep skips it. Cleared when it is returned again.
    decayed: bool,
}

impl MmapStack {
    /// Maps a stack with at least `size` usable bytes plus a guard page, rounded up to the
    /// page size. `requested` is the caller's original size — the pool key.
    fn new(size: usize, requested: usize) -> std::io::Result<Self> {
        let size = size.max(MIN_STACK_SIZE);
        let page = page_size();
        // Guard page + the usable region, rounded up to a page boundary.
        let mmap_len = size
            .checked_add(page + page - 1)
            .expect("stack size overflow")
            & !(page - 1);
        // SAFETY: anonymous mapping, null hint — the kernel chooses the address.
        let addr = unsafe {
            mm::mmap_anonymous(
                core::ptr::null_mut(),
                mmap_len,
                mm::ProtFlags::empty(), // PROT_NONE: the guard page stays unreadable
                mm::MapFlags::PRIVATE,
            )
        }?;
        let base = StackPointer::new(addr as usize + mmap_len).expect("non-null stack base");
        let stack = Self {
            base,
            mmap_len,
            requested,
            returned_at: std::time::Instant::now(),
            decayed: false,
        };
        // Make everything except the first (guard) page read/write. On failure `stack`
        // drops and unmaps the whole region.
        // SAFETY: `addr + page` .. `addr + mmap_len` lies inside the mapping just created.
        unsafe {
            mm::mprotect(
                (addr as *mut u8).add(page).cast(),
                mmap_len - page,
                mm::MprotectFlags::READ | mm::MprotectFlags::WRITE,
            )?;
        }
        Ok(stack)
    }

    /// The writable region — everything above the guard page — as `(addr, len)`. What
    /// [`StackPool::decay`] `madvise`s; the `PROT_NONE` guard page is excluded (it holds
    /// no resident pages).
    fn writable(&self) -> (*mut c_void, usize) {
        let page = page_size();
        let start = self.base.get() - self.mmap_len; // the mapping's low address
        ((start + page) as *mut c_void, self.mmap_len - page)
    }
}

impl Drop for MmapStack {
    fn drop(&mut self) {
        let addr = self.base.get() - self.mmap_len;
        // SAFETY: the exact `(addr, len)` returned by `mmap_anonymous`; no live references
        // into it remain (the coroutine on it has finished or been unwound).
        unsafe {
            let _ = mm::munmap(addr as *mut c_void, self.mmap_len);
        }
    }
}

// SAFETY: `base`/`limit` bound the writable region (guard page excluded from use but
// included in `limit`, per the trait contract), both page-aligned hence `STACK_ALIGNMENT`-
// aligned.
unsafe impl Stack for MmapStack {
    fn base(&self) -> StackPointer {
        self.base
    }

    fn limit(&self) -> StackPointer {
        StackPointer::new(self.base.get() - self.mmap_len).expect("non-null stack limit")
    }
}

/// This machine's default [`RuntimeConfig`]: total RAM (`sysinfo`) and the cgroup-aware core
/// count ([`available_parallelism`](std::thread::available_parallelism)) fed to
/// [`RuntimeConfig::for_machine`] (budget + calibrated decay schedule). `sysinfo` is infallible
/// on Linux; an unknown core count falls back to `1`, so the pool is always bounded. Used by the
/// no-arg constructors; [`with_config`](Runtime::with_config) takes an explicit config instead.
pub fn machine_config() -> RuntimeConfig {
    let info = rustix::system::sysinfo();
    // `totalram` is counted in `mem_unit`-byte units (1 on every current kernel).
    let total_ram = (info.totalram as u64).saturating_mul(info.mem_unit.max(1) as u64);
    let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
    RuntimeConfig::for_machine(total_ram, cpus)
}

/// A free list of [`MmapStack`]s keyed by requested size, so a finished frame's stack is
/// reused by the next same-sized frame instead of a fresh `mmap`. Owned by [`RuntimeInner`]
/// (an `Rc<StackPool>`), not a process- or thread-global: it is created with the [`Runtime`]
/// and freed with it. Each [`PooledStack`] holds its own `Rc` clone, so a stack can return
/// here as its frame drops regardless of field-drop order.
///
/// The idle pool is **bounded** by `budget` bytes ([`default_system::stack_pool_budget`]): a
/// returning stack that would push `pooled` past the cap is `munmap`ped instead of kept,
/// so a burst of concurrent frames that later subsides cannot leave its stacks parked
/// until the runtime drops (the glibc `stack_cache_size` bound). A live frame still always
/// gets a stack — over the cap [`acquire`](Self::acquire) maps a fresh one — so the bound
/// trades idle RSS for `mmap` churn under a burst, never correctness.
struct StackPool {
    free: RefCell<IntegerMap<usize, Vec<MmapStack>>>,
    /// Cap on `pooled` — total mapped bytes of idle stacks kept for reuse.
    budget: usize,
    /// Mapped bytes (`mmap_len`, guard page included) of every stack currently in `free`.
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

    /// Takes a pooled stack of `size` bytes, or maps a fresh one. A reused stack leaves
    /// the idle set, so its bytes come off `pooled`.
    fn acquire(self: &Rc<Self>, size: usize) -> PooledStack {
        let stack = self.free.borrow_mut().get_mut(&size).and_then(Vec::pop);
        if let Some(stack) = stack.as_ref() {
            self.pooled.set(self.pooled.get() - stack.mmap_len);
        }
        let stack = stack.unwrap_or_else(|| MmapStack::new(size, size).expect("coroutine stack"));
        PooledStack {
            stack: Some(stack),
            pool: self.clone(),
        }
    }

    /// The decay sweep interval this pool was configured with ([`RuntimeConfig`]) — the loop
    /// reads it to bound its self-wake wait while [`pending_decay`](Self::pending_decay).
    fn decay_sweep_interval(&self) -> std::time::Duration {
        self.sweep_interval
    }

    /// Loop-hook entry: at most once per `sweep_interval`,
    /// `madvise(MADV_DONTNEED)` the pages of stacks idle ≥ `idle_threshold` (both from
    /// [`RuntimeConfig`]), dropping their RSS while keeping the mapping (reuse re-faults, ~20%
    /// cheaper than a cold `mmap`). The runtime loops call this right before they block, so a
    /// runtime that bursts then idles releases its pool with no sweeper thread. Cheap on the
    /// common turn: one `Instant` compare when the interval has not elapsed.
    fn maybe_decay(&self) {
        let now = std::time::Instant::now();
        if now.duration_since(self.last_sweep.get()) < self.sweep_interval {
            return;
        }
        self.last_sweep.set(now);
        self.decay(now, self.idle_threshold, mm::Advice::LinuxDontNeed);
    }

    /// Whether any pooled stack still holds resident pages a future sweep would drop
    /// — an idle stack not yet `decayed`. The loop bounds its wait
    /// to a sweep interval while this is `true` (so a burst-then-idle runtime keeps waking
    /// to reclaim), and waits unbounded once it is `false` (a swept-clean or empty pool
    /// costs no idle wakeups).
    fn pending_decay(&self) -> bool {
        self.free
            .borrow()
            .values()
            .flatten()
            .any(|stack| !stack.decayed)
    }

    /// Drops the physical pages of idle stacks that
    /// have sat unused at least `threshold`, via `madvise(advice)` on their writable region
    /// — the mapping (and its budget accounting) stays, so reuse is a re-fault rather than a
    /// re-`mmap`, but the RSS is returned. The jemalloc/mimalloc decay idea *without* a
    /// sweeper thread: a runtime-loop idle hook calls this. `Advice::LinuxDontNeed` drops RSS
    /// now (reuse re-faults zero-filled); `Advice::LinuxFree` is lazier (RSS only drops under
    /// pressure). Returns bytes advised this pass; already-decayed stacks are skipped, so
    /// repeated calls are cheap.
    fn decay(
        &self,
        now: std::time::Instant,
        threshold: std::time::Duration,
        advice: mm::Advice,
    ) -> usize {
        let mut advised = 0;
        for stacks in self.free.borrow_mut().values_mut() {
            for stack in stacks.iter_mut() {
                if stack.decayed || now.duration_since(stack.returned_at) < threshold {
                    continue;
                }
                let (addr, len) = stack.writable();
                // SAFETY: `addr..addr+len` is the read/write region of a live mapping that
                // no coroutine runs on (it sits idle in `free`); `madvise` only drops/forgets
                // its physical pages, which re-fault on the next reuse.
                unsafe {
                    let _ = mm::madvise(addr, len, advice);
                }
                stack.decayed = true;
                advised += len;
            }
        }
        advised
    }
}

/// A pooled coroutine stack: an [`MmapStack`] that returns to its [`StackPool`] on drop
/// rather than unmapping, so steady-state frame churn does no `mmap`/`munmap`.
struct PooledStack {
    stack: Option<MmapStack>,
    pool: Rc<StackPool>,
}

unsafe impl Stack for PooledStack {
    fn base(&self) -> StackPointer {
        self.stack.as_ref().unwrap().base()
    }

    fn limit(&self) -> StackPointer {
        self.stack.as_ref().unwrap().limit()
    }
}

impl Drop for PooledStack {
    fn drop(&mut self) {
        if let Some(stack) = self.stack.take() {
            // Keep it for reuse only while the idle pool stays under budget; past the cap
            // let it drop here (its `Drop` `munmap`s — returning both address space and RSS,
            // stronger than an `madvise(MADV_DONTNEED)` decay).
            let footprint = stack.mmap_len;
            if self.pool.pooled.get() + footprint <= self.pool.budget {
                self.pool.pooled.set(self.pool.pooled.get() + footprint);
                // Freshly returned + resident again: age the decay sweep from now, and
                // re-arm a reused-then-returned stack so it is advised again, not skipped.
                let mut stack = stack;
                stack.returned_at = std::time::Instant::now();
                stack.decayed = false;
                self.pool
                    .free
                    .borrow_mut()
                    .entry(stack.requested)
                    .or_default()
                    .push(stack);
            }
            // else: `stack` drops → `munmap`.
        }
    }
}

pub mod sync {
    use core::{
        cell::UnsafeCell,
        ops::{Deref, DerefMut},
        sync::atomic::{AtomicU32, Ordering},
    };

    use rustix::thread::futex;

    struct SpinWait {
        counter: u32,
    }

    impl Default for SpinWait {
        fn default() -> Self {
            Self::new()
        }
    }

    impl SpinWait {
        const fn new() -> Self {
            Self { counter: 0 }
        }

        fn reset(&mut self) {
            self.counter = 0;
        }

        fn spin(&mut self) -> bool {
            if self.counter >= 10 {
                return false;
            }
            self.counter += 1;
            if self.counter <= 3 {
                let iterations = 1 << self.counter;
                for _ in 0..iterations {
                    core::hint::spin_loop();
                }
            } else {
                rustix::thread::sched_yield();
            }
            true
        }
    }

    pub struct Mutex<T> {
        state: AtomicU32, // 0 = unlocked, 1 = locked, 2 = locked with waiters
        value: UnsafeCell<T>,
    }

    unsafe impl<T: Send> Send for Mutex<T> {}
    unsafe impl<T: Send> Sync for Mutex<T> {}

    impl<T> Mutex<T> {
        pub const fn new(value: T) -> Self {
            Self {
                state: AtomicU32::new(0),
                value: UnsafeCell::new(value),
            }
        }

        pub fn lock(&self) -> MutexGuard<'_, T> {
            if self
                .state
                .compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
            {
                return MutexGuard { mutex: self };
            }
            self.lock_slow();
            MutexGuard { mutex: self }
        }

        pub fn try_lock(&self) -> Option<MutexGuard<'_, T>> {
            if self
                .state
                .compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
            {
                Some(MutexGuard { mutex: self })
            } else {
                None
            }
        }

        fn lock_slow(&self) {
            let mut spinwait = SpinWait::new();
            loop {
                if self.state.swap(2, Ordering::Acquire) == 0 {
                    return;
                }
                while self.state.load(Ordering::Relaxed) != 0 {
                    if !spinwait.spin() {
                        break;
                    }
                }
                if self.state.swap(2, Ordering::Acquire) == 0 {
                    return;
                }
                if let Err(err) = futex::wait(&self.state, futex::Flags::PRIVATE, 2, None)
                    && err != rustix::io::Errno::AGAIN
                    && err != rustix::io::Errno::INTR
                {
                    std::process::abort();
                }
                spinwait.reset();
            }
        }

        fn unlock(&self) {
            if self
                .state
                .compare_exchange(1, 0, Ordering::Release, Ordering::Relaxed)
                .is_err()
            {
                self.state.store(0, Ordering::Release);
                if futex::wake(&self.state, futex::Flags::PRIVATE, 1).is_err() {
                    std::process::abort();
                }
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
        sequence: AtomicU32,
    }

    impl Default for Condvar {
        fn default() -> Self {
            Self::new()
        }
    }

    impl Condvar {
        pub const fn new() -> Self {
            Self {
                sequence: AtomicU32::new(0),
            }
        }

        pub fn wait<'a, T>(&self, guard: MutexGuard<'a, T>) -> MutexGuard<'a, T> {
            let mutex = guard.mutex;
            let seq = self.sequence.load(Ordering::SeqCst);

            drop(guard);

            if let Err(err) = futex::wait(&self.sequence, futex::Flags::PRIVATE, seq, None)
                && err != rustix::io::Errno::AGAIN
                && err != rustix::io::Errno::INTR
            {
                std::process::abort();
            }

            mutex.lock()
        }

        pub fn notify_one(&self) {
            self.sequence.fetch_add(1, Ordering::SeqCst);
            if futex::wake(&self.sequence, futex::Flags::PRIVATE, 1).is_err() {
                std::process::abort();
            }
        }

        pub fn notify_all(&self) {
            self.sequence.fetch_add(1, Ordering::SeqCst);
            if futex::wake(&self.sequence, futex::Flags::PRIVATE, i32::MAX as u32).is_err() {
                std::process::abort();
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

        /// Runs blocking work while bounding only the caller's wait. The operating-system call
        /// itself may be uninterruptible; after timeout its eventual value is dropped by the
        /// worker through the shared result slot.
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
                    // Completion and timeout can race. Prefer a value already published under the
                    // slot lock; otherwise the worker owns the late value and drops it safely.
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
