//! Platform-neutral implementation shared by `default-runner-{platform}`.
//!
//! This crate contains orchestration only: scoped worker context, cross-thread
//! mailbox and the generic thread-per-core cluster. Concrete runtimes, handles,
//! wake primitives and synchronization live in the platform crates, which
//! implement [`Backend`] and re-export the configured common types.

use std::sync::atomic::AtomicU32;

pub use cluster::{Cluster, ClusterHandle, Worker};
use default_contract::{RuntimeConfig, System, Task};
pub use mailbox::{Receiver, Sender};

/// Platform-neutral state machine for retaining a frame's completion.
///
/// This is public only so the Linux and Windows backend crates can share the
/// exact same transitions. It is not part of the supported application API.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameCompletionInterest {
    /// No joiner exists; completion and its result are discarded.
    Detached,
    /// A live [`default_contract::FrameRegistration`] may still join after completion.
    Joinable,
    /// A parent is already parked waiting for completion.
    Awaited,
}

impl FrameCompletionInterest {
    /// Stops retaining this frame's completion, regardless of its current state.
    pub fn detach(&mut self) {
        *self = Self::Detached;
    }

    /// Transitions the one legal join edge, `Joinable -> Awaited`.
    ///
    /// Returns `false` for detached frames and frames that already have a waiter.
    #[must_use]
    pub fn begin_join(&mut self) -> bool {
        if *self != Self::Joinable {
            return false;
        }
        *self = Self::Awaited;
        true
    }

    /// Whether a returned frame must leave a completion marker for a future join.
    #[must_use]
    pub const fn retain_after_return(self) -> bool {
        matches!(self, Self::Joinable)
    }
}

/// Type-erased entry frame accepted by a platform [`Backend`].
pub type BackendEntry<B> = Box<
    dyn FnOnce(&dyn System<<B as Backend>::File, <B as Backend>::Socket, <B as Backend>::Stream>)
        + 'static,
>;

/// Adapter implemented by each concrete runner crate.
pub trait Backend: Send + Sync + Sized + 'static {
    type File: 'static;
    type Socket: 'static;
    type Stream: 'static;
    type Runtime: 'static;
    type AttachToken: Copy + Send + 'static;

    fn runtime(config: Option<RuntimeConfig>) -> std::io::Result<Self::Runtime>;
    fn attach_token(runtime: &Self::Runtime) -> Self::AttachToken;
    fn attached_runtime(
        token: Self::AttachToken,
        config: Option<RuntimeConfig>,
    ) -> std::io::Result<Self::Runtime>;
    fn pin_thread_to_core(core: usize) -> std::io::Result<()>;
    fn wake(word: &AtomicU32);
    fn block_on(runtime: &Self::Runtime, stack_size: usize, entry: BackendEntry<Self>);
    fn blocking<T, F>(task: &dyn Task<Self::File, Self::Socket, Self::Stream>, f: F) -> T
    where
        T: Send + 'static,
        F: FnOnce() -> T + Send + 'static;
}

thread_local! {
    /// A worker-local context installed for the dynamic extent of
    /// [`with_context_raw`]. The pointer is never exposed with a fabricated
    /// lifetime; callers can only inspect it through [`with_context`]'s scoped
    /// callback.
    static CURRENT_CONTEXT: std::cell::Cell<(*const (), std::any::TypeId)> =
        const { std::cell::Cell::new((std::ptr::null(), std::any::TypeId::of::<()>())) };
}

/// Runs `f` with the current worker context.
///
/// The higher-ranked callback prevents the borrowed context from escaping the
/// installed scope. Panics if no context is installed or `C` is wrong.
pub fn with_context<C: 'static, R>(f: impl for<'a> FnOnce(&'a C) -> R) -> R {
    CURRENT_CONTEXT.with(|cell| {
        let (ptr, type_id) = cell.get();
        assert!(!ptr.is_null(), "no context set on this thread");
        assert_eq!(
            type_id,
            std::any::TypeId::of::<C>(),
            "context type mismatch (expected: {})",
            std::any::type_name::<C>()
        );
        // SAFETY: `with_context_raw` keeps `C` alive for the whole callback and
        // the HRTB above prevents this borrow from escaping as the return value.
        f(unsafe { &*(ptr as *const C) })
    })
}

struct ContextGuard {
    previous: (*const (), std::any::TypeId),
}

impl Drop for ContextGuard {
    fn drop(&mut self) {
        CURRENT_CONTEXT.with(|cell| cell.set(self.previous));
    }
}

/// Installs `context` for the dynamic extent of `f`.
///
/// Restoration is RAII-based, so nested scopes and panics both restore the
/// previous context. Consumers should retrieve it through [`with_context`].
pub fn with_context_raw<C: 'static, R>(context: &C, f: impl FnOnce() -> R) -> R {
    let previous = CURRENT_CONTEXT.with(|cell| {
        cell.replace((
            context as *const C as *const (),
            std::any::TypeId::of::<C>(),
        ))
    });
    let _guard = ContextGuard { previous };
    f()
}

#[cfg(test)]
mod runner_test;

/// The cross-thread mailbox — shared across backends. Only the wakeup differs: the
/// runtime parks on the `word` via [`Task::park_until_changed`], and a send bumps
/// the word and calls [`Backend::wake`].
mod mailbox {
    use std::{
        collections::VecDeque,
        sync::{
            Arc,
            atomic::{AtomicU32, AtomicUsize, Ordering},
        },
    };

    use default_contract::Task;

    use crate::Backend;

    /// Shared mailbox state: a message queue plus a futex `word` the runtime parks on.
    struct Shared<M> {
        queue: std::sync::Mutex<VecDeque<M>>,
        /// Bumped on every send (under the queue lock); `Receiver::recv` snapshots it
        /// and parks on it via [`System::park_until_changed`].
        word: AtomicU32,
        /// Number of receivers currently parked (or about to park) on `word`.
        waiters: AtomicU32,
        /// Live [`Sender`] count; when it hits zero the channel is closed and
        /// [`recv_open`](Receiver::recv_open) returns `None` once drained.
        senders: AtomicUsize,
        wake: fn(&AtomicU32),
    }

    /// The send half of a [`crate::channel`] — `Send` + `Clone`, held by other threads. Sends
    /// never block (the mailbox is unbounded) and wake the runtime.
    pub struct Sender<M> {
        shared: Arc<Shared<M>>,
    }

    impl<M> Clone for Sender<M> {
        fn clone(&self) -> Self {
            self.shared.senders.fetch_add(1, Ordering::Relaxed);
            Self {
                shared: self.shared.clone(),
            }
        }
    }

    impl<M> Drop for Sender<M> {
        fn drop(&mut self) {
            // Last sender gone: bump + wake so a parked `recv_open` observes the close.
            if self.shared.senders.fetch_sub(1, Ordering::AcqRel) == 1 {
                self.shared.word.fetch_add(1, Ordering::Release);
                if self.shared.waiters.load(Ordering::Acquire) > 0 {
                    (self.shared.wake)(&self.shared.word);
                }
            }
        }
    }

    impl<M> Sender<M> {
        /// Enqueues `message` and wakes the runtime. Never blocks.
        pub fn send(&self, message: M) {
            {
                let mut queue = self.shared.queue.lock().expect("mailbox mutex poisoned");
                queue.push_back(message);
                // Bump under the lock so a receiver that saw the queue empty also saw
                // this older word value, and its park's value-compare then fails.
                self.shared.word.fetch_add(1, Ordering::Release);
            }
            if self.shared.waiters.load(Ordering::Acquire) > 0 {
                (self.shared.wake)(&self.shared.word);
            }
        }
    }

    /// The receive half of a [`crate::channel`] — lives on the runtime thread; frames receive
    /// from it.
    pub struct Receiver<M> {
        shared: Arc<Shared<M>>,
    }

    impl<M> Receiver<M> {
        /// Pops a queued message without parking, or `None` if the mailbox is empty.
        pub fn try_recv(&self) -> Option<M> {
            self.shared
                .queue
                .lock()
                .expect("mailbox mutex poisoned")
                .pop_front()
        }

        /// The shared park loop behind every `recv*`: pop a message, else consult `bail`
        /// under the queue lock — `true` returns `None` without parking (a closed/cancelled
        /// exit), `false` parks on the futex `word` and retries. Centralizing it keeps the
        /// `waiters`/`word` ordering (the value-compare a [`Sender::send`] races) in one place.
        fn recv_until<File, Socket, Stream>(
            &self,
            system: &dyn Task<File, Socket, Stream>,
            bail: impl Fn() -> bool,
        ) -> Option<M> {
            loop {
                let expected = {
                    let mut queue = self.shared.queue.lock().expect("mailbox mutex poisoned");
                    if let Some(message) = queue.pop_front() {
                        return Some(message);
                    }
                    if bail() {
                        return None;
                    }
                    self.shared.waiters.fetch_add(1, Ordering::SeqCst);
                    self.shared.word.load(Ordering::Acquire)
                };
                system.park_until_changed(&self.shared.word, expected);
                self.shared.waiters.fetch_sub(1, Ordering::SeqCst);
            }
        }

        /// Parks the calling frame until a message arrives, then returns it.
        pub fn recv<File, Socket, Stream>(&self, system: &dyn Task<File, Socket, Stream>) -> M {
            // Never bails, so the `None` arm is unreachable.
            self.recv_until(system, || false)
                .expect("recv parks until a message arrives")
        }

        /// Like [`recv`](Self::recv), but returns `None` if the calling frame is
        /// [cancelled](default_contract::Task::cancel_frame) while waiting — so a loop draining
        /// this mailbox stops promptly on shutdown. (`cancel_frame` interrupts the park;
        /// the next turn of the loop sees the cancel flag and bails instead of re-parking.)
        pub fn recv_cancellable<File, Socket, Stream>(
            &self,
            system: &dyn Task<File, Socket, Stream>,
        ) -> Option<M> {
            self.recv_until(system, || system.frame_cancelled())
        }

        /// Parks until a message arrives, or returns `None` once the mailbox is drained
        /// *and* every [`Sender`] has been dropped (the channel is closed) — the
        /// `futures::mpsc` "stream ended" signal a forwarding loop drains on.
        pub fn recv_open<File, Socket, Stream>(
            &self,
            system: &dyn Task<File, Socket, Stream>,
        ) -> Option<M> {
            self.recv_until(system, || self.shared.senders.load(Ordering::Acquire) == 0)
        }
    }

    /// Creates a cross-thread mailbox: a `Send` [`Sender`] for other threads and a
    /// [`Receiver`] for the runtime's frames. A send wakes the runtime's loop.
    pub fn channel<B: Backend, M>() -> (Sender<M>, Receiver<M>) {
        let shared = Arc::new(Shared {
            queue: std::sync::Mutex::new(VecDeque::new()),
            word: AtomicU32::new(0),
            waiters: AtomicU32::new(0),
            senders: AtomicUsize::new(1),
            wake: B::wake,
        });
        (
            Sender {
                shared: shared.clone(),
            },
            Receiver { shared },
        )
    }
}

/// Creates a mailbox whose cross-thread wake operation is supplied by `B`.
pub fn channel<B: Backend, M>() -> (Sender<M>, Receiver<M>) {
    mailbox::channel::<B, M>()
}

/// Runs `f` on the current backend runtime's blocking pool while the calling
/// frame is parked.
pub fn blocking<B: Backend, T, F>(task: &dyn Task<B::File, B::Socket, B::Stream>, f: F) -> T
where
    T: Send + 'static,
    F: FnOnce() -> T + Send + 'static,
{
    B::blocking(task, f)
}

/// The thread-per-core orchestrator. A [`Cluster`] runs one backend runtime per worker
/// thread — a UI app is the one-worker case (the UI runner); a service adds workers
/// for its online clients, a debug server, and so on. Workers are **shared-nothing on
/// the hot path** and talk only through [`channel`] mailboxes (set up before
/// [`run`](Cluster::run) and captured by the entry closures), so no mutable state
/// crosses threads.
///
/// The first worker's runtime is the *primary*; later workers receive its backend
/// attachment token. Linux uses it to share an io_uring kernel work queue;
/// Windows creates an independent IOCP for every worker.
/// With [`pin_to_cores`](Cluster::pin_to_cores), worker *i* is pinned to CPU *i* for
/// cache locality and predictable tail latency.
mod cluster {
    use std::{
        marker::PhantomData,
        thread::{self, JoinHandle},
    };

    use default_contract::{RuntimeConfig, System};

    use crate::Backend;

    /// Default coroutine stack for a worker's root frame (256 KiB) — overridable per
    /// worker with [`Cluster::worker_with_stack`].
    pub const DEFAULT_WORKER_STACK: usize = 256 * 1024;

    /// Builds a standalone worker runtime with the cluster's explicit `config` when set,
    /// else the backend's machine default.
    fn build_runtime<B: Backend>(config: Option<RuntimeConfig>) -> std::io::Result<B::Runtime> {
        B::runtime(config)
    }

    /// A worker's identity, handed to its entry closure: which role it is and which
    /// core it was pinned to (when [`Cluster::pin_to_cores`] is on).
    pub struct Worker {
        /// The role name given at [`Cluster::worker`].
        pub name: String,
        /// The worker's index in the cluster (`0` is the primary).
        pub index: usize,
        /// The CPU this worker was pinned to, or `None` when pinning is off.
        pub core: Option<usize>,
    }

    /// The boxed entry of one worker — the root frame of its runtime thread.
    type Entry<B> = Box<
        dyn FnOnce(
                &dyn System<<B as Backend>::File, <B as Backend>::Socket, <B as Backend>::Stream>,
                &Worker,
            ) + Send
            + 'static,
    >;

    struct Registration<B: Backend> {
        name: String,
        stack_size: usize,
        entry: Entry<B>,
    }

    /// Builds and runs a thread-per-core set of runners. Register roles with
    /// [`worker`](Self::worker), optionally [`pin_to_cores`](Self::pin_to_cores), then
    /// [`run`](Self::run); [`join`](ClusterHandle::join) waits for them.
    #[must_use = "a cluster builder must be run"]
    pub struct Cluster<B: Backend> {
        workers: Vec<Registration<B>>,
        pin_to_cores: bool,
        /// Explicit runtime config (stack-pool budget + decay schedule) for every worker;
        /// `None` = each worker uses the backend runtime's machine default.
        config: Option<RuntimeConfig>,
        backend: PhantomData<fn() -> B>,
    }

    impl<B: Backend> Default for Cluster<B> {
        fn default() -> Self {
            Self {
                workers: Vec::new(),
                pin_to_cores: false,
                config: None,
                backend: PhantomData,
            }
        }
    }

    impl<B: Backend> Cluster<B> {
        /// An empty cluster.
        pub fn new() -> Self {
            Self::default()
        }

        /// Pins worker *i* to CPU *i* (off by default). Cache locality + predictable
        /// tail latency, at the cost of the OS scheduler's freedom to migrate.
        pub fn pin_to_cores(mut self, pin: bool) -> Self {
            self.pin_to_cores = pin;
            self
        }

        /// Sets the [`RuntimeConfig`] (stack-pool budget + decay schedule) every worker's
        /// runtime is built with — the explicit, no-global path to tune memory behaviour for the
        /// whole cluster. Unset, each worker uses the backend's machine default.
        pub fn runtime_config(mut self, config: RuntimeConfig) -> Self {
            self.config = Some(config);
            self
        }

        /// Registers a worker role: `entry` is run as the root frame of a fresh thread's
        /// backend runtime, receiving its [`System`] and [`Worker`] identity. Capture the
        /// [`channel`](crate::channel) ends this worker talks over in `entry`.
        pub fn worker<F>(self, name: impl Into<String>, entry: F) -> Self
        where
            F: FnOnce(&dyn System<B::File, B::Socket, B::Stream>, &Worker) + Send + 'static,
        {
            self.worker_with_stack(name, DEFAULT_WORKER_STACK, entry)
        }

        /// Like [`worker`](Self::worker) but with a worker-specific thread-local context.
        /// `factory` constructs the context on the worker thread, and `entry` runs with it.
        pub fn worker_with_context<C, F, E>(
            self,
            name: impl Into<String>,
            stack_size: usize,
            factory: F,
            entry: E,
        ) -> Self
        where
            C: 'static,
            F: Fn(&dyn System<B::File, B::Socket, B::Stream>, &Worker) -> C + Send + Sync + 'static,
            E: FnOnce(&dyn System<B::File, B::Socket, B::Stream>, &C, &Worker) + Send + 'static,
        {
            let name_str = name.into();
            self.worker_with_stack(name_str, stack_size, move |system, worker| {
                let context = factory(system, worker);
                let context_ref = &context;
                crate::with_context_raw(context_ref, move || {
                    entry(system, context_ref, worker);
                });
            })
        }

        /// Like [`worker`](Self::worker) with an explicit root-frame stack size.
        pub fn worker_with_stack<F>(
            mut self,
            name: impl Into<String>,
            stack_size: usize,
            entry: F,
        ) -> Self
        where
            F: FnOnce(&dyn System<B::File, B::Socket, B::Stream>, &Worker) + Send + 'static,
        {
            self.workers.push(Registration {
                name: name.into(),
                stack_size,
                entry: Box::new(entry),
            });
            self
        }

        /// Spawns the worker threads and returns a handle to join them. The primary
        /// (worker `0`) starts first and publishes its attach token; the rest attach to
        /// it. Errors only if the primary's runtime can't be created.
        pub fn run(self) -> std::io::Result<ClusterHandle> {
            let pin = self.pin_to_cores;
            let config = self.config;
            let mut workers = self.workers.into_iter().enumerate();
            let Some((_, primary)) = workers.next() else {
                return Ok(ClusterHandle {
                    threads: Vec::new(),
                });
            };

            // The primary thread creates its runtime, sends back its attach token, then
            // runs its entry. A `None` means the runtime failed to construct.
            let (token_tx, token_rx) = std::sync::mpsc::channel::<Option<B::AttachToken>>();
            let mut threads = Vec::new();
            threads.push(spawn_worker::<B>(0, pin, config, primary, Some(token_tx)));

            let token = match token_rx.recv() {
                Ok(Some(token)) => token,
                _ => {
                    // Primary failed to build its runtime; surface the error after
                    // letting its (already-finished) thread join.
                    for thread in threads {
                        let _ = thread.join();
                    }
                    return Err(std::io::Error::other("cluster primary runtime failed"));
                }
            };

            for (index, reg) in workers {
                threads.push(spawn_attached_worker::<B>(index, pin, config, reg, token));
            }
            Ok(ClusterHandle { threads })
        }
    }

    /// Spawns the primary worker: builds its own runtime, publishes the attach token,
    /// then drives its entry to completion.
    fn spawn_worker<B: Backend>(
        index: usize,
        pin: bool,
        config: Option<RuntimeConfig>,
        reg: Registration<B>,
        token_tx: Option<std::sync::mpsc::Sender<Option<B::AttachToken>>>,
    ) -> JoinHandle<()> {
        thread::Builder::new()
            .name(reg.name.clone())
            .spawn(move || {
                let core = pin_if_requested::<B>(pin, index);
                let runtime = match build_runtime::<B>(config) {
                    Ok(runtime) => runtime,
                    Err(_) => {
                        if let Some(tx) = token_tx {
                            let _ = tx.send(None);
                        }
                        return;
                    }
                };
                if let Some(tx) = token_tx {
                    let _ = tx.send(Some(B::attach_token(&runtime)));
                }
                run_entry::<B>(&runtime, index, reg, core);
            })
            .expect("spawn cluster worker thread")
    }

    /// Spawns a non-primary worker attached to the primary's `token`.
    fn spawn_attached_worker<B: Backend>(
        index: usize,
        pin: bool,
        config: Option<RuntimeConfig>,
        reg: Registration<B>,
        token: B::AttachToken,
    ) -> JoinHandle<()> {
        thread::Builder::new()
            .name(reg.name.clone())
            .spawn(move || {
                let core = pin_if_requested::<B>(pin, index);
                // If the attach fails, fall back to an independent runtime so the worker
                // still runs (it just doesn't share the WQ).
                let runtime = B::attached_runtime(token, config)
                    .or_else(|_| build_runtime::<B>(config))
                    .expect("cluster worker runtime");
                run_entry::<B>(&runtime, index, reg, core);
            })
            .expect("spawn cluster worker thread")
    }

    /// Pins the current thread to `index` when `pin` is set; returns the pinned core.
    fn pin_if_requested<B: Backend>(pin: bool, index: usize) -> Option<usize> {
        if pin && B::pin_thread_to_core(index).is_ok() {
            Some(index)
        } else {
            None
        }
    }

    /// Runs a worker's entry as the root frame of `runtime`.
    fn run_entry<B: Backend>(
        runtime: &B::Runtime,
        index: usize,
        reg: Registration<B>,
        core: Option<usize>,
    ) {
        let worker = Worker {
            name: reg.name,
            index,
            core,
        };
        let entry = reg.entry;
        B::block_on(
            runtime,
            reg.stack_size,
            Box::new(move |system| entry(system, &worker)),
        );
    }

    /// A running [`Cluster`]'s worker threads. [`join`](Self::join) blocks until they
    /// all finish (a UI/daemon worker whose entry is an event loop runs until the
    /// process ends, so `join` is how the launcher thread parks).
    #[must_use = "a running cluster should be joined"]
    pub struct ClusterHandle {
        threads: Vec<JoinHandle<()>>,
    }

    impl ClusterHandle {
        /// Waits for every worker thread to finish.
        pub fn join(self) {
            for thread in self.threads {
                let _ = thread.join();
            }
        }
    }
}
