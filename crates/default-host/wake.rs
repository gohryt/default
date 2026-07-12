//! Cross-thread wake-up for the on-demand render loop. A background thread (a
//! daemon's I/O, a worker) wakes the UI through a [`Waker`]: the app makes one,
//! hands clones to its threads, and the backend *arms* it with its native wake
//! (a wake-socket write / thread message), checking [`take_woken`](Waker::take_woken)
//! each turn. `wake()` sets the polled flag *and* interrupts the blocking wait; a
//! wake landing before arming is not lost (the flag survives to the first turn).

use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

#[cfg(target_os = "linux")]
use default_runner_linux as runner;
#[cfg(target_os = "windows")]
use default_runner_windows as runner;
use runner::sync::Mutex;

type WakeFn = Box<dyn Fn() + Send + Sync>;

struct Inner {
    /// Set by `wake`, taken by the backend each turn to drive a redraw.
    woken: AtomicBool,
    /// The backend's native "interrupt the wait" call, installed by `arm`.
    interrupt: Mutex<Option<WakeFn>>,
}

/// A cross-thread handle that wakes the render loop. Clone it freely — all
/// clones share one state. Cheap (`Arc`); `Send + Sync`.
#[derive(Clone)]
pub struct Waker {
    inner: Arc<Inner>,
}

impl Default for Waker {
    fn default() -> Self {
        Self::new()
    }
}

impl Waker {
    /// A fresh, unarmed waker. `wake` is a no-op interrupt until a backend
    /// arms it, but the woken flag is still recorded.
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Inner {
                woken: AtomicBool::new(false),
                interrupt: Mutex::new(None),
            }),
        }
    }

    /// Wakes the render loop from any thread: records that a redraw is due and
    /// interrupts the backend's blocking wait so the turn happens promptly.
    pub fn wake(&self) {
        self.inner.woken.store(true, Ordering::Release);
        if let Some(interrupt) = self.inner.interrupt.lock().as_ref() {
            interrupt();
        }
    }

    /// Backend-facing: installs the native "interrupt the wait" call (e.g. a write to the wire
    /// backend's wake socket). Called once during loop setup.
    pub fn arm(&self, interrupt: WakeFn) {
        *self.inner.interrupt.lock() = Some(interrupt);
    }

    /// Backend-facing: uninstalls the native "interrupt the wait" call when the
    /// loop exits, so a background wake arriving after the loop ends does not
    /// trigger a write-after-close on a closed eventfd or thread handle.
    pub fn disarm(&self) {
        *self.inner.interrupt.lock() = None;
    }

    /// Backend-facing: clears and returns the woken flag — a turn should force a
    /// redraw when this is `true`.
    pub fn take_woken(&self) -> bool {
        self.inner.woken.swap(false, Ordering::AcqRel)
    }
}
