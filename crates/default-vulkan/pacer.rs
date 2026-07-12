//! The present-wait2 frame pacer: a waiter thread turns "the present *showed*"
//! (`vkWaitForPresent2KHR`) into an event — the display-event pacing signal where
//! there's no native one (Win32; Wayland prefers `wl_surface.frame`). The
//! renderer tags each present with a monotonic id and points the pacer at
//! `(swapchain, id)`; the waiter notifies the backend when it reaches the screen.
//!
//! # Threading
//!
//! present-wait2 permits the waited swapchain on other threads for everything but
//! `vkDestroySwapchainKHR`. That one overlap is a handshake: the waiter publishes
//! the handle it is inside a wait on ([`PresentPacer::is_inside`]), and the
//! renderer defers destroying a retired chain while it matches (waits sliced to
//! [`WAIT_SLICE_NS`], so the deferral is one poll at most).

use std::{
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    thread::JoinHandle,
};

#[cfg(target_os = "linux")]
use default_runner_linux as runner;
#[cfg(target_os = "windows")]
use default_runner_windows as runner;
use runner::sync::{Condvar, Mutex};

use crate::vk::{self, Handle};

/// Upper bound on one `vkWaitForPresent2KHR` call. Short enough that a stale
/// target (the swapchain was rebuilt mid-resize and a newer present
/// supersedes the waited one) or a shutdown is noticed promptly — and that a
/// retired chain's destroy is deferred by at most this — long enough that a
/// steady frame (shown within a refresh period) almost always completes the
/// wait on the first call.
const WAIT_SLICE_NS: u64 = 4_000_000;

/// What the waiter is asked to wait for next. `target` is last-writer-wins:
/// a newer present supersedes an unfinished wait, mirroring the driver's
/// single-state frame hold (its release releases everything).
struct PacerState {
    target: Option<(vk::SwapchainKHR, u64)>,
    shutdown: bool,
}

struct PacerShared {
    fns: ash::khr::present_wait2::Device,
    state: Mutex<PacerState>,
    wake: Condvar,
    /// Raw handle of the swapchain the waiter is currently *inside* a
    /// `vkWaitForPresent2KHR` call on (`0` = none) — the destroy handshake.
    in_wait: AtomicU64,
    /// The backend's wakeup (e.g. Win32 `PostMessageW`): called from the
    /// waiter thread whenever a waited present has shown (or the wait can
    /// no longer conclude — a retired chain — so a hold never sticks).
    notify: Box<dyn Fn() + Send + Sync>,
}

/// The waiter thread plus its shared state — owned by the `WindowRenderer`,
/// created by [`new`](Self::new) when the window's surface supports
/// present-wait2 and a backend asked for event pacing.
pub(crate) struct PresentPacer {
    shared: Arc<PacerShared>,
    thread: Option<JoinHandle<()>>,
}

impl PresentPacer {
    /// Spawns the waiter. `notify` is invoked from the waiter thread; it must
    /// only wake the backend's loop (post a message), never touch GPU state.
    pub(crate) fn new(
        instance: &ash::Instance,
        device: &ash::Device,
        notify: Box<dyn Fn() + Send + Sync>,
    ) -> Self {
        let shared = Arc::new(PacerShared {
            fns: ash::khr::present_wait2::Device::load(instance, device),
            state: Mutex::new(PacerState {
                target: None,
                shutdown: false,
            }),
            wake: Condvar::new(),
            in_wait: AtomicU64::new(0),
            notify,
        });
        let worker = shared.clone();
        let thread = std::thread::Builder::new()
            .name("present-pacer".into())
            .spawn(move || run(&worker))
            .expect("spawning the present-pacer thread");
        Self {
            shared,
            thread: Some(thread),
        }
    }

    /// Points the waiter at the present just submitted: notify when `id` on
    /// `swapchain` reaches the screen. Supersedes any unfinished wait.
    pub(crate) fn set_target(&self, swapchain: vk::SwapchainKHR, id: u64) {
        let mut state = self.shared.state.lock();
        state.target = Some((swapchain, id));
        self.shared.wake.notify_one();
    }

    /// Whether the waiter is currently inside a `vkWaitForPresent2KHR` call
    /// on `swapchain` — the destroy handshake: a retired chain's destroy is
    /// deferred while this holds (one [`WAIT_SLICE_NS`] at most).
    pub(crate) fn is_inside(&self, swapchain: vk::SwapchainKHR) -> bool {
        self.shared.in_wait.load(Ordering::Acquire) == swapchain.as_raw()
    }
}

impl Drop for PresentPacer {
    fn drop(&mut self) {
        {
            let mut state = self.shared.state.lock();
            state.shutdown = true;
            self.shared.wake.notify_one();
        }
        if let Some(thread) = self.thread.take() {
            // The waiter leaves any wait within a slice; bounded join.
            let _ = thread.join();
        }
    }
}

/// The waiter loop: take the newest target, wait for it in slices, notify on
/// completion. A retired-mid-wait chain (`OUT_OF_DATE`/`SUBOPTIMAL`) also
/// notifies — the frame either showed or never will, and the backend's hold
/// must not stick either way. A *persistent* wait failure (a driver whose
/// `vkWaitForPresent2KHR` errors despite advertising the extension — seen
/// with winevulkan returning `DEVICE_LOST`) degrades the pacer to a
/// pass-through: every target notifies immediately, so the backend's hold
/// releases at once and its clock pacing rules — logged once, not per frame.
fn run(shared: &PacerShared) {
    let mut broken = false;
    loop {
        let (swapchain, id) = {
            let mut state = shared.state.lock();
            loop {
                if state.shutdown {
                    return;
                }
                if let Some(target) = state.target.take() {
                    break target;
                }
                state = shared.wake.wait(state);
            }
        };
        if broken {
            (shared.notify)();
            continue;
        }
        shared.in_wait.store(swapchain.as_raw(), Ordering::Release);
        loop {
            let info = vk::PresentWait2InfoKHR::default()
                .present_id(id)
                .timeout(WAIT_SLICE_NS);
            let result = unsafe { shared.fns.wait_for_present2(swapchain, &info) };
            match result {
                Ok(()) => {
                    (shared.notify)();
                    break;
                }
                Err(vk::Result::TIMEOUT) => {
                    // Slice expired: a newer target or a shutdown may have
                    // arrived while we waited; otherwise keep waiting.
                    let state = shared.state.lock();
                    if state.shutdown {
                        shared.in_wait.store(0, Ordering::Release);
                        return;
                    }
                    if state.target.is_some() {
                        break;
                    }
                }
                Err(error) => {
                    // OUT_OF_DATE (the chain retired mid-wait) and
                    // SUBOPTIMAL are normal mid-resize verdicts; any other
                    // error marks the pacer broken — pass-through from here
                    // on (see the loop docs). Either way wake the backend so
                    // the frame hold cannot stick.
                    if !matches!(
                        error,
                        vk::Result::ERROR_OUT_OF_DATE_KHR | vk::Result::SUBOPTIMAL_KHR
                    ) {
                        broken = true;
                        tracing::warn!(
                            ?error,
                            "present-wait2 wait failed; the pacer degrades to \
                             pass-through (clock pacing rules from here on)"
                        );
                    }
                    (shared.notify)();
                    break;
                }
            }
        }
        shared.in_wait.store(0, Ordering::Release);
    }
}
