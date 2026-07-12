//! [`WindowSet`]: the windows of one backend run. It wraps the backend's `Vec`
//! of per-window state (a [`WindowDriver`] + native fields) so the *cross-window*
//! bookkeeping lives in one place — container plumbing, id lookup, and the
//! load-bearing tri-state frame-pacing deadline
//! ([`next_wakeup`](WindowSet::next_wakeup)) the run loop sleeps on.
//!
//! It deliberately owns **no** event loop/host/clipboard: a re-entrant Win32 pump
//! with modal loops fights a shared runner's borrow discipline, so the backend keeps
//! its own loop and reaches in by index; only the shared accounting lives here. (The
//! Wayland backend owns its windows directly in the wire loop, so this now backs the
//! Win32 run.)

use crate::{Surface, WindowDriver, WindowId};

/// The windows of one backend run. Wraps the backend's `Vec<W>` of per-window
/// state (`W` is the backend's own struct: a [`WindowDriver`] plus its native
/// fields), exposing the container surface a backend used on the bare `Vec`
/// (indexing, iteration, push/remove) plus the shared accounting that would
/// otherwise be copied into every backend.
pub struct WindowSet<W> {
    windows: Vec<W>,
}

impl<W> Default for WindowSet<W> {
    fn default() -> Self {
        Self::new()
    }
}

impl<W> WindowSet<W> {
    /// An empty set. The backend pushes each window (startup specs and runtime
    /// opens) through [`push`](Self::push).
    pub fn new() -> Self {
        Self {
            windows: Vec::new(),
        }
    }
}

impl<W> std::ops::Deref for WindowSet<W> {
    type Target = Vec<W>;
    fn deref(&self) -> &Self::Target {
        &self.windows
    }
}

impl<W> std::ops::DerefMut for WindowSet<W> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.windows
    }
}

impl<W> WindowSet<W> {
    /// The index of the window whose driver carries `id`, if any — the lookup
    /// behind a runtime [`WindowCommand::Close`](crate::WindowCommand)
    /// and a host close request (both name a window by its stable id).
    pub fn position_by_id<S: Surface>(&self, id: WindowId) -> Option<usize>
    where
        W: std::ops::Deref<Target = WindowDriver<S>>,
    {
        self.windows.iter().position(|w| w.deref().id() == id)
    }

    /// How long the run loop may sleep before the next useful frame attempt — the
    /// shared tri-state every backend paces its wait to:
    ///
    /// * `Some(ZERO)` — a window wants a frame *now*, render this turn;
    /// * `Some(t)` — the nearest deferred deadline across windows (backoff,
    ///   coalesced resize, the pacing gate); an arriving event wakes sooner;
    /// * `None` — nothing wants a frame: block until an event.
    ///
    /// An unconfigured window contributes nothing. The caret blink is paced by each backend's own
    /// timer (Win32 `WM_TIMER`; the Wayland backend by its `Surface`'s `redraw_after`), not here.
    pub fn next_wakeup<S: Surface>(&self, now: std::time::Instant) -> Option<std::time::Duration>
    where
        W: std::ops::Deref<Target = WindowDriver<S>>,
    {
        let mut wait: Option<std::time::Duration> = None;
        let mut merge = |t: std::time::Duration| {
            wait = Some(wait.map_or(t, |current| current.min(t)));
        };
        for window in &self.windows {
            let driver = window.deref();
            if driver.configured && driver.wants_frame(now) {
                match driver.frame_deadline() {
                    Some(deadline) => {
                        let remaining = deadline.saturating_duration_since(now);
                        // A due frame wins outright: render this turn, no sleep.
                        if remaining.is_zero() {
                            return Some(std::time::Duration::ZERO);
                        }
                        merge(remaining);
                    }
                    None => return Some(std::time::Duration::ZERO),
                }
            }
            // A widget's timed redraw (`request_redraw_after`) wakes the loop on both backends —
            // unlike the caret blink, it has no platform timer of its own, so it is folded in here.
            if let Some(deadline) = driver.redraw_deadline()
                && deadline > now
            {
                merge(deadline.saturating_duration_since(now));
            }
        }
        wait
    }
}

impl<'a, W> IntoIterator for &'a WindowSet<W> {
    type Item = &'a W;
    type IntoIter = std::slice::Iter<'a, W>;
    fn into_iter(self) -> Self::IntoIter {
        self.windows.iter()
    }
}

impl<'a, W> IntoIterator for &'a mut WindowSet<W> {
    type Item = &'a mut W;
    type IntoIter = std::slice::IterMut<'a, W>;
    fn into_iter(self) -> Self::IntoIter {
        self.windows.iter_mut()
    }
}
