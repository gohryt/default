//! The per-window frame protocol every backend shares (backend-facing).
//! [`WindowDriver`] holds everything platform-independent about driving one
//! window's frames — shell, font + atlas bookkeeping, input, caret blink, frame
//! timing, and the resume → frame → rescale lifecycle — so the semantics cannot
//! drift between a duplicated Wayland/Win32 copy.
//!
//! # Frame pacing
//!
//! Four layers keep GPU spend at display rate, not input-event rate, each
//! catching what the one above cannot (composed by [`frame_deadline`](WindowDriver::frame_deadline)):
//!
//! 1. **Display-event pacing** ([`hold_frames`](WindowDriver::hold_frames) /
//!    [`release_frames`](WindowDriver::release_frames)) — the primary, phase-exact
//!    pacer; the backend feeds it (Wayland `wl_surface.frame`, Win32 present-wait2).
//!    A lost/withheld signal degrades to the layers below after [`EVENT_PACING_FALLBACK`].
//! 2. **Display-pacing clock gate** ([`refresh_interval`](WindowDriver::refresh_interval)
//!    × [`REFRESH_PACING_SLACK`]) — a floor for the paths no event paces (a fresh
//!    swapchain's burst, a resize storm).
//! 3. **Not-ready backoff** (exponential, ≤ 2^[`NOT_READY_BACKOFF_MAX_EXP`] ms) —
//!    when [`Host::ready`] refuses a frame, retries pace to a deadline instead of
//!    spinning; the redraw request and input survive.
//! 4. **FIFO present** (renderer) — the precise steady-state pacer the rest guard.
//!
//! Constant ordering is deliberate: probe grace (~2 ms) < in-frame acquire
//! (~100 ms) < backoff cap (256 ms) < lost-callback fallback (~1 s).
//!
//! # Input latency invariant
//!
//! Input reaches the very next presented frame (one settle frame follows); no
//! layer may queue it behind an extra frame. Pacing changes must preserve this.

use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use default_draw::Vec2;

use crate::{
    Clipboard, CursorIcon, Host, InputState, KeyCode, Phase, RESIZE_BORDER, ResizeEdge, Surface,
    Window, WindowConfig, WindowId, WindowManager, resize_edge_at,
};

/// How long a [`hold_frames`](WindowDriver::hold_frames) hold lasts when its
/// release never arrives. Long deliberately: a presented frame always rides a
/// requested callback, so the only lost signal left is a *withheld* one (a
/// compositor starving an occluded window) — this fallback then drops a hidden
/// animating window to ~1 fps. An interactive window never reaches it.
pub const EVENT_PACING_FALLBACK: Duration = Duration::from_millis(1000);

/// Cap on the not-ready retry backoff (part of
/// [`WindowDriver::frame_deadline`]). High enough that a long-occluded window
/// costs ~4 polls a second instead of spinning the loop, low enough that it
/// resumes promptly when uncovered.
const NOT_READY_BACKOFF_MAX_EXP: u32 = 8; // 2^8 = 256 ms

/// Fraction of [`WindowDriver::refresh_interval`] the display-pacing gate waits
/// between frame builds. *Under* 1.0 but close to it: FIFO present is the precise
/// steady-state pacer and the gate must never out-wait it; the gate only catches
/// the unthrottled paths (a fresh swapchain's burst, a resize storm rebuilding per
/// configure), where it *is* the pacer at `1/slack ×` display rate (0.95 ≈ display
/// rate on a 120 Hz panel). The slack absorbs wakeup jitter.
const REFRESH_PACING_SLACK: f32 = 0.95;

/// What the mouse cursor over a window should show — the platform-neutral
/// *decision* ([`WindowDriver::cursor_target`]); the backend only maps it to
/// its native cursor. Splitting it this way keeps the borderless-resize UX
/// (which edge wins where) from drifting between platforms.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CursorTarget {
    /// Near a borderless window's edge: the directional resize cursor.
    Resize(ResizeEdge),
    /// Anywhere else: whatever the hovered widget requested.
    Widget(CursorIcon),
}

/// One window's platform-independent driving state, between the backend's native
/// events and the [`Host`] callbacks. The `pub` fields are the backend's to feed
/// and read (input, logical size, lifecycle flags, pointer); the private ones
/// (font, atlas version, blink, timing) are owned by the lifecycle methods below.
pub struct WindowDriver<S: Surface> {
    id: WindowId,
    /// The UI's per-window frame producer (the `Shell`-backed surface): owns the
    /// scene/widget tree, the baked font, and the font registry. The driver drives
    /// it through the [`Surface`] trait, never naming the UI's concrete types.
    pub surface: S,
    pub config: WindowConfig,
    /// The font-atlas version last uploaded to the host; lazily baked glyphs
    /// bump the surface's atlas version, prompting a re-upload before the next render.
    uploaded_atlas: u64,
    pub input: InputState,
    /// Logical (scale-independent) window size, set by the backend on every
    /// native resize.
    pub logical_size: Vec2,
    resumed: bool,
    /// Whether the native window has a size — set by the backend on its first
    /// configure/size event; [`resume`](Self::resume) is a no-op before that.
    pub configured: bool,
    /// Marked by the backend when the window should be torn down.
    pub closed: bool,
    /// Whether the next loop turn should render a frame. Backends set it on
    /// every event that changes what is on screen;
    /// [`render_frame`](Self::render_frame) consumes it (leaving one settle
    /// frame after interaction).
    pub needs_redraw: bool,
    last_frame: Instant,
    /// Consecutive [`Host::ready`] refusals, driving the exponential
    /// retry backoff below. Reset by the first ready frame.
    not_ready_streak: u32,
    /// While the host refuses frames (an occluded surface whose compositor
    /// stopped releasing buffers, a starved swapchain), retries are paced to
    /// this deadline instead of polling `ready` — whose probe is itself a
    /// bounded GPU wait — every loop turn.
    not_ready_until: Option<Instant>,
    /// Size changes coalesced between frames (the latest wins) and forwarded
    /// to the host (→ swapchain rebuild) by
    /// [`render_frame`](Self::render_frame), right before the frame builds —
    /// so a resize
    /// storm (one configure per pointer motion, several per loop turn) costs
    /// exactly one rebuild per *presented* frame, and every presented frame
    /// is laid out, rendered, and sized for the same extent.
    pending_resize: Option<(u32, u32)>,
    /// The logical size the host's swapchain was last built for — what frames
    /// are laid out at. Between the backend recording a configure and the
    /// next frame's flush, [`logical_size`](Self::logical_size) is already newer:
    /// laying out at it while rendering into the old-extent buffer would let
    /// the compositor scale the content *twice*, making elements shake.
    frame_size: Vec2,
    /// Last known pointer position in logical pixels, for cursor/resize-edge
    /// decisions.
    pub pointer_pos: Vec2,
    /// The display's refresh period, set by the backend from the window's output —
    /// the cadence the display-pacing gate holds frame builds to (see
    /// `REFRESH_PACING_SLACK`). `ZERO` (the default) disables the gate: the driver
    /// never invents a rate, falling back to the swapchain's FIFO pacing alone.
    pub refresh_interval: Duration,
    /// `Some(fallback deadline)` while the backend's display-event pacer owes a
    /// release — frames hold until [`release_frames`](Self::release_frames) or the
    /// deadline passes (a lost signal must degrade to the clock layers, never
    /// freeze the window).
    event_pace_until: Option<Instant>,
    /// A widget's timed redraw request (the surface's `redraw_after`): the loop
    /// *sleeps* until the deadline (unlike a per-frame redraw), then the frame is
    /// wanted. Each frame re-reads the fresh request. One-shot.
    redraw_deadline: Option<Instant>,
}

impl<S: Surface> WindowDriver<S> {
    /// A driver for `surface` in a freshly created native window. `logical` is the
    /// initial logical size. The surface owns its font + font registry; the backend
    /// builds the surface (its UI framework's glue does) and hands it here.
    pub fn new(id: WindowId, surface: S, config: WindowConfig, logical: Vec2) -> Self {
        let now = Instant::now();
        Self {
            id,
            surface,
            config,
            uploaded_atlas: 0,
            input: InputState::default(),
            logical_size: logical,
            resumed: false,
            configured: false,
            closed: false,
            needs_redraw: true,
            last_frame: now,
            not_ready_streak: 0,
            not_ready_until: None,
            pending_resize: None,
            frame_size: logical,
            pointer_pos: Vec2::default(),
            refresh_interval: Duration::ZERO,
            event_pace_until: None,
            redraw_deadline: None,
        }
    }

    pub fn id(&self) -> WindowId {
        self.id
    }

    /// Physical pixel size at `scale`: `round(logical × scale)`. The logical
    /// size itself came from dividing an integer native size by the scale, so
    /// the product can land at N − ε — truncation would undershoot the
    /// swapchain by a pixel. The one rounding rule every backend shares.
    pub fn physical(&self, scale: f32) -> (u32, u32) {
        (
            (self.logical_size.x * scale).round() as u32,
            (self.logical_size.y * scale).round() as u32,
        )
    }

    /// Whether [`resume`](Self::resume) has run — the host has a renderer for
    /// this window, so size changes must be forwarded to it.
    pub fn resumed(&self) -> bool {
        self.resumed
    }

    /// Whether this window wants a frame this loop turn. A coalesced resize
    /// counts: its flush (and the frame at the final size) must happen even
    /// after the storm's own redraws have settled.
    pub fn wants_frame(&self, now: Instant) -> bool {
        self.needs_redraw
            || self.config.is_continuous()
            // `wants_redraw` also folds in a pending font-registry re-sync.
            || self.surface.wants_redraw()
            || self.pending_resize.is_some()
            || self
                .redraw_deadline
                .is_some_and(|deadline| now >= deadline)
    }

    /// The instant a widget's timed redraw is due (the surface's `redraw_after`),
    /// if one is pending. The backend folds it into its wait (like
    /// [`blink_deadline`](Self::blink_deadline)) so the loop sleeps until then —
    /// an arriving event wakes it sooner — instead of rendering every frame.
    pub fn redraw_deadline(&self) -> Option<Instant> {
        self.redraw_deadline
    }

    /// The next instant a frame attempt is useful (when later than now) — the
    /// backend sleeps until it instead of waking for a frame the host will refuse;
    /// `None` means "render now". Three gates compose, latest wins: the event-pacing
    /// hold ([`hold_frames`](Self::hold_frames)), the not-ready retry backoff (the
    /// host refused last frame; exponential), and the display-pacing clock gate
    /// ([`refresh_interval`](Self::refresh_interval)).
    pub fn frame_deadline(&self) -> Option<Instant> {
        [
            self.event_pace_until,
            self.not_ready_until,
            self.pacing_deadline(),
        ]
        .into_iter()
        .flatten()
        .max()
    }

    /// The earliest instant the display-pacing gate admits the next frame
    /// build, or `None` when no refresh interval is known (gate disabled).
    fn pacing_deadline(&self) -> Option<Instant> {
        (self.refresh_interval > Duration::ZERO)
            .then(|| self.last_frame + self.refresh_interval.mul_f32(REFRESH_PACING_SLACK))
    }

    /// The backend's display-event pacer took charge: hold frame builds until
    /// [`release_frames`](Self::release_frames) or [`EVENT_PACING_FALLBACK`] from
    /// `now` (a lost signal then degrades to the clock layers). Backends call it per
    /// presented frame (Wayland's `wl_surface.frame` as releaser; Win32's
    /// present-wait2). `now` is the instant the frame was paced to, so the hold
    /// starts with the frame it guards; `REFRESH_PACING_SLACK < 1.0` keeps this
    /// pacer binding when active.
    pub fn hold_frames(&mut self, now: Instant) {
        self.event_pace_until = Some(now + EVENT_PACING_FALLBACK);
    }

    /// Records user input this turn: a frame is wanted. Backends call this on
    /// pointer motion / buttons / wheel / raw motion (keyboard goes through
    /// [`key`](Self::key)).
    pub fn note_input(&mut self) {
        self.needs_redraw = true;
    }

    /// The display consumed the last frame — build the next one as soon as
    /// the window wants it (the event-pacing counterpart of a `ready` frame).
    pub fn release_frames(&mut self) {
        self.event_pace_until = None;
    }

    /// Records a new physical size. Sizes are *coalesced* (latest wins) and
    /// forwarded to the host ([`Host::resized`] → swapchain rebuild) by
    /// [`render_frame`](Self::render_frame) right before the frame builds — one
    /// rebuild per presented frame, since rebuilding per configure freezes and
    /// rebuilding behind the frame stretches it. A zero dimension (minimized)
    /// forwards immediately (the renderer must park first). The backend must update
    /// [`logical_size`](Self::logical_size) *before* calling this — the flush
    /// snapshots it as the size frames are laid out at.
    pub fn resized<H: Host>(&mut self, host: &mut H, width: u32, height: u32) -> Result<()> {
        // A configure stream is an interactive resize — keep the window in the
        // interactive band so a frame callback dropped across the resize commit
        // recovers fast instead of freezing.
        self.note_input();
        // The parked refusal was measured against the *old* swapchain: during
        // an interactive resize the compositor withholds buffer releases of a
        // stale-size chain until the client commits at the new size, so a
        // continuous window's `ready` probes keep failing and the backoff
        // ratchets toward its cap — while the size change that would resolve
        // the starvation sits here, waiting out that very backoff (a feedback
        // loop felt as hard freezes). A new size invalidates the verdict:
        // clear the backoff so the next loop turn flushes it, rebuilds the
        // swapchain, and presents at the size the compositor is waiting for.
        self.clear_not_ready();
        if width == 0 || height == 0 {
            self.pending_resize = None;
            return host.resized(self.id, width, height).context("host resize");
        }
        self.pending_resize = Some((width, height));
        Ok(())
    }

    /// Builds the host's renderer once the native window is configured: loads
    /// the font at `scale`, then `resumed` + `resized` with `window`'s
    /// physical size. A no-op until [`configured`](Self::configured), and ever
    /// after the first success.
    pub fn resume<H: Host>(&mut self, host: &mut H, window: &Window, scale: f32) -> Result<()> {
        if !self.configured || self.resumed {
            return Ok(());
        }
        self.surface.resume(scale).context("loading the UI font")?;
        host.resumed(self.id, window, self.surface.atlas())
            .context("host resume")?;
        host.resized(self.id, window.width(), window.height())
            .context("host resize")?;
        self.frame_size = self.logical_size;
        self.uploaded_atlas = self.surface.atlas().atlas_version();
        self.resumed = true;
        self.needs_redraw = true;
        Ok(())
    }

    /// Drives one frame if anything asked for one: toggles the caret blink, takes
    /// this frame's input, runs the shell, re-uploads the font atlas when its
    /// version moved, and presents through `host`. Returns whether a frame was
    /// presented (the backend then applies `shell.cursor()`/`shell.window_action()`).
    ///
    /// `now` must be the *same* clock the backend pacing-gates its callback request
    /// against ([`frame_deadline`](Self::frame_deadline) `<= now`): one clock keeps
    /// "callback requested" and "frame presented" in lock-step, else a hold expiring
    /// between two `Instant::now()`s orphans the hold onto the full
    /// [`EVENT_PACING_FALLBACK`] (the splitter / fast-mouse freeze).
    pub fn render_frame<H: Host>(
        &mut self,
        now: Instant,
        host: &mut H,
        windows: &mut WindowManager<'_>,
        clipboard: &mut dyn Clipboard,
        scale: f32,
    ) -> Result<bool> {
        if !self.resumed {
            return Ok(false);
        }
        if !self.wants_frame(now) {
            return Ok(false);
        }
        // The frame gates, composed by `frame_deadline` (the same deadline
        // the backends pace their sleep to): the display-event hold, the
        // not-ready retry backoff, and the display-pacing clock gate — see
        // the module's pacing overview. Sitting *before* the flush, the gate
        // also keeps a pending size coalescing until the display can
        // actually show its frame.
        if let Some(until) = self.frame_deadline()
            && now < until
        {
            return Ok(false);
        }
        // Every gate passed; a still-set event hold has served its purpose.
        self.event_pace_until = None;
        // Sizes coalesced since the last frame flush now, *before* the host's
        // readiness probe acquires an image — so the acquire, the layout and
        // the presented buffer all see the same, newest extent and the frame
        // comes out exact (never stretched by the compositor).
        if let Some((width, height)) = self.pending_resize.take() {
            host.resized(self.id, width, height)
                .context("host resize")?;
            self.frame_size = self.logical_size;
        }
        // Asked *before* the frame is built: a busy host (an occluded surface
        // whose buffers stopped coming back, a vsync-starved swapchain) skips
        // this turn without consuming the input or the redraw request — the
        // frame is simply built later, when presenting it can succeed.
        if !host.ready(self.id) {
            // Exponential backoff (1, 2, 4, … 256 ms): a momentarily late GPU
            // costs one near-immediate retry, a long-occluded surface settles
            // at a few polls per second. Reset by the first ready frame.
            let exp = self.not_ready_streak.min(NOT_READY_BACKOFF_MAX_EXP);
            self.not_ready_until = Some(now + Duration::from_millis(1 << exp));
            self.not_ready_streak = self.not_ready_streak.saturating_add(1);
            return Ok(false);
        }
        self.clear_not_ready();

        let dt = (now - self.last_frame).as_secs_f32().min(0.1);
        self.last_frame = now;
        // One more frame after a click/keystroke, to show its settled result.
        let settle = self.input.has_activity();
        let mut input = self.input.take_frame(dt);
        input.needs_redraw =
            self.needs_redraw || self.redraw_deadline.is_some_and(|deadline| now >= deadline);
        // A runtime font-registry change reconciles in place (the surface keeps the
        // atlas + baked glyphs, only changed faces rebuild); the bumped atlas
        // version re-uploads via the check below.
        self.surface
            .sync_fonts(scale)
            .context("syncing the UI fonts")?;
        // Laid out at the size the swapchain was built for, not the newest
        // configure — see `frame_size` (the anti-shake invariant). `frame` builds
        // the list (returns whether one was produced); `painted()` reads it after.
        let mut screenshot = false;
        if !self
            .surface
            .frame(self.frame_size, &input, clipboard, &mut screenshot)
        {
            self.redraw_deadline = self.surface.redraw_after().map(|after| now + after);
            self.needs_redraw = settle;
            return Ok(false);
        }
        // Glyphs baked during the frame changed the atlas; upload it before drawing
        // a list whose UVs reference them. Done between building and presenting so
        // the surface borrow for the atlas and for the painted list don't overlap.
        let version = self.surface.atlas().atlas_version();
        if version != self.uploaded_atlas {
            host.atlas_changed(self.id, self.surface.atlas())
                .context("host atlas update")?;
            self.uploaded_atlas = version;
        }
        let presented = host
            .render(self.id, windows, self.surface.painted(), scale, screenshot)
            .context("host render")?;
        // A timed redraw the frame requested (a game step, a deferred task):
        // re-arm from this frame's fresh request, relative to the instant it was
        // paced to. The backend folds the deadline into its wait so the loop
        // sleeps until then instead of rendering every frame. Read after `frame`
        // (which borrows the shell) is done.
        self.redraw_deadline = self.surface.redraw_after().map(|after| now + after);
        if !presented {
            // The frame did not reach the display — the swapchain went out of
            // date (a resize), and the host rebuilds it for next time. Keep the
            // frame requested so `wants_frame` pulls the next loop turn in at
            // once (no event-pacing hold to wait out) and it retries on the
            // rebuilt swapchain; report no present, so the backend neither arms
            // a frame hold nor applies window actions for a frame nobody saw.
            // The shell already folded this turn's input into its state, so the
            // retry repaints that same settled state — no input is lost.
            self.needs_redraw = true;
            return Ok(false);
        }
        self.needs_redraw = settle;
        Ok(true)
    }

    /// Forgets any parked "not ready" backoff. The refusal was measured
    /// against the current swapchain; a caller about to rebuild it (resize,
    /// rescale) or one that just presented a frame calls this so the next loop
    /// turn re-probes from scratch instead of waiting out a stale verdict.
    fn clear_not_ready(&mut self) {
        self.not_ready_until = None;
        self.not_ready_streak = 0;
    }

    /// Applies a new HiDPI scale: re-bakes the font at it and resizes the
    /// host's swapchain to `physical`. On a font failure the previous bake is
    /// kept (wrong-resolution text beats losing the window) — the swapchain
    /// resize still happens, or the image would present at a stale size. On
    /// success the fresh atlas version makes
    /// [`render_frame`](Self::render_frame) upload it via
    /// `Host::atlas_changed`.
    pub fn rescale<H: Host>(
        &mut self,
        host: &mut H,
        scale: f32,
        physical: (u32, u32),
    ) -> Result<()> {
        // A pending coalesced size predates the scale change — its physical
        // pixels are computed at the old scale; flushing it later would
        // shrink/grow the swapchain to a size that no longer exists.
        self.pending_resize = None;
        // Like `resized`: the swapchain is rebuilt right below, so a refusal
        // verdict against the old one no longer applies.
        self.clear_not_ready();
        if self.resumed {
            // Best-effort re-bake at the new scale; the surface keeps the previous
            // bake (wrong-resolution text beats losing the window) and the swapchain
            // resize still happens, or the image would present at a stale size.
            self.surface
                .rescale(scale)
                .context("rescaling the UI font")?;
            host.resized(self.id, physical.0, physical.1)
                .context("host resize")?;
            self.frame_size = self.logical_size;
        }
        self.needs_redraw = true;
        Ok(())
    }

    /// Records a key event, un-blanks the caret, and requests a frame.
    /// `logical` is the key's meaning under the active layout (see
    /// [`KeyEvent::logical`](crate::KeyEvent::logical)); `text` is the
    /// typed text for a press (backends that deliver text separately — Win32
    /// `WM_CHAR` — pass `None` and use `input.push_utf16`). Modifier keys come
    /// through here too (a `Control_L` press is `KeyCode::ControlLeft`), so the
    /// held-set tracks them; there is no separate modifier flag to maintain.
    pub fn key(
        &mut self,
        code: KeyCode,
        logical: Option<KeyCode>,
        pressed: bool,
        repeat: bool,
        text: Option<&str>,
    ) {
        let phase = match (pressed, repeat) {
            (true, false) => Phase::Down,
            (true, true) => Phase::Repeat,
            (false, _) => Phase::Up,
        };
        self.input.key(code, logical, phase, text);
        self.note_input();
    }

    /// The window edge a press at logical `(x, y)` should start a system
    /// resize from, when this is a borderless window with the point inside
    /// its resize border — the shared decision both backends route a left
    /// press through before letting it reach the widgets.
    pub fn press_resize_edge(&self, x: f32, y: f32) -> Option<ResizeEdge> {
        if self.config.is_decorated() {
            return None;
        }
        // An interactive widget under the pointer (it requested a non-default cursor — e.g. a
        // title-bar button) takes precedence over the edge-resize, so its click isn't swallowed by a
        // border grab and it doesn't flash the resize cursor (`cursor_target` routes through here).
        if self.surface.cursor() != CursorIcon::Default {
            return None;
        }
        resize_edge_at(x, y, self.logical_size, RESIZE_BORDER)
    }

    /// What the cursor over this window should currently show: the resize
    /// cursor near a borderless edge, else the hovered widget's request. The
    /// backend maps the returned [`CursorTarget`] to its native cursor.
    pub fn cursor_target(&self) -> CursorTarget {
        match self.press_resize_edge(self.pointer_pos.x, self.pointer_pos.y) {
            Some(edge) => CursorTarget::Resize(edge),
            None => CursorTarget::Widget(self.surface.cursor()),
        }
    }

    /// The window lost keyboard focus: synthesizes releases for held keys (the
    /// real ones go to the newly focused window) and requests a settle frame.
    pub fn focus_lost(&mut self) {
        self.input.release_held_keys();
        self.needs_redraw = true;
    }
}
