//! Tests for the shared per-window frame protocol in `host/driver.rs`.
//!
//! Until the backend split, this protocol lived inside the platform crates and
//! could only be exercised through a real window system; now it drives a mock
//! [`Host`], so the lifecycle guarantees the backends rely on — resume
//! gating, the settle-frame cadence, the atlas re-upload on a lazy glyph
//! bake, the rescale contract — are pinned down here, platform-free.

use std::ptr::NonNull;

use anyhow::Result;
use default_draw::{Color, DrawList, Vec2};
use raw_window_handle::{
    RawDisplayHandle, RawWindowHandle, WaylandDisplayHandle, WaylandWindowHandle,
};

use crate::{
    Clipboard, ClipboardItem, FontAtlas, Input, KeyCode, ReactiveSurface,
    host::{
        DefaultFontManager, EVENT_PACING_FALLBACK, Host, Window, WindowCommand, WindowConfig,
        WindowDriver, WindowId, WindowManager,
    },
    reactive::{Label, UpdateCx, Widget, label},
    shell::Shell,
    text::Font,
};

/// A host that only records which callbacks ran — the protocol under test is
/// the *sequence*, not any rendering.
struct MockHost {
    resumed: usize,
    resized: Vec<(u32, u32)>,
    atlas_changed: usize,
    rendered: usize,
    /// What `ready` reports — `false` simulates a busy swapchain.
    ready: bool,
    /// How many times `ready` was polled — the not-ready backoff bounds this.
    ready_polls: usize,
    /// What `render` reports — `false` simulates a present that showed nothing
    /// (the swapchain went out of date on a resize; the host rebuilds it for
    /// next time). The default presents.
    present: bool,
}

impl Default for MockHost {
    fn default() -> Self {
        Self {
            resumed: 0,
            resized: Vec::new(),
            atlas_changed: 0,
            rendered: 0,
            ready: true,
            ready_polls: 0,
            present: true,
        }
    }
}

impl Host for MockHost {
    fn resumed(
        &mut self,
        _window: WindowId,
        _surface: &Window,
        _atlas: &dyn FontAtlas,
    ) -> Result<()> {
        self.resumed += 1;
        Ok(())
    }

    fn resized(&mut self, _window: WindowId, width: u32, height: u32) -> Result<()> {
        self.resized.push((width, height));
        Ok(())
    }

    fn atlas_changed(&mut self, _window: WindowId, _atlas: &dyn FontAtlas) -> Result<()> {
        self.atlas_changed += 1;
        Ok(())
    }

    fn render(
        &mut self,
        _window: WindowId,
        _windows: &mut WindowManager,
        _frame: &DrawList,
        _scale: f32,
        _screenshot: bool,
    ) -> Result<bool> {
        self.rendered += 1;
        Ok(self.present)
    }

    fn ready(&mut self, _window: WindowId) -> bool {
        self.ready_polls += 1;
        self.ready
    }
}

struct NoClip;
impl Clipboard for NoClip {
    fn set(&mut self, _item: ClipboardItem) {}
}

/// A `Window` whose raw handles are never dereferenced — the mock host
/// ignores them, so dangling pointers satisfy the (unused) validity contract.
fn dummy_window(width: u32, height: u32) -> Window {
    let surface = WaylandWindowHandle::new(NonNull::dangling());
    let display = WaylandDisplayHandle::new(NonNull::dangling());
    // SAFETY: nothing in these tests calls `window_handle`/`display_handle`,
    // so the pointers are never read.
    unsafe {
        Window::new(
            RawWindowHandle::Wayland(surface),
            RawDisplayHandle::Wayland(display),
            width,
            height,
        )
    }
}

/// A widget drawing non-ASCII text, so the first frame bakes glyphs lazily.
struct CyrillicLabel;
impl Widget for CyrillicLabel {
    type View = Label;
    fn view(&self) -> Self::View {
        label("Привет", Color::WHITE)
    }
}

fn driver_with(widget: impl Widget + 'static) -> WindowDriver<ReactiveSurface> {
    let shell = Shell::reactive(widget);
    let fonts = std::sync::Arc::new(DefaultFontManager::default());
    WindowDriver::new(
        WindowId(0),
        ReactiveSurface::new(shell, fonts),
        WindowConfig::new("test"),
        Vec2::new(200.0, 200.0),
    )
}

/// A reactive widget that renders an empty label — an inert window filler.
struct Blank;
impl Widget for Blank {
    type View = Label;
    fn view(&self) -> Self::View {
        label("", Color::WHITE)
    }
}

/// A widget that asks for one more frame after a fixed delay each tick — the
/// timed-redraw (`request_redraw_after`) path a game step or deferred task uses.
struct TimedRedraw(std::time::Duration);
impl Widget for TimedRedraw {
    type View = Label;
    fn view(&self) -> Self::View {
        label("", Color::WHITE)
    }
    fn tick(&mut self, _input: &Input, cx: &mut UpdateCx) {
        cx.request_redraw_after(self.0);
    }
}

/// Renders one frame against the mock, returning whether one was presented.
fn frame(driver: &mut WindowDriver<ReactiveSurface>, host: &mut MockHost) -> bool {
    frame_at(driver, host, std::time::Instant::now())
}

/// Renders one frame at an explicit clock `now` — the instant the backend would
/// have paced both its callback request and this present against. Lets a test
/// drive the request/present lock-step that [`WindowDriver::render_frame`]
/// guarantees.
fn frame_at(
    driver: &mut WindowDriver<ReactiveSurface>,
    host: &mut MockHost,
    now: std::time::Instant,
) -> bool {
    let mut commands: Vec<WindowCommand> = Vec::new();
    let mut next_id = 1;
    let mut manager = WindowManager::new(&mut commands, &mut next_id);
    driver
        .render_frame(now, host, &mut manager, &mut NoClip, 1.0)
        .expect("mock host never fails")
}

#[test]
fn resume_waits_for_configure_and_runs_once() {
    Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let mut driver = driver_with(Blank);
    let mut host = MockHost::default();
    let window = dummy_window(320, 240);

    driver
        .resume(&mut host, &window, 1.0)
        .expect("unconfigured resume is a no-op");
    assert_eq!(host.resumed, 0, "resume must wait for the first configure");
    assert!(!driver.resumed());

    driver.configured = true;
    driver.resume(&mut host, &window, 1.0).expect("resume");
    assert_eq!(host.resumed, 1);
    assert_eq!(
        host.resized,
        [(320, 240)],
        "the initial resize reports the Window's physical size"
    );
    assert!(driver.resumed());

    driver.resume(&mut host, &window, 1.0).expect("re-resume");
    assert_eq!(host.resumed, 1, "resume must run once");
}

#[test]
fn frame_cadence_renders_then_settles_then_idles() {
    Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let mut driver = driver_with(Blank);
    let mut host = MockHost::default();

    assert!(
        !frame(&mut driver, &mut host),
        "no frame before resume — the host has no renderer yet"
    );

    driver.configured = true;
    driver
        .resume(&mut host, &dummy_window(320, 240), 1.0)
        .expect("resume");

    assert!(
        frame(&mut driver, &mut host),
        "the first frame after resume"
    );
    assert!(
        !frame(&mut driver, &mut host),
        "nothing changed — the window idles instead of spinning"
    );

    // A keystroke renders one frame *plus* one settle frame (so its handled
    // result is visible), then the window idles again.
    driver.key(KeyCode::A, Some(KeyCode::A), true, false, Some("a"));
    assert!(frame(&mut driver, &mut host), "the interaction frame");
    assert!(frame(&mut driver, &mut host), "the settle frame after it");
    assert!(!frame(&mut driver, &mut host), "then idle again");
    assert_eq!(host.rendered, 3);
}

#[test]
fn timed_redraw_arms_a_future_wakeup_deadline() {
    Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let mut driver = driver_with(TimedRedraw(std::time::Duration::from_millis(50)));
    let mut host = MockHost::default();
    driver.configured = true;
    driver
        .resume(&mut host, &dummy_window(320, 240), 1.0)
        .expect("resume");

    // The widget's `request_redraw_after(50ms)` arms a wakeup deadline relative
    // to the frame's instant — the loop sleeps until then, not every frame.
    let now = std::time::Instant::now();
    assert!(frame_at(&mut driver, &mut host, now), "the frame renders");
    assert_eq!(
        driver.redraw_deadline(),
        Some(now + std::time::Duration::from_millis(50)),
        "the timed redraw arms a deadline at now + the requested delay"
    );
}

#[test]
fn a_due_timed_redraw_wants_a_frame_a_far_one_idles() {
    Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    // A zero delay is immediately due → the window wants the next frame.
    let mut driver = driver_with(TimedRedraw(std::time::Duration::ZERO));
    let mut host = MockHost::default();
    driver.configured = true;
    driver
        .resume(&mut host, &dummy_window(320, 240), 1.0)
        .expect("resume");
    assert!(frame(&mut driver, &mut host));
    assert!(
        driver.wants_frame(std::time::Instant::now()),
        "a due timed redraw pulls the next frame"
    );

    // A far-future delay is not due → nothing else pending, the window idles.
    let mut driver = driver_with(TimedRedraw(std::time::Duration::from_secs(3600)));
    let mut host = MockHost::default();
    driver.configured = true;
    driver
        .resume(&mut host, &dummy_window(320, 240), 1.0)
        .expect("resume");
    assert!(frame(&mut driver, &mut host));
    assert!(
        !driver.wants_frame(std::time::Instant::now()),
        "a far-future timed redraw lets the window sleep until its deadline"
    );
}

#[test]
fn a_busy_host_skips_the_frame_without_losing_it() {
    Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let mut driver = driver_with(Blank);
    let mut host = MockHost::default();
    driver.configured = true;
    driver
        .resume(&mut host, &dummy_window(320, 240), 1.0)
        .expect("resume");

    // The host is busy (occluded surface, starved swapchain): the frame is
    // not built, the input not consumed, the redraw request kept — the
    // window simply tries again next loop turn.
    host.ready = false;
    driver.key(KeyCode::A, Some(KeyCode::A), true, false, Some("a"));
    assert!(!frame(&mut driver, &mut host));
    assert!(!frame(&mut driver, &mut host));
    assert_eq!(host.rendered, 0);
    assert!(
        driver.wants_frame(std::time::Instant::now()),
        "the redraw request survives"
    );

    // Once the host frees up, the deferred frame renders with the input
    // intact (plus its settle frame, as usual). The refusals above parked a
    // retry backoff, so wait it out rather than assume the next call renders.
    host.ready = true;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while !frame(&mut driver, &mut host) {
        assert!(
            std::time::Instant::now() < deadline,
            "the deferred frame never rendered"
        );
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert!(frame(&mut driver, &mut host), "its settle frame");
    assert!(!frame(&mut driver, &mut host), "then idle");
    assert_eq!(host.rendered, 2);
}

#[test]
fn a_refusing_host_is_polled_with_backoff_not_spun() {
    Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let mut driver = driver_with(Blank);
    let mut host = MockHost::default();
    driver.configured = true;
    driver
        .resume(&mut host, &dummy_window(320, 240), 1.0)
        .expect("resume");

    // A window that wants a frame from a host that keeps refusing — the
    // occluded-surface scenario. Hammer the driver the way a zero-timeout
    // event loop would: the host must see a bounded number of `ready` polls
    // (paced by the backoff), not one per call.
    host.ready = false;
    driver.key(KeyCode::A, Some(KeyCode::A), true, false, Some("a"));
    for _ in 0..1000 {
        assert!(!frame(&mut driver, &mut host));
    }
    assert!(
        host.ready_polls < 20,
        "ready() was polled {} times in a hot loop; the backoff must bound it",
        host.ready_polls
    );
    assert!(
        driver.frame_deadline().is_some(),
        "a refusal parks a retry deadline for the backend's wait to pace to"
    );
    assert_eq!(host.rendered, 0);
    assert!(
        driver.wants_frame(std::time::Instant::now()),
        "the redraw request survives throughout"
    );
}

#[test]
fn a_resize_busts_the_not_ready_backoff() {
    Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let mut driver = driver_with(Blank);
    let mut host = MockHost::default();
    driver.configured = true;
    driver
        .resume(&mut host, &dummy_window(320, 240), 1.0)
        .expect("resume");
    let baseline = host.resized.len();

    // Ratchet the backoff the way a continuous window does mid-resize: the
    // compositor withholds buffers of the stale-size swapchain, so `ready`
    // keeps refusing and the retry deadline grows toward its cap.
    host.ready = false;
    driver.key(KeyCode::A, Some(KeyCode::A), true, false, Some("a"));
    for _ in 0..1000 {
        let _ = frame(&mut driver, &mut host);
    }
    assert!(driver.frame_deadline().is_some(), "a backoff is parked");

    // A configure arrives with the new size. The refusal was measured against
    // the *old* swapchain, so the size must not wait the backoff out: the very
    // next frame attempt flushes it (rebuilding the swapchain the compositor
    // is starving) instead of freezing for up to the backoff cap.
    driver.resized(&mut host, 640, 480).expect("resized");
    assert!(
        driver.frame_deadline().is_none(),
        "a new size invalidates the parked refusal verdict"
    );
    host.ready = true; // the rebuilt swapchain would accept frames again
    assert!(
        frame(&mut driver, &mut host),
        "the resize flushes and renders immediately, not after the backoff"
    );
    assert_eq!(
        host.resized.len() - baseline,
        1,
        "the coalesced size reached the host exactly once"
    );
    assert_eq!(host.resized.last(), Some(&(640, 480)));
}

#[test]
fn an_event_paced_window_holds_frames_until_released() {
    Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let mut driver = driver_with(Blank);
    let mut host = MockHost::default();
    driver.configured = true;
    driver
        .resume(&mut host, &dummy_window(320, 240), 1.0)
        .expect("resume");
    let now = std::time::Instant::now();
    assert!(frame_at(&mut driver, &mut host, now), "the first frame");

    // The backend's event pacer (a Wayland frame callback) took charge: frames
    // hold, the redraw request survives, and the lost-signal fallback is parked.
    driver.hold_frames(now);
    driver.needs_redraw = true;
    assert!(
        !frame_at(&mut driver, &mut host, now),
        "held while the display digests"
    );
    assert!(
        driver.wants_frame(now),
        "the redraw request survives the hold"
    );
    assert!(
        driver.frame_deadline().is_some_and(|d| d > now),
        "the hold parks a future deadline for the backend to sleep to"
    );

    // The display consumed the frame: the very next attempt builds.
    driver.release_frames();
    assert!(
        frame_at(&mut driver, &mut host, now),
        "released — the frame builds"
    );

    // A genuinely lost release (the compositor withholding callbacks from an
    // occluded surface, never an orphaned one — those are paced out, see the
    // next test) degrades to the long power-saving fallback, dropping a hidden
    // continuous surface to ~1 fps rather than spinning it.
    driver.hold_frames(now);
    driver.needs_redraw = true;
    let deadline = driver
        .frame_deadline()
        .expect("a lost-signal hold parks a deadline");
    assert_eq!(
        deadline,
        now + EVENT_PACING_FALLBACK,
        "the hold sits exactly one fallback past the frame's own clock"
    );
}

#[test]
fn a_present_is_paced_on_the_passed_now_not_a_private_clock() {
    Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let mut driver = driver_with(Blank);
    let mut host = MockHost::default();
    driver.configured = true;
    driver
        .resume(&mut host, &dummy_window(320, 240), 1.0)
        .expect("resume");
    let base = std::time::Instant::now();
    assert!(frame_at(&mut driver, &mut host, base), "the first frame");

    // The freeze's root cause was a torn decision: the Wayland backend gates
    // its frame-*callback request* on `frame_deadline() <= now`, then
    // `render_frame` gated the *present* on a second, later `Instant::now()`. A
    // hold expiring between the two presented a frame whose callback was never
    // requested — an orphaned hold that froze on the full fallback. The fix
    // makes the present a pure function of the *passed* `now`, the very instant
    // the backend gated the request on. These two turns pin that: only the
    // passed `now` moves (a whole fallback), while wall-clock barely advances —
    // so a `render_frame` that read its own clock would decide the opposite.
    driver.hold_frames(base);
    driver.needs_redraw = true;
    assert!(
        !frame_at(&mut driver, &mut host, base + EVENT_PACING_FALLBACK / 2),
        "a turn whose passed now is still inside the hold is held"
    );

    // At the expiry the backend's request gate (`frame_deadline() <= now`) is
    // true, so the present must fire too — on the same passed `now`. A
    // `render_frame` reading its own clock would still see the hold unexpired
    // (wall-clock moved microseconds, not a fallback) and wrongly hold this
    // frame: the regression this pins against.
    driver.needs_redraw = true;
    let expiry = base + EVENT_PACING_FALLBACK;
    assert!(
        driver.frame_deadline().is_some_and(|d| d <= expiry),
        "the backend would request a callback at the expiry"
    );
    assert!(
        frame_at(&mut driver, &mut host, expiry),
        "a turn at the expiry presents — gated on the passed now, matching the request"
    );
}

#[test]
fn an_out_of_date_present_keeps_the_frame_requested_without_presenting() {
    Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let mut driver = driver_with(Blank);
    let mut host = MockHost::default();
    driver.configured = true;
    driver
        .resume(&mut host, &dummy_window(320, 240), 1.0)
        .expect("resume");
    assert!(frame(&mut driver, &mut host), "the first frame presents");

    // The swapchain goes out of date (a resize): the host's `render` shows
    // nothing and flags itself to rebuild for next time. `render_frame` must
    // report *no* present and keep the frame requested — so the loop comes
    // straight back to retry — and it must not leave a shown-frame trace the
    // backend would arm an event-pacing hold on (the win32 freeze class). This
    // is the deferred-recreate contract exercised without a GPU.
    host.present = false;
    driver.needs_redraw = true;
    assert!(
        !frame(&mut driver, &mut host),
        "an out-of-date present reports not-shown"
    );
    assert!(
        driver.wants_frame(std::time::Instant::now()),
        "the redraw request survives, so the next turn retries"
    );
    assert!(
        driver.frame_deadline().is_none(),
        "nothing showed, so no hold is in play — the retry is immediate, not paced"
    );

    // The host rebuilt the swapchain; the retry presents and consumes the
    // request, ending the out-of-date loop.
    host.present = true;
    assert!(
        frame(&mut driver, &mut host),
        "the retry presents on the rebuilt swapchain"
    );
}

#[test]
fn the_display_pacing_gate_holds_frames_and_flushes_to_the_refresh() {
    Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let mut driver = driver_with(Blank);
    let mut host = MockHost::default();
    driver.configured = true;
    driver
        .resume(&mut host, &dummy_window(320, 240), 1.0)
        .expect("resume");
    assert!(frame(&mut driver, &mut host), "the first frame");
    let baseline = host.resized.len();

    // The backend learned the display's refresh; from here the gate holds
    // every frame build — and with it every coalesced-resize flush — to that
    // cadence, even though the host (a fresh swapchain mid-resize) would
    // accept frames as fast as they come.
    driver.refresh_interval = std::time::Duration::from_millis(40);
    driver.resized(&mut host, 400, 300).expect("resized");
    assert!(
        !frame(&mut driver, &mut host),
        "a frame right after the last one is deferred, not built"
    );
    assert_eq!(
        host.resized.len() - baseline,
        0,
        "the deferred frame's resize keeps coalescing"
    );
    assert!(
        driver.wants_frame(std::time::Instant::now()),
        "the pending size still wants its frame"
    );
    let deadline = driver
        .frame_deadline()
        .expect("the gate parks a deadline for the backend to sleep to");
    assert!(deadline > std::time::Instant::now());

    // Once the display has had its period, the newest size flushes and the
    // frame builds — one rebuild-and-frame per refresh, not per configure.
    driver
        .resized(&mut host, 500, 400)
        .expect("a newer size coalesces");
    std::thread::sleep(std::time::Duration::from_millis(45));
    assert!(frame(&mut driver, &mut host), "the paced frame renders");
    assert_eq!(host.resized.len() - baseline, 1);
    assert_eq!(host.resized.last(), Some(&(500, 400)));
}

#[test]
fn a_resize_storm_is_coalesced_to_one_rebuild_per_frame() {
    Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let mut driver = driver_with(Blank);
    let mut host = MockHost::default();
    driver.configured = true;
    driver
        .resume(&mut host, &dummy_window(320, 240), 1.0)
        .expect("resume");
    let baseline = host.resized.len(); // the resume's initial resize

    // An interactive resize: one size per pointer motion, several per loop
    // turn. None reach the host between frames…
    for step in 0..50u32 {
        driver
            .resized(&mut host, 400 + step * 4, 300 + step * 3)
            .expect("resized");
    }
    assert_eq!(
        host.resized.len() - baseline,
        0,
        "a storm must not rebuild the swapchain per size"
    );
    assert!(
        driver.wants_frame(std::time::Instant::now()),
        "the coalesced size wants its frame"
    );

    // …and the next frame flushes exactly the *final* size, then renders.
    assert!(frame(&mut driver, &mut host), "the flush frame renders");
    assert_eq!(
        host.resized.last(),
        Some(&(400 + 49 * 4, 300 + 49 * 3)),
        "the storm's last size is what reaches the host"
    );
    assert_eq!(
        host.resized.len() - baseline,
        1,
        "one rebuild per presented frame"
    );
}

#[test]
fn minimize_bypasses_the_resize_coalescing() {
    Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let mut driver = driver_with(Blank);
    let mut host = MockHost::default();
    driver.configured = true;
    driver
        .resume(&mut host, &dummy_window(320, 240), 1.0)
        .expect("resume");

    // A resize immediately followed by a minimize: the zero extent must
    // reach the host now (the renderer parks on it), not at the next frame.
    driver.resized(&mut host, 400, 300).expect("coalesced");
    driver.resized(&mut host, 0, 0).expect("minimize");
    assert_eq!(host.resized.last(), Some(&(0, 0)));
    // The coalesced (400, 300) must NOT be flushed later over the parked state.
    let _ = frame(&mut driver, &mut host);
    assert_eq!(
        host.resized.last(),
        Some(&(0, 0)),
        "a pre-minimize size must not resurrect the swapchain"
    );
}

#[test]
fn rescale_resizes_the_swapchain_even_when_the_font_fails() {
    Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let mut driver = driver_with(Blank);
    let mut host = MockHost::default();
    driver.configured = true;
    driver
        .resume(&mut host, &dummy_window(320, 240), 1.0)
        .expect("resume");

    // Sabotage the font source: the re-bake fails, but the swapchain must
    // still follow the new physical size (the bug class this contract fixes).
    driver
        .surface
        .set_fonts(std::sync::Arc::new(DefaultFontManager::from_path(
            "/nonexistent/font.ttf",
        )));
    driver
        .rescale(&mut host, 2.0, (640, 480))
        .expect("rescale itself must not fail on a font error");
    assert_eq!(
        host.resized.last(),
        Some(&(640, 480)),
        "the swapchain resize must happen despite the font failure"
    );
    assert!(
        driver.wants_frame(std::time::Instant::now()),
        "a rescale requests a frame"
    );
}

#[test]
fn lazily_baked_glyphs_trigger_an_atlas_reupload() {
    Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let mut driver = driver_with(CyrillicLabel);
    let mut host = MockHost::default();
    driver.configured = true;
    driver
        .resume(&mut host, &dummy_window(320, 240), 1.0)
        .expect("resume");
    assert_eq!(
        host.atlas_changed, 0,
        "the resume itself uploads via `resumed`"
    );

    // The first frame draws Cyrillic text: the glyphs bake lazily, bump the
    // atlas version, and the driver must re-upload before presenting.
    assert!(frame(&mut driver, &mut host));
    assert_eq!(host.rendered, 1);
    assert!(
        host.atlas_changed >= 1,
        "newly baked glyphs must reach the host before the frame using them"
    );
}
