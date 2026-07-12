//! The Wayland backend: drives the compositor over our own wire protocol
//! ([`default_wayland_wire`]) instead of libwayland, presenting each window's Vulkan render as a
//! dmabuf (no `VK_KHR_wayland_surface`/swapchain). It connects, binds the globals the backend needs,
//! runs the `select_readable` event loop, and translates seat input, HiDPI scale, server-side
//! decoration, resize, clipboard, and the file dialog. The whole windowing backend now — libwayland
//! is gone.
#![cfg(target_os = "linux")]

use std::{
    cell::RefCell,
    collections::HashMap,
    os::{
        fd::{AsFd, BorrowedFd, OwnedFd},
        unix::net::UnixStream,
    },
    rc::Rc,
    sync::Arc,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, bail, ensure};
use default_draw::{DrawList, Vec2};
use default_host::{
    Clipboard, ClipboardItem, CursorIcon, EVENT_PACING_FALLBACK, FilePicker, FontAtlas, InputState,
    Phase, RESIZE_BORDER, RenderedFrame, ResizeEdge, SCROLL_PIXELS_PER_NOTCH, Surface, Waker,
    WaylandPresenter, WindowAction, WindowCommand, WindowConfig, WindowId, WindowManager,
    resize_edge_at,
};
use default_memory::Gpa;
use default_runner_linux as runner;
use default_wayland_wire::{Connection, DISPLAY_ID, RawMessage, protocol};
use runner::Runtime;

type WlConn = Connection<Gpa<'static>>;
type WlRaw = RawMessage<Gpa<'static>>;
type WlPointerEvent = protocol::wl_pointer::Event<Gpa<'static>>;
type WlKeyboardEvent = protocol::wl_keyboard::Event<Gpa<'static>>;
type WlCallbackEvent = protocol::wl_callback::Event<Gpa<'static>>;
use xkbcommon::xkb;

use crate::keymap;

/// `VK_FORMAT_B8G8R8A8_UNORM` ↔ DRM `XRGB8888` ('XR24') — the UI present format the renderer's
/// dmabuf images use, so the backend negotiates its modifiers.
const DRM_XRGB8888: u32 = 0x3432_5258;

/// Coroutine stack for a clipboard pipe-read frame, and a cap on a single paste (a selection source
/// is untrusted — bound how much it can stream into us).
const CLIPBOARD_STACK: usize = 64 * 1024;
const CLIPBOARD_MAX_BYTES: usize = 16 * 1024 * 1024;
/// How long a paste read waits for the (silent-able) selection owner before giving up.
const CLIPBOARD_READ_TIMEOUT: Duration = Duration::from_secs(5);

/// The compositor globals the backend binds at startup.
struct Globals {
    compositor: protocol::wl_compositor::WlCompositor,
    wm_base: protocol::xdg_wm_base::XdgWmBase,
    dmabuf: protocol::zwp_linux_dmabuf_v1::ZwpLinuxDmabufV1,
    /// Bound when advertised — input + scale arrive on these.
    seat: Option<protocol::wl_seat::WlSeat>,
    output: Option<protocol::wl_output::WlOutput>,
    /// Clipboard (selection) transport, when the compositor offers it.
    data_device_manager: Option<protocol::wl_data_device_manager::WlDataDeviceManager>,
    /// Cursor shape — so the pointer stays visible (+ themed) over our surface, when offered.
    cursor_shape_manager: Option<protocol::wp_cursor_shape_manager_v1::WpCursorShapeManagerV1>,
    /// Pointer lock (`set_pointer_lock`): confines+hides the cursor and feeds relative motion, for
    /// a camera/game UI. Needs both — the constraint to lock, the manager for the deltas.
    pointer_constraints: Option<protocol::zwp_pointer_constraints_v1::ZwpPointerConstraintsV1>,
    relative_pointer_manager:
        Option<protocol::zwp_relative_pointer_manager_v1::ZwpRelativePointerManagerV1>,
    /// Server-side window decorations (title bar), when the compositor offers them.
    decoration: Option<protocol::zxdg_decoration_manager_v1::ZxdgDecorationManagerV1>,
    /// Fractional scale + viewport: the buffer is rendered at a fractional physical size
    /// and `wp_viewport.set_destination` maps it back to the logical surface size. Preferred over the
    /// integer `wl_output.scale` path when both are advertised.
    fractional_manager:
        Option<protocol::wp_fractional_scale_manager_v1::WpFractionalScaleManagerV1>,
    viewporter: Option<protocol::wp_viewporter::WpViewporter>,
    /// The XRGB8888 dmabuf modifiers the compositor can import — intersected with the device's
    /// renderable set when the per-window `DmabufRenderer` is built.
    xrgb_modifiers: Vec<u64>,
}

/// The wire connection + runtime + bound globals — the root of the wire backend. Windows, input,
/// and the present loop hang off this as the phase progresses.
struct WireBackend {
    conn: WlConn,
    runtime: Runtime,
    globals: Globals,
}

impl WireBackend {
    /// Connects to the compositor (`$WAYLAND_DISPLAY`) and binds the globals the backend needs,
    /// adopting the caller's `runtime` (created up front so the app can pre-load resources on it
    /// before the window opens — thread-per-core: one runtime per UI thread).
    fn connect(runtime: Runtime) -> Result<Self> {
        let mut conn = Connection::connect_in(default_memory::Gpa::process())
            .context("connect to the Wayland compositor")?;
        let globals = bind_globals(&mut conn, &runtime)?;
        Ok(Self {
            conn,
            runtime,
            globals,
        })
    }
}

/// A self-contained smoke test of the dmabuf present path: connect, map an xdg toplevel, and present
/// `ui` (a static [`DrawList`]) through `presenter` (a [`WaylandPresenter`] — e.g. `DmabufGpu`) for
/// `duration`. Drives the present loop directly: render → wrap each slot's dmabuf in a `wl_buffer`
/// (cached per slot) → attach/commit + `wl_surface.frame`, reusing slots on `wl_buffer.release`. The
/// full interactive backend is [`run`]; this is the live GPU+wire integration / leak check.
pub fn present_demo(
    presenter: &mut dyn WaylandPresenter,
    atlas: &dyn FontAtlas,
    ui: &DrawList,
    width: u32,
    height: u32,
    scale: f32,
    duration: Duration,
) -> Result<()> {
    // Self-contained smoke test: it owns its runtime (the interactive `run` takes the app's).
    let runtime = Runtime::new().context("create the Linux runtime")?;
    let mut backend = WireBackend::connect(runtime)?;
    let window = WindowId(0);
    let WireBackend {
        conn,
        runtime,
        globals,
    } = &mut backend;
    let mut pending_commands: Vec<WindowCommand> = Vec::new();
    let mut next_id = 1;

    // Map an xdg toplevel and wait for the compositor to configure it.
    let surface = globals.compositor.create_surface(conn);
    let xdg_surface = globals.wm_base.get_xdg_surface(conn, surface);
    let toplevel = xdg_surface.get_toplevel(conn);
    toplevel.set_title(conn, "default-wayland (wire)");
    toplevel.set_app_id(conn, "default.wayland.wire");
    surface.commit(conn); // initial commit (no buffer) → the compositor configures us
    conn.flush()?;
    // Wait for the compositor to configure the window.
    let mut configured = false;
    let start_time = Instant::now();
    while !configured {
        ensure!(
            start_time.elapsed() < Duration::from_secs(5),
            "no xdg_surface.configure in demo"
        );
        if pump(runtime, conn)? == 0 {
            continue;
        }
        while let Some(msg) = conn.poll_message()? {
            if msg.object == globals.wm_base.id() {
                if let Some(protocol::xdg_wm_base::Event::Ping { serial }) =
                    protocol::xdg_wm_base::decode(conn, &msg, Gpa::process())
                {
                    globals.wm_base.pong(conn, serial);
                }
            } else if msg.object == xdg_surface.id() {
                if let Some(protocol::xdg_surface::Event::Configure { serial }) =
                    protocol::xdg_surface::decode(conn, &msg, Gpa::process())
                {
                    xdg_surface.ack_configure(conn, serial);
                    configured = true;
                }
            } else {
                check_fatal(conn, &msg)?;
            }
        }
        conn.flush()?;
    }

    // Build this window's dmabuf renderer (its modifiers ∩ the compositor's).
    presenter.resumed(window, width, height, &globals.xrgb_modifiers, atlas)?;

    // Present loop: a `wl_buffer` is cached per pool slot (rebuilt only when first seen).
    let mut buffers: HashMap<(u32, usize), protocol::wl_buffer::WlBuffer> = HashMap::new();
    let mut slot_of_buffer: HashMap<u32, (u32, usize)> = HashMap::new();
    let mut frame_cb: Option<protocol::wl_callback::WlCallback> = None;
    let mut awaiting = true; // render the first frame immediately
    let start = Instant::now();
    while start.elapsed() < duration {
        if pump(runtime, conn)? != 0 {
            while let Some(msg) = conn.poll_message()? {
                if msg.object == globals.wm_base.id() {
                    if let Some(protocol::xdg_wm_base::Event::Ping { serial }) =
                        protocol::xdg_wm_base::decode(conn, &msg, Gpa::process())
                    {
                        globals.wm_base.pong(conn, serial);
                    }
                } else if msg.object == xdg_surface.id() {
                    if let Some(protocol::xdg_surface::Event::Configure { serial }) =
                        protocol::xdg_surface::decode(conn, &msg, Gpa::process())
                    {
                        xdg_surface.ack_configure(conn, serial);
                    }
                } else if msg.object == toplevel.id() {
                    if matches!(
                        protocol::xdg_toplevel::decode(conn, &msg, Gpa::process()),
                        Some(protocol::xdg_toplevel::Event::Close { .. })
                    ) {
                        presenter.closed(window);
                        return Ok(());
                    }
                } else if frame_cb.is_some_and(|c| c.id() == msg.object) {
                    if is_done(protocol::wl_callback::decode(conn, &msg, Gpa::process())) {
                        awaiting = true;
                    }
                } else if let Some(&(pool_id, slot)) = slot_of_buffer.get(&msg.object) {
                    if matches!(
                        protocol::wl_buffer::decode(conn, &msg, Gpa::process()),
                        Some(protocol::wl_buffer::Event::Release { .. })
                    ) && presenter.released(window, pool_id, slot)
                        && let Some(buffer) = buffers.remove(&(pool_id, slot))
                    {
                        slot_of_buffer.remove(&buffer.id());
                        buffer.destroy(conn);
                    }
                } else {
                    check_fatal(conn, &msg)?;
                }
            }
        }
        let mut manager = WindowManager::new(&mut pending_commands, &mut next_id);
        if awaiting
            && let Some(rendered) = presenter.render(window, &mut manager, ui, scale, false)?
        {
            let buffer = wrap_buffer(
                conn,
                globals.dmabuf,
                &mut buffers,
                &mut slot_of_buffer,
                &rendered,
            )?;
            surface.attach(conn, buffer.id(), 0, 0);
            surface.damage_buffer(conn, 0, 0, width as i32, height as i32);
            frame_cb = Some(surface.frame(conn));
            surface.commit(conn);
            awaiting = false;
        }
        conn.flush()?;
    }
    presenter.closed(window);
    Ok(())
}

/// A socketpair the loop polls so a cross-thread [`Waker`] (e.g. the file-dialog portal replying
/// off the UI thread) can end a `select_readable` sleep. Mirrors the libwayland backend's `WakeFd`.
struct WakeSocket {
    sender: UnixStream,
    receiver: UnixStream,
}

impl WakeSocket {
    fn new() -> Result<Self> {
        let (sender, receiver) = UnixStream::pair().context("creating the wake socketpair")?;
        sender.set_nonblocking(true)?;
        receiver.set_nonblocking(true)?;
        Ok(Self { sender, receiver })
    }

    /// A `Send` closure that wakes the loop from any thread.
    fn notifier(&self) -> impl Fn() + Send + Sync + 'static {
        let sender = self.sender.try_clone().expect("clone the wake socket");
        move || {
            use std::io::Write;
            let _ = (&sender).write(&[1]);
        }
    }

    fn poll_fd(&self) -> BorrowedFd<'_> {
        self.receiver.as_fd()
    }

    /// Drains pending wakes; returns whether any byte was read (a waker fired).
    fn drain(&self) -> bool {
        use std::io::Read;
        let mut buffer = [0u8; 64];
        let mut any = false;
        let mut receiver = &self.receiver;
        while let Ok(n) = receiver.read(&mut buffer) {
            if n == 0 {
                break;
            }
            any = true;
        }
        any
    }
}

/// Per-window wire state: the UI [`Surface`], its xdg objects, scale/size, and its present
/// bookkeeping. The seat (input + clipboard) is shared across windows by [`run`].
/// Which window-management operations the compositor advertises via `xdg_toplevel.wm_capabilities`.
/// Per the protocol, if that event is never sent every capability is assumed available — hence the
/// all-`true` [`Default`]; a sent event replaces the set, so the parser starts from all-`false`.
#[derive(Clone, Copy)]
struct WindowCapabilities {
    maximize: bool,
    minimize: bool,
    fullscreen: bool,
}

impl Default for WindowCapabilities {
    fn default() -> Self {
        Self {
            maximize: true,
            minimize: true,
            fullscreen: true,
        }
    }
}

/// Whether an `xdg_toplevel.configure` `states` array (packed native-endian u32 flags) contains
/// `maximized` (value 1) — tells `ToggleMaximize` which way to flip.
fn states_maximized(states: &[u8]) -> bool {
    states
        .as_chunks::<4>()
        .0
        .iter()
        .any(|&bytes| u32::from_ne_bytes(bytes) == 1)
}

/// Parses an `xdg_toplevel.wm_capabilities` array (packed native-endian u32 enum values) into the
/// ops we gate. The event *replaces* the set, so an absent value means "unsupported" — hence the
/// all-`false` start (window_menu=1, maximize=2, fullscreen=3, minimize=4).
fn parse_wm_capabilities(capabilities: &[u8]) -> WindowCapabilities {
    let mut caps = WindowCapabilities {
        maximize: false,
        minimize: false,
        fullscreen: false,
    };
    for &bytes in capabilities.as_chunks::<4>().0 {
        match u32::from_ne_bytes(bytes) {
            2 => caps.maximize = true,
            3 => caps.fullscreen = true,
            4 => caps.minimize = true,
            _ => {}
        }
    }
    caps
}

/// Maps a [`ResizeEdge`] to the `xdg_toplevel.resize` edge code (`resize_edge` enum).
fn xdg_resize_edge(edge: ResizeEdge) -> u32 {
    match edge {
        ResizeEdge::Top => 1,
        ResizeEdge::Bottom => 2,
        ResizeEdge::Left => 4,
        ResizeEdge::TopLeft => 5,
        ResizeEdge::BottomLeft => 6,
        ResizeEdge::Right => 8,
        ResizeEdge::TopRight => 9,
        ResizeEdge::BottomRight => 10,
    }
}

/// Maps a [`ResizeEdge`] to the matching directional `wp_cursor_shape` value (so a borderless
/// window's resize border shows the right resize cursor on hover).
fn resize_cursor_shape(edge: ResizeEdge) -> u32 {
    match edge {
        ResizeEdge::Top => 19,         // n_resize
        ResizeEdge::Bottom => 22,      // s_resize
        ResizeEdge::Left => 25,        // w_resize
        ResizeEdge::Right => 18,       // e_resize
        ResizeEdge::TopLeft => 21,     // nw_resize
        ResizeEdge::TopRight => 20,    // ne_resize
        ResizeEdge::BottomLeft => 24,  // sw_resize
        ResizeEdge::BottomRight => 23, // se_resize
    }
}

/// Whether `w` may present a new frame now: true when no presented frame is in flight, or the
/// pending one's `wl_surface.frame` callback was lost (its `frame_deadline` passed). The gate that
/// paces input-driven renders to the compositor's frame callback.
fn frame_released(w: &WireWindow, now: Instant) -> bool {
    w.frame_cb.is_none() || w.frame_deadline.is_some_and(|d| now >= d)
}

/// Whether `w` should paint this iteration: it wants to (input / continuous animation / a pending
/// font sync) *and* isn't holding an already-presented frame — renders are paced to the
/// `wl_surface.frame` callback, so input coalesces to the frame rate instead of presenting per event.
/// A held frame whose callback was lost releases after `frame_deadline` (degrades to the clock rather
/// than freezing). Gates both the wake timeout and the actual render so they never disagree.
fn paints_now(w: &WireWindow, now: Instant) -> bool {
    w.resumed && (w.awaiting || w.continuous || w.surface.wants_redraw()) && frame_released(w, now)
}

struct WireWindow {
    id: WindowId,
    surface: Box<dyn Surface>,
    surf: protocol::wl_surface::WlSurface,
    xdg_surface: protocol::xdg_surface::XdgSurface,
    toplevel: protocol::xdg_toplevel::XdgToplevel,
    viewport: Option<protocol::wp_viewport::WpViewport>,
    fractional: Option<protocol::wp_fractional_scale_v1::WpFractionalScaleV1>,
    scale: f32,
    baked_scale: f32,
    /// `FontAtlas::atlas_version` last uploaded to the GPU. When a frame bakes a new glyph (a
    /// non-ASCII char like Cyrillic, or a non-primary face — ASCII is pre-baked into the initial
    /// upload) the version bumps and the atlas must be re-uploaded before drawing UVs that point at
    /// it; otherwise the glyph is in the CPU atlas but blank on the GPU. (The driver-based backends
    /// do this in `WindowDriver`; the wire loop must too.)
    uploaded_atlas: u64,
    logical_w: u32,
    logical_h: u32,
    pending_size: Option<(u32, u32)>,
    /// The compositor's last-configured maximized state (from `xdg_toplevel.configure` states) —
    /// drives `WindowAction::ToggleMaximize`.
    maximized: bool,
    /// Window-management operations the compositor advertises (`wm_capabilities`); gates the
    /// `Minimize`/`ToggleMaximize`/fullscreen requests so we never send an unsupported one.
    capabilities: WindowCapabilities,
    reconfigure: bool,
    awaiting: bool,
    /// Continuous-redraw flag (from the window config) — repaint every frame (a game/animation)
    /// rather than only on input/timer.
    continuous: bool,
    /// Whether the compositor draws decorations (`config.is_decorated()`). A borderless window
    /// (`false`) owns its own edge-resize: a left press in the resize border starts a system resize.
    decorated: bool,
    closed: bool,
    /// A timed redraw the surface asked for (animation tick / caret blink) — the loop wakes then.
    redraw_at: Option<Instant>,
    /// Tells the next `surface.frame` that the backend forced this frame (a timer fired / expose),
    /// not input — so the shell runs its update (advances animation) instead of skipping it.
    force_redraw: bool,
    last_frame: Instant,
    input: InputState,
    clipboard: WireClipboard,
    buffers: HashMap<(u32, usize), protocol::wl_buffer::WlBuffer>,
    slot_of_buffer: HashMap<u32, (u32, usize)>,
    /// The pending `wl_surface.frame` callback — set while a presented frame is in flight. The next
    /// render holds until it fires (frame pacing: input coalesces to the compositor's frame rate
    /// instead of presenting per event).
    frame_cb: Option<protocol::wl_callback::WlCallback>,
    frame_deadline: Option<Instant>,
    resumed: bool,
}

impl WireWindow {
    /// Maps an xdg toplevel for `surface` (objects + initial commit), pre-configure.
    fn map(
        conn: &mut WlConn,
        globals: &Globals,
        id: WindowId,
        surface: Box<dyn Surface>,
        config: &WindowConfig,
    ) -> Self {
        let logical = surface.initial_size();
        let surf = globals.compositor.create_surface(conn);
        let viewport = globals.viewporter.map(|v| v.get_viewport(conn, surf));
        let fractional = globals
            .fractional_manager
            .map(|m| m.get_fractional_scale(conn, surf));
        let xdg_surface = globals.wm_base.get_xdg_surface(conn, surf);
        let toplevel = xdg_surface.get_toplevel(conn);
        toplevel.set_title(conn, config.title());
        toplevel.set_app_id(
            conn,
            config.application_id().unwrap_or("default.wayland.wire"),
        );
        // Pick the decoration mode from the window config: a server-side title bar by default, or
        // client-side (1) for a borderless window (`decorations(false)`, e.g. an app that draws its
        // own title bar) so the compositor doesn't stack its own over it. 2 = `server_side`.
        if let Some(decoration) = globals.decoration {
            let mode = if config.is_decorated() { 2 } else { 1 };
            decoration
                .get_toplevel_decoration(conn, toplevel)
                .set_mode(conn, mode);
        }
        // Tell the compositor the UI's minimum size, so a resize can't shrink the window below it
        // and clip the content (the driver-based backends do the same via `set_min_size`).
        let min = surface.min_size();
        if min.x >= 1.0 || min.y >= 1.0 {
            toplevel.set_min_size(conn, min.x as i32, min.y as i32);
        }
        // Open fullscreen when the config asks for it (the runtime toggle is handled in the loop).
        if config.is_fullscreen() {
            toplevel.set_fullscreen(conn, 0);
        }
        surf.commit(conn);
        Self {
            id,
            surface,
            surf,
            xdg_surface,
            toplevel,
            viewport,
            fractional,
            scale: 1.0,
            baked_scale: 1.0,
            uploaded_atlas: 0,
            logical_w: logical.x.max(1.0) as u32,
            logical_h: logical.y.max(1.0) as u32,
            pending_size: None,
            maximized: false,
            capabilities: WindowCapabilities::default(),
            reconfigure: false,
            awaiting: true,
            continuous: config.is_continuous(),
            decorated: config.is_decorated(),
            closed: false,
            redraw_at: None,
            force_redraw: false,
            last_frame: Instant::now(),
            input: InputState::default(),
            clipboard: WireClipboard::default(),
            buffers: HashMap::new(),
            slot_of_buffer: HashMap::new(),
            frame_cb: None,
            frame_deadline: None,
            resumed: false,
        }
    }
}

/// The Wayland-native entry — drives one or more UI [`Surface`]s (Shells) over our wire
/// protocol, presenting each frame's `DrawList` through `presenter` (e.g. `DmabufGpu`). The seat
/// (pointer/keyboard input + clipboard) is shared; input routes to the focused window. Runs until
/// every window is closed.
pub fn run(
    runtime: Runtime,
    specs: Vec<(Box<dyn Surface>, WindowConfig)>,
    presenter: &mut dyn WaylandPresenter,
    file_dialog: Option<Arc<dyn FilePicker>>,
    waker: Option<Waker>,
) -> Result<()> {
    let mut backend = WireBackend::connect(runtime)?;
    let WireBackend {
        conn,
        runtime,
        globals,
    } = &mut backend;

    // The run-wide waker: a widget's off-thread work (the file-dialog portal) wakes the loop by
    // writing the socketpair the `select_readable` below also polls, so its reply is picked up
    // promptly instead of waiting for the next input event.
    let app_waker = waker.unwrap_or_default();
    let wake = WakeSocket::new()?;
    app_waker.arm(Box::new(wake.notifier()));

    // Make this runtime the thread-local `CURRENT` for the whole loop, so `default_runner_linux::spawn`
    // (free fn) schedules onto it — used by off-loop clipboard reads here and by the file-dialog
    // portal (`default_dbus::fulfill`). `select_readable` below drives those spawned frames. The
    // guard restores the previous `CURRENT` on return.
    let _enter = runtime.enter();

    // Shared seat state: input objects, the (seat-global) xkb keymap, the clipboard data device +
    // its tracked selection offer, the active copy source, and the latest input serial
    // (set_selection must cite one). Input is routed to the focused window.
    let pointer = globals.seat.map(|seat| seat.get_pointer(conn));
    let keyboard = globals.seat.map(|seat| seat.get_keyboard(conn));
    let data_device = globals
        .data_device_manager
        .zip(globals.seat)
        .map(|(manager, seat)| manager.get_data_device(conn, seat));
    // Cursor shape: the client must set a cursor on `wl_pointer.enter` or the compositor hides it.
    let cursor_device = globals
        .cursor_shape_manager
        .zip(pointer)
        .map(|(manager, pointer)| manager.get_pointer(conn, pointer));
    let xkb_context = xkb::Context::new(xkb::CONTEXT_NO_FLAGS);
    let mut xkb_state: Option<xkb::State> = None;
    // The keyboard's keymap arrives right after `get_keyboard` — *before* the per-window
    // `await_configure`, which would drop it as a non-xdg event. Without it `xkb_state` stays `None`,
    // so `key_get_utf8` is empty: a focused field then gets only edit-action keys (space, arrows),
    // never typed letters. Drain it now via a sync roundtrip so text translation is live from the
    // first keypress. (Auto-repeat is the compositor's — `key_state` 2 — so no repeat-info needed.)
    let mut serial: u32 = 0;
    let mut pointer_scroll = PointerScroll::default();
    let mut offers: HashMap<u32, (protocol::wl_data_offer::WlDataOffer, Vec<String>)> =
        HashMap::new();
    let mut selection: Option<(protocol::wl_data_offer::WlDataOffer, Vec<String>)> = None;
    let mut copy_source: Option<(protocol::wl_data_source::WlDataSource, ClipboardItem)> = None;
    let mut keyboard_focus: Option<usize> = None;
    let mut pointer_focus: Option<usize> = None;
    let mut pointer_enter_serial: u32 = 0; // the latest wl_pointer.enter serial (for set_shape)
    let mut cursor_shape: u32 = 0; // the shape currently set (0 = none yet), to avoid redundant sets
    // Pointer lock (camera/game UI): the active constraint + relative-motion source (kept while the
    // app wants the lock), plus `lock_engaged` — whether the compositor *currently* has the lock
    // active. A persistent lock disengages when an overlay/launcher (KDE's Super) steals focus and
    // re-engages on return (`zwp_locked_pointer.Unlocked`/`Locked`); the cursor is hidden only while
    // engaged, so it behaves normally over our window while the launcher is up.
    let mut locked_pointer: Option<protocol::zwp_locked_pointer_v1::ZwpLockedPointerV1> = None;
    let mut relative_pointer: Option<protocol::zwp_relative_pointer_v1::ZwpRelativePointerV1> =
        None;
    let mut lock_engaged = false;
    // Which window's surface the lock is on (the lock state is otherwise loop-global) — so closing
    // that window tears the lock down instead of leaving it stuck-engaged over the survivors.
    let mut lock_owner: Option<WindowId> = None;

    let mut pending_commands: Vec<WindowCommand> = Vec::new();
    let mut next_id = specs.len();

    // Map every window and bring its renderer up at the first configure.
    // Map every window and let them configure/resume inside the main loop.
    let mut windows: Vec<WireWindow> = Vec::new();
    for (index, (surface, config)) in specs.into_iter().enumerate() {
        let window = WireWindow::map(conn, globals, WindowId(index), surface, &config);
        windows.push(window);
    }
    conn.flush()?;

    loop {
        // Sleep until input/a waker, or the soonest window's timed redraw (animation tick / caret
        // blink) — or not at all if a window already needs rendering. `None` blocks until a fd wakes
        // us (fully idle: no animation, no pending frame).
        let now = Instant::now();
        let timeout = if windows.iter().any(|w| paints_now(w, now)) {
            Some(Duration::ZERO)
        } else {
            // The soonest of each window's timed redraw and its held-frame fallback, so the loop
            // wakes to paint even with no input.
            windows
                .iter()
                .flat_map(|w| [w.redraw_at, w.frame_deadline])
                .flatten()
                .map(|at| at.saturating_duration_since(now))
                .min()
        };
        let woke = runtime
            .select_readable(&[conn.as_fd(), wake.poll_fd()], timeout)
            .context("select_readable on the wl_display + wake fds")?;
        // Arm any window whose timed redraw is now due (force the shell's update so it advances), and
        // flip the caret of any focused window once its blink deadline passes.
        let now = Instant::now();
        for window in &mut windows {
            if window.redraw_at.is_some_and(|at| now >= at) {
                window.redraw_at = None;
                window.awaiting = true;
                window.force_redraw = true;
            }
        }
        // A waker fired (e.g. a daemon event or a file-dialog portal reply landed): re-render
        // every window so its widgets poll their pending results next frame. `force_redraw`
        // (→ `needs_redraw`) so the *shell* produces a fresh frame instead of skipping it as
        // idle — matching the Windows backend's `apply_wake`. Without it, a background wake
        // with no pointer/key input would render a stale frame.
        if wake.drain() {
            for window in &mut windows {
                window.awaiting = true;
                window.force_redraw = true;
            }
        }
        let has_data = if woke.is_some() {
            match conn.fill() {
                // The compositor closed the connection (logout/restart) — exit cleanly, like a
                // close of the last window, instead of busy-looping on a permanently-readable EOF.
                Ok(0) => return Ok(()),
                Ok(_) => true,
                // Only the wake fd was ready (no display data): not an error, just render.
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => false,
                Err(error) => return Err(error).context("reading the wl_display socket"),
            }
        } else {
            false
        };
        if has_data {
            while let Some(msg) = conn.poll_message()? {
                if msg.object == globals.wm_base.id() {
                    if let Some(protocol::xdg_wm_base::Event::Ping { serial }) =
                        protocol::xdg_wm_base::decode(conn, &msg, Gpa::process())
                    {
                        globals.wm_base.pong(conn, serial);
                    }
                } else if globals.output.is_some_and(|o| o.id() == msg.object) {
                    // Integer output scale — the fallback for windows with no fractional object,
                    // applied to all of them (single-output assumption).
                    if let Some(protocol::wl_output::Event::Scale { factor }) =
                        protocol::wl_output::decode(conn, &msg, Gpa::process())
                        && factor >= 1
                    {
                        for window in &mut windows {
                            if window.fractional.is_none() && factor as f32 != window.scale {
                                window.scale = factor as f32;
                                window.reconfigure = true;
                            }
                        }
                    }
                } else if pointer.is_some_and(|p| p.id() == msg.object) {
                    let event = protocol::wl_pointer::decode(conn, &msg, Gpa::process());
                    match &event {
                        Some(WlPointerEvent::Enter {
                            serial, surface, ..
                        }) => {
                            pointer_focus =
                                windows.iter().position(|w| w.surf.id() == surface.id());
                            pointer_enter_serial = *serial;
                            if lock_engaged {
                                // Re-entered while still logically locked: the compositor broke the
                                // lock for an overlay (KDE's launcher on Super) and re-engages it on
                                // return. Each enter resets the cursor, so re-hide it — otherwise it
                                // reappears even though the lock (and relative motion) is back.
                                if let Some(pointer) = pointer {
                                    pointer.set_cursor(conn, *serial, 0, 0, 0); // null surface = hidden
                                }
                            } else if let Some(device) = cursor_device {
                                // Make the cursor visible immediately (default arrow); the per-frame
                                // update below themes it from the focused window's requested cursor.
                                device.set_shape(conn, *serial, 1);
                                cursor_shape = 1;
                            }
                        }
                        Some(WlPointerEvent::Leave { .. }) => pointer_focus = None,
                        _ => {}
                    }
                    if let Some(i) = pointer_focus {
                        // Borderless edge-resize: a left press inside the resize border starts a
                        // compositor-driven resize (a `decorations(false)` window draws no border, so
                        // the wire backend owns this — the driver-based backends route the press
                        // through `resize_edge_at` the same way). Consume the press so it doesn't also
                        // reach the widgets.
                        if let Some(WlPointerEvent::Button {
                            button: 0x110,
                            state: 1,
                            serial: s,
                            ..
                        }) = &event
                            && !windows[i].decorated
                            // An interactive widget under the pointer (it requested a non-default
                            // cursor — e.g. a title-bar button) takes precedence over the edge-resize,
                            // so its click isn't swallowed by a border grab.
                            && windows[i].surface.cursor() == CursorIcon::Default
                            && let Some(seat) = globals.seat
                        {
                            let pos = windows[i].input.pointer();
                            let size =
                                Vec2::new(windows[i].logical_w as f32, windows[i].logical_h as f32);
                            if let Some(edge) = resize_edge_at(pos.x, pos.y, size, RESIZE_BORDER) {
                                windows[i]
                                    .toplevel
                                    .resize(conn, seat, *s, xdg_resize_edge(edge));
                                windows[i].awaiting = true;
                                continue;
                            }
                        }
                        feed_pointer(
                            &mut windows[i].input,
                            &mut serial,
                            &mut pointer_scroll,
                            event,
                        );
                        windows[i].awaiting = true;
                    }
                } else if relative_pointer.is_some_and(|r| r.id() == msg.object) {
                    // Unaccelerated motion deltas → `Input::raw_motion` (drives a camera, not the
                    // cursor/UI). The relative pointer reports motion whenever our surface has pointer
                    // focus, *independent* of the lock — so gate on `lock_engaged`: while an overlay
                    // disengaged the lock the cursor is free, and free motion must not move the camera.
                    if let Some(protocol::zwp_relative_pointer_v1::Event::RelativeMotion {
                        dx_unaccel,
                        dy_unaccel,
                        ..
                    }) = protocol::zwp_relative_pointer_v1::decode(conn, &msg, Gpa::process())
                        && lock_engaged
                        && let Some(i) = pointer_focus
                    {
                        windows[i]
                            .input
                            .relative_motion(dx_unaccel as f32, dy_unaccel as f32);
                        windows[i].awaiting = true;
                    }
                } else if locked_pointer.is_some_and(|l| l.id() == msg.object) {
                    // The compositor toggling the (persistent) lock as focus comes and goes — drive
                    // the cursor's visibility off the *actual* lock state, not just our intent.
                    match protocol::zwp_locked_pointer_v1::decode(conn, &msg, Gpa::process()) {
                        Some(protocol::zwp_locked_pointer_v1::Event::Locked { .. }) => {
                            lock_engaged = true;
                            if let Some(pointer) = pointer {
                                pointer.set_cursor(conn, pointer_enter_serial, 0, 0, 0); // hide
                            }
                        }
                        Some(protocol::zwp_locked_pointer_v1::Event::Unlocked { .. }) => {
                            // Focus stolen by an overlay: let the cursor be normal again. The next
                            // `wl_pointer.enter` over our window re-themes it (fresh serial).
                            lock_engaged = false;
                            cursor_shape = 0;
                        }
                        Some(_) => {}
                        None => {}
                    }
                } else if keyboard.is_some_and(|k| k.id() == msg.object) {
                    let event = protocol::wl_keyboard::decode(conn, &msg, Gpa::process());
                    // Pick the destination window for THIS event, then update focus. `Leave` must go
                    // to the window that *held* focus (so its held keys are released there), not the
                    // post-clear fallback; keymap/modifiers/repeat carry no focus, so they fall back
                    // to window 0 (they only touch the shared `xkb_state`).
                    let target = match &event {
                        Some(WlKeyboardEvent::Enter { surface, .. }) => {
                            keyboard_focus =
                                windows.iter().position(|w| w.surf.id() == surface.id());
                            keyboard_focus
                        }
                        Some(WlKeyboardEvent::Leave { .. }) => keyboard_focus.take(),
                        _ => keyboard_focus.or(Some(0)),
                    };
                    if let Some(i) = target.filter(|&i| i < windows.len()) {
                        feed_keyboard(
                            &mut windows[i].input,
                            &mut serial,
                            &xkb_context,
                            &mut xkb_state,
                            event,
                        );
                        windows[i].awaiting = true;
                    }
                } else if data_device.is_some_and(|d| d.id() == msg.object) {
                    match protocol::wl_data_device::decode(conn, &msg, Gpa::process()) {
                        // A new selection offer; its MIME types arrive next as `wl_data_offer.offer`.
                        Some(protocol::wl_data_device::Event::DataOffer { id }) => {
                            offers.insert(id.id(), (id, Vec::new()));
                        }
                        // The selection changed to `id` (0 = cleared); the rest are stale.
                        Some(protocol::wl_data_device::Event::Selection { id }) => {
                            // Destroy the offer we were holding + every non-selected one (server
                            // objects, `destroy` only — their ids are server-allocated, not ours).
                            if let Some((old, _)) = selection.take() {
                                old.destroy(conn);
                            }
                            let chosen = (id != 0).then(|| offers.remove(&id)).flatten();
                            for (_, (offer, _)) in offers.drain() {
                                offer.destroy(conn);
                            }
                            selection = chosen;
                        }
                        _ => {}
                    }
                } else if let Some((_, mimes)) = offers.get_mut(&msg.object) {
                    if let Some(protocol::wl_data_offer::Event::Offer { mime_type }) =
                        protocol::wl_data_offer::decode(conn, &msg, Gpa::process())
                    {
                        mimes.push(mime_type.to_string());
                    }
                } else if copy_source
                    .as_ref()
                    .is_some_and(|(s, _)| s.id() == msg.object)
                {
                    match protocol::wl_data_source::decode(conn, &msg, Gpa::process()) {
                        // Another client is reading our selection: write the content to its fd. Still
                        // a blocking write on the loop — a small text selection fits the pipe buffer
                        // and returns at once, so the freeze risk is only a huge payload with a
                        // slow/stalled reader. Off-loading it cleanly needs a `wait_writable` the `System`
                        // trait lacks today (the paste read uses `wait_readable`); follow-up.
                        Some(protocol::wl_data_source::Event::Send { mime_type, fd }) => {
                            if let Some((_, item)) = &copy_source
                                && item.mime == mime_type.as_str()
                            {
                                use std::io::Write;
                                let _ = std::fs::File::from(fd).write_all(&item.content);
                            }
                        }
                        // Our selection was superseded by another client's: destroy our source so the
                        // compositor stops sending to it (no stray fd-bearing `send` to desync us).
                        Some(protocol::wl_data_source::Event::Cancelled { .. }) => {
                            if let Some((source, _)) = copy_source.take() {
                                source.destroy(conn);
                            }
                        }
                        _ => {}
                    }
                } else if let Some(i) = windows
                    .iter()
                    .position(|w| w.xdg_surface.id() == msg.object)
                {
                    if let Some(protocol::xdg_surface::Event::Configure { serial }) =
                        protocol::xdg_surface::decode(conn, &msg, Gpa::process())
                    {
                        let window = &mut windows[i];
                        window.xdg_surface.ack_configure(conn, serial);
                        if !window.resumed {
                            let scale = window.scale;
                            window.surface.resume(scale)?;
                            presenter.resumed(
                                window.id,
                                physical(window.logical_w, scale),
                                physical(window.logical_h, scale),
                                &globals.xrgb_modifiers,
                                window.surface.atlas(),
                            )?;
                            window.uploaded_atlas = window.surface.atlas().atlas_version();
                            apply_scale(
                                conn,
                                window.surf,
                                window.viewport,
                                window.logical_w,
                                window.logical_h,
                                scale,
                            );
                            window.resumed = true;
                        }
                        // A new logical size from xdg_toplevel.configure → reconfigure on ack.
                        if let Some((w, h)) = window.pending_size.take()
                            && (w, h) != (window.logical_w, window.logical_h)
                        {
                            window.logical_w = w;
                            window.logical_h = h;
                            window.reconfigure = true;
                        }
                        window.awaiting = true;
                    }
                } else if let Some(i) = windows.iter().position(|w| w.toplevel.id() == msg.object) {
                    match protocol::xdg_toplevel::decode(conn, &msg, Gpa::process()) {
                        Some(protocol::xdg_toplevel::Event::Configure {
                            width: w,
                            height: h,
                            states,
                        }) => {
                            windows[i].maximized = states_maximized(&states);
                            // A non-zero size is the compositor's proposal; 0 means "you decide".
                            if w > 0 && h > 0 {
                                windows[i].pending_size = Some((w as u32, h as u32));
                            }
                        }
                        // The compositor may re-advertise its window-management capabilities at any
                        // time; the *initial* set is captured up front in `await_configure`.
                        Some(protocol::xdg_toplevel::Event::WmCapabilities { capabilities }) => {
                            windows[i].capabilities = parse_wm_capabilities(&capabilities);
                        }
                        Some(protocol::xdg_toplevel::Event::Close { .. }) => {
                            windows[i].closed = true
                        }
                        _ => {}
                    }
                } else if let Some(i) = windows
                    .iter()
                    .position(|w| w.fractional.is_some_and(|f| f.id() == msg.object))
                {
                    // Fractional scale: `preferred_scale` is the scale × 120 (e.g. 180 = 1.5×).
                    if let Some(protocol::wp_fractional_scale_v1::Event::PreferredScale {
                        scale: preferred,
                    }) = protocol::wp_fractional_scale_v1::decode(conn, &msg, Gpa::process())
                    {
                        let preferred = preferred as f32 / 120.0;
                        if preferred > 0.0 && preferred != windows[i].scale {
                            windows[i].scale = preferred;
                            windows[i].reconfigure = true;
                        }
                    }
                } else if let Some(i) = windows
                    .iter()
                    .position(|w| w.frame_cb.is_some_and(|c| c.id() == msg.object))
                {
                    if is_done(protocol::wl_callback::decode(conn, &msg, Gpa::process())) {
                        // The one-shot callback is spent; forget its id before the server recycles it
                        // (via `delete_id` → `free_id`) so a reused id can't false-match this branch.
                        windows[i].frame_cb = None;
                        windows[i].frame_deadline = None;
                        windows[i].awaiting = true;
                    }
                } else if let Some((i, p, s)) = windows
                    .iter()
                    .enumerate()
                    .find_map(|(i, w)| w.slot_of_buffer.get(&msg.object).map(|&(p, s)| (i, p, s)))
                {
                    if matches!(
                        protocol::wl_buffer::decode(conn, &msg, Gpa::process()),
                        Some(protocol::wl_buffer::Event::Release { .. })
                    ) {
                        if presenter.released(windows[i].id, p, s)
                            && let Some(buffer) = windows[i].buffers.remove(&(p, s))
                        {
                            windows[i].slot_of_buffer.remove(&buffer.id());
                            buffer.destroy(conn);
                        }
                        // A slot freed up — re-render so a frame dropped under slot pressure (all
                        // slots were in flight, `render` returned `None`) is retried.
                        windows[i].awaiting = true;
                    }
                } else {
                    check_fatal(conn, &msg)?;
                }
            }
        }
        // Per-window: rebuild on reconfigure, then render + run the clipboard intents.
        for window in &mut windows {
            if window.reconfigure {
                window.reconfigure = false;
                let scale = window.scale;
                // Re-bake the font only when the scale changed (a resize keeps it).
                let scale_changed = scale != window.baked_scale;
                if scale_changed {
                    window.surface.rescale(scale)?;
                    window.baked_scale = scale;
                }
                presenter.resized(
                    window.id,
                    physical(window.logical_w, scale),
                    physical(window.logical_h, scale),
                    &globals.xrgb_modifiers,
                )?;
                if scale_changed {
                    presenter.atlas_changed(window.id, window.surface.atlas())?;
                    window.uploaded_atlas = window.surface.atlas().atlas_version();
                }
                apply_scale(
                    conn,
                    window.surf,
                    window.viewport,
                    window.logical_w,
                    window.logical_h,
                    scale,
                );
                window.awaiting = true;
            }
            // Whether a reactive frame actually runs this iteration. The shell's one-shot requests
            // below (file dialog, fullscreen, window action, pointer lock) are only freshly set during
            // that frame and must be read exactly once — reading them every loop iteration re-applies
            // a stale request (e.g. ToggleMaximize toggles dozens of times per click as each configure
            // wakes the loop), so they're all gated on `rendered`.
            let rendered = paints_now(window, now);
            if rendered {
                let mut manager = WindowManager::new(&mut pending_commands, &mut next_id);
                render_window(
                    conn,
                    globals,
                    presenter,
                    &mut manager,
                    window,
                    &mut Seat {
                        data_device,
                        serial: &mut serial,
                        selection: &selection,
                        copy_source: &mut copy_source,
                        waker: &app_waker,
                    },
                )?;
            }
            // A widget asked to open a file dialog this frame: hand it to the fulfiller (the portal
            // opens it off-thread, delivers the result through the request's handle, and wakes us).
            if rendered
                && let Some(request) = window.surface.take_file_dialog_request()
                && let Some(picker) = &file_dialog
            {
                picker.fulfill(request, Some(app_waker.clone()));
            }

            // A fullscreen toggle (`set_fullscreen`): the compositor replies with a configure at the
            // new size, handled by the resize path. `0` lets it pick the output. Going fullscreen is
            // gated on the advertised capability; leaving it is always allowed.
            if rendered && let Some(want) = window.surface.fullscreen_request() {
                if want && window.capabilities.fullscreen {
                    window.toplevel.set_fullscreen(conn, 0);
                } else if !want {
                    window.toplevel.unset_fullscreen(conn);
                }
            }

            // Window-management actions from a client-side title bar (e.g. company draws its own
            // buttons): forward to the compositor. Move/Resize begin an interactive grab keyed to a
            // recent input serial; Minimize/ToggleMaximize are gated on `wm_capabilities`; Close ends
            // this window. (The Windows backend routes these through `perform_window_actions`.)
            if rendered && let Some(action) = window.surface.window_action() {
                match action {
                    WindowAction::Move => {
                        if let Some(seat) = globals.seat {
                            window.toplevel.r#move(conn, seat, serial);
                        }
                    }
                    WindowAction::Resize(edge) => {
                        if let Some(seat) = globals.seat {
                            window
                                .toplevel
                                .resize(conn, seat, serial, xdg_resize_edge(edge));
                        }
                    }
                    WindowAction::Minimize => {
                        if window.capabilities.minimize {
                            window.toplevel.set_minimized(conn);
                        }
                    }
                    WindowAction::ToggleMaximize => {
                        if window.capabilities.maximize {
                            if window.maximized {
                                window.toplevel.unset_maximized(conn);
                            } else {
                                window.toplevel.set_maximized(conn);
                            }
                        }
                    }
                    WindowAction::Close => window.closed = true,
                }
            }

            // A pointer-lock toggle (`set_pointer_lock`, for a camera/game UI): confine + hide the
            // cursor and start unaccelerated relative motion, or release and restore.
            if rendered
                && let Some(want) = window.surface.pointer_lock_request()
                && let Some(pointer) = pointer
            {
                if want && locked_pointer.is_none() {
                    if let (Some(constraints), Some(rel_mgr)) = (
                        globals.pointer_constraints,
                        globals.relative_pointer_manager,
                    ) {
                        // Lifetime 2 = persistent: the lock holds until we destroy it.
                        let lock = constraints.lock_pointer(conn, window.surf, pointer, 0, 2);
                        // Hint where the (now-hidden) cursor should reappear on unlock — its lock-time
                        // position — so the compositor warps it back there instead of jumping it to
                        // wherever it confined the pointer. Double-buffered, so commit it.
                        let pos = window.input.pointer();
                        lock.set_cursor_position_hint(conn, pos.x as f64, pos.y as f64);
                        window.surf.commit(conn);
                        locked_pointer = Some(lock);
                        relative_pointer = Some(rel_mgr.get_relative_pointer(conn, pointer));
                        pointer.set_cursor(conn, pointer_enter_serial, 0, 0, 0); // null surface = hidden
                        lock_engaged = true;
                        lock_owner = Some(window.id);
                    }
                } else if !want && locked_pointer.is_some() {
                    if let Some(lock) = locked_pointer.take() {
                        lock.destroy(conn);
                    }
                    if let Some(rel) = relative_pointer.take() {
                        rel.destroy(conn);
                    }
                    lock_engaged = false;
                    lock_owner = None;
                    cursor_shape = 0; // force the theming below to restore the cursor
                }
            }
        }

        // Theme the cursor from the pointer-focused window's requested icon (the enter handler
        // already made it visible with the default shape). Skipped while the pointer is locked — the

        let pending = std::mem::take(&mut pending_commands);
        for command in pending {
            match command {
                WindowCommand::Open {
                    id,
                    surface,
                    config,
                } => {
                    let window = WireWindow::map(conn, globals, id, surface, &config);
                    windows.push(window);
                }
                WindowCommand::Close(id) => {
                    if let Some(pos) = windows.iter().position(|w| w.id == id) {
                        windows[pos].closed = true;
                    }
                }
            }
        }
        // cursor stays hidden then.
        if let (Some(device), Some(i)) = (cursor_device, pointer_focus)
            && !lock_engaged
        {
            // A borderless window's resize border shows the matching resize cursor; elsewhere the
            // shell's requested icon.
            // The resize border shows its resize cursor only where the shell isn't already asking for
            // a specific cursor — an interactive widget (non-default cursor) keeps its own, so a
            // title-bar button doesn't flash the resize arrow.
            let ui_cursor = windows[i].surface.cursor();
            let edge = (!windows[i].decorated && ui_cursor == CursorIcon::Default)
                .then(|| {
                    let pos = windows[i].input.pointer();
                    let size = Vec2::new(windows[i].logical_w as f32, windows[i].logical_h as f32);
                    resize_edge_at(pos.x, pos.y, size, RESIZE_BORDER)
                })
                .flatten();
            let shape = match edge {
                Some(edge) => resize_cursor_shape(edge),
                None => shape_of(ui_cursor),
            };
            if shape != cursor_shape {
                device.set_shape(conn, pointer_enter_serial, shape);
                cursor_shape = shape;
            }
        }

        // Drop closed windows; exit once none remain.
        let mut i = 0;
        while i < windows.len() {
            if windows[i].closed {
                let window = windows.remove(i);
                // If this window held the pointer lock, tear it down before its surface goes —
                // otherwise lock_engaged stays stuck (cursor hidden on the survivors, free motion
                // driving the camera) and the lock/relative-pointer objects leak.
                if lock_owner == Some(window.id) {
                    if let Some(lock) = locked_pointer.take() {
                        lock.destroy(conn);
                    }
                    if let Some(rel) = relative_pointer.take() {
                        rel.destroy(conn);
                    }
                    lock_engaged = false;
                    lock_owner = None;
                    cursor_shape = 0;
                }
                // Release the compositor's `wl_buffer` refs first so the dmabuf memory can be
                // reclaimed once the renderer's images go, then tear down the wire objects
                // children-before-parents. (`wl_callback`/`frame_cb` has no destroy — its id is
                // recycled via `wl_display.delete_id`.)
                for (_, buffer) in window.buffers {
                    buffer.destroy(conn);
                }
                presenter.closed(window.id);
                if let Some(viewport) = window.viewport {
                    viewport.destroy(conn);
                }
                if let Some(fractional) = window.fractional {
                    fractional.destroy(conn);
                }
                window.toplevel.destroy(conn);
                window.xdg_surface.destroy(conn);
                window.surf.destroy(conn);
                if keyboard_focus == Some(i) {
                    keyboard_focus = None;
                } else if let Some(idx) = &mut keyboard_focus
                    && *idx > i
                {
                    *idx -= 1;
                }
                if pointer_focus == Some(i) {
                    pointer_focus = None;
                } else if let Some(idx) = &mut pointer_focus
                    && *idx > i
                {
                    *idx -= 1;
                }
            } else {
                i += 1;
            }
        }
        if windows.is_empty() {
            return Ok(());
        }
        conn.flush()?;
    }
}

/// The shared seat's clipboard state, threaded into [`render_window`] to run copy/paste intents.
struct Seat<'a> {
    data_device: Option<protocol::wl_data_device::WlDataDevice>,
    serial: &'a mut u32,
    selection: &'a Option<(protocol::wl_data_offer::WlDataOffer, Vec<String>)>,
    copy_source: &'a mut Option<(protocol::wl_data_source::WlDataSource, ClipboardItem)>,
    /// Wakes the loop when an off-loop clipboard read frame finishes (so `take_paste` is polled).
    waker: &'a Waker,
}

/// Renders `window`'s frame, then executes its deferred clipboard intents against the shared `seat`.
fn render_window(
    conn: &mut WlConn,
    globals: &Globals,
    presenter: &mut dyn WaylandPresenter,
    windows: &mut WindowManager,
    window: &mut WireWindow,
    seat: &mut Seat,
) -> Result<()> {
    window.awaiting = false;
    let now = Instant::now();
    let dt = now.duration_since(window.last_frame).as_secs_f32();
    window.last_frame = now;
    // Re-sync the UI fonts (a no-op unless the font registry changed) — this clears the pending-sync
    // that `wants_redraw` folds in (else it stays set and busy-loops the repaint), and a registry
    // change re-bakes the atlas → the version check below re-uploads it. Mirrors `WindowDriver`.
    // Re-sync the UI fonts (a no-op unless the font registry changed) — re-bakes changed faces in
    // place and clears the pending-sync that `wants_redraw` folds in (else it would never settle); a
    // re-bake bumps the atlas version, picked up by the re-upload check below. Mirrors `WindowDriver`.
    window.surface.sync_fonts(window.scale)?;
    let mut frame_input = window.input.take_frame(dt);
    // A timer/expose-forced frame tells the shell to run its update (advance animation), not skip.
    frame_input.needs_redraw = window.force_redraw;
    window.force_redraw = false;
    let mut screenshot = false;
    let produced = window.surface.frame(
        Vec2::new(window.logical_w as f32, window.logical_h as f32),
        &frame_input,
        &mut window.clipboard,
        &mut screenshot,
    );
    // Glyphs baked during the frame changed the atlas (e.g. a non-ASCII char like Cyrillic, baked
    // lazily — ASCII is pre-baked into the initial upload). Re-upload it before drawing a list whose
    // UVs point at it, else the new glyph sits in the CPU atlas but draws blank. Mirrors the
    // `WindowDriver` step the driver-based backends run.
    if produced {
        let atlas_version = window.surface.atlas().atlas_version();
        if atlas_version != window.uploaded_atlas {
            presenter.atlas_changed(window.id, window.surface.atlas())?;
            window.uploaded_atlas = atlas_version;
        }
    }
    if produced
        && let Some(rendered) = presenter.render(
            window.id,
            windows,
            window.surface.painted(),
            window.scale,
            screenshot,
        )?
    {
        let buffer = wrap_buffer(
            conn,
            globals.dmabuf,
            &mut window.buffers,
            &mut window.slot_of_buffer,
            &rendered,
        )?;
        window.surf.attach(conn, buffer.id(), 0, 0);
        window.surf.damage_buffer(
            conn,
            0,
            0,
            physical(window.logical_w, window.scale) as i32,
            physical(window.logical_h, window.scale) as i32,
        );
        window.frame_cb = Some(window.surf.frame(conn));
        // Hold the next render until this frame's callback fires (pacing), with a fallback so a lost
        // callback can't freeze the window.
        window.frame_deadline = Some(now + EVENT_PACING_FALLBACK);
        window.surf.commit(conn);
    }
    // The clipboard intents the UI recorded during `surface.frame` (deferred so the `Clipboard`
    // trait need not hold the wire `WlConn`).
    if let Some(item) = window.clipboard.pending_copy.take()
        && let (Some(device), Some(manager)) = (seat.data_device, globals.data_device_manager)
    {
        let source = manager.create_data_source(conn);
        source.offer(conn, &item.mime);
        device.set_selection(conn, source.id(), *seat.serial);
        // Destroy the previous source: it is dead now, and leaving it alive lets the compositor send
        // `wl_data_source.send` (with an fd) to an object we no longer match — which would desync the
        // inbound fd FIFO (the fd never gets popped).
        if let Some((old, _)) = seat.copy_source.replace((source, item)) {
            old.destroy(conn);
        }
    }
    if let Some(wanted) = window.clipboard.pending_paste.take()
        && let Some((offer, available)) = seat.selection
    {
        let offer = *offer;
        // Prefer a requested MIME the offer provides; otherwise its first.
        let chosen = wanted
            .iter()
            .find(|w| available.contains(w))
            .map(|w| w.to_string())
            .or_else(|| available.first().map(|w| w.to_string()));
        if let Some(mime) = chosen
            && let Ok((reader, writer)) = std::io::pipe()
        {
            // Hand the compositor the write end, then read the selection OFF the loop: a spawned
            // frame parks on the pipe (`wait_readable`) so a slow/large/silent owner never freezes
            // the UI thread (which still has to pong `xdg_wm_base.ping`). The bytes land in the
            // shared `paste_result`; the waker re-renders so the next `take_paste` collects them.
            offer.receive(conn, &mime, OwnedFd::from(writer));
            conn.flush()?;
            let read_fd = OwnedFd::from(reader);
            let result = window.clipboard.paste_result.clone();
            let waker = seat.waker.clone();
            runner::spawn(CLIPBOARD_STACK, move |system| {
                let mut file = std::fs::File::from(read_fd);
                let mut content = Vec::new();
                let mut buf = [0u8; 4096];
                // Loop ends when the owner goes silent (`Ok(false)` timeout) or errors; readable
                // (io_uring POLLIN) means the read below returns at once (data or EOF).
                // SAFETY: `file` owns the descriptor throughout this loop, and each stream token
                // is used only by the synchronous wait before the next iteration.
                while let Ok(true) = system.wait_readable(
                    unsafe { runner::Stream::from_borrowed_fd(file.as_fd()) },
                    CLIPBOARD_READ_TIMEOUT,
                ) {
                    match std::io::Read::read(&mut file, &mut buf) {
                        Ok(0) => break, // EOF: the whole selection is read
                        Ok(n) => {
                            content.extend_from_slice(&buf[..n]);
                            if content.len() >= CLIPBOARD_MAX_BYTES {
                                break;
                            }
                        }
                        Err(_) => break,
                    }
                }
                *result.borrow_mut() = Some(ClipboardItem { mime, content });
                waker.wake();
            });
        }
    }
    // Schedule the surface's next timed redraw (animation tick / caret blink), so the loop wakes for
    // it even with no input. (Continuous `wants_redraw` animation is paced by the frame callback:
    // each produced frame requests one, whose `done` re-arms `awaiting`.)
    window.redraw_at = window.surface.redraw_after().map(|after| now + after);
    Ok(())
}

/// Records the UI's clipboard intents during `surface.frame`; the event loop in `run` then
/// executes them against the wire (it owns the `WlConn` + the data device).
#[derive(Default)]
struct WireClipboard {
    /// A copy the UI requested this frame (becomes the `wl_data_source` selection).
    pending_copy: Option<ClipboardItem>,
    /// A paste the UI requested (preferred MIME types, in order).
    pending_paste: Option<Vec<String>>,
    /// Where a completed paste lands — shared with the off-loop read frame the backend spawns
    /// (single-threaded runtime, so `Rc` suffices); `take_paste` collects it on a later frame.
    paste_result: Rc<RefCell<Option<ClipboardItem>>>,
}
impl Clipboard for WireClipboard {
    fn set(&mut self, item: ClipboardItem) {
        self.pending_copy = Some(item);
    }
    fn request_paste(&mut self, mimes: &[&str]) {
        self.pending_paste = Some(mimes.iter().map(|m| m.to_string()).collect());
    }
    fn take_paste(&mut self) -> Option<ClipboardItem> {
        self.paste_result.borrow_mut().take()
    }
}

/// Wraps slot `rendered.slot`'s dmabuf in a `wl_buffer` (one `add` per memory plane), caching one
/// per slot — the per-slot `wl_buffer` is rebuilt only the first time the slot is presented.
fn wrap_buffer(
    conn: &mut WlConn,
    dmabuf: protocol::zwp_linux_dmabuf_v1::ZwpLinuxDmabufV1,
    buffers: &mut HashMap<(u32, usize), protocol::wl_buffer::WlBuffer>,
    slot_of_buffer: &mut HashMap<u32, (u32, usize)>,
    rendered: &RenderedFrame,
) -> Result<protocol::wl_buffer::WlBuffer> {
    if let Some(&buffer) = buffers.get(&(rendered.pool_id, rendered.slot)) {
        return Ok(buffer);
    }
    let params = dmabuf.create_params(conn);
    for (plane, layout) in rendered.planes.iter().enumerate() {
        params.add(
            conn,
            rendered
                .fd
                .try_clone_to_owned()
                .context("dup the dmabuf fd")?,
            plane as u32,
            layout.offset,
            layout.stride,
            (rendered.modifier >> 32) as u32,
            rendered.modifier as u32,
        );
    }
    let buffer = params.create_immed(
        conn,
        rendered.width as i32,
        rendered.height as i32,
        DRM_XRGB8888,
        0,
    );
    // The params object is single-use; destroy it now (the `wl_buffer` outlives it).
    params.destroy(conn);
    buffers.insert((rendered.pool_id, rendered.slot), buffer);
    slot_of_buffer.insert(buffer.id(), (rendered.pool_id, rendered.slot));
    Ok(buffer)
}

/// Translates a decoded `wl_pointer` event into the per-frame [`InputState`] (motion, buttons,
/// scroll). The pointer coords are surface-local logical pixels.
/// Per-frame scroll bookkeeping: which axes already got a high-res `axis_value120` this pointer
/// frame, so the paired low-res `axis` (a redundant duplicate for a wheel) is dropped instead of
/// double-counted. Reset on `wl_pointer.frame`.
#[derive(Default)]
struct PointerScroll {
    v120_vertical: bool,
    v120_horizontal: bool,
}

fn feed_pointer(
    input: &mut InputState,
    serial: &mut u32,
    scroll: &mut PointerScroll,
    event: Option<WlPointerEvent>,
) {
    match event {
        Some(
            WlPointerEvent::Enter {
                surface_x,
                surface_y,
                ..
            }
            | WlPointerEvent::Motion {
                surface_x,
                surface_y,
                ..
            },
        ) => input.motion(surface_x as f32, surface_y as f32),
        // The compositor teleported the pointer (wl_pointer v11) — e.g. our `set_cursor_position_hint`
        // warp on lock release. Track the position without a delta (not a user move).
        Some(WlPointerEvent::Warp {
            surface_x,
            surface_y,
        }) => input.warp(surface_x as f32, surface_y as f32),
        Some(WlPointerEvent::Button {
            serial: s,
            button,
            state,
            ..
        }) => {
            *serial = s; // a recent serial for clipboard set_selection
            // Linux input-event button codes; `state` 1 = pressed.
            let pressed = state == 1;
            match button {
                0x110 => input.left(pressed),   // BTN_LEFT
                0x111 => input.right(pressed),  // BTN_RIGHT
                0x112 => input.middle(pressed), // BTN_MIDDLE
                _ => {}
            }
        }
        // High-res wheel (wl_pointer v8+): `value120` is in 1/120 of a notch. Normalize to the same
        // logical pixels-per-notch as the other backends so scroll feel matches. axis 0 = vertical,
        // 1 = horizontal; positive is down/right.
        Some(WlPointerEvent::AxisValue120 { axis: 0, value120 }) => {
            scroll.v120_vertical = true;
            input.scroll(0.0, -(value120 as f32 / 120.0 * SCROLL_PIXELS_PER_NOTCH));
        }
        Some(WlPointerEvent::AxisValue120 { value120, .. }) => {
            scroll.v120_horizontal = true;
            input.scroll(value120 as f32 / 120.0 * SCROLL_PIXELS_PER_NOTCH, 0.0);
        }
        // Low-res / continuous axis. For a wheel this duplicates the `value120` above (skip it); for a
        // touchpad no `value120` is sent and this continuous value is already in logical pixels.
        Some(WlPointerEvent::Axis { axis: 0, value, .. }) => {
            if !std::mem::take(&mut scroll.v120_vertical) {
                input.scroll(0.0, -(value as f32));
            }
        }
        Some(WlPointerEvent::Axis { value, .. }) => {
            if !std::mem::take(&mut scroll.v120_horizontal) {
                input.scroll(value as f32, 0.0);
            }
        }
        Some(WlPointerEvent::Frame {}) => *scroll = PointerScroll::default(),
        _ => {}
    }
}

/// Translates a decoded `wl_keyboard` event into the per-frame [`InputState`], using C
/// libxkbcommon for the keymap fd → keysym/text translation. `keymap.rs` supplies the pure
/// keysym/evdev → [`KeyCode`](default_host::KeyCode) mappers. Auto-repeat is the compositor's
/// (`key_state` 2 = repeated, wl_keyboard v10+), surfaced as [`Phase::Repeat`].
fn feed_keyboard(
    input: &mut InputState,
    serial: &mut u32,
    context: &xkb::Context,
    state: &mut Option<xkb::State>,
    event: Option<WlKeyboardEvent>,
) {
    match event {
        // format 1 = `WL_KEYBOARD_KEYMAP_FORMAT_XKB_V1`.
        Some(WlKeyboardEvent::Keymap {
            format: 1,
            fd,
            size,
        }) => match load_xkb(context, fd, size) {
            Ok(loaded) => *state = Some(loaded),
            Err(error) => tracing::warn!(?error, "failed to load the xkb keymap"),
        },
        Some(WlKeyboardEvent::Key {
            serial: s,
            key,
            state: pressed,
            ..
        }) => {
            *serial = s; // a recent serial for clipboard set_selection
            // `key_state`: 1 = pressed, 2 = repeated (the compositor's own auto-repeat, wl_keyboard
            // v10+), else released.
            let phase = match pressed {
                1 => Phase::Down,
                2 => Phase::Repeat,
                _ => Phase::Up,
            };
            let physical = keymap::keycode_from_evdev(key);
            // The xkb keycode is the evdev keycode + 8.
            let (logical, text) = match state.as_ref() {
                Some(state) => {
                    let xkb_key = xkb::Keycode::new(key + 8);
                    let logical = keymap::keycode_from_keysym(state.key_get_one_sym(xkb_key).raw());
                    (logical, state.key_get_utf8(xkb_key))
                }
                None => (None, String::new()),
            };
            let text = (!text.is_empty()).then_some(text);
            input.key(physical, logical, phase, text.as_deref());
        }
        Some(WlKeyboardEvent::Modifiers {
            mods_depressed,
            mods_latched,
            mods_locked,
            group,
            ..
        }) => {
            if let Some(state) = state.as_mut() {
                state.update_mask(mods_depressed, mods_latched, mods_locked, 0, 0, group);
            }
        }
        // Keyboard focus left this surface; its real key releases go elsewhere, so drop the held set.
        Some(WlKeyboardEvent::Leave { .. }) => input.release_held_keys(),
        _ => {}
    }
}

/// Reads the compositor's keymap from `fd` (a memfd of `size` bytes, NUL-terminated) and compiles
/// it into an xkb [`State`](xkb::State). Seeks to 0 first — the dup'd fd shares the sender's offset.
fn load_xkb(context: &xkb::Context, fd: std::os::fd::OwnedFd, size: u32) -> Result<xkb::State> {
    use std::io::{Read, Seek, SeekFrom};
    let mut file = std::fs::File::from(fd);
    file.seek(SeekFrom::Start(0))
        .context("seek the keymap fd")?;
    let mut bytes = vec![0u8; size as usize];
    file.read_exact(&mut bytes).context("read the keymap fd")?;
    let text = String::from_utf8_lossy(&bytes)
        .trim_end_matches('\0')
        .to_string();
    let keymap = xkb::Keymap::new_from_string(
        context,
        text,
        xkb::KEYMAP_FORMAT_TEXT_V1,
        xkb::KEYMAP_COMPILE_NO_FLAGS,
    )
    .context("compile the xkb keymap")?;
    Ok(xkb::State::new(&keymap))
}

/// Maps the UI's requested [`CursorIcon`] to a `wp_cursor_shape_device_v1` shape value.
fn shape_of(icon: CursorIcon) -> u32 {
    match icon {
        CursorIcon::Default => 1,
        CursorIcon::Pointer => 4,
        CursorIcon::Text => 9,
        CursorIcon::ResizeEw => 26,
        CursorIcon::ResizeNs => 27,
    }
}

/// Physical pixels for a `logical` extent at `scale` (rounded, at least 1).
fn physical(logical: u32, scale: f32) -> u32 {
    (logical as f32 * scale).round().max(1.0) as u32
}

/// Maps the physical-pixel buffer back onto the logical surface size: through `wp_viewport`
/// (the fractional path) when present, else `wl_surface.set_buffer_scale` (integer scales only).
fn apply_scale(
    conn: &mut WlConn,
    surf: protocol::wl_surface::WlSurface,
    viewport: Option<protocol::wp_viewport::WpViewport>,
    logical_w: u32,
    logical_h: u32,
    scale: f32,
) {
    match viewport {
        Some(viewport) => viewport.set_destination(conn, logical_w as i32, logical_h as i32),
        None => surf.set_buffer_scale(conn, scale.round() as i32),
    }
}

/// Enumerates the registry and binds `wl_compositor` / `xdg_wm_base` / `zwp_linux_dmabuf_v1`
/// (required) plus `wl_seat` / `wl_output` (optional), collecting the compositor's XRGB8888 dmabuf
/// modifiers via the v3 `format`/`modifier` events (a two-sync roundtrip so they aren't dropped).
fn bind_globals(conn: &mut WlConn, runtime: &Runtime) -> Result<Globals> {
    let display = protocol::wl_display::WlDisplay(DISPLAY_ID);
    let registry = display.get_registry(conn);
    let initial = display.sync(conn);
    conn.flush().context("flush the registry request")?;

    let mut compositor = None;
    let mut wm_base = None;
    let mut dmabuf: Option<protocol::zwp_linux_dmabuf_v1::ZwpLinuxDmabufV1> = None;
    let mut seat = None;
    let mut output = None;
    let mut decoration = None;
    let mut fractional_manager = None;
    let mut viewporter = None;
    let mut data_device_manager = None;
    let mut cursor_shape_manager = None;
    let mut pointer_constraints = None;
    let mut relative_pointer_manager = None;
    let mut modifiers = Vec::new();
    // dmabuf v4+: formats/modifiers arrive via a feedback object (the legacy `format`/`modifier`
    // events are deprecated). Read the shared (format, modifier) table once, then resolve each
    // tranche's u16 indices into it. Wait for both the registry enum (`globals_done`) and the
    // feedback's `done` (`feedback_done`).
    let mut feedback: Option<protocol::zwp_linux_dmabuf_feedback_v1::ZwpLinuxDmabufFeedbackV1> =
        None;
    let mut format_table: Vec<(u32, u64)> = Vec::new();
    let mut globals_done = false;
    let mut feedback_done = false;
    let mut done = false;
    let start = Instant::now();
    while !done {
        ensure!(
            start.elapsed() < Duration::from_secs(5),
            "binding the compositor globals timed out"
        );
        if pump(runtime, conn)? == 0 {
            continue;
        }
        while let Some(msg) = conn.poll_message()? {
            if msg.object == registry.id() {
                if let Some(protocol::wl_registry::Event::Global {
                    name,
                    interface,
                    version,
                }) = protocol::wl_registry::decode(conn, &msg, Gpa::process())
                {
                    bind_global(
                        conn,
                        registry,
                        name,
                        &interface,
                        version,
                        &mut compositor,
                        &mut wm_base,
                        &mut dmabuf,
                        &mut seat,
                        &mut output,
                        &mut decoration,
                        &mut fractional_manager,
                        &mut viewporter,
                        &mut data_device_manager,
                        &mut cursor_shape_manager,
                        &mut pointer_constraints,
                        &mut relative_pointer_manager,
                    );
                    // Once the dmabuf is bound, ask for its default feedback (the v4+ replacement for
                    // the format/modifier events).
                    if let Some(dmabuf) = dmabuf
                        && feedback.is_none()
                    {
                        feedback = Some(dmabuf.get_default_feedback(conn));
                    }
                }
            } else if Some(msg.object) == feedback.map(|f| f.id()) {
                match protocol::zwp_linux_dmabuf_feedback_v1::decode(conn, &msg, Gpa::process()) {
                    // The shared (format, modifier) table — 16 bytes/entry (u32 format, 4 pad,
                    // u64 modifier). Read at offset 0 (pread; the fd's offset is shared with the peer).
                    Some(protocol::zwp_linux_dmabuf_feedback_v1::Event::FormatTable {
                        fd,
                        size,
                    }) => {
                        let file = std::fs::File::from(fd);
                        let mut buf = vec![0u8; (size as usize).min(16 * 1024 * 1024)];
                        std::os::unix::fs::FileExt::read_exact_at(&file, &mut buf, 0)
                            .context("read the dmabuf format table")?;
                        format_table = buf
                            .as_chunks::<16>()
                            .0
                            .iter()
                            .map(|e| {
                                (
                                    u32::from_ne_bytes(e[0..4].try_into().unwrap()),
                                    u64::from_ne_bytes(e[8..16].try_into().unwrap()),
                                )
                            })
                            .collect();
                    }
                    // A tranche's formats: u16 indices into the table. Keep the XRGB8888 modifiers
                    // (the table is guaranteed sent before any tranche referencing it).
                    Some(protocol::zwp_linux_dmabuf_feedback_v1::Event::TrancheFormats {
                        indices,
                    }) => {
                        for &chunk in indices.as_chunks::<2>().0 {
                            let idx = u16::from_ne_bytes(chunk) as usize;
                            if let Some(&(format, modifier)) = format_table.get(idx)
                                && format == DRM_XRGB8888
                            {
                                modifiers.push(modifier);
                            }
                        }
                    }
                    Some(protocol::zwp_linux_dmabuf_feedback_v1::Event::Done { .. }) => {
                        feedback_done = true;
                    }
                    Some(_) => {}
                    _ => {}
                }
            } else if msg.object == initial.id()
                && is_done(protocol::wl_callback::decode(conn, &msg, Gpa::process()))
            {
                globals_done = true;
            } else {
                check_fatal(conn, &msg)?;
            }
            done = globals_done && feedback_done;
        }
        conn.flush().context("flush during global binding")?;
    }

    // The same modifier can appear in several tranches; the feedback object is done with.
    modifiers.sort_unstable();
    modifiers.dedup();
    if let Some(feedback) = feedback {
        feedback.destroy(conn);
    }

    Ok(Globals {
        compositor: compositor.context("compositor lacks wl_compositor")?,
        wm_base: wm_base.context("compositor lacks xdg_wm_base")?,
        dmabuf: dmabuf.context("compositor lacks zwp_linux_dmabuf_v1")?,
        seat,
        output,
        decoration,
        fractional_manager,
        viewporter,
        data_device_manager,
        cursor_shape_manager,
        pointer_constraints,
        relative_pointer_manager,
        xrgb_modifiers: modifiers,
    })
}

/// Binds one advertised global into the matching slot (at the version we generated bindings for).
#[allow(clippy::too_many_arguments)]
fn bind_global(
    conn: &mut WlConn,
    registry: protocol::wl_registry::WlRegistry,
    name: u32,
    interface: &str,
    version: u32,
    compositor: &mut Option<protocol::wl_compositor::WlCompositor>,
    wm_base: &mut Option<protocol::xdg_wm_base::XdgWmBase>,
    dmabuf: &mut Option<protocol::zwp_linux_dmabuf_v1::ZwpLinuxDmabufV1>,
    seat: &mut Option<protocol::wl_seat::WlSeat>,
    output: &mut Option<protocol::wl_output::WlOutput>,
    decoration: &mut Option<protocol::zxdg_decoration_manager_v1::ZxdgDecorationManagerV1>,
    fractional_manager: &mut Option<
        protocol::wp_fractional_scale_manager_v1::WpFractionalScaleManagerV1,
    >,
    viewporter: &mut Option<protocol::wp_viewporter::WpViewporter>,
    data_device_manager: &mut Option<protocol::wl_data_device_manager::WlDataDeviceManager>,
    cursor_shape_manager: &mut Option<protocol::wp_cursor_shape_manager_v1::WpCursorShapeManagerV1>,
    pointer_constraints: &mut Option<protocol::zwp_pointer_constraints_v1::ZwpPointerConstraintsV1>,
    relative_pointer_manager: &mut Option<
        protocol::zwp_relative_pointer_manager_v1::ZwpRelativePointerManagerV1,
    >,
) {
    match interface {
        "wl_compositor" if compositor.is_none() => {
            let v = version.min(protocol::wl_compositor::VERSION);
            *compositor = Some(protocol::wl_compositor::WlCompositor(
                registry.bind(conn, name, interface, v),
            ));
        }
        "xdg_wm_base" if wm_base.is_none() => {
            let v = version.min(protocol::xdg_wm_base::VERSION);
            *wm_base = Some(protocol::xdg_wm_base::XdgWmBase(
                registry.bind(conn, name, interface, v),
            ));
        }
        "zwp_linux_dmabuf_v1" if dmabuf.is_none() => {
            let v = version.min(protocol::zwp_linux_dmabuf_v1::VERSION);
            *dmabuf = Some(protocol::zwp_linux_dmabuf_v1::ZwpLinuxDmabufV1(
                registry.bind(conn, name, interface, v),
            ));
        }
        "wl_seat" if seat.is_none() => {
            let v = version.min(protocol::wl_seat::VERSION);
            *seat = Some(protocol::wl_seat::WlSeat(
                registry.bind(conn, name, interface, v),
            ));
        }
        "wl_output" if output.is_none() => {
            let v = version.min(protocol::wl_output::VERSION);
            *output = Some(protocol::wl_output::WlOutput(
                registry.bind(conn, name, interface, v),
            ));
        }
        "zxdg_decoration_manager_v1" if decoration.is_none() => {
            let v = version.min(protocol::zxdg_decoration_manager_v1::VERSION);
            *decoration = Some(
                protocol::zxdg_decoration_manager_v1::ZxdgDecorationManagerV1(
                    registry.bind(conn, name, interface, v),
                ),
            );
        }
        "wp_fractional_scale_manager_v1" if fractional_manager.is_none() => {
            let v = version.min(protocol::wp_fractional_scale_manager_v1::VERSION);
            *fractional_manager = Some(
                protocol::wp_fractional_scale_manager_v1::WpFractionalScaleManagerV1(
                    registry.bind(conn, name, interface, v),
                ),
            );
        }
        "wp_viewporter" if viewporter.is_none() => {
            let v = version.min(protocol::wp_viewporter::VERSION);
            *viewporter = Some(protocol::wp_viewporter::WpViewporter(
                registry.bind(conn, name, interface, v),
            ));
        }
        "wl_data_device_manager" if data_device_manager.is_none() => {
            let v = version.min(protocol::wl_data_device_manager::VERSION);
            *data_device_manager = Some(protocol::wl_data_device_manager::WlDataDeviceManager(
                registry.bind(conn, name, interface, v),
            ));
        }
        "wp_cursor_shape_manager_v1" if cursor_shape_manager.is_none() => {
            let v = version.min(protocol::wp_cursor_shape_manager_v1::VERSION);
            *cursor_shape_manager = Some(
                protocol::wp_cursor_shape_manager_v1::WpCursorShapeManagerV1(
                    registry.bind(conn, name, interface, v),
                ),
            );
        }
        "zwp_pointer_constraints_v1" if pointer_constraints.is_none() => {
            let v = version.min(protocol::zwp_pointer_constraints_v1::VERSION);
            *pointer_constraints = Some(
                protocol::zwp_pointer_constraints_v1::ZwpPointerConstraintsV1(
                    registry.bind(conn, name, interface, v),
                ),
            );
        }
        "zwp_relative_pointer_manager_v1" if relative_pointer_manager.is_none() => {
            let v = version.min(protocol::zwp_relative_pointer_manager_v1::VERSION);
            *relative_pointer_manager = Some(
                protocol::zwp_relative_pointer_manager_v1::ZwpRelativePointerManagerV1(
                    registry.bind(conn, name, interface, v),
                ),
            );
        }
        _ => {}
    }
}

fn is_done(event: Option<WlCallbackEvent>) -> bool {
    matches!(event, Some(WlCallbackEvent::Done { .. }))
}

/// Surfaces a `wl_display.error` as a hard error (a protocol violation is fatal).
fn check_fatal(conn: &mut WlConn, msg: &WlRaw) -> Result<()> {
    if msg.object == DISPLAY_ID {
        match protocol::wl_display::decode(conn, msg, Gpa::process()) {
            Some(protocol::wl_display::Event::Error { code, message, .. }) => {
                anyhow::bail!("wl_display.error code={code}: {message}");
            }
            // The server freed a client-allocated id (a destroyed source/buffer/params, or a fired
            // frame callback) — recycle it so ids don't grow unbounded.
            Some(protocol::wl_display::Event::DeleteId { id }) => conn.free_id(id),
            Some(_) => {}
            None => {}
        }
    }
    Ok(())
}

/// Waits for the connection to be readable (≤200ms) and reads one batch; `Ok(0)` = timeout tick (the
/// caller re-checks its deadline / does idle work). Errors if the peer closed the connection (EOF) or
/// the socket faulted, so callers exit instead of busy-looping or panicking.
fn pump(runtime: &Runtime, conn: &mut WlConn) -> Result<usize> {
    if runtime
        .select_readable(&[conn.as_fd()], Some(Duration::from_millis(200)))
        .context("select_readable on the wl_display fd")?
        .is_none()
    {
        return Ok(0);
    }
    match conn.fill() {
        Ok(0) => bail!("the Wayland compositor closed the connection"),
        Ok(n) => Ok(n),
        Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => Ok(0),
        Err(error) => Err(error).context("reading the wl_display socket"),
    }
}

#[cfg(test)]
#[path = "wire_backend_test.rs"]
mod wire_backend_test;
