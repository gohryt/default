//! The desktop seam between a windowing backend and a UI, with **no UI dependency**.
//! A backend (`default-wayland`/`default-windows`) owns the native windows + event
//! loop and drives a [`WindowDriver`](crate::WindowDriver) per window; the driver
//! turns input into frames through a [`Surface`] (the UI's per-window producer) and
//! presents them through a [`Host`] (the renderer). A UI framework supplies the
//! `Surface`; a renderer supplies the `Host`. Neither names the other.

// The dmabuf present seam is Linux-only (`std::os::fd` + Wayland); see `WaylandPresenter`.
#[cfg(target_os = "linux")]
use std::os::fd::BorrowedFd;
use std::time::Duration;

use anyhow::Result;
use default_draw::{DrawList, Vec2};

use crate::{
    Clipboard, CursorIcon, FileDialogRequest, FontAtlas, Input, Window, WindowAction, WindowConfig,
    WindowId,
};

/// A UI's per-window frame producer — what a [`WindowDriver`](crate::WindowDriver)
/// drives. The UI framework implements it (bundling its scene/widget tree, its font,
/// and the font registry); the driver owns the pacing/lifecycle around it and never
/// names the UI's concrete types. The font is the surface's own — `frame` takes no
/// font, and the atlas is handed to the renderer through [`atlas`](Self::atlas).
pub trait Surface {
    /// Bakes the font for `scale` and prepares to produce frames. Called once the
    /// native window is configured.
    fn resume(&mut self, scale: f32) -> Result<()>;

    /// Re-bakes the font for a new HiDPI `scale`.
    fn rescale(&mut self, scale: f32) -> Result<()>;

    /// Reconciles a runtime font-registry change (re-bake the changed faces in
    /// place), once per frame before [`frame`](Self::frame).
    fn sync_fonts(&mut self, scale: f32) -> Result<()>;

    /// The glyph atlas, for the renderer to (re-)upload — see [`FontAtlas`].
    fn atlas(&self) -> &dyn FontAtlas;

    /// Builds this frame's draw list at `window` size from `input` (using its own
    /// font); returns whether a frame was produced (`false` = nothing changed, the
    /// driver skips). `screenshot` is set if a capture was requested. The list is
    /// then read via [`painted`](Self::painted) — split so the driver can borrow the
    /// [`atlas`](Self::atlas) (to re-upload) between building and presenting.
    fn frame(
        &mut self,
        window: Vec2,
        input: &Input,
        clipboard: &mut dyn Clipboard,
        screenshot: &mut bool,
    ) -> bool;

    /// The draw list the last [`frame`](Self::frame) produced — valid only after it
    /// returned `true`.
    fn painted(&self) -> &DrawList;

    /// A timed redraw the surface asked for (a fixed-cadence animation step).
    fn redraw_after(&self) -> Option<Duration>;

    /// The cursor the surface wants shown.
    fn cursor(&self) -> CursorIcon;

    /// Whether a focusable element holds keyboard focus (drives caret blink).
    fn is_focused(&self) -> bool;

    /// Whether the surface wants another frame regardless of input.
    fn wants_redraw(&self) -> bool;

    /// A window-management request a widget made (move/resize/minimize/…).
    fn window_action(&self) -> Option<WindowAction>;

    /// A fullscreen state change the surface requested.
    fn fullscreen_request(&self) -> Option<bool>;

    /// A pointer-lock state change the surface requested.
    fn pointer_lock_request(&self) -> Option<bool>;

    /// The minimum window size the surface needs.
    fn min_size(&self) -> Vec2;

    /// The initial logical window size to open at.
    fn initial_size(&self) -> Vec2;

    /// A native file dialog a widget asked to open this frame, for the backend to
    /// fulfill off-thread.
    fn take_file_dialog_request(&mut self) -> Option<FileDialogRequest>;
}

/// A boxed surface is itself a surface (delegates through the box), so a backend
/// holds one `WindowDriver<Box<dyn Surface>>` type for both its startup windows and
/// any opened at runtime — whatever UI framework produced them.
impl Surface for Box<dyn Surface> {
    fn resume(&mut self, scale: f32) -> Result<()> {
        (**self).resume(scale)
    }
    fn rescale(&mut self, scale: f32) -> Result<()> {
        (**self).rescale(scale)
    }
    fn sync_fonts(&mut self, scale: f32) -> Result<()> {
        (**self).sync_fonts(scale)
    }
    fn atlas(&self) -> &dyn FontAtlas {
        (**self).atlas()
    }
    fn frame(
        &mut self,
        window: Vec2,
        input: &Input,
        clipboard: &mut dyn Clipboard,
        screenshot: &mut bool,
    ) -> bool {
        (**self).frame(window, input, clipboard, screenshot)
    }
    fn painted(&self) -> &DrawList {
        (**self).painted()
    }
    fn redraw_after(&self) -> Option<Duration> {
        (**self).redraw_after()
    }
    fn cursor(&self) -> CursorIcon {
        (**self).cursor()
    }
    fn is_focused(&self) -> bool {
        (**self).is_focused()
    }
    fn wants_redraw(&self) -> bool {
        (**self).wants_redraw()
    }
    fn window_action(&self) -> Option<WindowAction> {
        (**self).window_action()
    }
    fn fullscreen_request(&self) -> Option<bool> {
        (**self).fullscreen_request()
    }
    fn pointer_lock_request(&self) -> Option<bool> {
        (**self).pointer_lock_request()
    }
    fn min_size(&self) -> Vec2 {
        (**self).min_size()
    }
    fn initial_size(&self) -> Vec2 {
        (**self).initial_size()
    }
    fn take_file_dialog_request(&mut self) -> Option<FileDialogRequest> {
        (**self).take_file_dialog_request()
    }
}

/// What the windowing backend cannot do itself: present a frame and react to the
/// window lifecycle (set up, resize, tear down a GPU backend). Every callback is
/// tagged with its [`WindowId`], so one host drives several windows (a
/// single-window run is the one-element case). An error from any method ends the
/// loop. The atlas crosses as a [`FontAtlas`], so the host never names the UI font.
pub trait Host {
    /// Window `window` is ready: build its renderer from `surface` and upload the
    /// `atlas`. The first call is where a shared GPU context is created.
    fn resumed(&mut self, window: WindowId, surface: &Window, atlas: &dyn FontAtlas) -> Result<()>;

    /// Window `window` was resized to `width`x`height` physical pixels.
    fn resized(&mut self, window: WindowId, width: u32, height: u32) -> Result<()>;

    /// Window `window`'s font atlas changed — a HiDPI re-bake, or newly (lazily)
    /// baked glyphs; re-upload it. Always called before the `render` that needs it.
    fn atlas_changed(&mut self, window: WindowId, atlas: &dyn FontAtlas) -> Result<()>;

    /// Present one UI frame for `window` (`scale` is its HiDPI factor); `windows`
    /// lets the host open/close windows at runtime. Returns whether the frame
    /// reached the display — `false` (e.g. a swapchain out of date on resize,
    /// rebuilt for next time) keeps the frame requested for a retry and paces
    /// nothing.
    fn render(
        &mut self,
        window: WindowId,
        windows: &mut WindowManager,
        frame: &DrawList,
        scale: f32,
        screenshot: bool,
    ) -> Result<bool>;

    /// Whether a `render` for `window` would present promptly. Per-window, so one
    /// busy (occluded, vsync-starved) window never stalls its siblings' frames.
    fn ready(&mut self, window: WindowId) -> bool {
        let _ = window;
        true
    }

    /// Starts display-event frame pacing for `window`. Per-window: each window's
    /// pacer waits on its own swapchain.
    fn start_frame_pacing(
        &mut self,
        window: WindowId,
        notify: Box<dyn Fn() + Send + Sync>,
    ) -> bool {
        let _ = (window, notify);
        false
    }

    /// Window `window` was closed and is about to be dropped — release its
    /// per-window GPU resources. The run ends when the last window closes.
    fn closed(&mut self, window: WindowId) -> Result<()> {
        let _ = window;
        Ok(())
    }
}

/// The Wayland-native **dmabuf present** seam: the alternative to [`Host`] for the
/// `default-wayland` wire backend, which owns the compositor connection and presents a rendered
/// dmabuf itself (no `VK_KHR_wayland_surface`/swapchain — that needs libwayland). The renderer (a
/// GPU crate's glue) draws the UI into an exportable dmabuf and returns its handle + layout; the
/// backend wraps that in a `wl_buffer` and attaches it. Like [`Host`], it names no UI or wire types.
/// Linux-only (the dmabuf fd is `std::os::fd`; Wayland is Linux).
#[cfg(target_os = "linux")]
pub trait WaylandPresenter {
    /// Window `window` is ready at `width`×`height` physical pixels: build its dmabuf renderer (a
    /// pool whose modifier is the device's renderable set ∩ the compositor's `modifiers`) and
    /// upload the `atlas`. The first call is where a shared GPU context is created.
    fn resumed(
        &mut self,
        window: WindowId,
        width: u32,
        height: u32,
        modifiers: &[u64],
        atlas: &dyn FontAtlas,
    ) -> Result<()>;

    /// Window `window` was resized — rebuild its dmabuf pool at the new size.
    fn resized(
        &mut self,
        window: WindowId,
        width: u32,
        height: u32,
        modifiers: &[u64],
    ) -> Result<()>;

    /// Re-upload `window`'s font atlas (a HiDPI re-bake or newly baked glyphs). Always called
    /// before the `render` that needs it.
    fn atlas_changed(&mut self, window: WindowId, atlas: &dyn FontAtlas) -> Result<()>;

    /// Render one UI `frame` for `window` (`scale` is its HiDPI factor) into a free dmabuf slot,
    /// returning the slot's handle + layout — or `None` when every slot is still held by the
    /// compositor (skip the frame; retry after the next [`released`](Self::released)). The backend
    /// wraps the slot in a `wl_buffer` (caching one per slot) and attaches it. When `screenshot`
    /// is set, the presenter also captures the rendered frame to disk.
    fn render(
        &mut self,
        window: WindowId,
        windows: &mut WindowManager,
        frame: &DrawList,
        scale: f32,
        screenshot: bool,
    ) -> Result<Option<RenderedFrame<'_>>>;

    /// The compositor released `window`'s slot-`slot` `wl_buffer` (from `pool_id`).
    /// Returns `true` if the pool is retired and the backend should destroy the `wl_buffer`.
    fn released(&mut self, window: WindowId, pool_id: u32, slot: usize) -> bool;

    /// Window `window` closed — release its per-window GPU resources.
    fn closed(&mut self, window: WindowId);
}

/// A dmabuf the [`WaylandPresenter`] rendered, for the backend to wrap in a `wl_buffer`
/// (`zwp_linux_dmabuf_v1`: one `add` per plane, then `create_immed`).
#[cfg(target_os = "linux")]
pub struct RenderedFrame<'a> {
    /// Which pool this frame belongs to, incremented on resize to avoid caching collisions.
    pub pool_id: u32,
    /// Which pool slot was rendered — stable across frames, so the backend caches one `wl_buffer`
    /// per slot and re-attaches it (rather than rebuilding it every frame).
    pub slot: usize,
    /// The dmabuf fd (a borrow; the backend dups it per plane for `add`).
    pub fd: BorrowedFd<'a>,
    pub modifier: u64,
    pub planes: &'a [PlaneLayout],
    pub width: u32,
    pub height: u32,
}

/// One memory plane's layout in an exported dmabuf (a tiled modifier can have several).
#[cfg(target_os = "linux")]
pub struct PlaneLayout {
    pub offset: u32,
    pub stride: u32,
}

/// A command queued by the host through a [`WindowManager`], applied by the
/// backend's runner after the host callback returns. Backend-facing: the backend
/// drains and executes these.
pub enum WindowCommand {
    Open {
        id: WindowId,
        /// The new window's frame producer — built by the UI framework's glue.
        surface: Box<dyn Surface>,
        config: WindowConfig,
    },
    Close(WindowId),
}

/// Handed to [`Host::render`] so the host can open and close windows at runtime.
/// Opening returns a [`WindowId`] immediately; the window itself appears next frame
/// (the host's `resumed`/`render` are then called for it). Closing tears the window
/// down next frame (`closed` is called).
pub struct WindowManager<'a> {
    commands: &'a mut Vec<WindowCommand>,
    next_id: &'a mut usize,
}

impl<'a> WindowManager<'a> {
    /// Wraps the backend's command queue and id counter for one `render` callback.
    /// Backend-facing.
    pub fn new(commands: &'a mut Vec<WindowCommand>, next_id: &'a mut usize) -> Self {
        Self { commands, next_id }
    }

    /// Opens a new window for `surface` with `config`; returns its stable id.
    pub fn open(&mut self, surface: Box<dyn Surface>, config: WindowConfig) -> WindowId {
        let id = WindowId(*self.next_id);
        *self.next_id += 1;
        self.commands.push(WindowCommand::Open {
            id,
            surface,
            config,
        });
        id
    }

    /// Requests that window `id` be closed.
    pub fn close(&mut self, id: WindowId) {
        self.commands.push(WindowCommand::Close(id));
    }
}
