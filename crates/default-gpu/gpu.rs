//! The platform-neutral half of the GPU glue: [`GpuHost`], a reusable [`Host`]
//! that presents a [`default_2d::Shell`] with the Vulkan renderer (one shared
//! [`RenderContext`], a [`WindowRenderer`] per window). It speaks only the
//! `default_2d::host` seam and `raw-window-handle`, so it knows nothing of
//! Wayland/Win32; the per-platform crates add only the `run_gpu*` one-liners.
//!
//! An app that drives the renderer (a 3D scene, an offscreen viewport, RTT
//! layers) implements the small [`Scene`] trait and runs with `run_gpu_scene`
//! instead of reimplementing [`Host`] — `GpuHost` keeps the shared context,
//! renderers, atlas uploads, readiness probe, pacing and teardown.

mod panel;
pub use panel::{Layer, Viewport};
// The dmabuf present glue for the Wayland-native wire backend. Linux-only.
#[cfg(target_os = "linux")]
mod dmabuf_gpu;

use std::{collections::HashMap, rc::Rc};

use anyhow::Result;
use default_2d::{
    Font, FontAtlas, Host, Input, Layout, Shell, Window, WindowId, WindowManager,
    reactive::{
        Adapt, Canvas, Handled, LayoutView, UpdateCx, Widget, canvas, canvas_input,
        dynamic_layout_view, embed, panels,
    },
};
use default_draw::{DrawList, Rect};
use default_vulkan::{MemoryAllocator, RenderContext, Renderer, WindowRenderer};
#[cfg(target_os = "linux")]
pub use dmabuf_gpu::DmabufGpu;

/// A 2D overlay drawn over a scene-root window's 3D scene each frame — the HUD of
/// the 3D-with-2D-overlay shape (`hud(list, panel_area, font)`).
type Hud = Rc<dyn Fn(&mut DrawList, Rect, &Font)>;

/// The reactive widget behind [`scene_root_shell`] / [`scene_root_with_hud`]: it
/// forwards each frame's raw [`Input`] to the shared [`Viewport`] handle (so the
/// paired [`Scene`] drives its own camera) and draws the optional 2D `hud`
/// overlay. The app writes no widget — the window's root *is* the scene.
struct ViewportRoot<T> {
    view: Viewport<T>,
    hud: Hud,
    layout: Layout,
}

impl<T: 'static> Widget for ViewportRoot<T> {
    type View = LayoutView<Self>;

    fn view(&self) -> Self::View {
        let view = self.view.clone();
        let hud = Rc::clone(&self.hud);
        let layout = self.layout.clone();
        dynamic_layout_view(
            0,
            move || Ok(layout.clone()),
            panels().panel(
                "viewport",
                canvas(move |list, area, font| {
                    // In the direct path `compose` draws nothing (no offscreen image); it
                    // still reports the panel size. The `hud` is the 2D overlay the
                    // renderer composites over the scene (empty = a pure-3D root).
                    view.compose(area, list);
                    hud(list, area, font);
                }),
            ),
        )
    }

    fn tick(&mut self, input: &Input, cx: &mut UpdateCx) {
        // A full-window 3D root is always engaged — no sibling 2D widgets gate it.
        // Forward raw input + keep asking for frames while unsized or streaming.
        self.view.set_input(input.clone());
        self.view.set_engaged(true);
        if self.view.needs_redraw() {
            cx.request_redraw();
        }
    }
}

/// Builds a [`Shell`] whose whole content is a 3D scene viewport — the
/// **root-as-content** sugar: the window's
/// root *is* the scene, full-window, with no hand-written viewport widget.
/// `layout` supplies the window's initial size; `view` is the shared handle the
/// paired [`Scene`] reads its input + panel size from. Run the result with
/// `run_gpu_scene` and [`GpuHost::with_scene`] holding a clone of `view`.
pub fn scene_root_shell<T: 'static>(layout: Layout, view: Viewport<T>) -> Shell {
    scene_root_with_hud(layout, view, |_, _, _| {})
}

/// Like [`scene_root_shell`], plus a 2D **overlay** (HUD) drawn over the 3D scene
/// each frame via `hud(list, area, font)` — the *3D-with-2D-overlay* app shape.
/// The scene renders directly into the swapchain; the HUD composites on top.
pub fn scene_root_with_hud<T: 'static>(
    layout: Layout,
    view: Viewport<T>,
    hud: impl Fn(&mut DrawList, Rect, &Font) + 'static,
) -> Shell {
    Shell::reactive(ViewportRoot {
        view,
        hud: Rc::new(hud),
        layout,
    })
}

/// The reactive root for [`scene_root_over`]: it renders a full 2D `overlay`
/// widget over the 3D scene (via [`embed`], so the overlay owns its own state and
/// floating panels) and forwards each frame's raw [`Input`] to the shared
/// [`Viewport`] handle so the paired [`Scene`] drives its camera.
struct OverlayRoot<W, T> {
    overlay: W,
    view: Viewport<T>,
}

impl<W: Widget, T: 'static> Widget for OverlayRoot<W, T> {
    type View = Adapt<Self, W, W::View>;

    fn view(&self) -> Self::View {
        embed(|root: &mut Self| &mut root.overlay, &self.overlay)
    }

    fn tick(&mut self, input: &Input, cx: &mut UpdateCx) {
        // Store this frame's input and disengage; the `scene_panel` re-engages in
        // the pointer pass if the pointer reached it, so `Viewport::input` is
        // neutral when the pointer is over a 2D widget or another panel.
        self.view.set_input(input.clone());
        self.view.set_engaged(false);
        self.overlay.tick(input, cx);
        if self.view.needs_redraw() {
            cx.request_redraw();
        }
    }

    fn command(&mut self, command: &str) {
        self.overlay.command(command);
    }
}

/// Like [`scene_root_shell`], but with a full reactive 2D `overlay` widget over the
/// 3D scene (a `LayoutView`, a HUD). The overlay's `DrawList` composites over the
/// *direct* scene, its transparent areas showing the 3D through — the **same**
/// floating mechanism as over a 2D layout. The scene drives its camera from the
/// forwarded input. (An interactive overlay's input also reaches the scene —
/// the same fall-through as between sibling 2D widgets, applied to overlay-vs-scene.)
pub fn scene_root_over<W: Widget, T: 'static>(view: Viewport<T>, overlay: W) -> Shell {
    Shell::reactive(OverlayRoot { overlay, view })
}

/// A built-in panel content that **is** a 3D scene — the 3D-scene-as-panel-content
/// node. Drop it into a `panels().panel(name, scene_panel(view))` slot: the panel
/// reports its rectangle to the shared `view` (so the paired [`Scene`] renders
/// into it — straight into the swapchain via [`Viewport::sync_direct`], or into an
/// offscreen target via [`Viewport::sync`]) and composites the offscreen image
/// when one exists. No hand-written canvas: a panel just declares its scene.
pub fn scene_panel<T: 'static>(view: Viewport<T>) -> Canvas {
    let paint_view = view.clone();
    canvas_input(
        move |list, area, _font| {
            paint_view.compose(area, list);
        },
        move |input, cx| {
            // Mark the scene engaged this frame — it reads the root-stored frame
            // input only while engaged. While a button is held, capture so an orbit
            // drag survives leaving the panel. Consume — the scene uses the pointer
            // here, so it does not bubble to anything beneath.
            view.set_engaged(true);
            if input.left_down {
                cx.request_capture();
            }
            Handled::Consumed
        },
    )
}

/// Application hooks for the GPU work a UI-only host can't do: uploading a 3D
/// scene, sizing an offscreen viewport, driving RTT layers. Implement it and run
/// with `run_gpu_scene` instead of reimplementing [`Host`] — [`GpuHost`] owns the
/// shared context, renderers, atlas uploads, the [`ready`](Host::ready) probe,
/// pacing and teardown, calling these at the matching points. Every method defaults
/// to a no-op.
pub trait Scene {
    /// Window `window`'s renderer was just created — the scene's chance to
    /// upload geometry and textures (`renderer.set_scene(...)`) once.
    fn resumed(&mut self, window: WindowId, renderer: &mut Renderer<'_>) -> Result<()> {
        let _ = (window, renderer);
        Ok(())
    }

    /// Called every frame after the UI built its `DrawList` and *before* it is
    /// presented: size the viewport to the panel, set the camera, refresh a
    /// layer's content. `scale` is the window's HiDPI factor (logical →
    /// physical). The viewport/layer images this writes are what the
    /// already-built `DrawList` composites this same frame.
    fn render(&mut self, window: WindowId, renderer: &mut Renderer<'_>, scale: f32) -> Result<()> {
        let _ = (window, renderer, scale);
        Ok(())
    }

    /// The 3-D scene pass for `window`, threaded into the renderer's offscreen
    /// viewport each frame. The renderer reaches the scene only through the
    /// [`default_vulkan::Pass3d`] trait — its `record`/`poll`/`is_dirty` are driven
    /// per frame — so the app keeps owning the concrete scene type and its rich
    /// config API (set_scene/add_*/set_camera/materials/…). Defaults to `None`
    /// (UI-only host with no 3-D content).
    fn scene_pass(&mut self, window: WindowId) -> Option<&mut dyn default_vulkan::Pass3d> {
        let _ = window;
        None
    }

    /// Provides all 3D scenes this window composites to `f`, indexed by a scene
    /// viewport's `scene_index` (bound via `Renderer::set_scene_viewport_scene`).
    /// Defaults to the single [`scene_pass`](Self::scene_pass) — the common case;
    /// override to drive **different** 3D content per panel without allocating.
    fn with_scenes<F, R>(&mut self, window: WindowId, mut f: F) -> R
    where
        F: FnMut(&mut [&mut dyn default_vulkan::Pass3d]) -> R,
    {
        if let Some(pass) = self.scene_pass(window) {
            f(&mut [pass])
        } else {
            f(&mut [])
        }
    }

    /// Window `window` is closing — drop any per-window scene state. The
    /// renderer's own GPU resources are torn down by [`GpuHost`].
    fn closed(&mut self, window: WindowId) -> Result<()> {
        let _ = window;
        Ok(())
    }

    /// The host is shutting down — free any GPU resources. The shared
    /// `RenderContext` and `MemoryAllocator` are provided to safely
    /// teardown Vulkan objects.
    fn destroy(&mut self, ctx: &RenderContext, alloc: &mut MemoryAllocator) {
        let _ = (ctx, alloc);
    }
}

/// Abstract interface to the underlying Vulkan renderer for 2D UI panels (viewports/layers).
/// Encapsulates the Vulkan-specific details so the UI widget code in [`panel`] remains
/// graphics-API agnostic.
pub trait GpuRenderer {
    /// Creates an offscreen 3D viewport.
    fn create_scene_viewport(&mut self, width: u32, height: u32) -> Result<default_draw::ImageId>;
    /// Resizes an offscreen 3D viewport.
    fn resize_scene_viewport(
        &mut self,
        id: default_draw::ImageId,
        width: u32,
        height: u32,
    ) -> Result<()>;
    /// Sets the direct rendering region for the swapchain root pass.
    fn set_direct_region(&mut self, region: [u32; 4]);
    /// Creates an offscreen 2D layer.
    fn create_layer(&mut self, width: u32, height: u32) -> Result<default_draw::ImageId>;
    /// Resizes an offscreen 2D layer.
    fn resize_layer(&mut self, id: default_draw::ImageId, width: u32, height: u32) -> Result<()>;
    /// Replaces the 2D layer's content.
    fn set_layer_content(&mut self, id: default_draw::ImageId, list: default_draw::DrawList);
}

impl<'a> GpuRenderer for default_vulkan::Renderer<'a> {
    fn create_scene_viewport(&mut self, width: u32, height: u32) -> Result<default_draw::ImageId> {
        self.create_scene_viewport(width, height)
    }
    fn resize_scene_viewport(
        &mut self,
        id: default_draw::ImageId,
        width: u32,
        height: u32,
    ) -> Result<()> {
        self.resize_scene_viewport(id, width, height)
    }
    fn set_direct_region(&mut self, region: [u32; 4]) {
        self.set_direct(default_vulkan::Direct::Region(region))
    }
    fn create_layer(&mut self, width: u32, height: u32) -> Result<default_draw::ImageId> {
        self.create_layer(width, height)
    }
    fn resize_layer(&mut self, id: default_draw::ImageId, width: u32, height: u32) -> Result<()> {
        self.resize_layer(id, width, height)
    }
    fn set_layer_content(&mut self, id: default_draw::ImageId, list: default_draw::DrawList) {
        self.set_layer_content(id, list)
    }
}
/// [`GpuHost::default`] use. A `GpuHost` with no type argument is a
/// `GpuHost<NoScene>`.
#[derive(Default)]
pub struct NoScene;

impl Scene for NoScene {}

/// A multi-window GPU host: the shared immutable [`RenderContext`] and the one
/// shared [`MemoryAllocator`] (created from it once), a [`WindowRenderer`] per
/// window, and an application [`Scene`] (defaulting to [`NoScene`] for UI-only
/// hosts). Every per-window call reads the context by `&` and the allocator by
/// `&mut` — the shared resources are created once here and injected into the
/// renderers, never owned by them.
#[derive(Default)]
pub struct GpuHost<S: Scene = NoScene> {
    context: Option<RenderContext>,
    allocator: Option<MemoryAllocator>,
    windows: HashMap<WindowId, WindowRenderer>,
    scene: S,
}

impl<S: Scene> GpuHost<S> {
    /// A GPU host that drives `scene`. Run it via `run_gpu_scene` /
    /// `run_gpu_multi_scene` (or hand it to a backend's `run_multi`).
    pub fn with_scene(scene: S) -> Self {
        Self {
            context: None,
            allocator: None,
            windows: HashMap::new(),
            scene,
        }
    }

    /// `window`'s renderer bound to the shared context and allocator — the
    /// ergonomic [`Renderer`] surface for the callbacks that don't also touch
    /// the scene. `None` before the context exists or for an unknown window.
    /// The three are disjoint fields, so the context borrows `&` while the
    /// allocator and renderer borrow `&mut`. The scene-bearing callbacks
    /// destructure `self` directly instead, so the scene can borrow alongside.
    fn renderer(&mut self, window: WindowId) -> Option<Renderer<'_>> {
        let ctx = self.context.as_ref()?;
        let alloc = self.allocator.as_mut()?;
        let renderer = self.windows.get_mut(&window)?;
        Some(renderer.bind(ctx, alloc))
    }
}

/// Raises `font`'s atlas ceiling from the Vulkan guaranteed minimum to this
/// device's real limit (capacities stay hardware-bounded), then uploads its
/// atlas through `renderer`. Run on window creation and after a rescale hands
/// over a fresh font; idempotent for plain glyph-bake updates.
fn upload_atlas(renderer: &mut Renderer<'_>, atlas: &dyn FontAtlas) -> Result<()> {
    atlas.set_max_atlas_height(renderer.max_image_dimension_2d());
    // `FontAtlas::with_atlas` takes a `&mut dyn FnMut` (no return, for object
    // safety), so the upload result is captured out of the closure.
    let mut result = Ok(());
    atlas.with_atlas(&mut |bytes, w, h| result = renderer.set_ui_atlas(bytes, w, h));
    result
}

impl<S: Scene> Host for GpuHost<S> {
    fn resumed(&mut self, window: WindowId, surface: &Window, atlas: &dyn FontAtlas) -> Result<()> {
        if self.context.is_none() {
            // The context and its one shared allocator are created together.
            let ctx = RenderContext::new(surface)?;
            self.allocator = Some(ctx.create_allocator());
            self.context = Some(ctx);
        }
        // Disjoint borrows: the scene borrows alongside the context/allocator/
        // renderer the new window needs.
        let Self {
            context,
            allocator,
            windows,
            scene,
        } = self;
        let ctx = context.as_ref().expect("context created above");
        let alloc = allocator
            .as_mut()
            .expect("allocator created with the context");
        let mut renderer =
            WindowRenderer::new(ctx, alloc, surface, surface.width(), surface.height())?;
        let setup = (|| {
            let mut r = renderer.bind(ctx, alloc);
            upload_atlas(&mut r, atlas)?;
            scene.resumed(window, &mut r)
        })();
        if let Err(error) = setup {
            // The renderer is fully built but never stored; tear it down so its
            // Drop guard doesn't fire and its GPU resources don't leak (a
            // texture-heavy `Scene::resumed` can realistically OOM here).
            renderer.bind(ctx, alloc).destroy();
            return Err(error);
        }
        windows.insert(window, renderer);
        Ok(())
    }

    fn resized(&mut self, window: WindowId, width: u32, height: u32) -> Result<()> {
        if let Some(mut r) = self.renderer(window) {
            r.resize(width, height)?;
        }
        Ok(())
    }

    fn atlas_changed(&mut self, window: WindowId, atlas: &dyn FontAtlas) -> Result<()> {
        if let Some(mut r) = self.renderer(window) {
            upload_atlas(&mut r, atlas)?;
        }
        Ok(())
    }

    fn render(
        &mut self,
        window: WindowId,
        _windows: &mut WindowManager,
        frame: &DrawList,
        scale: f32,
        screenshot: bool,
    ) -> Result<bool> {
        // Disjoint borrows: the scene touches the renderer (sizing the
        // viewport, setting the camera) before the UI frame is presented.
        let Self {
            context,
            allocator,
            windows,
            scene,
        } = self;
        let (Some(ctx), Some(alloc), Some(renderer)) = (
            context.as_ref(),
            allocator.as_mut(),
            windows.get_mut(&window),
        ) else {
            // No renderer for this window yet — nothing to present, but report
            // it as shown so the caller doesn't spin re-requesting a frame.
            return Ok(true);
        };
        let mut r = renderer.bind(ctx, alloc);
        if screenshot {
            r.request_screenshot();
        }
        scene.render(window, &mut r, scale)?;
        let presented = scene.with_scenes(window, |scenes| r.render(frame, scale, scenes))?;
        if screenshot
            && presented
            && let Some((pixels, w, h)) = r.take_screenshot()
        {
            save_screenshot(&pixels, w, h);
        }
        Ok(presented)
    }

    fn ready(&mut self, window: WindowId) -> bool {
        match self.renderer(window) {
            Some(mut r) => r.ready(),
            None => true,
        }
    }

    fn start_frame_pacing(
        &mut self,
        window: WindowId,
        notify: Box<dyn Fn() + Send + Sync>,
    ) -> bool {
        match self.renderer(window) {
            Some(mut r) => r.start_present_pacing(notify),
            None => false,
        }
    }

    fn closed(&mut self, window: WindowId) -> Result<()> {
        // Disjoint borrows: the scene's GPU teardown runs alongside the renderer's.
        let Self {
            context,
            allocator,
            windows,
            scene,
        } = self;
        if let (Some(ctx), Some(alloc), Some(mut renderer)) = (
            context.as_ref(),
            allocator.as_mut(),
            windows.remove(&window),
        ) {
            renderer.bind(ctx, alloc).destroy();
            // The renderer only *borrows* the app-owned scene (via `scene_pass`)
            // each frame — it never owns it. The scene's GPU buffers/images
            // are freed globally by `Scene::destroy` when the host drops.
        }
        scene.closed(window)
    }
}

impl<S: Scene> Drop for GpuHost<S> {
    fn drop(&mut self) {
        if let (Some(ctx), Some(alloc)) = (self.context.as_ref(), self.allocator.as_mut()) {
            for renderer in self.windows.values_mut() {
                renderer.bind(ctx, alloc).destroy();
            }
            unsafe {
                let _ = ctx.device.device_wait_idle();
            }
            self.scene.destroy(ctx, alloc);
            // The shared allocator's blocks must be freed against the live
            // device before the context's `Drop` destroys it.
            unsafe { alloc.destroy() };
        }
    }
}

/// Writes a captured RGBA8 frame to a timestamped PNG in the working directory.
pub fn save_screenshot(pixels: &[u8], width: u32, height: u32) {
    use std::time::{SystemTime, UNIX_EPOCH};
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let path = format!("screenshot-{stamp}.png");
    match image::save_buffer(
        &path,
        pixels,
        width,
        height,
        image::ExtendedColorType::Rgba8,
    ) {
        Ok(()) => tracing::info!(path, "saved screenshot"),
        Err(error) => tracing::error!(%error, "failed to save screenshot"),
    }
}
