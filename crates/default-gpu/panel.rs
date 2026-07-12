//! Widget ↔ [`Scene`](crate::Scene) handles for GPU content panels. A widget
//! can't hold the renderer and the scene never sees the widget; these cloneable
//! handles carry the little state that crosses (the widget's panel size one way,
//! the composited image id the other), so an app needn't hand-roll an
//! `Rc<RefCell<…>>` bridge per viewport/layer.

use std::{cell::RefCell, rc::Rc};

use anyhow::Result;
use default_2d::Input;
use default_draw::{Color, DrawList, ImageId, Rect};

use crate::GpuRenderer;

/// A handle shared between a widget and the [`Scene`](crate::Scene) that draws
/// a 3-D viewport into the panel. The widget reports its size and composites
/// the viewport image; the scene sizes the offscreen target and reads `T` —
/// whatever per-view state the app drives (camera orbit, …) — to set its
/// camera. `T` defaults to `()` for a viewport with no shared state.
pub struct Viewport<T = ()> {
    inner: Rc<RefCell<ViewportInner<T>>>,
}

struct ViewportInner<T> {
    /// Logical panel rectangle (position + size), written by the widget each
    /// frame — its size sizes the offscreen target, its position lets a *direct*
    /// nested scene render into that part of the swapchain ([`Viewport::sync_direct`]).
    rect: Option<Rect>,
    /// This viewport's offscreen scene-viewport id once created — what the widget
    /// composites via `ui.image(id)` (`None` in direct mode, or before first sync).
    id: Option<ImageId>,
    /// The offscreen target's current physical size, for resize detection.
    pixels: Option<(u32, u32)>,
    /// Whether the scene has sized the offscreen target at least once — until
    /// then the widget asks for redraws instead of compositing a missing image.
    ready: bool,
    /// Whether the scene renders *directly* (into the swapchain, via
    /// [`sync_direct`](Viewport::sync_direct)) rather than an offscreen target: it
    /// composites no image, so `needs_redraw` must not spin on `!ready` — a direct
    /// scene has no offscreen to wait for; input and streaming drive its redraws.
    direct: bool,
    /// Whether the pointer reached the scene this frame (gated by the pointer
    /// pass): the `scene_panel`'s pointer handler sets it, the root widget resets
    /// it each frame. [`input`](Viewport::input) returns neutral while `false`, so
    /// a pointer over a sibling 2D widget never drives the scene's camera.
    engaged: bool,
    /// Whether the scene still has GPU work in flight (`sync` reads it from the
    /// renderer) — the widget keeps asking for frames so an on-demand host
    /// doesn't idle before a slow streaming upload reaches the screen.
    streaming: bool,
    /// This frame's raw input, forwarded by the viewport-root widget so a
    /// root scene drives its own camera without a 2D widget folding it (see
    /// [`set_input`](Viewport::set_input)).
    input: Input,
    /// App view state shuttled widget → scene (camera orbit, …).
    state: T,
}

// A handle clone shares the cell; `T` need not be `Clone` (derive would demand
// it).
impl<T> Clone for Viewport<T> {
    fn clone(&self) -> Self {
        Self {
            inner: Rc::clone(&self.inner),
        }
    }
}

impl<T: Default> Default for Viewport<T> {
    fn default() -> Self {
        Self::new(T::default())
    }
}

impl<T> Viewport<T> {
    /// A fresh viewport handle seeded with `state`.
    pub fn new(state: T) -> Self {
        Self {
            inner: Rc::new(RefCell::new(ViewportInner {
                rect: None,
                id: None,
                pixels: None,
                ready: false,
                direct: false,
                engaged: false,
                streaming: true,
                input: Input::default(),
                state,
            })),
        }
    }

    /// Mutates the shared view state — e.g. the widget folding this frame's
    /// drag/scroll into the camera orbit.
    pub fn update(&self, f: impl FnOnce(&mut T)) {
        f(&mut self.inner.borrow_mut().state);
    }

    /// Reads the shared view state — e.g. the scene building a camera from the
    /// orbit the widget set.
    pub fn read<R>(&self, f: impl FnOnce(&T) -> R) -> R {
        f(&self.inner.borrow().state)
    }

    /// Forwards this frame's raw [`Input`] from the viewport-root widget — a
    /// root scene reads it via [`input`](Self::input) to drive its own camera,
    /// so it needs no 2D widget folding input on its behalf.
    pub fn set_input(&self, input: Input) {
        self.inner.borrow_mut().input = input;
    }

    /// This frame's input for the scene to fold into its camera from
    /// `Scene::render` — **neutral while disengaged** (the pointer is over a
    /// sibling 2D widget or another panel), so only a pointer that actually reached
    /// the scene this frame drives it. See [`set_engaged`](Self::set_engaged).
    pub fn input(&self) -> Input {
        let inner = self.inner.borrow();
        if inner.engaged {
            inner.input.clone()
        } else {
            Input::default()
        }
    }

    /// Marks whether the scene is **engaged** this frame — set by the
    /// `scene_panel`'s pointer handler when the pointer reaches it (gated by the
    /// pointer pass + bubble), reset by the root widget each frame. Gates
    /// [`input`](Self::input) so a pointer over a 2D widget never reaches the scene.
    pub fn set_engaged(&self, engaged: bool) {
        self.inner.borrow_mut().engaged = engaged;
    }

    /// Sizes the offscreen 3-D target to the panel (logical × `scale`, in
    /// physical pixels) and marks it ready so the widget composites it — a
    /// no-op when unchanged, a no-stall swap when not. Call from
    /// `Scene::render`; set the camera afterwards with [`read`](Self::read).
    pub fn sync(&self, renderer: &mut dyn GpuRenderer, scale: f32) -> Result<()> {
        let rect = self.inner.borrow().rect;
        let Some(rect) = rect else {
            return Ok(());
        };
        let physical = |v: f32| (v * scale).round().max(1.0) as u32;
        let (pw, ph) = (physical(rect.size.x), physical(rect.size.y));
        let mut inner = self.inner.borrow_mut();
        match inner.id {
            None => {
                inner.id = Some(renderer.create_scene_viewport(pw, ph)?);
                inner.pixels = Some((pw, ph));
            }
            Some(id) if inner.pixels != Some((pw, ph)) => {
                renderer.resize_scene_viewport(id, pw, ph)?;
                inner.pixels = Some((pw, ph));
            }
            _ => {}
        }
        inner.ready = true;
        Ok(())
    }

    /// This viewport's offscreen scene-viewport id, once [`sync`](Self::sync) has
    /// created it — e.g. to query its extent for the camera aspect. `None` in
    /// direct mode or before the first sync.
    pub fn id(&self) -> Option<ImageId> {
        self.inner.borrow().id
    }

    /// This panel's `[x, y, w, h]` in physical pixels (logical × `scale`, `w`/`h` ≥
    /// 1), or `None` until laid out — the shared region the direct-mode entry points
    /// build from.
    fn physical_region(&self, scale: f32) -> Option<[u32; 4]> {
        self.inner.borrow().rect.map(|rect| {
            let px = |v: f32| (v * scale).round().max(0.0) as u32;
            [
                px(rect.x),
                px(rect.y),
                px(rect.size.x).max(1),
                px(rect.size.y).max(1),
            ]
        })
    }

    /// Points a *direct* nested scene at this panel's rectangle: sets the panel rect
    /// (physical pixels) as the renderer's direct region, so the scene renders
    /// straight into that part of the swapchain while the 2D layer draws around it.
    /// The direct analog of [`sync`](Self::sync) (which sizes an offscreen target).
    /// Leaves `ready` untouched (direct mode composites no image). Call from
    /// `Scene::render`; set the camera afterwards with [`read`](Self::read).
    pub fn sync_direct(&self, renderer: &mut dyn GpuRenderer, scale: f32) {
        if let Some(region) = self.physical_region(scale) {
            renderer.set_direct_region(region);
            self.inner.borrow_mut().direct = true;
        }
    }

    /// Reports whether the app's scene still has GPU uploads in flight, so a
    /// reactive widget's `tick` keeps asking for frames until they land
    /// ([`needs_redraw`](Self::needs_redraw)). The renderer no longer owns the
    /// scene, so the app (which owns its `default-3d` `Scene`) pushes its
    /// `is_streaming()` here each frame from `Scene::render`.
    pub fn set_streaming(&self, streaming: bool) {
        self.inner.borrow_mut().streaming = streaming;
    }

    /// Records the panel `area`'s size and composites the viewport image into
    /// `list` over `area` once the scene has sized its target — for a reactive
    /// widget painting into a `DrawList` directly (a `Canvas`). Returns whether
    /// it drew.
    pub fn compose(&self, area: Rect, list: &mut DrawList) -> bool {
        let mut inner = self.inner.borrow_mut();
        inner.rect = Some(area);
        match inner.id {
            Some(id) if inner.ready => {
                list.image(area, id, Color::WHITE);
                true
            }
            // No offscreen image: direct mode (the scene shows through the
            // swapchain), or the target is not sized yet.
            _ => false,
        }
    }

    /// Whether a reactive widget's `tick` should request another frame: the
    /// target is not sized yet, or the scene is still streaming GPU uploads.
    /// (Once ready and idle, the cached texture composites with no redraws.)
    pub fn needs_redraw(&self) -> bool {
        let inner = self.inner.borrow();
        if inner.direct {
            // A direct scene composites no offscreen image: input + streaming
            // drive its redraws, not a one-time `ready` sizing — so it idles
            // (no frame requested) once uploads land, until the next input.
            inner.streaming
        } else {
            !inner.ready || inner.streaming
        }
    }
}

/// A handle shared between a widget and the [`Scene`](crate::Scene) that draws
/// a cached 2-D layer into the panel. The widget reports its size and
/// composites the layer; the scene creates/resizes the layer's texture and
/// hands its id back. The content is (re)drawn only on create/resize, so a
/// static surface is rendered once and cached.
#[derive(Clone, Default)]
pub struct Layer {
    inner: Rc<RefCell<LayerInner>>,
}

#[derive(Default)]
struct LayerInner {
    /// Logical panel size, written by the widget each frame.
    size: Option<(f32, f32)>,
    /// The layer's stable id once created — what the widget composites.
    id: Option<ImageId>,
    /// The texture's current physical size, for resize detection.
    pixels: Option<(u32, u32)>,
}

impl Layer {
    /// A fresh layer handle (no texture until the scene creates one).
    pub fn new() -> Self {
        Self::default()
    }

    /// Keeps the layer's texture matched to the panel (logical × `scale`, in
    /// physical pixels), (re)filling it with `draw(width, height)` on creation
    /// and on every resize — never otherwise. Call from `Scene::render`.
    pub fn sync(
        &self,
        renderer: &mut dyn GpuRenderer,
        scale: f32,
        draw: impl Fn(u32, u32) -> DrawList,
    ) -> Result<()> {
        let size = self.inner.borrow().size;
        let Some((lw, lh)) = size else {
            return Ok(());
        };
        let (pw, ph) = ((lw * scale).max(1.0) as u32, (lh * scale).max(1.0) as u32);
        let mut inner = self.inner.borrow_mut();
        match (inner.id, inner.pixels) {
            (None, _) => {
                let id = renderer.create_layer(pw, ph)?;
                renderer.set_layer_content(id, draw(pw, ph));
                inner.id = Some(id);
                inner.pixels = Some((pw, ph));
            }
            (Some(id), Some((w, h))) if (w, h) != (pw, ph) => {
                renderer.resize_layer(id, pw, ph)?;
                renderer.set_layer_content(id, draw(pw, ph));
                inner.pixels = Some((pw, ph));
            }
            _ => {}
        }
        Ok(())
    }

    /// Records the panel `area`'s size and composites the cached layer into
    /// `list` over `area` once the scene has created it — for a reactive widget
    /// that paints into a `DrawList` directly (a `Canvas`).
    /// Returns whether it drew; `false` means the layer is not ready yet.
    pub fn compose(&self, area: Rect, list: &mut DrawList) -> bool {
        let mut inner = self.inner.borrow_mut();
        inner.size = Some((area.size.x, area.size.y));
        match inner.id {
            Some(id) => {
                list.image(area, id, Color::WHITE);
                true
            }
            None => false,
        }
    }

    /// Whether the scene has created the layer's texture. A reactive widget's
    /// `tick` requests another frame until it has, then idles (the cache holds).
    pub fn ready(&self) -> bool {
        self.inner.borrow().id.is_some()
    }

    pub fn id(&self) -> Option<ImageId> {
        self.inner.borrow().id
    }
}
