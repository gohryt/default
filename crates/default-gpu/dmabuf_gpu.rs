//! `DmabufGpu` — the GPU glue for the Wayland-native dmabuf present path. It implements
//! the neutral [`WaylandPresenter`] seam by rendering each window's UI into an exportable dmabuf via
//! [`DmabufRenderer`] (no swapchain — `VK_KHR_wayland_surface` needs libwayland). The dmabuf mirror
//! of [`GpuHost`](crate::GpuHost): one shared headless [`RenderContext`] + a `DmabufRenderer` per
//! window. The wire backend (`default-wayland`) drives it and presents the returned
//! [`RenderedFrame`] over the wire itself. Linux-only (dmabuf export is Linux).
#![cfg(target_os = "linux")]

use std::collections::HashMap;

use anyhow::Result;
use default_2d::{
    FontAtlas, PlaneLayout, RenderedFrame, WaylandPresenter, WindowId, WindowManager,
};
use default_draw::DrawList;
use default_vulkan::{DmabufRenderer, MemoryAllocator, RenderContext, Renderer};

use crate::{NoScene, Scene};

/// Triple-buffered, like the swapchain path.
const POOL_SIZE: usize = 3;

/// Per-window state: the dmabuf renderer + each slot's plane layout converted to the neutral
/// [`PlaneLayout`] once at build time (default-vulkan's `DmabufPlane` and default-host's
/// `PlaneLayout` are distinct types) so `render` hands the backend a borrowed [`RenderedFrame`]
/// without re-converting every frame.
struct WindowGpu {
    renderer: DmabufRenderer,
    planes: Vec<Vec<PlaneLayout>>,
}

/// The GPU glue for Wayland-native dmabuf present — a [`WaylandPresenter`] the wire backend drives.
pub struct DmabufGpu<S: Scene = NoScene> {
    context: Option<RenderContext>,
    allocator: Option<MemoryAllocator>,
    windows: HashMap<WindowId, WindowGpu>,
    scene: S,
}

impl<S: Scene> DmabufGpu<S> {
    /// A GPU presenter that drives `scene`.
    pub fn with_scene(scene: S) -> Self {
        Self {
            context: None,
            allocator: None,
            windows: HashMap::new(),
            scene,
        }
    }
}

impl DmabufGpu<NoScene> {
    /// An empty host; the shared headless context is created on the first [`resumed`](WaylandPresenter::resumed).
    pub fn new() -> Self {
        Self::default()
    }
}

impl Default for DmabufGpu<NoScene> {
    fn default() -> Self {
        Self {
            context: None,
            allocator: None,
            windows: HashMap::new(),
            scene: NoScene,
        }
    }
}

impl<S: Scene> WaylandPresenter for DmabufGpu<S> {
    fn resumed(
        &mut self,
        window: WindowId,
        width: u32,
        height: u32,
        modifiers: &[u64],
        atlas: &dyn FontAtlas,
    ) -> Result<()> {
        if self.context.is_none() {
            // The headless (no-surface) context + its one shared allocator are created together.
            let ctx = RenderContext::new_dmabuf()?;
            self.allocator = Some(ctx.create_allocator());
            self.context = Some(ctx);
        }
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
        let mut renderer = DmabufRenderer::new(ctx, alloc, width, height, modifiers, POOL_SIZE)?;
        let setup = (|| {
            let mut r = renderer.bind(ctx, alloc);
            upload_atlas(&mut r, atlas)?;
            scene.resumed(window, &mut r)
        })();
        if let Err(error) = setup {
            renderer.destroy(ctx, alloc);
            return Err(error);
        }
        let planes = collect_planes(&renderer);
        if let Some(mut old) = windows.insert(window, WindowGpu { renderer, planes }) {
            old.renderer.destroy(ctx, alloc);
        }
        Ok(())
    }

    fn resized(
        &mut self,
        window: WindowId,
        width: u32,
        height: u32,
        modifiers: &[u64],
    ) -> Result<()> {
        let Self {
            context, windows, ..
        } = self;
        let (Some(ctx), Some(wgpu)) = (context.as_ref(), windows.get_mut(&window)) else {
            return Ok(());
        };
        wgpu.renderer.resize(ctx, width, height, modifiers)?;
        wgpu.planes = collect_planes(&wgpu.renderer);
        Ok(())
    }

    fn atlas_changed(&mut self, window: WindowId, atlas: &dyn FontAtlas) -> Result<()> {
        let Self {
            context,
            allocator,
            windows,
            ..
        } = self;
        let (Some(ctx), Some(alloc), Some(wgpu)) = (
            context.as_ref(),
            allocator.as_mut(),
            windows.get_mut(&window),
        ) else {
            return Ok(());
        };
        let mut r = wgpu.renderer.bind(ctx, alloc);
        upload_atlas(&mut r, atlas)
    }

    fn render(
        &mut self,
        window: WindowId,
        _windows: &mut WindowManager,
        frame: &DrawList,
        scale: f32,
        screenshot: bool,
    ) -> Result<Option<RenderedFrame<'_>>> {
        let Self {
            context,
            allocator,
            windows,
            scene,
        } = self;
        let (Some(ctx), Some(alloc), Some(wgpu)) = (
            context.as_ref(),
            allocator.as_mut(),
            windows.get_mut(&window),
        ) else {
            return Ok(None);
        };
        let mut r = wgpu.renderer.bind(ctx, alloc);
        if screenshot {
            r.request_screenshot();
        }
        scene.render(window, &mut r, scale)?;
        let Some(slot) = scene.with_scenes(window, |scenes| {
            wgpu.renderer.render(ctx, alloc, frame, scale, scenes)
        })?
        else {
            return Ok(None);
        };
        if screenshot && let Some((pixels, width, height)) = wgpu.renderer.take_screenshot() {
            crate::save_screenshot(&pixels, width, height);
        }
        let dmabuf = wgpu.renderer.frame(slot);
        Ok(Some(RenderedFrame {
            pool_id: dmabuf.pool_id,
            slot,
            fd: dmabuf.fd,
            modifier: dmabuf.modifier,
            planes: &wgpu.planes[slot],
            width: dmabuf.width,
            height: dmabuf.height,
        }))
    }

    fn released(&mut self, window: WindowId, pool_id: u32, slot: usize) -> bool {
        if let Some(wgpu) = self.windows.get_mut(&window) {
            wgpu.renderer.release(pool_id, slot)
        } else {
            true
        }
    }

    fn closed(&mut self, window: WindowId) {
        let Self {
            context,
            allocator,
            windows,
            scene,
        } = self;
        if let (Some(ctx), Some(alloc), Some(mut wgpu)) = (
            context.as_ref(),
            allocator.as_mut(),
            windows.remove(&window),
        ) {
            wgpu.renderer.destroy(ctx, alloc);
            // The renderer only *borrows* the app-owned scene (via `scene_pass`)
            // each frame — it never owns it. The scene's GPU buffers/images
            // are freed globally by `Scene::destroy` when the host drops.
        }
        let _ = scene.closed(window);
    }
}

impl<S: Scene> Drop for DmabufGpu<S> {
    fn drop(&mut self) {
        if let (Some(ctx), Some(alloc)) = (self.context.as_ref(), self.allocator.as_mut()) {
            for (_, mut wgpu) in self.windows.drain() {
                wgpu.renderer.destroy(ctx, alloc);
            }
            unsafe {
                let _ = ctx.device.device_wait_idle();
            }
            self.scene.destroy(ctx, alloc);
            unsafe { alloc.destroy() };
        }
    }
}

fn upload_atlas(renderer: &mut Renderer<'_>, atlas: &dyn FontAtlas) -> Result<()> {
    atlas.set_max_atlas_height(renderer.max_image_dimension_2d());
    let mut result = Ok(());
    atlas.with_atlas(&mut |bytes, width, height| {
        result = renderer.set_ui_atlas(bytes, width, height);
    });
    result
}

fn collect_planes(renderer: &DmabufRenderer) -> Vec<Vec<PlaneLayout>> {
    (0..renderer.pool_size())
        .map(|slot| {
            renderer
                .frame(slot)
                .planes
                .iter()
                .map(|plane| PlaneLayout {
                    offset: plane.offset,
                    stride: plane.stride,
                })
                .collect()
        })
        .collect()
}
