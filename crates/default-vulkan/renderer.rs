use default_draw::{DrawList, ImageId};
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};

use crate::{
    Buffer, Context, DEPTH_FORMAT, DebugMessenger, Device, Entry, FRAMES_IN_FLIGHT, Image,
    LAYER_ID_BASE, Layer, MemoryAllocator, MemoryUsage, Pass2d, PhysicalDevice, PresentPacer,
    RenderTarget, ResourceState, Result, Swapchain, Texture, bail, create_image_view,
    create_instance, create_logical_device, select_physical_device, subresource_range,
    surface_present_supported, surface_present_wait2_supported, transition, transition_image,
    vk::{self, TaggedStructure},
};
// The headless (no-surface) device path for Wayland dmabuf present.
#[cfg(target_os = "linux")]
use crate::{create_headless_instance, select_dmabuf_device};

/// Background the window is cleared to each frame. A dark, slightly blue
/// neutral grey — a comfortable editor backdrop.
pub const CLEAR_COLOR: [f32; 4] = [0.06, 0.06, 0.08, 1.0];

/// Grace period (ns) [`WindowRenderer::ready`] grants the fence wait and the image
/// acquire each (~2 ms): enough that a marginally late GPU doesn't skip frames,
/// short enough that one busy window costs its siblings a bounded slice. Not a
/// whole vsync — blocking that long lets the CPU run ahead and starve the display
/// in bursts; the short probe + driver backoff keeps the cadence even.
const READY_GRACE_NS: u64 = 2_000_000;

/// A swapchain replaced by a rebuild, parked until provably unused: `safe_at`
/// (the frame-fence window) covers queue work against its images, and `fences`
/// (maintenance1 present fences) cover the presentation engine and its waits on
/// `semaphores`. Without the extension `fences` is empty and the rebuild waited
/// the device idle (the classic stalling path).
struct RetiredSwapchain {
    handle: vk::SwapchainKHR,
    views: Vec<vk::ImageView>,
    semaphores: Vec<vk::Semaphore>,
    fences: Vec<vk::Fence>,
    safe_at: u64,
}

/// The payload of one retired-UI-resource queue entry — see
/// [`WindowRenderer::retiring`](WindowRenderer). Each variant rides the same
/// `(slot, payload, safe-at frame)` discipline; only the destroy differs.
pub(crate) enum Retired {
    /// A removed 2D content layer.
    Layer(Layer),
    /// A replaced coverage atlas.
    Texture(Texture),
    /// A resized (or dropped) 3D viewport target.
    Viewport(RenderTarget),
    /// A resized layer's previous render target (the layer itself lives on
    /// under its stable id — see [`WindowRenderer::resize_layer`]).
    LayerTarget(Image, vk::ImageView),
}

impl Retired {
    pub(crate) unsafe fn destroy(self, device: &ash::Device, allocator: &mut MemoryAllocator) {
        unsafe {
            match self {
                Retired::Layer(layer) => layer.destroy(device, allocator),
                Retired::Texture(texture) => texture.destroy(device, allocator),
                Retired::Viewport(target) => target.destroy(device, allocator),
                Retired::LayerTarget(image, view) => {
                    device.destroy_image_view(view, None);
                    allocator.destroy_image(image);
                }
            }
        }
    }
}

/// Why a presented frame asks for a swapchain rebuild.
enum Rebuild {
    /// Present succeeded; nothing to do.
    No,
    /// The presentation engine flagged the swapchain suboptimal — typically
    /// mid-resize, when the surface size has already moved past the
    /// swapchain's. Worth a rebuild only with a genuinely *new* extent:
    /// rebuilding at the same one just repeats the verdict, and a continuous
    /// window then thrashes rebuilds at its full frame rate.
    Suboptimal,
    /// Presenting is impossible until the swapchain is rebuilt.
    OutOfDate,
    /// No image came back within the bounded acquire wait — the frame was
    /// skipped, nothing was submitted, and the swapchain is fine. Only the
    /// no-[`ready`](WindowRenderer::ready)-probe path can hit this (the probe
    /// pre-acquires); hosts driving occludable windows should implement
    /// `ready`, this is the bound that keeps a missing probe from hanging
    /// the whole loop on one starved surface.
    Skipped,
}

/// Cap on the *in-frame* image acquire — the fallback when there was no prior
/// [`ready`](WindowRenderer::ready) probe. Long enough for a busy vsync or two,
/// short enough that an occluded surface costs a bounded hiccup, not a hang.
const ACQUIRE_TIMEOUT_NS: u64 = 100_000_000;

/// Per-frame-in-flight CPU/GPU synchronization and its dedicated command
/// recording resources.
pub(crate) struct FrameSync {
    command_pool: vk::CommandPool,
    command_buffer: vk::CommandBuffer,
    /// Signaled when this frame's submission finishes; waited on before the
    /// slot is reused.
    pub(crate) in_flight_fence: vk::Fence,
    /// Signaled by `acquire_next_image`, waited on by the frame's submission.
    image_available: vk::Semaphore,
}

/// The shared, window-independent Vulkan core: one per process — instance, device
/// and queue, loaders, pipeline cache. Holds only resources **immutable after
/// construction**, so window renderers borrow it as a shared `&RenderContext` (no
/// `&mut` serialization). The one mutable shared resource, the `MemoryAllocator`,
/// is created separately (`Self::create_allocator`) and injected as `&mut` into the
/// calls that allocate. Tears down the shared core on drop, *after* every
/// `WindowRenderer` has been `WindowRenderer::destroy`ed.
pub struct RenderContext {
    entry: Entry,
    instance: ash::Instance,
    debug: Option<DebugMessenger>,
    surface_loader: ash::khr::surface::Instance,
    /// `VK_KHR_get_surface_capabilities2`, when the instance has it — the
    /// per-surface queries (present-wait2 support) go through this.
    surface_caps2: Option<ash::khr::get_surface_capabilities2::Instance>,
    physical: PhysicalDevice,
    pub device: Device,
    queue: crate::SharedQueue,
    /// The device's pipeline cache, seeded from disk and saved back on drop —
    /// every pipeline creation in the crate goes through it, so later runs
    /// (and mid-session bindless-capacity rebuilds) skip the shader compile.
    pipeline_cache: vk::PipelineCache,
    /// Where to save the cache on drop (`None` when no cache dir resolved).
    pipeline_cache_path: Option<std::path::PathBuf>,
}

impl RenderContext {
    /// Creates the instance and picks/opens a device able to present to `window`.
    /// A temporary surface is created just for device selection and destroyed
    /// immediately; per-window surfaces live in `WindowRenderer`, keeping the
    /// context window-independent.
    pub fn new<W>(window: &W) -> Result<Self>
    where
        W: HasDisplayHandle + HasWindowHandle,
    {
        let display_handle = window
            .display_handle()
            .context("failed to get the window display handle")?
            .as_raw();
        let window_handle = window
            .window_handle()
            .context("failed to get the window handle")?
            .as_raw();

        let (entry, instance, debug, instance_caps) = create_instance(display_handle)?;
        let surface_loader = ash::khr::surface::Instance::load(&entry, &instance);
        let surface_caps2 = instance_caps
            .surface_capabilities2
            .then(|| ash::khr::get_surface_capabilities2::Instance::load(&entry, &instance));

        // Temporary surface, just to check present support during device
        // selection; the real per-window surface is created in WindowRenderer.
        let surface_factory = ash_window::SurfaceFactory::new(&entry, &instance, display_handle)
            .context("failed to create the Vulkan surface factory")?;
        let temp_surface = unsafe {
            surface_factory
                .create_surface(window_handle, None)
                .context("failed to create the bootstrap Vulkan surface")?
        };
        let physical = match select_physical_device(
            &instance,
            &surface_loader,
            temp_surface,
            &instance_caps,
        ) {
            Ok(physical) => physical,
            Err(error) => {
                unsafe { surface_loader.destroy_surface(temp_surface, None) };
                return Err(error);
            }
        };
        unsafe { surface_loader.destroy_surface(temp_surface, None) };

        if physical.max_sampler_anisotropy <= 1.0 {
            tracing::info!(
                "device lacks the samplerAnisotropy feature; scene textures filter \
                 isotropically (grazing-angle surfaces will blur sooner)"
            );
        }
        if physical.swapchain_maintenance1.is_none() {
            // Spec-legal even on Vulkan 1.4 (WSI never joins core), though on
            // desktop every 1.4-era driver ships it. The missing piece was
            // already named at detection (instance/device logs above); this
            // states the workaround taken.
            tracing::warn!(
                "swapchain-maintenance1 unavailable: falling back to device-idle swapchain \
                 rebuilds — interactive resizes will stall for the pipeline drain"
            );
        }
        let (device, raw_queue) = create_logical_device(&instance, &physical, false)?;
        let queue = crate::SharedQueue::new(raw_queue);
        let properties = unsafe { instance.get_physical_device_properties(physical.handle) };
        let (pipeline_cache, pipeline_cache_path) =
            crate::pipeline_cache::load(&device, &properties);

        Ok(Self {
            entry,
            instance,
            debug,
            surface_loader,
            surface_caps2,
            physical,
            device,
            queue,
            pipeline_cache,
            pipeline_cache_path,
        })
    }

    /// Creates a context with **no window surface** — the Wayland dmabuf present path,
    /// where there is no `raw-window-handle` to present to. The renderer draws the UI into an
    /// exportable image (see [`dmabuf`](crate::dmabuf)) and the backend wraps the dmabuf in a
    /// `wl_buffer`; `VK_KHR_wayland_surface`/swapchain would need libwayland, which we've retired.
    /// The device is selected for dmabuf export, not presentation; `surface_loader` is loaded but
    /// never called and `surface_caps2` is `None`.
    #[cfg(target_os = "linux")]
    pub fn new_dmabuf() -> Result<Self> {
        let (entry, instance, debug) = create_headless_instance()?;
        let surface_loader = ash::khr::surface::Instance::load(&entry, &instance);
        let physical = select_dmabuf_device(&instance)?;
        let (device, raw_queue) = create_logical_device(&instance, &physical, true)?;
        let queue = crate::SharedQueue::new(raw_queue);
        let properties = unsafe { instance.get_physical_device_properties(physical.handle) };
        let (pipeline_cache, pipeline_cache_path) =
            crate::pipeline_cache::load(&device, &properties);

        Ok(Self {
            entry,
            instance,
            debug,
            surface_loader,
            surface_caps2: None,
            physical,
            device,
            queue,
            pipeline_cache,
            pipeline_cache_path,
        })
    }

    /// Creates the shared [`MemoryAllocator`] for this context — the one
    /// mutable shared GPU resource, owned by the host and injected as `&mut`
    /// into the renderer's allocating calls (the audit's "create the shared
    /// resource once, pass it into the consumers" rule). One allocator backs
    /// every window's renderer.
    pub fn create_allocator(&self) -> MemoryAllocator {
        MemoryAllocator::new(
            &self.instance,
            &self.device,
            self.physical.handle,
            self.physical.memory_priority,
            self.physical.memory_budget,
        )
    }

    /// The device's `maxImageDimension2D` — the hard ceiling on any 2D
    /// texture. Hosts use it to raise dynamic caps that default to the
    /// guaranteed minimum (e.g. `Font::set_max_atlas_height`), keeping
    /// capacities hardware-bounded rather than constant-bounded.
    pub fn max_image_dimension_2d(&self) -> u32 {
        self.physical.max_image_dimension_2d
    }

    /// The graphics+present queue. A scene the app owns submits its streaming
    /// uploads on this queue (the renderer drives the per-frame `record`/`poll`,
    /// but `set_scene`/`set_materials` run on the app's side and need it).
    pub fn queue(&self) -> &crate::SharedQueue {
        &self.queue
    }

    /// The graphics+present queue family index — paired with [`queue`](`Self::queue`)
    /// for the scene's command-pool and ownership-transfer bookkeeping.
    pub fn queue_family_index(&self) -> u32 {
        self.physical.queue_family_index
    }

    /// The instance (for the dmabuf-export queries that take an `ash::Instance`).
    #[cfg(target_os = "linux")]
    #[allow(dead_code)] // consumed by the dmabuf presenter + the dmabuf test
    pub(crate) fn instance(&self) -> &ash::Instance {
        &self.instance
    }

    /// The chosen physical device handle (for the dmabuf-export queries).
    #[cfg(target_os = "linux")]
    #[allow(dead_code)] // consumed by the dmabuf presenter + the dmabuf test
    pub(crate) fn physical_handle(&self) -> vk::PhysicalDevice {
        self.physical.handle
    }
    #[cfg(target_os = "linux")]
    pub(crate) fn physical(&self) -> &PhysicalDevice {
        &self.physical
    }

    /// The device's anisotropic-filtering ceiling (`1.0` when unsupported) — the
    /// scene sampler clamps to it. Surfaced so an app-owned scene can be built.
    pub fn max_sampler_anisotropy(&self) -> f32 {
        self.physical.max_sampler_anisotropy
    }

    /// How many sampled-image descriptors one set/stage holds — the hard bound
    /// on an app-owned scene's bindless texture array.
    pub fn max_sampled_images(&self) -> u32 {
        self.physical.max_sampled_images
    }

    /// Whether `R8G8B8A8_SRGB` images support linear-filtered blits (the mip
    /// generation path); an app-owned scene uploads single-level textures when
    /// `false`.
    pub fn rgba8_srgb_blit_mips(&self) -> bool {
        self.physical.rgba8_srgb_blit_mips
    }

    /// The shared on-disk pipeline cache — every pipeline an app-owned scene
    /// builds should go through it, so later runs skip the shader compile.
    pub fn pipeline_cache(&self) -> vk::PipelineCache {
        self.pipeline_cache
    }
}

impl Drop for RenderContext {
    fn drop(&mut self) {
        unsafe {
            // Every WindowRenderer must already be destroyed; wait idle then free
            // the shared core in dependency order.
            let _ = self.device.device_wait_idle();
            // Persist the pipelines compiled this run for the next one.
            if let Some(path) = self.pipeline_cache_path.as_deref() {
                crate::pipeline_cache::save(&self.device, self.pipeline_cache, path);
            }
            if self.pipeline_cache != vk::PipelineCache::null() {
                self.device
                    .destroy_pipeline_cache(self.pipeline_cache, None);
            }
            // The shared `MemoryAllocator` is the host's now — it must already
            // have been destroyed (its blocks freed) against the live device
            // before this point, like every `WindowRenderer`.
            self.device.destroy_device(None);
            if let Some(debug) = self.debug.as_mut() {
                debug.destroy();
            }
            self.instance.destroy_instance(None);
        }
        // `self.entry` unloads the Vulkan loader when dropped.
        let _ = &self.entry;
    }
}

/// A color render destination a pass records into: the `image` (for layout
/// transitions), its `view` (the attachment), the `extent`, and the graph
/// `state` to advance. Wraps the swapchain image — the seam the **direct** 3D path
/// ([`Direct::Whole`]/[`Direct::Region`]) records a scene straight into the window
/// through, not only into an offscreen viewport.
pub(crate) struct ColorTarget<'a> {
    pub(crate) image: vk::Image,
    pub(crate) view: vk::ImageView,
    pub(crate) extent: vk::Extent2D,
    pub(crate) state: &'a mut ResourceState,
}

/// A window-sized depth buffer for the **direct** 3D-root path: the scene renders
/// into the swapchain color + this depth (no offscreen viewport). Single-buffered
/// like the viewport depth; recreated to match the swapchain on resize.
pub(crate) struct DepthTarget {
    pub(crate) image: Image,
    pub(crate) view: vk::ImageView,
    pub(crate) state: ResourceState,
    pub(crate) extent: vk::Extent2D,
}

/// How a window's 3D scene reaches the swapchain — one value, set wholesale by
/// [`Renderer::set_direct`](crate::Renderer::set_direct), so the mode and target
/// can never disagree (no separate gate + region leaving a stale rectangle to
/// capture the wrong frame). Rectangles are `[x, y, width, height]` in physical
/// pixels.
#[derive(Clone, Debug, Default)]
pub enum Direct {
    /// The scene renders into its offscreen viewport and the 2D pass composites it
    /// (with any 2D layers). The default.
    #[default]
    Off,
    /// The whole window — a 3D-root scene fills the swapchain, the 2D pass over it.
    Whole,
    /// One panel rectangle; the 2D layer draws around the hole it shows through — a
    /// scene nested in a 2D layout. For *several* rearrangeable 3D panels, give each
    /// its own offscreen scene viewport
    /// ([`Renderer::create_scene_viewport`](crate::Renderer::create_scene_viewport))
    /// instead — they composite and z-order through the 2D layout.
    Region([u32; 4]),
}

/// `[x, y, width, height]` physical pixels → a Vulkan rect, for the direct paths.
pub(crate) fn direct_rect([x, y, width, height]: [u32; 4]) -> vk::Rect2D {
    vk::Rect2D {
        offset: vk::Offset2D {
            x: x as i32,
            y: y as i32,
        },
        extent: vk::Extent2D { width, height },
    }
}

/// One offscreen 3D viewport: a [`RenderTarget`] (colour + depth + water-capture)
/// the scene renders into, composited as a UI image (`ui.image(id)`) exactly like a
/// [`Layer`] — so N of them place and z-order through the 2D layout for free. The
/// `id`/`slot`/retire machinery is the same a layer uses; only the painter (a
/// [`Pass3d`](crate::Pass3d), with depth) differs.
pub(crate) struct SceneViewport {
    pub(crate) target: RenderTarget,
    /// Stable name draw lists composite by (`LAYER_ID_BASE | n`, shared with the
    /// layer id space), resolved to `slot` at record time so the target can rotate
    /// under it across a resize.
    pub(crate) id: u32,
    /// Bindless slot the current target is bound to.
    pub(crate) slot: u32,
    /// Which scene renders this viewport — an index into the `scenes` slice
    /// `render` is given (`0` and a single scene by default). Set via
    /// [`set_scene_viewport_scene`](WindowRenderer::set_scene_viewport_scene).
    pub(crate) scene_index: usize,
    /// Which of that scene's cameras frames this viewport (the app's per-viewport
    /// camera index; `0` and a single camera for one viewport). Set via
    /// [`set_scene_viewport_camera`](WindowRenderer::set_scene_viewport_camera).
    pub(crate) camera_index: usize,
    /// Re-render this target next frame: set when (re)created and when the scene
    /// reports new work. OR-ed with [`Pass3d::is_dirty`](crate::Pass3d::is_dirty),
    /// so a clean viewport composites its cached texture (the ~80% scene-pass skip).
    pub(crate) needs_render: bool,
}

/// A single window's render target: surface, swapchain, per-frame sync, the 2D/3D
/// passes and the offscreen 3D viewport. All GPU work for one window lives here;
/// the shared core comes in as `&RenderContext`, the [`MemoryAllocator`] as `&mut`
/// on allocating calls. It can't clean up in `Drop` (needs both), so the owner must
/// call `Self::destroy` first.
pub struct WindowRenderer {
    surface: vk::SurfaceKHR,
    pass2d: Pass2d,
    /// Offscreen 3D viewports: each is a [`RenderTarget`] the scene renders into
    /// (colour + its own depth, sized to a panel for a correct aspect), composited
    /// by the UI pass via `ui.image(id)` like a [`Layer`]. So N rearrangeable 3D
    /// panels place + z-order through the 2D layout. Empty until the app creates
    /// one via [`create_scene_viewport`](Self::create_scene_viewport).
    viewports: Vec<SceneViewport>,
    /// Window-sized depth for the **direct** 3D-root path; `None` until a direct
    /// window first records, recreated to match the swapchain.
    window_depth: Option<DepthTarget>,
    /// How this window's 3D scene reaches the swapchain — offscreen-composited
    /// ([`Direct::Off`]) or rendered directly into it. Set wholesale via
    /// [`set_direct`](Self::set_direct).
    direct: Direct,
    /// 2D content layers (cached panels / mini-games): each is a `DrawList`
    /// rendered to its own texture and composited via `ui.image(id)` (stable
    /// ids from [`create_layer`](Self::create_layer)), re-rendered only when
    /// dirty. Bindless slots start after the viewport's.
    layers: Vec<Layer>,
    /// UI resources taken out of service while in-flight frames may still sample
    /// them (removed layers, replaced atlases, resized viewports). One rule:
    /// `(slot, payload, safe-at frame)`, freed once that frame's fence is waited
    /// (see [`retire_resources`](Self::retire_resources)) — never a device-idle stall.
    retiring: Vec<(u32, Retired, u64)>,
    /// Replaced image-available semaphores (a pre-acquired image invalidated
    /// by a rebuild), freed a few frames later — the acquire's signal op
    /// comes from the presentation engine, which no core wait covers.
    retiring_semaphores: Vec<(vk::Semaphore, u64)>,
    /// Swapchains replaced by a rebuild, parked with everything only they may
    /// reference (views + present-wait semaphores) instead of a device-idle drain
    /// (the stall that froze interactive resizes). Freed once the frame-fence
    /// window passes and (with maintenance1) their present fences signal.
    retiring_swapchains: Vec<RetiredSwapchain>,
    /// Recyclable present fences (swapchain-maintenance1): each present
    /// signals one, proving when the engine is done with that image — the
    /// signal `recreate_swapchain` needs to free retired chains without an
    /// idle wait. Empty on devices without the extension.
    present_fences_free: Vec<vk::Fence>,
    /// Present fences outstanding against the *current* swapchain, recycled
    /// as they signal; a rebuild hands them to the retired entry.
    present_fences_inflight: Vec<vk::Fence>,
    /// Bindless slots returned by retired layers/atlases/viewports, reused
    /// before `next_slot` grows the range.
    free_slots: Vec<u32>,
    /// Next never-used bindless texture slot (0 = permanent placeholder; the font
    /// atlas, 2D layers and 3D scene viewports rotate through dynamic slots from 1).
    next_slot: u32,
    /// Monotonic count of frames drawn, advanced after each frame-fence wait;
    /// drives layer retirement.
    frame_counter: u64,
    /// Next stable layer id to hand out (`LAYER_ID_BASE | n`); never reused —
    /// a stale id in a late draw list then names nothing instead of someone
    /// else's layer.
    next_layer_id: u32,
    pub(crate) swapchain: Swapchain,
    pub(crate) frames: Vec<FrameSync>,
    /// One semaphore per swapchain image, signaled by the submission that
    /// renders into that image and waited on by present. Indexed by image
    /// index (not frame index) to avoid reusing a semaphore still pending in
    /// the presentation engine.
    render_finished: Vec<vk::Semaphore>,
    pub(crate) frame_index: usize,
    extent_hint: vk::Extent2D,
    /// A swapchain image [`ready`](Self::ready) acquired ahead of the frame
    /// (`(image index, suboptimal)`), consumed by the next
    /// [`render`](Self::render); invalidated when the swapchain is rebuilt.
    acquired: Option<(u32, bool)>,
    /// Whether this window's surface supports present-wait2 (device features
    /// plus the mandatory per-surface capability): swapchains then carry the
    /// id/wait create flags and every present is tagged with a monotonic id,
    /// the precondition for
    /// [`start_present_pacing`](Self::start_present_pacing).
    present_wait2: bool,
    /// The id the last present on the *current* swapchain carried (`0` =
    /// none yet); ids restart per swapchain generation, as the spec scopes
    /// them. Only advanced while [`present_wait2`](Self::present_wait2).
    present_id: u64,
    /// The present-wait2 waiter thread, once a backend asked for event
    /// pacing — it turns "present `id` reached the screen" into the
    /// backend's wakeup. See [`pacer`](crate::pacer).
    pacer: Option<PresentPacer>,
    /// An out-of-date *present* asked for a rebuild, deferred to the next frame's
    /// entry rather than the present path (recreating mid-present stalls and
    /// thrashes window-sized allocations during a resize — the deferred-recreate
    /// pattern). An out-of-date *acquire* in `ready` is already at frame entry, so
    /// it rebuilds inline.
    swapchain_dirty: bool,
    /// Set by [`request_screenshot`](Self::request_screenshot); the next rendered
    /// frame is copied to `screenshot_buffer` and read back into `screenshot_out`.
    pub(crate) screenshot_requested: bool,
    pub(crate) screenshot_buffer: Option<Buffer>,
    pub(crate) screenshot_out: Option<(Vec<u8>, u32, u32)>,
    /// Set by [`destroy`](Self::destroy). The `Drop` below debug-asserts on it
    /// so a renderer dropped without `destroy` (which needs the context and
    /// allocator `Drop` cannot reach) is caught in development — the RAII
    /// guard a manual-teardown resource cannot give itself.
    destroyed: bool,
}

impl Drop for WindowRenderer {
    fn drop(&mut self) {
        // `destroy(ctx, alloc)` is the real teardown — it needs the shared
        // context and allocator, which `Drop` has no way to reach. This only
        // catches the mistake of forgetting it (a GPU-resource leak) in debug
        // builds; in release it compiles away.
        debug_assert!(
            self.destroyed,
            "WindowRenderer dropped without `destroy(ctx, alloc)` — its GPU \
             resources leak; call it before dropping the renderer"
        );
    }
}

impl WindowRenderer {
    /// Creates the window's surface, swapchain, per-frame sync, and the 2D/3D
    /// passes, using the shared `ctx`.
    pub fn new<W>(
        ctx: &RenderContext,
        alloc: &mut MemoryAllocator,
        window: &W,
        width: u32,
        height: u32,
    ) -> Result<Self>
    where
        W: HasDisplayHandle + HasWindowHandle,
    {
        let display_handle = window
            .display_handle()
            .context("failed to get the window display handle")?
            .as_raw();
        let window_handle = window
            .window_handle()
            .context("failed to get the window handle")?
            .as_raw();

        let surface_factory =
            ash_window::SurfaceFactory::new(&ctx.entry, &ctx.instance, display_handle)
                .context("failed to create the Vulkan surface factory")?;
        let surface = unsafe {
            surface_factory
                .create_surface(window_handle, None)
                .context("failed to create the Vulkan window surface")?
        };
        // The device was selected against the first window; verify this window's
        // surface can be presented to on the same queue family before building on
        // it (on a shared compositor this holds, but check rather than assume).
        if !surface_present_supported(&ctx.surface_loader, &ctx.physical, surface)? {
            unsafe { ctx.surface_loader.destroy_surface(surface, None) };
            bail!("the device's queue family cannot present to this window's surface");
        }

        // Present-wait2 needs the per-surface capability (the query v1
        // lacked); when it holds, every swapchain generation opts in via the
        // create flags so presents can be tagged and waited on.
        let present_wait2 =
            surface_present_wait2_supported(ctx.surface_caps2.as_ref(), &ctx.physical, surface)
                .unwrap_or(false);
        let extent_hint = vk::Extent2D { width, height };
        // The opt-in flags ride every generation of this window's swapchain
        // (the spec requires them for id tagging and the wait).
        let flags = if present_wait2 {
            vk::SwapchainCreateFlagsKHR::PRESENT_ID_2 | vk::SwapchainCreateFlagsKHR::PRESENT_WAIT_2
        } else {
            vk::SwapchainCreateFlagsKHR::empty()
        };
        let swapchain = Swapchain::new(
            &ctx.instance,
            &ctx.device,
            ctx.physical.handle,
            &ctx.surface_loader,
            surface,
            extent_hint,
            flags,
        )?;

        let frames = create_frames(&ctx.device, ctx.physical.queue_family_index)?;
        let render_finished = create_semaphores(&ctx.device, swapchain.images.len())?;

        let pass2d = Pass2d::new(
            &ctx.device,
            alloc,
            ctx.queue(),
            ctx.physical.queue_family_index,
            swapchain.format,
            ctx.pipeline_cache,
        )?;
        Ok(Self {
            surface,
            pass2d,
            viewports: Vec::new(),
            window_depth: None,
            direct: Direct::Off,
            layers: Vec::new(),
            retiring: Vec::new(),
            retiring_semaphores: Vec::new(),
            retiring_swapchains: Vec::new(),
            present_fences_free: Vec::new(),
            present_fences_inflight: Vec::new(),
            free_slots: Vec::new(),
            // Slot 0 is the permanent placeholder; dynamic slots start at 1.
            next_slot: 1,
            frame_counter: 0,
            next_layer_id: 0,
            swapchain,
            frames,
            render_finished,
            frame_index: 0,
            extent_hint,
            acquired: None,
            present_wait2,
            present_id: 0,
            pacer: None,
            swapchain_dirty: false,
            screenshot_requested: false,
            screenshot_buffer: None,
            screenshot_out: None,
            destroyed: false,
        })
    }

    /// Bundles this renderer with the shared `ctx` and `alloc` into a
    /// [`Renderer`] — the ergonomic surface for every per-window operation.
    /// Call it each time a host callback needs the renderer and chain the
    /// work off it (`window.bind(ctx, alloc).render(ui, scale)`): the bundle
    /// borrows, owns nothing, and supplies `(ctx, alloc)` to the calls that
    /// need them, so application and host code never thread them by hand.
    pub fn bind<'a>(
        &'a mut self,
        ctx: &'a RenderContext,
        alloc: &'a mut MemoryAllocator,
    ) -> Renderer<'a> {
        Renderer {
            ctx,
            alloc,
            target: RendererTarget::Window(self),
        }
    }

    /// Starts display-event frame pacing for this window, when the surface
    /// supports present-wait2: a waiter thread calls `notify` each time a
    /// presented frame actually reaches the screen — the backend wakes its
    /// loop on it and releases the driver's frame hold. Returns whether the
    /// pacer engaged (`false` = unsupported; the backend keeps clock pacing
    /// as the floor either way). Idempotent. `notify` must only wake the
    /// loop (post a message), never touch GPU state.
    pub(crate) fn start_present_pacing(
        &mut self,
        ctx: &RenderContext,
        notify: Box<dyn Fn() + Send + Sync>,
    ) -> bool {
        if !self.present_wait2 {
            return false;
        }
        if self.pacer.is_none() {
            self.pacer = Some(PresentPacer::new(&ctx.instance, &ctx.device, notify));
            tracing::info!("present-wait2 frame pacing engaged");
        }
        true
    }

    /// This window's swapchain color format — the format an app-owned scene's
    /// offscreen pass must render into (it composites through the viewport,
    /// which inherits this format).
    pub fn swapchain_format(&self) -> vk::Format {
        self.swapchain.format
    }

    /// Sets how this window's 3D scene reaches the swapchain (see [`Direct`]): the
    /// scene's offscreen viewport composited by the 2D pass ([`Direct::Off`], the
    /// default), or rendered directly into the swapchain ([`Whole`](Direct::Whole)
    /// / [`Region`](Direct::Region)) with the 2D pass over it. Set wholesale, so the
    /// mode and target can never disagree.
    pub(crate) fn set_direct(&mut self, direct: Direct) {
        self.direct = direct;
    }

    /// This window's swapchain size `(width, height)` in physical pixels — what a
    /// nested scene sizes its panel rectangle against.
    pub(crate) fn window_extent(&self) -> (u32, u32) {
        (self.swapchain.extent.width, self.swapchain.extent.height)
    }

    /// Ensures `window_depth` exists and matches the swapchain extent before a
    /// direct frame records, recreating it on a resize. The recreate idles the
    /// device first (the old depth may be in flight) — cheap, as resize is rare
    /// and already stalls on the swapchain rebuild.
    fn ensure_window_depth(
        &mut self,
        ctx: &RenderContext,
        alloc: &mut MemoryAllocator,
    ) -> Result<()> {
        let extent = self.swapchain.extent;
        if self
            .window_depth
            .as_ref()
            .is_some_and(|d| d.extent == extent)
        {
            return Ok(());
        }
        if let Some(old) = self.window_depth.take() {
            unsafe {
                let _ = ctx.device.device_wait_idle();
                ctx.device.destroy_image_view(old.view, None);
            }
            alloc.destroy_image(old.image);
        }
        let image = alloc.create_image(
            extent.width,
            extent.height,
            1,
            DEPTH_FORMAT,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            MemoryUsage::GpuOnly,
            true,
        )?;
        let view = create_image_view(
            &ctx.device,
            image.handle,
            DEPTH_FORMAT,
            subresource_range(vk::ImageAspectFlags::DEPTH, 0, 1),
        )?;
        self.window_depth = Some(DepthTarget {
            image,
            view,
            state: ResourceState::undefined(),
            extent,
        });
        Ok(())
    }

    /// The renderer's monotonic frame counter — the clock an app-owned scene's
    /// load-time calls (`set_scene`) and the per-frame `poll` (driven by the
    /// renderer) share, so their retire-fence windows align.
    pub fn frame_counter(&self) -> u64 {
        self.frame_counter
    }

    /// Scene viewport `id`'s current extent — the aspect an app-owned scene's
    /// `view_proj` must match to fill what is composited. `None` for an unknown id.
    pub fn scene_viewport_extent(&self, id: ImageId) -> Option<vk::Extent2D> {
        self.viewports
            .iter()
            .find(|v| v.id == id.0)
            .map(|v| v.target.extent)
    }

    /// Creates an offscreen 3D viewport of `width`x`height` physical pixels,
    /// returning its stable id (so `ui.image(id)` composites it) — the 3D analog of
    /// [`create_layer`](Self::create_layer), sharing its slot/retire machinery. The
    /// scene renders into it and the 2D layout places + z-orders it like any image;
    /// resize/remove via [`resize_scene_viewport`](Self::resize_scene_viewport) /
    /// [`remove_scene_viewport`](Self::remove_scene_viewport).
    pub(crate) fn create_scene_viewport(
        &mut self,
        ctx: &RenderContext,
        alloc: &mut MemoryAllocator,
        width: u32,
        height: u32,
    ) -> Result<ImageId> {
        let slot = self.alloc_ui_slot(ctx, alloc)?;
        let extent = vk::Extent2D {
            width: width.max(1),
            height: height.max(1),
        };
        let id = LAYER_ID_BASE | self.next_layer_id;
        let built = RenderTarget::new(&ctx.device, alloc, extent, self.swapchain.format);
        let target = self.reclaim_on_err(slot, built)?;
        self.next_layer_id += 1;
        self.pass2d
            .set_image_at(&ctx.device, slot, target.color_view);
        self.pass2d.set_name(id, slot);
        self.viewports.push(SceneViewport {
            target,
            id,
            slot,
            scene_index: 0,
            camera_index: 0,
            needs_render: true,
        });
        Ok(ImageId(id))
    }

    /// Resizes scene viewport `id` in place: a fresh target (in a fresh slot) at the
    /// new size under the *same* id, the old one retired behind the frames still
    /// sampling it (lists resolve the id at record time, so no one-frame stretch).
    /// No-op for an unknown id or unchanged size.
    pub(crate) fn resize_scene_viewport(
        &mut self,
        ctx: &RenderContext,
        alloc: &mut MemoryAllocator,
        id: ImageId,
        width: u32,
        height: u32,
    ) -> Result<()> {
        let Some(pos) = self.viewports.iter().position(|v| v.id == id.0) else {
            return Ok(());
        };
        let extent = vk::Extent2D {
            width: width.max(1),
            height: height.max(1),
        };
        if self.viewports[pos].target.extent == extent {
            return Ok(());
        }
        let slot = self.alloc_ui_slot(ctx, alloc)?;
        let built = RenderTarget::new(&ctx.device, alloc, extent, self.swapchain.format);
        let target = self.reclaim_on_err(slot, built)?;
        let view = target.color_view;
        let vp = &mut self.viewports[pos];
        let old_target = std::mem::replace(&mut vp.target, target);
        let old_slot = std::mem::replace(&mut vp.slot, slot);
        vp.needs_render = true;
        self.pass2d.set_image_at(&ctx.device, slot, view);
        self.pass2d.set_name(id.0, slot);
        self.retiring
            .push((old_slot, Retired::Viewport(old_target), self.retire_at()));
        Ok(())
    }

    /// Removes scene viewport `id`: its texture and slot are reclaimed once no
    /// in-flight frame may still sample it. No-op for an unknown id.
    pub(crate) fn remove_scene_viewport(&mut self, id: ImageId) {
        if let Some(pos) = self.viewports.iter().position(|v| v.id == id.0) {
            let vp = self.viewports.remove(pos);
            self.pass2d.remove_name(id.0);
            self.retiring
                .push((vp.slot, Retired::Viewport(vp.target), self.retire_at()));
        }
    }

    /// Binds scene viewport `id` to the scene's `camera_index`-th camera (the index
    /// [`Pass3d::record_offscreen`](crate::Pass3d::record_offscreen) frames it from),
    /// marking it for re-render. No-op for an unknown id. Default is `0`.
    pub(crate) fn set_scene_viewport_camera(&mut self, id: ImageId, camera_index: usize) {
        if let Some(vp) = self.viewports.iter_mut().find(|v| v.id == id.0)
            && vp.camera_index != camera_index
        {
            vp.camera_index = camera_index;
            vp.needs_render = true;
        }
    }

    /// Binds scene viewport `id` to the `scene_index`-th scene of the `render`
    /// slice — for showing *different* 3D content per panel. No-op for an unknown
    /// id. Default is `0` (the single-scene case).
    pub(crate) fn set_scene_viewport_scene(&mut self, id: ImageId, scene_index: usize) {
        if let Some(vp) = self.viewports.iter_mut().find(|v| v.id == id.0)
            && vp.scene_index != scene_index
        {
            vp.scene_index = scene_index;
            vp.needs_render = true;
        }
    }

    /// Creates a 2D content layer of `width`x`height` physical pixels, returning its
    /// stable layer id (so `ui.image(id)` composites it). The id is a *name* resolved
    /// to the current texture at record time, so it survives
    /// [`resize_layer`](Self::resize_layer). Transparent until
    /// [`set_layer_content`](Self::set_layer_content) fills it; re-rendered only on
    /// change. The bindless array grows past the slot count, so there's no fixed
    /// layer budget (only the device's descriptor limit).
    pub(crate) fn create_layer(
        &mut self,
        ctx: &RenderContext,
        alloc: &mut MemoryAllocator,
        width: u32,
        height: u32,
    ) -> Result<ImageId> {
        let slot = self.alloc_ui_slot(ctx, alloc)?;
        let extent = vk::Extent2D {
            width: width.max(1),
            height: height.max(1),
        };
        let id = LAYER_ID_BASE | self.next_layer_id;
        let built = Layer::new(&ctx.device, alloc, extent, self.swapchain.format, id, slot);
        let layer = self.reclaim_on_err(slot, built)?;
        self.next_layer_id += 1;
        self.pass2d
            .set_image_at(&ctx.device, slot, layer.color_view);
        self.pass2d.set_name(id, slot);
        self.layers.push(layer);
        Ok(ImageId(id))
    }

    /// Resizes layer `id` in place: a fresh texture (in a fresh slot) at the new
    /// size under the *same* stable id, the old target retired behind the frames
    /// still sampling it. Lists resolve the id at record time, so even a list built
    /// *before* this call composites the new, exactly-sized texture (no one-frame
    /// stretch). Content resets — set it before the next frame or the layer renders
    /// transparent. No-op for an unknown id or unchanged size.
    pub(crate) fn resize_layer(
        &mut self,
        ctx: &RenderContext,
        alloc: &mut MemoryAllocator,
        id: ImageId,
        width: u32,
        height: u32,
    ) -> Result<()> {
        let id = id.0;
        let Some(pos) = self.layers.iter().position(|l| l.id == id) else {
            return Ok(());
        };
        let extent = vk::Extent2D {
            width: width.max(1),
            height: height.max(1),
        };
        if self.layers[pos].extent == extent {
            return Ok(());
        }
        let slot = self.alloc_ui_slot(ctx, alloc)?;
        let replaced = self.layers[pos].replace_target(
            &ctx.device,
            alloc,
            extent,
            self.swapchain.format,
            slot,
        );
        let (old_slot, old_image, old_view) = self.reclaim_on_err(slot, replaced)?;
        let view = self.layers[pos].color_view;
        self.pass2d.set_image_at(&ctx.device, slot, view);
        self.pass2d.set_name(id, slot);
        self.retiring.push((
            old_slot,
            Retired::LayerTarget(old_image, old_view),
            self.retire_at(),
        ));
        Ok(())
    }

    /// Hands `result` through, returning `slot` to the free list on error —
    /// the shared unwind of every "allocate a slot, then build the resource
    /// for it" path.
    fn reclaim_on_err<T>(&mut self, slot: u32, result: Result<T>) -> Result<T> {
        if result.is_err() {
            self.free_slots.push(slot);
        }
        result
    }

    /// Hands out a free UI bindless slot: a retired one if available, else the
    /// next never-used slot, reclaiming/growing the array when exhausted.
    /// Slots from here satisfy the update-after-bind contract — no pending
    /// frame dynamically samples them.
    fn alloc_ui_slot(&mut self, ctx: &RenderContext, alloc: &mut MemoryAllocator) -> Result<u32> {
        if self.free_slots.is_empty() && self.next_slot >= self.pass2d.capacity() {
            // Out of slots: reclaim retired-but-unfreed resources and, if that
            // yields nothing, grow the bindless array.
            self.reclaim_and_grow_ui_slots(ctx, alloc)?;
        }
        Ok(self.take_slot())
    }

    /// A banked free slot if one exists, else the next never-used index —
    /// `alloc_ui_slot` ensures capacity before calling this.
    fn take_slot(&mut self) -> u32 {
        self.free_slots.pop().unwrap_or_else(|| {
            let slot = self.next_slot;
            self.next_slot += 1;
            slot
        })
    }

    /// Replaces layer `id`'s content with `list` (authored in the layer's own
    /// pixel space) and marks it dirty, so it re-renders on the next frame. The
    /// GPU upload itself is deferred into [`render`](Self::render), after the
    /// frame fence — uploading here would overwrite mapped buffers a frame
    /// still in flight may be reading. Taken by value: an animated layer
    /// hands over a fresh list every frame, and a borrow would force a full
    /// vertex/index clone per frame here. A no-op if `id` is not a layer.
    pub(crate) fn set_layer_content(&mut self, id: ImageId, list: DrawList) {
        if let Some(layer) = self.layers.iter_mut().find(|l| l.id == id.0) {
            layer.set_pending(list);
        }
    }

    /// Removes layer `id`: draw lists naming it skip from the next record on
    /// (the id resolves to nothing), while its texture and slot are reclaimed
    /// only after every frame that may still sample it has finished (the
    /// private `retire_resources`) — no device-idle hitch.
    /// The slot is then reused by a later [`create_layer`](Self::create_layer);
    /// the id never is.
    pub(crate) fn remove_layer(&mut self, id: ImageId) {
        let id = id.0;
        if let Some(pos) = self.layers.iter().position(|l| l.id == id) {
            let layer = self.layers.remove(pos);
            self.pass2d.remove_name(id);
            // Lists carry the *id*, resolved at record time — no later
            // submission can reach the slot, so the standard window suffices.
            self.retiring
                .push((layer.slot, Retired::Layer(layer), self.retire_at()));
        }
    }

    /// Reclaims UI bindless slots when `alloc_ui_slot` finds none free: waits the
    /// device idle, frees every retiring layer/atlas immediately (the idle wait
    /// retires every in-flight frame), and if that yields no slot, grows the
    /// bindless array and rebinds the live images into the fresh descriptor set.
    /// The idle hitch is the rare price of growth, never a per-frame cost; the only
    /// hard bound is the device's update-after-bind descriptor limit.
    fn reclaim_and_grow_ui_slots(
        &mut self,
        ctx: &RenderContext,
        alloc: &mut MemoryAllocator,
    ) -> Result<()> {
        // No full device drain: once this window's in-flight frames are done,
        // every retiring resource's window has passed and the bindless array
        // can be rebound with nothing sampling the old descriptors.
        self.wait_frames_idle(&ctx.device)?;
        for (slot, resource, _) in self.retiring.drain(..) {
            self.pass2d.clear_image_at(&ctx.device, slot);
            self.free_slots.push(slot);
            unsafe { resource.destroy(&ctx.device, alloc) };
        }
        // The idle wait also retired every queue submission against any
        // parked swapchain, so the frame-fence window no longer gates them —
        // only their present fences do; reclaim what the engine released.
        // (`retiring_semaphores` stay on their frame-counter clock: their
        // pending signal op comes from the presentation engine, which a
        // device-idle wait does not cover.)
        self.drain_retired_swapchains(ctx, None);
        if !self.free_slots.is_empty() {
            return Ok(());
        }

        let needed = self.next_slot + 1;
        let limit = ctx.physical.max_update_after_bind_sampled_images;
        if needed > limit {
            bail!(
                "the UI needs {needed} bindless texture slots, but the device supports at most \
                 {limit} update-after-bind sampled images"
            );
        }
        let capacity = needed.next_power_of_two().min(limit);
        // `grow` rebinds the placeholder and the atlas (which the pass owns);
        // the scene viewports and layers are ours to rebind, each by its slot.
        self.pass2d.grow(&ctx.device, capacity)?;
        for viewport in &self.viewports {
            self.pass2d
                .set_image_at(&ctx.device, viewport.slot, viewport.target.color_view);
        }
        for layer in &self.layers {
            self.pass2d
                .set_image_at(&ctx.device, layer.slot, layer.color_view);
        }
        Ok(())
    }

    /// Waits until every in-flight render submission on *this window* completes —
    /// the targeted alternative to `device_wait_idle` for the rare paths that
    /// rewrite shared GPU state (a scene swap, a bindless grow). Tighter than an
    /// idle wait: it drains only this window's frame fences, not unrelated work or
    /// the presentation engine (a retired swapchain stays gated on its own present
    /// fences in [`drain_retired_swapchains`](Self::drain_retired_swapchains)).
    /// Unused slots start signaled, so it returns at once when nothing is in flight.
    fn wait_frames_idle(&self, device: &ash::Device) -> Result<()> {
        let fences: Vec<vk::Fence> = self.frames.iter().map(|f| f.in_flight_fence).collect();
        unsafe { device.wait_for_fences(&fences, true, u64::MAX) }
            .context("failed to wait for this window's in-flight frames")?;
        Ok(())
    }

    /// The frame counter value at which a resource taken out of service *now*
    /// has outlived every submission that may still sample it — the frame-
    /// fence window each retirement records as its `safe_at`.
    fn retire_at(&self) -> u64 {
        self.frame_counter + FRAMES_IN_FLIGHT as u64
    }

    /// Frees retired UI resources (layers, atlases, viewport targets) whose last
    /// possible sampling frame has completed. Runs right after the frame fence wait:
    /// a resource removed at frame `N` is sampled by submissions up to `N`, all
    /// retired once the counter reaches `N + FRAMES_IN_FLIGHT`. Each slot is rebound
    /// to the placeholder (a stale `ui.image(id)` then samples something defined)
    /// and returned to `free_slots`.
    fn retire_resources(&mut self, ctx: &RenderContext, alloc: &mut MemoryAllocator) {
        let frame_counter = self.frame_counter;
        for (slot, resource, _) in self
            .retiring
            .extract_if(.., |&mut (_, _, safe_at)| frame_counter >= safe_at)
        {
            self.pass2d.clear_image_at(&ctx.device, slot);
            self.free_slots.push(slot);
            unsafe { resource.destroy(&ctx.device, alloc) };
        }
        // Present-wait semaphores parked by a swapchain rebuild — see
        // `recreate_swapchain` for the retirement rationale.
        self.retiring_semaphores.retain(|&(semaphore, safe_at)| {
            if frame_counter >= safe_at {
                unsafe { ctx.device.destroy_semaphore(semaphore, None) };
                false
            } else {
                true
            }
        });
        // Recycle the current chain's present fences as they signal, so a
        // steady resize cycles a handful instead of growing the pool.
        let device = &ctx.device;
        let (inflight, free) = (
            &mut self.present_fences_inflight,
            &mut self.present_fences_free,
        );
        inflight.retain(|&fence| match unsafe { device.get_fence_status(fence) } {
            Ok(true) => {
                free.push(fence);
                false
            }
            _ => true,
        });
        // Swapchains parked by a rebuild — see `drain_retired_swapchains`.
        self.drain_retired_swapchains(ctx, Some(frame_counter));
    }

    /// Frees parked swapchains whose retire conditions hold: the frame-fence window
    /// passed (`counter` ≥ `safe_at`; `None` when a device-idle wait already
    /// retired every submission), every present fence signaled, and the
    /// present-wait2 pacer is not *inside* a wait on the chain (the one overlap
    /// `vkDestroySwapchainKHR` forbids; waits are sliced, so a deferral lasts one
    /// poll). Without maintenance1 `fences` is empty and the rebuild waited idle.
    fn drain_retired_swapchains(&mut self, ctx: &RenderContext, counter: Option<u64>) {
        let device = &ctx.device;
        let pacer = self.pacer.as_ref();
        for retired in self.retiring_swapchains.extract_if(.., |retired| {
            counter.is_none_or(|counter| counter >= retired.safe_at)
                && pacer.is_none_or(|pacer| !pacer.is_inside(retired.handle))
                && retired
                    .fences
                    .iter()
                    .all(|&fence| unsafe { device.get_fence_status(fence) } == Ok(true))
        }) {
            unsafe {
                for view in retired.views {
                    ctx.device.destroy_image_view(view, None);
                }
                for semaphore in retired.semaphores {
                    ctx.device.destroy_semaphore(semaphore, None);
                }
                self.swapchain
                    .loader()
                    .destroy_swapchain(retired.handle, None);
            }
            self.present_fences_free.extend(retired.fences);
        }
    }

    /// Updates the target size and rebuilds the swapchain. A zero dimension
    /// (minimized window) just records the size; rendering is skipped until it
    /// becomes non-zero again. A size equal to the current one is a no-op —
    /// windowing systems report "resizes" on focus/state changes too, and a
    /// full swapchain rebuild (with its device-idle wait) on every alt-tab
    /// would be a visible hitch.
    pub(crate) fn resize(&mut self, ctx: &RenderContext, width: u32, height: u32) -> Result<()> {
        if width == self.extent_hint.width && height == self.extent_hint.height {
            return Ok(());
        }
        self.extent_hint = vk::Extent2D { width, height };
        if self.is_minimized() {
            return Ok(());
        }
        self.recreate_swapchain(ctx)
    }

    /// Uploads the UI coverage atlas (e.g. the font glyph atlas) the UI pass
    /// samples. `bytes` is tightly packed R8, `width * height`.
    ///
    /// The new atlas binds into a fresh bindless slot while frames in flight
    /// keep sampling the previous one, which then retires like a removed
    /// layer — so a lazily baked glyph (the common reason the atlas changes
    /// mid-session) never stalls the pipeline with a device-idle wait.
    pub(crate) fn set_ui_atlas(
        &mut self,
        ctx: &RenderContext,
        alloc: &mut MemoryAllocator,
        bytes: &[u8],
        width: u32,
        height: u32,
    ) -> Result<()> {
        let slot = self.alloc_ui_slot(ctx, alloc)?;
        let uploaded = Texture::upload(
            &ctx.device,
            alloc,
            ctx.queue(),
            ctx.physical.queue_family_index,
            bytes,
            width,
            height,
            vk::Format::R8_UNORM,
        );
        let texture = self.reclaim_on_err(slot, uploaded)?;
        if let Some((old_slot, old_texture)) = self.pass2d.install_atlas(&ctx.device, slot, texture)
        {
            self.retiring
                .push((old_slot, Retired::Texture(old_texture), self.retire_at()));
        }
        Ok(())
    }

    /// Renders and presents a single frame, drawing `ui` on top (`ui_scale` is the
    /// HiDPI factor mapping logical coords to the physical swapchain). Returns
    /// whether a frame reached the surface — `false` means the swapchain was out of
    /// date and nothing showed; it is flagged
    /// ([`swapchain_dirty`](Self::swapchain_dirty)) and rebuilt at the *next* call's
    /// entry (never inline), so keep the redraw pending and render again.
    pub(crate) fn render(
        &mut self,
        ctx: &RenderContext,
        alloc: &mut MemoryAllocator,
        ui: &DrawList,
        ui_scale: f32,
        scenes: &mut [&mut dyn crate::Pass3d],
    ) -> Result<bool> {
        if self.is_minimized() {
            // Nothing to show — but report it as presented so the caller paces
            // this window normally: its event hold then orphans onto the
            // lost-signal fallback, the ~1 fps a hidden window should sit at.
            // Reporting "not shown" instead would spin a continuous one.
            return Ok(true);
        }
        // Deferred recreate from a prior frame's out-of-date verdict — done
        // here, at frame entry on a quiet swapchain, never inline in the
        // present path below. `ready` flushes the same flag, so on the normal
        // path it has already run; this covers a `render` with no preceding
        // `ready`.
        if self.swapchain_dirty {
            self.recreate_swapchain(ctx)?;
            self.swapchain_dirty = false;
        }
        let rebuild = self.draw_frame(ctx, alloc, ui, ui_scale, scenes)?;
        // An out-of-date acquire/present (nothing shown), or a suboptimal one
        // whose surface has moved past the chain: flag the rebuild for the
        // *next* frame's entry instead of recreating here. Recreating in the
        // present path stalls and thrashes window-sized allocations at input
        // rate during a resize — the deferred-recreate pattern every Vulkan
        // renderer settles on. Nothing showed on out-of-date, so the caller
        // pulls the next frame in promptly and it rebuilds then.
        match rebuild {
            Rebuild::OutOfDate => self.swapchain_dirty = true,
            Rebuild::Suboptimal if self.extent_hint != self.swapchain.extent => {
                self.swapchain_dirty = true;
            }
            _ => {}
        }
        // Whether a frame reached the surface (so the pacer is tracking it).
        // Only an out-of-date present showed nothing; a not-ready (`Skipped`)
        // acquire did too, but `ready` gates that off the normal path. On
        // `false` the caller keeps the redraw pending, so the next turn retries
        // on the rebuilt chain.
        Ok(!matches!(rebuild, Rebuild::OutOfDate | Rebuild::Skipped))
    }

    /// Tears down every per-window GPU resource using the shared `ctx`. Call once,
    /// before the context is dropped; the `WindowRenderer` must not be used after.
    pub(crate) fn destroy(&mut self, ctx: &RenderContext, alloc: &mut MemoryAllocator) {
        // First: stop the present-wait2 pacer (its drop joins the waiter,
        // which leaves any sliced wait within ~ms) — no thread may sit
        // inside a wait on a swapchain this teardown is about to destroy.
        self.pacer = None;
        unsafe {
            let _ = ctx.device.device_wait_idle();

            for semaphore in self.render_finished.drain(..) {
                ctx.device.destroy_semaphore(semaphore, None);
            }
            for frame in self.frames.drain(..) {
                ctx.device.destroy_semaphore(frame.image_available, None);
                ctx.device.destroy_fence(frame.in_flight_fence, None);
                // Destroying the pool frees its command buffers.
                ctx.device.destroy_command_pool(frame.command_pool, None);
            }
            for viewport in self.viewports.drain(..) {
                viewport.target.destroy(&ctx.device, alloc);
            }
            if let Some(depth) = self.window_depth.take() {
                ctx.device.destroy_image_view(depth.view, None);
                alloc.destroy_image(depth.image);
            }
            for layer in self.layers.drain(..) {
                layer.destroy(&ctx.device, alloc);
            }
            // Resources still waiting out their retire frames are safe to
            // free now too — the idle wait above covers them.
            for (_, resource, _) in self.retiring.drain(..) {
                resource.destroy(&ctx.device, alloc);
            }
            for (semaphore, _) in self.retiring_semaphores.drain(..) {
                ctx.device.destroy_semaphore(semaphore, None);
            }
            // Wait every outstanding present fence (retired chains and the
            // current one): with maintenance1 this — not the idle wait — is
            // what proves the presentation engine released the images and
            // their wait semaphores.
            let outstanding: Vec<vk::Fence> = self
                .present_fences_inflight
                .iter()
                .copied()
                .chain(
                    self.retiring_swapchains
                        .iter()
                        .flat_map(|retired| retired.fences.iter().copied()),
                )
                .collect();
            if !outstanding.is_empty() {
                let _ = ctx.device.wait_for_fences(&outstanding, true, u64::MAX);
            }
            self.present_fences_free
                .append(&mut self.present_fences_inflight);
            // Every fence is signaled and the pacer is gone, so the standard
            // drain frees each parked chain (views, semaphores, swapchain)
            // and recycles its fences into the free list destroyed below.
            self.drain_retired_swapchains(ctx, None);
            for fence in self.present_fences_free.drain(..) {
                ctx.device.destroy_fence(fence, None);
            }
            self.pass2d.destroy(&ctx.device, alloc);
            if let Some(buffer) = self.screenshot_buffer.take() {
                alloc.destroy_buffer(buffer);
            }
            self.swapchain.destroy(&ctx.device);
            ctx.surface_loader.destroy_surface(self.surface, None);
        }
        self.destroyed = true;
    }

    fn is_minimized(&self) -> bool {
        self.extent_hint.width == 0 || self.extent_hint.height == 0
    }

    /// Whether [`render`](Self::render) would present promptly: the frame slot's
    /// fence has retired (or does within the grace period) *and* a swapchain image
    /// could be acquired (kept for the following `render`, which then can't stall).
    /// The per-window pacing signal (shaped for `default_2d::host::Host::ready`,
    /// which this crate doesn't depend on): without it, one occluded surface could
    /// block the acquire forever and freeze every window on the same loop.
    pub(crate) fn ready(&mut self, ctx: &RenderContext) -> bool {
        if self.is_minimized() {
            // `render` skips minimized windows without blocking.
            return true;
        }
        // Deferred recreate from a prior out-of-date verdict — at frame entry,
        // before the acquire below, on a quiet swapchain (never mid-present).
        if self.swapchain_dirty {
            if let Err(error) = self.recreate_swapchain(ctx) {
                tracing::error!(?error, "failed to recreate a stale swapchain");
                return false;
            }
            self.swapchain_dirty = false;
        }
        let frame = &self.frames[self.frame_index];
        let fence_done = unsafe {
            ctx.device
                .wait_for_fences(&[frame.in_flight_fence], true, READY_GRACE_NS)
                .is_ok()
        };
        if !fence_done {
            return false;
        }
        if self.acquired.is_some() {
            return true;
        }
        let acquire = unsafe {
            self.swapchain.loader().acquire_next_image(
                self.swapchain.handle,
                READY_GRACE_NS,
                frame.image_available,
                vk::Fence::null(),
            )
        };
        match acquire {
            Ok(acquired) => {
                self.acquired = Some(acquired);
                true
            }
            // No image within the grace period — the window is throttled or
            // occluded; come back next turn.
            Err(vk::Result::TIMEOUT | vk::Result::NOT_READY) => false,
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                // Stale swapchain — rebuild now: this is frame entry, *before*
                // any present, so it is not the present-path recreate the
                // deferred flag avoids. Doing it here (rather than flagging)
                // keeps a window whose frame was wanted only by a caret blink
                // or a paced hold from parking on a stale chain. Retry next
                // turn on the fresh one.
                if let Err(error) = self.recreate_swapchain(ctx) {
                    tracing::error!(?error, "failed to recreate an out-of-date swapchain");
                }
                false
            }
            Err(error) => {
                // Let `render` run and surface the error: its own acquire is
                // bounded (`ACQUIRE_TIMEOUT_NS`), so a persistent failure
                // ends the run with the error instead of hanging the loop.
                tracing::error!(?error, "failed to acquire a swapchain image");
                true
            }
        }
    }

    /// Acquires, records, submits and presents one frame, reporting whether
    /// (and how urgently) the swapchain wants a rebuild afterwards.
    fn draw_frame(
        &mut self,
        ctx: &RenderContext,
        alloc: &mut MemoryAllocator,
        ui: &DrawList,
        ui_scale: f32,
        scenes: &mut [&mut dyn crate::Pass3d],
    ) -> Result<Rebuild> {
        let frame = &self.frames[self.frame_index];
        let image_available = frame.image_available;
        let in_flight_fence = frame.in_flight_fence;
        let command_buffer = frame.command_buffer;
        let command_pool = frame.command_pool;

        unsafe {
            ctx.device
                .wait_for_fences(&[in_flight_fence], true, u64::MAX)
                .context("failed to wait for the frame fence")?;
        }

        // Use the image `ready` already acquired for this slot, when the host
        // asked; a standalone `render` (no `ready` call) acquires here — with
        // a bounded wait, never `u64::MAX`: an occluded Wayland surface whose
        // compositor stopped releasing buffers would otherwise block the
        // whole event loop on this one window (on a timeout the semaphore is
        // left unsignaled, so the slot is safe to retry).
        let acquire = match self.acquired.take() {
            Some(acquired) => Ok(acquired),
            None => unsafe {
                self.swapchain.loader().acquire_next_image(
                    self.swapchain.handle,
                    ACQUIRE_TIMEOUT_NS,
                    image_available,
                    vk::Fence::null(),
                )
            },
        };
        let (image_index, suboptimal) = match acquire {
            Ok(acquired) => acquired,
            // Nothing was reset or submitted yet; the frame just skips.
            Err(vk::Result::TIMEOUT | vk::Result::NOT_READY) => return Ok(Rebuild::Skipped),
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => return Ok(Rebuild::OutOfDate),
            Err(err) => bail!("failed to acquire a swapchain image: {err:?}"),
        };

        unsafe {
            ctx.device
                .reset_fences(&[in_flight_fence])
                .context("failed to reset the frame fence")?;
            ctx.device
                .reset_command_pool(command_pool, vk::CommandPoolResetFlags::empty())
                .context("failed to reset the frame command pool")?;
        }

        // The fence wait above retired this slot's previous submission: count
        // the new frame and free any resources whose retire frame has passed.
        self.frame_counter += 1;
        self.retire_resources(ctx, alloc);
        // Advance the scene's streaming upload on the same clock: promote a
        // freshly uploaded scene once its fence signals (re-rendering the
        // viewport that showed the backdrop meanwhile) and free retired scenes.
        for (scene_index, s) in scenes.iter_mut().enumerate() {
            if s.poll(
                &ctx.device,
                alloc,
                ctx.queue(),
                ctx.physical.queue_family_index,
                self.frame_counter,
            ) {
                // This scene became re-renderable — re-render the viewports showing it.
                for vp in &mut self.viewports {
                    if vp.scene_index == scene_index {
                        vp.needs_render = true;
                    }
                }
            }
        }

        self.pass2d.prepare(alloc, self.frame_index, ui)?;
        // Layer content queued by `set_layer_content` is uploaded only now,
        // after the fence: this frame slot's previous submission has finished,
        // so the CPU write cannot race a GPU read.
        for layer in &mut self.layers {
            layer.flush_pending(alloc, self.frame_index)?;
        }
        self.prepare_screenshot(alloc)?;
        // A direct window needs its window-sized depth ready before the direct
        // pass records (recreated here on a resize).
        if !matches!(self.direct, Direct::Off) {
            self.ensure_window_depth(ctx, alloc)?;
        }
        // The swapchain image is freshly acquired; its graph state is local to this frame
        // (contents not preserved, the first barrier chains with the image-available semaphore).
        let mut swapchain_state = ResourceState::swapchain_acquired();
        let mut target = ColorTarget {
            image: self.swapchain.images[image_index as usize],
            view: self.swapchain.views[image_index as usize],
            extent: self.swapchain.extent,
            state: &mut swapchain_state,
        };
        self.record_frame(ctx, command_buffer, &mut target, ui_scale, scenes)?;
        // Final transition for presentation — the swapchain caller's job (the dmabuf caller
        // releases to the foreign queue family instead). NLL releases `target`'s borrow of
        // `swapchain_state` at the `record_frame` call above, so it is free to transition here.
        transition(
            &ctx.device,
            command_buffer,
            self.swapchain.images[image_index as usize],
            vk::ImageAspectFlags::COLOR,
            &mut swapchain_state,
            ResourceState::present(),
        );
        unsafe {
            ctx.device
                .end_command_buffer(command_buffer)
                .context("failed to finish recording the frame command buffer")?;
        }

        let render_finished = self.render_finished[image_index as usize];
        let command_buffer_infos =
            [vk::CommandBufferSubmitInfo::default().command_buffer(command_buffer)];
        let wait_infos = [vk::SemaphoreSubmitInfo::default()
            .semaphore(image_available)
            .stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)];
        let signal_infos = [vk::SemaphoreSubmitInfo::default()
            .semaphore(render_finished)
            .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
        let submits = [vk::SubmitInfo2::default()
            .wait_semaphore_infos(&wait_infos)
            .command_buffer_infos(&command_buffer_infos)
            .signal_semaphore_infos(&signal_infos)];
        ctx.queue()
            .submit2(&ctx.device, &submits, in_flight_fence)
            .context("failed to submit the frame command buffer")?;
        let wait_present = [render_finished];
        let swapchains = [self.swapchain.handle];
        let image_indices = [image_index];
        let mut present_info = vk::PresentInfoKHR::default()
            .wait_semaphores(&wait_present)
            .swapchains(&swapchains)
            .image_indices(&image_indices);
        // With swapchain-maintenance1, every present signals a fence — the
        // proof `recreate_swapchain` needs to free a retired chain (and its
        // semaphores) without a device-idle wait.
        let present_fences;
        let mut present_fence_info;
        if ctx.physical.swapchain_maintenance1.is_some() {
            let fence = self.take_present_fence(&ctx.device)?;
            present_fences = [fence];
            present_fence_info =
                vk::SwapchainPresentFenceInfoEXT::default().fences(&present_fences);
            present_info = present_info.push(&mut present_fence_info);
            self.present_fences_inflight.push(fence);
        }
        // Present-wait2: tag the present with the next monotonic id (scoped
        // to this swapchain generation — `recreate_swapchain` restarts it),
        // so the pacer thread can wait for exactly this frame to *show*.
        let present_ids;
        let mut present_id_info;
        if self.present_wait2 {
            self.present_id += 1;
            present_ids = [self.present_id];
            present_id_info = vk::PresentId2KHR::default().present_ids(&present_ids);
            present_info = present_info.push(&mut present_id_info);
        }
        let present = ctx.queue().present(self.swapchain.loader(), &present_info);
        let rebuild = match present {
            Ok(true) => Rebuild::Suboptimal,
            Ok(false) if suboptimal => Rebuild::Suboptimal,
            Ok(false) => Rebuild::No,
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => Rebuild::OutOfDate,
            Err(err) => bail!("failed to present a swapchain image: {err:?}"),
        };
        // The present was queued (even a suboptimal one shows): point the
        // pacer at it. An out-of-date present never shows — no target; the
        // retry presents (and re-targets) against the fresh chain.
        if !matches!(rebuild, Rebuild::OutOfDate)
            && let Some(pacer) = self.pacer.as_ref()
        {
            pacer.set_target(self.swapchain.handle, self.present_id);
        }

        self.finish_screenshot(ctx)?;
        self.frame_index = (self.frame_index + 1) % FRAMES_IN_FLIGHT;
        Ok(rebuild)
    }

    /// Records the scene + 2D UI into `target` using dynamic rendering, leaving it in
    /// COLOR_ATTACHMENT (or TRANSFER_SRC after a screenshot copy). Target-agnostic: the caller
    /// passes the swapchain image (present path) or a dmabuf pool slot (the Wayland present path)
    /// and applies the final transition itself (present, or a foreign-queue release).
    fn record_frame(
        &mut self,
        ctx: &RenderContext,
        command_buffer: vk::CommandBuffer,
        target: &mut ColorTarget,
        ui_scale: f32,
        scenes: &mut [&mut dyn crate::Pass3d],
    ) -> Result<()> {
        let image = target.image;
        let view = target.view;
        let extent = target.extent;

        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        unsafe {
            ctx.device
                .begin_command_buffer(command_buffer, &begin_info)
                .context("failed to begin recording the frame command buffer")?;
        }

        // Render the 3D scene into the offscreen viewport (its own color + depth,
        // sized to the widget rect for a correct aspect), then transition it to be
        // sampled by the UI. The viewport is single-buffered: this frame's scene
        // write is ordered after the previous frame's UI sample by the barriers.
        //
        // Reached only through the `Pass3d` trait — the whole cull → opaque +
        // materials → water → transitions sequence now lives in the scene's
        // `record`. Skipped entirely when the viewport target was not (re)created
        // and the scene reports clean (camera/scene/size unchanged): the cached
        // texture (left in SHADER_READ) is composited as-is, saving the whole
        // scene pass — ~80% of the GPU frame — on UI-only redraws.
        if !matches!(self.direct, Direct::Off) {
            // Direct 3D path: the scene renders straight into the swapchain colour
            // + window depth — a *sub-region* for a scene nested in a 2D panel, the
            // whole window for a 3D root — then the 2D `DrawList` composites over
            // it. The swapchain is not cached like the offscreen viewport, so every
            // frame fills it.
            transition(
                &ctx.device,
                command_buffer,
                image,
                vk::ImageAspectFlags::COLOR,
                target.state,
                ResourceState::color_attachment(),
            );
            // A single direct scene: the whole window for a 3D root
            // ([`Direct::Whole`]), or one panel rectangle for a scene nested in a 2D
            // layout ([`Direct::Region`]).
            let full = vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent,
            };
            let region = match &self.direct {
                Direct::Region(rect) => direct_rect(*rect),
                _ => full,
            };
            let sub_region = region.offset.x != 0
                || region.offset.y != 0
                || region.extent.width != extent.width
                || region.extent.height != extent.height;
            // A sub-region scene leaves the rest of the window for the 2D layer (and
            // the backdrop where it is transparent): clear the whole image first; the
            // scene then clears + draws only its rectangle.
            if sub_region {
                begin_color_pass(&ctx.device, command_buffer, view, extent, CLEAR_COLOR, None);
                unsafe { ctx.device.cmd_end_rendering(command_buffer) };
                color_self_barrier(&ctx.device, command_buffer, image);
            }
            // The direct path is a 3D-root (one scene fills the window) — scene 0.
            if let (Some(scene), Some(depth)) = (scenes.first_mut(), self.window_depth.as_mut()) {
                transition(
                    &ctx.device,
                    command_buffer,
                    depth.image.handle,
                    vk::ImageAspectFlags::DEPTH,
                    &mut depth.state,
                    ResourceState::depth_attachment(),
                );
                scene.record_direct(
                    ctx,
                    command_buffer,
                    self.frame_index,
                    view,
                    depth.view,
                    region,
                );
            } else if !sub_region {
                // No scene yet (still building) and full-window: clear the image so it
                // does not present stale contents.
                begin_color_pass(&ctx.device, command_buffer, view, extent, CLEAR_COLOR, None);
                unsafe { ctx.device.cmd_end_rendering(command_buffer) };
            }
            // The scene's colour writes must complete before the 2D overlay loads.
            color_self_barrier(&ctx.device, command_buffer, image);
            // 2D overlay/layer over the scene (load, not clear): transparent where
            // the scene shows through (a 3D panel's hole), the HUD / other panels
            // drawing elsewhere. Empty for a pure-3D root (a no-op).
            begin_color_pass_load(&ctx.device, command_buffer, view, extent, None);
            unsafe {
                self.pass2d.record(
                    &ctx.device,
                    command_buffer,
                    self.frame_index,
                    extent,
                    ui_scale,
                );
                ctx.device.cmd_end_rendering(command_buffer);
            }
        } else {
            // Render each scene viewport whose target needs it (just resized, or its
            // scene reported new work) or whose scene is dirty; a clean one composites
            // its cached texture (the ~80% scene-pass skip). Each viewport draws its
            // bound scene (`scene_index`) from its bound camera (`camera_index`).
            let frame_index = self.frame_index;
            for vp in &mut self.viewports {
                let Some(scene) = scenes.get_mut(vp.scene_index) else {
                    continue;
                };
                if vp.needs_render || scene.is_dirty() {
                    scene.record_offscreen(
                        ctx,
                        command_buffer,
                        frame_index,
                        &mut vp.target,
                        vp.camera_index,
                    );
                    vp.needs_render = false;
                }
            }

            // Pass: render any dirty 2D layers (RepaintBoundary) into their own
            // offscreen textures, each composited later by `ui.image(layer.id)`.
            self.record_layers(ctx, command_buffer);

            // Pass: composite the whole 2D UI into the target — the final, presented pass. Leaves
            // `target.state` in COLOR_ATTACHMENT for the screenshot / final transitions the caller
            // applies below.
            self.record_ui(ctx, command_buffer, target, ui_scale);
        }

        if let (true, Some(buffer)) = (self.screenshot_requested, self.screenshot_buffer.as_ref()) {
            transition(
                &ctx.device,
                command_buffer,
                image,
                vk::ImageAspectFlags::COLOR,
                target.state,
                ResourceState::transfer_src(),
            );
            let region = [vk::BufferImageCopy::default()
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .layer_count(1),
                )
                .image_extent(vk::Extent3D {
                    width: extent.width,
                    height: extent.height,
                    depth: 1,
                })];
            unsafe {
                ctx.device.cmd_copy_image_to_buffer(
                    command_buffer,
                    image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    buffer.handle,
                    &region,
                );
            }
        }
        Ok(())
    }

    /// Pass: records every dirty 2D layer (a RepaintBoundary) into its own
    /// offscreen texture, composited later by `ui.image(layer.id)`. Each layer is
    /// single-buffered like the viewport, so the start barrier orders this write
    /// after the previous frame's composite read; a clean (non-dirty) layer is
    /// skipped and its cached texture composited as-is.
    fn record_layers(&mut self, ctx: &RenderContext, command_buffer: vk::CommandBuffer) {
        // Split borrows: the pass records each layer's geometry while the layer's
        // own sync state is mutated — disjoint fields of `self`.
        let frame_index = self.frame_index;
        let Self { layers, pass2d, .. } = &mut *self;
        for layer in layers.iter_mut() {
            if !layer.dirty && layer.rendered {
                continue;
            }
            transition(
                &ctx.device,
                command_buffer,
                layer.color.handle,
                vk::ImageAspectFlags::COLOR,
                &mut layer.color_state,
                ResourceState::color_attachment(),
            );
            // Layers clear to transparent — the panel beneath shows through.
            begin_color_pass(
                &ctx.device,
                command_buffer,
                layer.color_view,
                layer.extent,
                [0.0, 0.0, 0.0, 0.0],
                None,
            );
            unsafe {
                // The layer's DrawList is authored in its own pixel space (scale 1).
                pass2d.record_frame(
                    &ctx.device,
                    command_buffer,
                    layer.frame(frame_index),
                    layer.extent,
                    1.0,
                );
                ctx.device.cmd_end_rendering(command_buffer);
            }
            transition(
                &ctx.device,
                command_buffer,
                layer.color.handle,
                vk::ImageAspectFlags::COLOR,
                &mut layer.color_state,
                ResourceState::sampled(),
            );
            layer.dirty = false;
            layer.rendered = true;
        }
    }

    /// Pass: composites the 2D UI into `target` — clear to the editor backdrop,
    /// then the whole `DrawList` on top (including the viewport image quad, which
    /// samples the offscreen 3D surface). Leaves `target.state` in
    /// `COLOR_ATTACHMENT` for the screenshot / present transitions the caller
    /// emits next. Today `target` is always the swapchain; the [`ColorTarget`]
    /// seam is what will let other passes (a 3D scene) target it directly.
    fn record_ui(
        &mut self,
        ctx: &RenderContext,
        command_buffer: vk::CommandBuffer,
        target: &mut ColorTarget,
        ui_scale: f32,
    ) {
        // The graph emits the acquire→color barrier (its `src` is the acquired
        // state's COLOR_ATTACHMENT_OUTPUT, chaining with the image-available
        // semaphore waited at that stage).
        transition(
            &ctx.device,
            command_buffer,
            target.image,
            vk::ImageAspectFlags::COLOR,
            target.state,
            ResourceState::color_attachment(),
        );
        begin_color_pass(
            &ctx.device,
            command_buffer,
            target.view,
            target.extent,
            CLEAR_COLOR,
            None,
        );
        unsafe {
            self.pass2d.record(
                &ctx.device,
                command_buffer,
                self.frame_index,
                target.extent,
                ui_scale,
            );
            ctx.device.cmd_end_rendering(command_buffer);
        }
    }

    /// Rebuilds the swapchain at the current `extent_hint`. With
    /// swapchain-maintenance1 there is **no device-idle wait**: the old swapchain is
    /// parked with its views + present-wait semaphores and freed once the frame-fence
    /// window passes and its present fences signal — so an interactive resize costs
    /// image allocation only. Without the extension nothing proves the engine done
    /// (vkQueuePresentKHR takes no fence — Vulkan-Docs#2007), so the classic
    /// idle-wait rebuild remains as the fallback.
    fn recreate_swapchain(&mut self, ctx: &RenderContext) -> Result<()> {
        // Logged so a resize stall can be attributed (RUST_LOG=vulkan=debug).
        let started = std::time::Instant::now();
        let maintenance1 = ctx.physical.swapchain_maintenance1.is_some();
        let safe_at = self.retire_at();
        // Present ids are scoped to a swapchain generation; the fresh chain
        // restarts at 1 (the pacer's unfinished wait on the old chain either
        // concludes or returns OUT_OF_DATE — both wake the backend).
        self.present_id = 0;
        if !maintenance1 {
            unsafe {
                ctx.device
                    .device_wait_idle()
                    .context("failed to wait for the device before recreating the swapchain")?;
            }
        }
        if self.acquired.take().is_some() {
            // The pre-acquire signaled this slot's image-available semaphore
            // and nothing will consume it now that the image is gone — a
            // binary semaphore cannot be acquired against again while
            // signaled, so replace it. The old one is parked, not destroyed:
            // its signal op comes from the presentation engine, which no
            // core-Vulkan wait can prove finished.
            // We submit a dummy wait to the queue to clear the pending signal
            // before destroying it when it retires.
            let frame = &mut self.frames[self.frame_index];
            let replacement = unsafe {
                ctx.device
                    .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
                    .context("failed to replace the image-available semaphore")?
            };
            let retired = std::mem::replace(&mut frame.image_available, replacement);

            let submit = vk::SubmitInfo::default()
                .wait_semaphores(std::slice::from_ref(&retired))
                .wait_dst_stage_mask(&[vk::PipelineStageFlags::BOTTOM_OF_PIPE]);
            ctx.queue()
                .submit(&ctx.device, &[submit], vk::Fence::null())
                .context("failed to submit dummy wait for orphaned image_available semaphore")?;
            self.retiring_semaphores.push((retired, safe_at));
        }
        let (old_handle, old_views) = self.swapchain.recreate(
            &ctx.device,
            ctx.physical.handle,
            &ctx.surface_loader,
            self.surface,
            self.extent_hint,
        )?;
        // The present-wait semaphores retire *with their generation*: a
        // present against the old chain may still have its semaphore wait
        // pending in the engine, so re-signaling one for the new chain would
        // race it. Fresh per-image semaphores per generation, the old ones
        // freed with the old chain.
        let old_semaphores = std::mem::replace(
            &mut self.render_finished,
            create_semaphores(&ctx.device, self.swapchain.images.len())?,
        );
        self.retiring_swapchains.push(RetiredSwapchain {
            handle: old_handle,
            views: old_views,
            semaphores: old_semaphores,
            // The fences of every present submitted against the old chain —
            // all signaled when the engine is done with it. Empty without
            // maintenance1 (the idle wait above is then the best available).
            fences: std::mem::take(&mut self.present_fences_inflight),
            safe_at,
        });

        // The 3D viewport is sized to the widget rect, not the window, so it is
        // not resized here — the app drives it via `set_viewport_size`.

        tracing::debug!(
            width = self.swapchain.extent.width,
            height = self.swapchain.extent.height,
            ms = started.elapsed().as_secs_f32() * 1000.0,
            "swapchain recreated"
        );
        Ok(())
    }

    /// A reset present fence from the pool (or a fresh one) — present fences
    /// recycle as they signal, so a steady resize reuses a handful.
    fn take_present_fence(&mut self, device: &ash::Device) -> Result<vk::Fence> {
        if let Some(fence) = self.present_fences_free.pop() {
            unsafe {
                device
                    .reset_fences(&[fence])
                    .context("failed to reset a present fence")?;
            }
            return Ok(fence);
        }
        unsafe {
            device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .context("failed to create a present fence")
        }
    }
}

/// A short-lived bundle of the shared [`RenderContext`], the shared
/// [`MemoryAllocator`], and one window's [`WindowRenderer`] — the ergonomic
/// surface for per-window GPU work, built by [`WindowRenderer::bind`]. It
/// borrows all three and owns nothing, supplying `(ctx, alloc)` to every call
/// that needs them, so application and host code stop threading the shared
/// resources through each operation. Build a fresh one per host callback;
/// dropping it releases the borrows.
#[cfg(target_os = "linux")]
use crate::DmabufRenderer;

pub enum RendererTarget<'a> {
    Window(&'a mut WindowRenderer),
    #[cfg(target_os = "linux")]
    Dmabuf(&'a mut DmabufRenderer),
}

pub struct Renderer<'a> {
    ctx: &'a RenderContext,
    alloc: &'a mut MemoryAllocator,
    target: RendererTarget<'a>,
}

impl<'a> Renderer<'a> {
    pub fn from_window(
        ctx: &'a RenderContext,
        alloc: &'a mut MemoryAllocator,
        window: &'a mut WindowRenderer,
    ) -> Self {
        Self {
            ctx,
            alloc,
            target: RendererTarget::Window(window),
        }
    }

    #[cfg(target_os = "linux")]
    pub fn from_dmabuf(
        ctx: &'a RenderContext,
        alloc: &'a mut MemoryAllocator,
        window: &'a mut DmabufRenderer,
    ) -> Self {
        Self {
            ctx,
            alloc,
            target: RendererTarget::Dmabuf(window),
        }
    }

    /// The device's `maxImageDimension2D` — the hard ceiling on any 2D
    /// texture (see [`RenderContext::max_image_dimension_2d`]), surfaced here
    /// so atlas-ceiling code can read it without a separate context borrow.
    pub fn max_image_dimension_2d(&self) -> u32 {
        self.ctx.max_image_dimension_2d()
    }

    /// The shared [`RenderContext`] this renderer is bound to — an app-owned
    /// `default-3d` scene reads `ctx.device` and the device limits from it to
    /// build itself (see [`RenderContext::queue`] etc.).
    pub fn context(&self) -> &RenderContext {
        self.ctx
    }

    /// The device's anisotropic-filtering ceiling — see
    /// [`RenderContext::max_sampler_anisotropy`].
    pub fn max_sampler_anisotropy(&self) -> f32 {
        self.ctx.max_sampler_anisotropy()
    }

    /// How many sampled-image descriptors one set/stage holds — see
    /// [`RenderContext::max_sampled_images`].
    pub fn max_sampled_images(&self) -> u32 {
        self.ctx.max_sampled_images()
    }

    /// Whether `R8G8B8A8_SRGB` images support linear-filtered blits — see
    /// [`RenderContext::rgba8_srgb_blit_mips`].
    pub fn rgba8_srgb_blit_mips(&self) -> bool {
        self.ctx.rgba8_srgb_blit_mips()
    }

    /// The shared on-disk pipeline cache — see [`RenderContext::pipeline_cache`].
    pub fn pipeline_cache(&self) -> vk::PipelineCache {
        self.ctx.pipeline_cache()
    }

    /// The inputs an app-owned `default-3d` scene's load-time calls
    /// (`set_scene` / `set_materials` / `add_*`) need: the device, the shared
    /// allocator (`&mut`), the graphics+present queue and its family index, and
    /// the renderer's monotonic frame counter (so the scene's retire-fence
    /// window aligns with the per-frame `poll` the renderer drives).
    pub fn scene_inputs(
        &mut self,
    ) -> (&Device, &mut MemoryAllocator, &crate::SharedQueue, u32, u64) {
        let frame = match &self.target {
            RendererTarget::Window(w) => w.frame_counter(),
            #[cfg(target_os = "linux")]
            RendererTarget::Dmabuf(d) => d.frame_counter(),
        };
        (
            &self.ctx.device,
            self.alloc,
            self.ctx.queue(),
            self.ctx.queue_family_index(),
            frame,
        )
    }

    /// Sets how this window's 3D scene reaches the swapchain (see [`Direct`]):
    /// offscreen-composited ([`Direct::Off`]) or rendered directly into it
    /// ([`Whole`](Direct::Whole) / [`Region`](Direct::Region)). Call from
    /// `Scene::resumed`/`render`.
    pub fn set_direct(&mut self, direct: Direct) {
        match &mut self.target {
            RendererTarget::Window(w) => w.set_direct(direct),
            #[cfg(target_os = "linux")]
            RendererTarget::Dmabuf(d) => d.set_direct(direct),
        }
    }

    /// This window's swapchain size `(width, height)` in physical pixels — what a
    /// nested scene sizes its panel rectangle against.
    pub fn window_extent(&self) -> (u32, u32) {
        match &self.target {
            RendererTarget::Window(w) => w.window_extent(),
            #[cfg(target_os = "linux")]
            RendererTarget::Dmabuf(d) => d.window_extent(),
        }
    }

    /// Renders and presents one frame, drawing `ui` on top — see
    /// [`WindowRenderer`]. Rebuilds the swapchain as needed. Returns whether a
    /// frame reached the surface: `false` means the swapchain was out of date
    /// and nothing showed (it rebuilds on the next call — render again).
    /// `scenes` are the window's 3D scenes (a scene viewport's `scene_index` selects
    /// one); pass `&mut []` for a UI-only window, or one scene for the common case.
    pub fn render(
        &mut self,
        ui: &DrawList,
        ui_scale: f32,
        scenes: &mut [&mut dyn crate::Pass3d],
    ) -> Result<bool> {
        match &mut self.target {
            RendererTarget::Window(w) => w.render(self.ctx, self.alloc, ui, ui_scale, scenes),
            #[cfg(target_os = "linux")]
            RendererTarget::Dmabuf(d) => {
                let slot = d.render(self.ctx, self.alloc, ui, ui_scale, scenes)?;
                Ok(slot.is_some())
            }
        }
    }

    /// Whether [`render`](Self::render) would present promptly — the
    /// per-window pacing signal (`default_2d::host::Host::ready`).
    pub fn ready(&mut self) -> bool {
        match &mut self.target {
            RendererTarget::Window(w) => w.ready(self.ctx),
            #[cfg(target_os = "linux")]
            RendererTarget::Dmabuf(d) => d.ready(),
        }
    }

    /// This window's swapchain color format — the format an app-owned
    /// `default-3d` pass must render into (it composites through the
    /// renderer-owned viewport, which inherits this format).
    pub fn swapchain_format(&self) -> vk::Format {
        match &self.target {
            RendererTarget::Window(w) => w.swapchain_format(),
            #[cfg(target_os = "linux")]
            RendererTarget::Dmabuf(d) => d.swapchain_format(),
        }
    }

    /// The renderer's monotonic frame counter — the clock an app-owned scene's
    /// load-time calls (`set_scene`/`set_materials`) share with the per-frame
    /// `poll` the renderer drives, so their retire-fence windows align.
    pub fn frame_counter(&self) -> u64 {
        match &self.target {
            RendererTarget::Window(w) => w.frame_counter(),
            #[cfg(target_os = "linux")]
            RendererTarget::Dmabuf(d) => d.frame_counter(),
        }
    }

    /// Scene viewport `id`'s current extent — the aspect an app-owned scene's
    /// `view_proj` must match what is composited.
    pub fn scene_viewport_extent(&self, id: ImageId) -> Option<vk::Extent2D> {
        match &self.target {
            RendererTarget::Window(w) => w.scene_viewport_extent(id),
            #[cfg(target_os = "linux")]
            RendererTarget::Dmabuf(d) => d.scene_viewport_extent(id),
        }
    }

    /// Updates the target size and rebuilds the swapchain.
    pub fn resize(&mut self, width: u32, height: u32) -> Result<()> {
        match &mut self.target {
            RendererTarget::Window(w) => w.resize(self.ctx, width, height),
            #[cfg(target_os = "linux")]
            RendererTarget::Dmabuf(d) => d.resize_width_height(self.ctx, width, height),
        }
    }

    /// Creates an offscreen 3D viewport and returns its [`ImageId`] for
    /// `ui.image(id)` — the 3D analog of [`create_layer`](Self::create_layer).
    pub fn create_scene_viewport(&mut self, width: u32, height: u32) -> Result<ImageId> {
        match &mut self.target {
            RendererTarget::Window(w) => {
                w.create_scene_viewport(self.ctx, self.alloc, width, height)
            }
            #[cfg(target_os = "linux")]
            RendererTarget::Dmabuf(d) => {
                d.create_scene_viewport(self.ctx, self.alloc, width, height)
            }
        }
    }

    /// Resizes scene viewport `id` in place under the same stable id.
    pub fn resize_scene_viewport(&mut self, id: ImageId, width: u32, height: u32) -> Result<()> {
        match &mut self.target {
            RendererTarget::Window(w) => {
                w.resize_scene_viewport(self.ctx, self.alloc, id, width, height)
            }
            #[cfg(target_os = "linux")]
            RendererTarget::Dmabuf(d) => {
                d.resize_scene_viewport(self.ctx, self.alloc, id, width, height)
            }
        }
    }

    /// Removes scene viewport `id`; its target and slot retire behind in-flight frames.
    pub fn remove_scene_viewport(&mut self, id: ImageId) {
        match &mut self.target {
            RendererTarget::Window(w) => w.remove_scene_viewport(id),
            #[cfg(target_os = "linux")]
            RendererTarget::Dmabuf(d) => d.remove_scene_viewport(id),
        }
    }

    /// Binds scene viewport `id` to the scene's `camera_index`-th camera.
    pub fn set_scene_viewport_camera(&mut self, id: ImageId, camera_index: usize) {
        match &mut self.target {
            RendererTarget::Window(w) => w.set_scene_viewport_camera(id, camera_index),
            #[cfg(target_os = "linux")]
            RendererTarget::Dmabuf(d) => d.set_scene_viewport_camera(id, camera_index),
        }
    }

    /// Binds scene viewport `id` to the `scene_index`-th scene of the `render`
    /// slice — for different 3D content per panel. Default `0` (single scene).
    pub fn set_scene_viewport_scene(&mut self, id: ImageId, scene_index: usize) {
        match &mut self.target {
            RendererTarget::Window(w) => w.set_scene_viewport_scene(id, scene_index),
            #[cfg(target_os = "linux")]
            RendererTarget::Dmabuf(d) => d.set_scene_viewport_scene(id, scene_index),
        }
    }

    /// Creates a 2D content layer and returns its [`ImageId`] for `ui.image(id)`.
    pub fn create_layer(&mut self, width: u32, height: u32) -> Result<ImageId> {
        match &mut self.target {
            RendererTarget::Window(w) => w.create_layer(self.ctx, self.alloc, width, height),
            #[cfg(target_os = "linux")]
            RendererTarget::Dmabuf(d) => d.create_layer(self.ctx, self.alloc, width, height),
        }
    }

    /// Resizes layer `id` in place under the same stable id.
    pub fn resize_layer(&mut self, id: ImageId, width: u32, height: u32) -> Result<()> {
        match &mut self.target {
            RendererTarget::Window(w) => w.resize_layer(self.ctx, self.alloc, id, width, height),
            #[cfg(target_os = "linux")]
            RendererTarget::Dmabuf(d) => d.resize_layer(self.ctx, self.alloc, id, width, height),
        }
    }

    /// Replaces layer `id`'s content (re-rendered on the next frame).
    pub fn set_layer_content(&mut self, id: ImageId, list: DrawList) {
        match &mut self.target {
            RendererTarget::Window(w) => w.set_layer_content(id, list),
            #[cfg(target_os = "linux")]
            RendererTarget::Dmabuf(d) => d.set_layer_content(id, list),
        }
    }

    /// Removes layer `id`; its texture and slot retire behind in-flight frames.
    pub fn remove_layer(&mut self, id: ImageId) {
        match &mut self.target {
            RendererTarget::Window(w) => w.remove_layer(id),
            #[cfg(target_os = "linux")]
            RendererTarget::Dmabuf(d) => d.remove_layer(id),
        }
    }

    /// Uploads the UI coverage atlas (e.g. the font glyph atlas).
    pub fn set_ui_atlas(&mut self, bytes: &[u8], width: u32, height: u32) -> Result<()> {
        match &mut self.target {
            RendererTarget::Window(w) => w.set_ui_atlas(self.ctx, self.alloc, bytes, width, height),
            #[cfg(target_os = "linux")]
            RendererTarget::Dmabuf(d) => d.set_ui_atlas(self.ctx, self.alloc, bytes, width, height),
        }
    }

    /// Starts display-event frame pacing when the surface supports
    /// present-wait2; returns whether the pacer engaged.
    pub fn start_present_pacing(&mut self, notify: Box<dyn Fn() + Send + Sync>) -> bool {
        match &mut self.target {
            RendererTarget::Window(w) => w.start_present_pacing(self.ctx, notify),
            #[cfg(target_os = "linux")]
            RendererTarget::Dmabuf(d) => d.start_present_pacing(notify),
        }
    }

    /// Requests that the next rendered frame be captured.
    pub fn request_screenshot(&mut self) {
        match &mut self.target {
            RendererTarget::Window(w) => w.request_screenshot(),
            #[cfg(target_os = "linux")]
            RendererTarget::Dmabuf(d) => d.request_screenshot(),
        }
    }

    /// Returns and clears the most recent captured frame (RGBA8 + dimensions).
    pub fn take_screenshot(&mut self) -> Option<(Vec<u8>, u32, u32)> {
        match &mut self.target {
            RendererTarget::Window(w) => w.take_screenshot(),
            #[cfg(target_os = "linux")]
            RendererTarget::Dmabuf(d) => d.take_screenshot(),
        }
    }

    /// Tears down every per-window GPU resource. Call once, before the
    /// context and allocator are dropped; the renderer must not be used after.
    pub fn destroy(&mut self) {
        match &mut self.target {
            RendererTarget::Window(w) => w.destroy(self.ctx, self.alloc),
            #[cfg(target_os = "linux")]
            RendererTarget::Dmabuf(d) => d.destroy(self.ctx, self.alloc),
        }
    }
}
/// here uses (scene → viewport, layer → texture, UI → swapchain). The caller
/// records its draws and ends with `cmd_end_rendering`.
pub fn begin_color_pass(
    device: &Device,
    command_buffer: vk::CommandBuffer,
    view: vk::ImageView,
    extent: vk::Extent2D,
    clear: [f32; 4],
    depth_view: Option<vk::ImageView>,
) {
    begin_color_pass_at(
        device,
        command_buffer,
        view,
        vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent,
        },
        clear,
        depth_view,
    );
}

/// [`begin_color_pass`] into a sub-`region` of the attachment (its render area)
/// — for rendering a 3D scene into a panel's rectangle of the swapchain rather
/// than the whole image (the caller also sets a matching viewport/scissor).
pub fn begin_color_pass_at(
    device: &Device,
    command_buffer: vk::CommandBuffer,
    view: vk::ImageView,
    region: vk::Rect2D,
    clear: [f32; 4],
    depth_view: Option<vk::ImageView>,
) {
    let color = [vk::RenderingAttachmentInfo::default()
        .image_view(view)
        .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
        .load_op(vk::AttachmentLoadOp::CLEAR)
        .store_op(vk::AttachmentStoreOp::STORE)
        .clear_value(vk::ClearValue {
            color: vk::ClearColorValue { float32: clear },
        })];
    let depth = depth_view.map(|view| {
        vk::RenderingAttachmentInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: 1.0,
                    stencil: 0,
                },
            })
    });
    let mut info = vk::RenderingInfo::default()
        .render_area(region)
        .layer_count(1)
        .color_attachments(&color);
    if let Some(depth) = depth.as_ref() {
        info = info.depth_attachment(depth);
    }
    unsafe { device.cmd_begin_rendering(command_buffer, &info) };
}

/// A colour-attachment self-dependency barrier on `image`: orders one render
/// pass's colour writes before the next pass reads or writes them — two passes
/// into one swapchain image (a scene then the 2D overlay; the backdrop clear then
/// a sub-region scene), which dynamic rendering does not order by itself.
fn color_self_barrier(device: &Device, command_buffer: vk::CommandBuffer, image: vk::Image) {
    transition_image(
        device,
        command_buffer,
        image,
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
        vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
        vk::AccessFlags2::COLOR_ATTACHMENT_READ | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        subresource_range(vk::ImageAspectFlags::COLOR, 0, 1),
    );
}

/// Begins a color pass that **loads** (preserves) the existing colour and depth
/// instead of clearing — used for the water segment, which draws over the already
/// rendered opaque scene.
pub fn begin_color_pass_load(
    device: &Device,
    command_buffer: vk::CommandBuffer,
    view: vk::ImageView,
    extent: vk::Extent2D,
    depth_view: Option<vk::ImageView>,
) {
    let color = [vk::RenderingAttachmentInfo::default()
        .image_view(view)
        .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
        .load_op(vk::AttachmentLoadOp::LOAD)
        .store_op(vk::AttachmentStoreOp::STORE)];
    let depth = depth_view.map(|view| {
        vk::RenderingAttachmentInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::DONT_CARE)
    });
    let mut info = vk::RenderingInfo::default()
        .render_area(vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent,
        })
        .layer_count(1)
        .color_attachments(&color);
    if let Some(depth) = depth.as_ref() {
        info = info.depth_attachment(depth);
    }
    unsafe { device.cmd_begin_rendering(command_buffer, &info) };
}

/// Copies the just-rendered opaque viewport colour + depth into the render
/// target's scene-capture images (leaving the viewport images ready to be drawn
/// into again by the water segment, and the captures ready to be sampled).
pub fn capture_scene(
    device: &Device,
    command_buffer: vk::CommandBuffer,
    viewport: &mut RenderTarget,
) {
    let extent = viewport.extent;
    // Sources → transfer-src, capture targets → transfer-dst.
    transition(
        device,
        command_buffer,
        viewport.color.handle,
        vk::ImageAspectFlags::COLOR,
        &mut viewport.color_state,
        ResourceState::transfer_src(),
    );
    transition(
        device,
        command_buffer,
        viewport.depth.handle,
        vk::ImageAspectFlags::DEPTH,
        &mut viewport.depth_state,
        ResourceState::transfer_src(),
    );
    transition(
        device,
        command_buffer,
        viewport.scene_color.handle,
        vk::ImageAspectFlags::COLOR,
        &mut viewport.scene_color_state,
        ResourceState::transfer_dst(),
    );
    transition(
        device,
        command_buffer,
        viewport.scene_depth.handle,
        vk::ImageAspectFlags::DEPTH,
        &mut viewport.scene_depth_state,
        ResourceState::transfer_dst(),
    );
    let copy = |aspect: vk::ImageAspectFlags, src: vk::Image, dst: vk::Image| {
        let layers = vk::ImageSubresourceLayers::default()
            .aspect_mask(aspect)
            .mip_level(0)
            .base_array_layer(0)
            .layer_count(1);
        let region = vk::ImageCopy::default()
            .src_subresource(layers)
            .dst_subresource(layers)
            .extent(vk::Extent3D {
                width: extent.width,
                height: extent.height,
                depth: 1,
            });
        unsafe {
            device.cmd_copy_image(
                command_buffer,
                src,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                dst,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
            );
        }
    };
    copy(
        vk::ImageAspectFlags::COLOR,
        viewport.color.handle,
        viewport.scene_color.handle,
    );
    copy(
        vk::ImageAspectFlags::DEPTH,
        viewport.depth.handle,
        viewport.scene_depth.handle,
    );
    // Captures → sampled (for the water pass), viewport images back to attachments.
    transition(
        device,
        command_buffer,
        viewport.scene_color.handle,
        vk::ImageAspectFlags::COLOR,
        &mut viewport.scene_color_state,
        ResourceState::sampled(),
    );
    transition(
        device,
        command_buffer,
        viewport.scene_depth.handle,
        vk::ImageAspectFlags::DEPTH,
        &mut viewport.scene_depth_state,
        ResourceState::sampled(),
    );
    transition(
        device,
        command_buffer,
        viewport.color.handle,
        vk::ImageAspectFlags::COLOR,
        &mut viewport.color_state,
        ResourceState::color_attachment(),
    );
    transition(
        device,
        command_buffer,
        viewport.depth.handle,
        vk::ImageAspectFlags::DEPTH,
        &mut viewport.depth_state,
        ResourceState::depth_attachment(),
    );
}

fn create_frames(device: &ash::Device, queue_family_index: u32) -> Result<Vec<FrameSync>> {
    (0..FRAMES_IN_FLIGHT)
        .map(|_| {
            let pool_info = vk::CommandPoolCreateInfo::default()
                .flags(vk::CommandPoolCreateFlags::TRANSIENT)
                .queue_family_index(queue_family_index);
            let command_pool = unsafe {
                device
                    .create_command_pool(&pool_info, None)
                    .context("failed to create a frame command pool")?
            };
            let alloc_info = vk::CommandBufferAllocateInfo::default()
                .command_pool(command_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            let command_buffer = unsafe {
                device
                    .allocate_command_buffers(&alloc_info)
                    .context("failed to allocate a frame command buffer")?[0]
            };
            let fence_info = vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED);
            let in_flight_fence = unsafe {
                device
                    .create_fence(&fence_info, None)
                    .context("failed to create a frame fence")?
            };
            let image_available = unsafe {
                device
                    .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
                    .context("failed to create the image-available semaphore")?
            };
            Ok(FrameSync {
                command_pool,
                command_buffer,
                in_flight_fence,
                image_available,
            })
        })
        .collect()
}

fn create_semaphores(device: &ash::Device, count: usize) -> Result<Vec<vk::Semaphore>> {
    (0..count)
        .map(|_| unsafe {
            device
                .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
                .context("failed to create the render-finished semaphore")
        })
        .collect()
}
