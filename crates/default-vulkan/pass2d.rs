use std::{cell::RefCell, collections::HashSet};

use default_draw::{Batch, DrawList, Vertex2d};

use crate::{
    Context, Device, FRAMES_IN_FLIGHT, LAYER_ID_BASE, PipelineDescription, Result, Spirv, Texture,
    allocator::{Buffer, MemoryAllocator, MemoryUsage},
    build_graphics_pipeline,
    vk::{self, TaggedStructure},
};

/// The 2D UI shader, precompiled from `shaders/ui.slang` by `build.rs`. `vs_main`
/// maps window-pixel positions to clip space directly (no y-flip), with the window
/// size + batch texture id from the push constant:
/// - id `0` is the R8 coverage atlas (text + solid quads multiply vertex alpha by
///   its red; solid quads use UV `(0,0)`, kept white). The atlas lives in the
///   *rotating* slot `push.atlas`, so id `0` is an API name, not an array index;
/// - any other id is an RGBA image (RTT viewport / cached layer).
///
/// The texture id is a push constant, so it is uniform per draw — no non-uniform
/// qualifier needed. The bindless array (binding 0) is **runtime-sized**
/// (`OpTypeRuntimeArray`): the slot count lives in the descriptor-set layout, so a
/// grow ([`Pass2d::grow`]) re-declares the layout, not the shader. Bindings 1/2 are
/// the nearest atlas / linear image samplers.
static COMPOSITE_SPV: &Spirv<[u8]> =
    &Spirv::new(*include_bytes!(concat!(env!("OUT_DIR"), "/composite.spv")));

/// Starting size of the bindless UI texture array. Slot `0` holds a permanent
/// 1×1 white placeholder (also what retired slots rebind to); the coverage
/// atlas rotates through dynamic slots, and the rest hold registered RGBA
/// images (RTT viewports / cached 2D layers). A floor, not a budget:
/// [`Pass2d::grow`] rebuilds the array bigger when the renderer runs out of
/// slots, bounded only by the device's update-after-bind descriptor limit.
pub(crate) const INITIAL_UI_TEXTURE_CAPACITY: u32 = 64;

/// Push-constant block: the logical screen size (vertex stage), the batch's
/// texture id, and the atlas's current bindless slot (fragment stage).
/// 16 bytes, no padding.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Push2d {
    size: [f32; 2],
    texture: u32,
    atlas: u32,
}

const INITIAL_VERTEX_CAPACITY: vk::DeviceSize = 64 * 1024;
const INITIAL_INDEX_CAPACITY: vk::DeviceSize = 16 * 1024;

/// Per-frame-in-flight dynamic geometry. Each frame gets its own buffers so the
/// CPU can overwrite them without racing a submission still in flight. The window
/// UI owns one per frame; a 2D layer ([`Layer`](crate::Layer)) owns its
/// own set too, so the same pipeline records both.
pub(crate) struct UiFrame {
    vertex: Option<Buffer>,
    index: Option<Buffer>,
    batches: Vec<Batch>,
}

impl UiFrame {
    pub(crate) fn empty() -> Self {
        Self {
            vertex: None,
            index: None,
            batches: Vec::new(),
        }
    }

    /// Uploads `list` into these buffers, growing them if needed.
    pub(crate) fn upload(
        &mut self,
        allocator: &mut MemoryAllocator,
        list: &DrawList,
    ) -> Result<()> {
        self.batches.clear();
        if list.is_empty() {
            return Ok(());
        }
        self.batches.extend_from_slice(&list.batches);
        upload(
            allocator,
            &mut self.vertex,
            list.vertex_bytes(),
            INITIAL_VERTEX_CAPACITY,
            vk::BufferUsageFlags::VERTEX_BUFFER,
        )?;
        upload(
            allocator,
            &mut self.index,
            list.index_bytes(),
            INITIAL_INDEX_CAPACITY,
            vk::BufferUsageFlags::INDEX_BUFFER,
        )?;
        Ok(())
    }

    pub(crate) fn destroy(self, allocator: &mut MemoryAllocator) {
        if let Some(buffer) = self.vertex {
            allocator.destroy_buffer(buffer);
        }
        if let Some(buffer) = self.index {
            allocator.destroy_buffer(buffer);
        }
    }
}

/// Renders a [`DrawList`] of colored and text-glyph quads over the current
/// frame with alpha blending, sampling a coverage atlas. Uses dynamic rendering
/// and a pixel-space ortho projection.
pub(crate) struct Pass2d {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    descriptor_set_layout: vk::DescriptorSetLayout,
    descriptor_pool: vk::DescriptorPool,
    descriptor_set: vk::DescriptorSet,
    /// Current size of the bindless texture array; grown by [`grow`](Self::grow).
    capacity: u32,
    /// The shared on-disk pipeline cache (owned by `RenderContext`), used by
    /// every pipeline build here — including capacity-growth rebuilds.
    cache: vk::PipelineCache,
    /// Color format the pipeline renders to, kept for capacity rebuilds.
    color_format: vk::Format,
    /// Which bindless slots currently hold a written descriptor. A batch whose
    /// texture id points at an unwritten (or out-of-range) slot is skipped at
    /// record time — sampling an unbound descriptor is GPU UB, and the id comes
    /// from the fully public `DrawList` API, so it cannot be trusted.
    bound: Vec<bool>,
    /// Texture ids already warned about, so a bad id logs once, not per frame.
    /// `RefCell` because [`record_frame`](Self::record_frame) takes `&self` —
    /// a layer pass borrows the geometry from the *layer* while the window
    /// pass borrows `self.frames`, so `&mut self` would conflict there.
    warned: RefCell<HashSet<u32>>,
    /// Nearest sampler for the coverage atlas (1 texel ↔ 1 pixel, crisp text).
    atlas_sampler: vk::Sampler,
    /// Linear, clamp-to-edge sampler for RGBA images (RTT viewports scale).
    image_sampler: vk::Sampler,
    /// The current coverage atlas, owned here; `None` until the first
    /// [`install_atlas`](Self::install_atlas) (the placeholder covers solid
    /// quads in the meantime).
    atlas: Option<Texture>,
    /// Bindless slot the current atlas occupies — rides in the push constants
    /// as `push.atlas`. Starts at `0` (the placeholder): each installed atlas
    /// binds into a fresh slot the renderer allocates, so frames in flight
    /// keep sampling the previous one without a device-idle wait.
    atlas_slot: u32,
    /// A permanent 1×1 white texture at slot 0, also bound into retired bindless
    /// slots ([`clear_image_at`](Self::clear_image_at)) so a stale `ui.image(id)`
    /// samples something defined. RGBA, not R8: an R8 texel would decode to
    /// `(1,0,0,1)`, flashing red instead of white. Never replaced, so retired slots
    /// survive atlas swaps. `Option` only so [`destroy`](Self::destroy) can take it.
    placeholder: Option<Texture>,
    /// API *name* → current bindless slot, the record-time remap shared by every
    /// composited image — 2D layers and 3D scene viewports, all [`LAYER_ID_BASE`]-
    /// tagged stable ids: the images live in rotating slots so a resize retires the
    /// old target behind in-flight frames, and even a draw list built *before* the
    /// rotation composites the current one. A `Vec` over a map — a window holds a
    /// few named images, scanned once per batch.
    names: Vec<(u32, u32)>,
    frames: Vec<UiFrame>,
}

/// Whether a draw-list texture id is an API *name* (a layer or scene viewport)
/// resolved through [`Pass2d::name_slot`] at record time, as opposed to a raw
/// bindless index (the atlas's id `0`).
fn is_name(id: u32) -> bool {
    id >= LAYER_ID_BASE
}

impl Pass2d {
    pub(crate) fn new(
        device: &Device,
        allocator: &mut MemoryAllocator,
        queue: &crate::SharedQueue,
        queue_family_index: u32,
        color_format: vk::Format,
        cache: vk::PipelineCache,
    ) -> Result<Self> {
        let capacity = INITIAL_UI_TEXTURE_CAPACITY;
        let atlas_sampler = create_atlas_sampler(device)?;
        let image_sampler = create_image_sampler(device)?;

        let (descriptor_set_layout, layout, pipeline, descriptor_pool, descriptor_set) =
            build_ui_objects(device, color_format, capacity, cache)?;

        // Bind the two samplers once per set; they never change. Image slots
        // are bound lazily by `set_image_at`; `PARTIALLY_BOUND` lets the unused
        // ones stay empty.
        write_sampler_descriptors(device, descriptor_set, atlas_sampler, image_sampler);

        // The permanent placeholder takes slot 0; `atlas_slot` starts there
        // too, so solid quads (white texel at UV (0,0)) render before any
        // font atlas is installed. RGBA white — see the field's docs.
        let placeholder = Texture::upload(
            device,
            allocator,
            queue,
            queue_family_index,
            &[255, 255, 255, 255],
            1,
            1,
            vk::Format::R8G8B8A8_UNORM,
        )?;
        write_image_descriptor(device, descriptor_set, 0, placeholder.view);

        let mut bound = vec![false; capacity as usize];
        bound[0] = true;
        let frames = (0..FRAMES_IN_FLIGHT).map(|_| UiFrame::empty()).collect();
        Ok(Self {
            pipeline,
            layout,
            descriptor_set_layout,
            descriptor_pool,
            descriptor_set,
            capacity,
            cache,
            color_format,
            bound,
            warned: RefCell::new(HashSet::new()),
            atlas_sampler,
            image_sampler,
            atlas: None,
            atlas_slot: 0,
            placeholder: Some(placeholder),
            names: Vec::new(),
            frames,
        })
    }

    /// The current bindless slot count (the renderer allocates layer slots
    /// against this and calls [`grow`](Self::grow) when it runs out).
    pub(crate) fn capacity(&self) -> u32 {
        self.capacity
    }

    /// Rebuilds the bindless array with `capacity` slots: a fresh descriptor
    /// layout/pool/set and a pipeline whose shader is instantiated for the new
    /// size. The samplers, the placeholder (slot 0) and the atlas (at its
    /// current slot) are rewritten here — they are this pass's own; every
    /// other slot comes back **unbound** and the caller must rebind its live
    /// images (viewport, layers) afterwards. The caller must hold the device
    /// idle: the old set and pipeline are destroyed in place.
    pub(crate) fn grow(&mut self, device: &ash::Device, capacity: u32) -> Result<()> {
        debug_assert!(capacity > self.capacity, "grow must increase capacity");
        // Build the replacements first, so a failure leaves the pass intact.
        let (descriptor_set_layout, layout, pipeline, descriptor_pool, descriptor_set) =
            build_ui_objects(device, self.color_format, capacity, self.cache)?;

        write_sampler_descriptors(
            device,
            descriptor_set,
            self.atlas_sampler,
            self.image_sampler,
        );
        if let Some(placeholder) = self.placeholder.as_ref() {
            write_image_descriptor(device, descriptor_set, 0, placeholder.view);
        }
        if let Some(atlas) = self.atlas.as_ref() {
            // Capacity only grows, so the atlas's slot always still fits.
            write_image_descriptor(device, descriptor_set, self.atlas_slot, atlas.view);
        }

        unsafe {
            device.destroy_descriptor_pool(self.descriptor_pool, None);
            device.destroy_descriptor_set_layout(self.descriptor_set_layout, None);
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.layout, None);
        }
        self.descriptor_set_layout = descriptor_set_layout;
        self.layout = layout;
        self.pipeline = pipeline;
        self.descriptor_pool = descriptor_pool;
        self.descriptor_set = descriptor_set;
        self.capacity = capacity;
        self.bound = vec![false; capacity as usize];
        self.bound[0] = true;
        self.bound[self.atlas_slot as usize] = true;
        self.warned.borrow_mut().clear();
        tracing::info!(capacity, "grew the UI bindless texture array");
        Ok(())
    }

    /// Installs `texture` as the coverage atlas at bindless slot `slot` (a
    /// fresh one from the renderer's allocator) and returns the previous
    /// atlas with its slot, for the caller to retire once no in-flight frame
    /// samples it — the no-stall atlas update path. `None` on the first
    /// install (the placeholder at slot 0 needs no retirement).
    pub(crate) fn install_atlas(
        &mut self,
        device: &ash::Device,
        slot: u32,
        texture: Texture,
    ) -> Option<(u32, Texture)> {
        debug_assert!(slot < self.capacity, "UI texture slot out of range");
        write_image_descriptor(device, self.descriptor_set, slot, texture.view);
        self.bound[slot as usize] = true;
        let previous_slot = self.atlas_slot;
        self.atlas_slot = slot;
        self.atlas
            .replace(texture)
            .map(|previous| (previous_slot, previous))
    }

    /// Binds `view` into bindless texture slot `slot` (2D layers, the
    /// rotating atlas and viewport), so a [`DrawList`] batch with `texture =
    /// slot` samples it. The view is borrowed, not owned — the caller (an RTT
    /// `Surface`/`Layer`) keeps it alive while referenced. The binding is
    /// update-after-bind, so the write may happen while frames are in flight,
    /// provided no pending frame *dynamically samples* `slot` (it is fresh,
    /// fully retired, or the GPU is idle).
    pub(crate) fn set_image_at(&mut self, device: &ash::Device, slot: u32, view: vk::ImageView) {
        debug_assert!(slot < self.capacity, "UI texture slot out of range");
        write_image_descriptor(device, self.descriptor_set, slot, view);
        self.bound[slot as usize] = true;
    }

    /// Rebinds bindless slot `slot` to the permanent 1×1 placeholder — called
    /// when a layer retires, so the slot never dangles even though the layer's
    /// texture is destroyed (it stays *bound*, just to a white texel). Same
    /// pending-frames contract as [`set_image_at`](Self::set_image_at).
    pub(crate) fn clear_image_at(&mut self, device: &ash::Device, slot: u32) {
        if let Some(placeholder) = self.placeholder.as_ref() {
            write_image_descriptor(device, self.descriptor_set, slot, placeholder.view);
            self.bound[slot as usize] = true;
        }
    }

    /// Points API name `name` (the viewport, a layer id) at bindless slot
    /// `slot`, inserting the entry on first sight — the renderer binds the
    /// image with [`set_image_at`](Self::set_image_at) first.
    pub(crate) fn set_name(&mut self, name: u32, slot: u32) {
        match self.names.iter_mut().find(|(known, _)| *known == name) {
            Some((_, current)) => *current = slot,
            None => self.names.push((name, slot)),
        }
    }

    /// Forgets API name `name` — batches naming it are skipped from now on
    /// (the retired texture is freed behind in-flight frames).
    pub(crate) fn remove_name(&mut self, name: u32) {
        self.names.retain(|(known, _)| *known != name);
    }

    /// The current slot of API name `name`, or `0` (never a named image's
    /// slot — the permanent placeholder lives there) when unknown.
    pub(crate) fn name_slot(&self, name: u32) -> u32 {
        self.names
            .iter()
            .find(|(known, _)| *known == name)
            .map_or(0, |&(_, slot)| slot)
    }

    /// Uploads `list` into the window-UI buffers for `frame_index`.
    pub(crate) fn prepare(
        &mut self,
        allocator: &mut MemoryAllocator,
        frame_index: usize,
        list: &DrawList,
    ) -> Result<()> {
        self.frames[frame_index].upload(allocator, list)
    }

    /// Records the window-UI draw for `frame_index`. Must be called inside an
    /// active `cmd_begin_rendering`/`cmd_end_rendering` scope.
    pub(crate) fn record(
        &self,
        device: &ash::Device,
        command_buffer: vk::CommandBuffer,
        frame_index: usize,
        extent: vk::Extent2D,
        scale: f32,
    ) {
        self.record_frame(
            device,
            command_buffer,
            &self.frames[frame_index],
            extent,
            scale,
        );
    }

    /// Records the draw for an arbitrary geometry set `frame` into the current
    /// rendering scope, scissored and scaled to `extent`/`scale`. Used both for
    /// the window UI and to render a 2D layer's content into its own texture.
    pub(crate) fn record_frame(
        &self,
        device: &ash::Device,
        command_buffer: vk::CommandBuffer,
        frame: &UiFrame,
        extent: vk::Extent2D,
        scale: f32,
    ) {
        let (Some(vertex), Some(index)) = (frame.vertex.as_ref(), frame.index.as_ref()) else {
            return;
        };
        if frame.batches.is_empty() {
            return;
        }

        // The UI is authored in logical pixels; map them to the physical
        // swapchain by dividing the screen size by the HiDPI scale.
        let scale = scale.max(1.0);
        let screen = [extent.width as f32 / scale, extent.height as f32 / scale];
        let viewport = [vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: extent.width as f32,
            height: extent.height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }];
        unsafe {
            device.cmd_bind_pipeline(
                command_buffer,
                vk::PipelineBindPoint::GRAPHICS,
                self.pipeline,
            );
            device.cmd_set_viewport(command_buffer, 0, &viewport);
            device.cmd_bind_descriptor_sets(
                command_buffer,
                vk::PipelineBindPoint::GRAPHICS,
                self.layout,
                0,
                &[self.descriptor_set],
                &[],
            );
            device.cmd_bind_vertex_buffers(command_buffer, 0, &[vertex.handle], &[0]);
            device.cmd_bind_index_buffer(command_buffer, index.handle, 0, vk::IndexType::UINT32);

            // The push constants change only with the batch texture (size and
            // atlas slot are frame constants), so consecutive same-texture
            // batches — clip splits, the common case — skip the re-push; the
            // scissor likewise re-records only when the clip actually moved
            // (texture splits within one panel share its clip).
            let mut pushed = None;
            let mut scissored = None;
            for batch in &frame.batches {
                // Remap an API name to its current slot at record time (see
                // [`Pass2d::names`]); an unknown name resolves to 0 and is
                // skipped below — slot 0 is the placeholder, never a named
                // image's target.
                let named = is_name(batch.texture);
                let texture = if named {
                    self.name_slot(batch.texture)
                } else {
                    batch.texture
                };
                // The texture id comes from the public `DrawList` API, so it is
                // untrusted: an id past the array or pointing at a slot nothing
                // ever bound would make the shader sample an unwritten bindless
                // descriptor (GPU UB / device lost). Skip such batches — and a
                // name with no live target — warning once per id.
                if (named && texture == 0)
                    || texture >= self.capacity
                    || !self.bound[texture as usize]
                {
                    if self.warned.borrow_mut().insert(batch.texture) {
                        tracing::warn!(
                            texture = batch.texture,
                            "draw batch references an unbound UI texture slot; skipping it"
                        );
                    }
                    continue;
                }
                let Some(scissor) = clip_to_scissor(batch.clip, extent, scale) else {
                    continue;
                };
                // The texture id rides in the push constant (uniform per draw),
                // so the fragment stage picks atlas-vs-image without a vertex
                // attribute or extra descriptor binds. `atlas` is the rotating
                // slot the current coverage atlas occupies (id 0 maps to it).
                if pushed != Some(texture) {
                    let push = Push2d {
                        size: screen,
                        texture,
                        atlas: self.atlas_slot,
                    };
                    device.cmd_push_constants(
                        command_buffer,
                        self.layout,
                        vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                        0,
                        default_draw::slice_bytes(std::slice::from_ref(&push)),
                    );
                    pushed = Some(texture);
                }
                if scissored != Some(scissor) {
                    device.cmd_set_scissor(command_buffer, 0, &[scissor]);
                    scissored = Some(scissor);
                }
                device.cmd_draw_indexed(
                    command_buffer,
                    batch.index_count,
                    1,
                    batch.index_start,
                    0,
                    0,
                );
            }
        }
    }

    pub(crate) unsafe fn destroy(&mut self, device: &ash::Device, allocator: &mut MemoryAllocator) {
        if let Some(atlas) = self.atlas.take() {
            unsafe { atlas.destroy(device, allocator) };
        }
        if let Some(placeholder) = self.placeholder.take() {
            unsafe { placeholder.destroy(device, allocator) };
        }
        unsafe {
            device.destroy_sampler(self.atlas_sampler, None);
            device.destroy_sampler(self.image_sampler, None);
            device.destroy_descriptor_pool(self.descriptor_pool, None);
            device.destroy_descriptor_set_layout(self.descriptor_set_layout, None);
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.layout, None);
        }
        for frame in self.frames.drain(..) {
            frame.destroy(allocator);
        }
    }
}

/// Creates everything that depends on the bindless array size as one unit —
/// the set layout, pipeline layout, pipeline (shader instantiated for
/// `capacity`), descriptor pool and set — unwinding on failure so the caller
/// never sees a half-built group. Shared by [`Pass2d::new`] and
/// [`Pass2d::grow`].
fn build_ui_objects(
    device: &ash::Device,
    color_format: vk::Format,
    capacity: u32,
    cache: vk::PipelineCache,
) -> Result<(
    vk::DescriptorSetLayout,
    vk::PipelineLayout,
    vk::Pipeline,
    vk::DescriptorPool,
    vk::DescriptorSet,
)> {
    let descriptor_set_layout = create_descriptor_set_layout(device, capacity)?;
    let built = (|| {
        let set_layouts = [descriptor_set_layout];
        let push_constant_ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
            .offset(0)
            .size(size_of::<Push2d>() as u32)];
        let layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&set_layouts)
            .push_constant_ranges(&push_constant_ranges);
        let layout = unsafe {
            device
                .create_pipeline_layout(&layout_info, None)
                .context("failed to create the UI pipeline layout")?
        };
        let pipeline = match build_pipeline(device, layout, color_format, cache) {
            Ok(pipeline) => pipeline,
            Err(error) => {
                unsafe { device.destroy_pipeline_layout(layout, None) };
                return Err(error);
            }
        };
        let (pool, set) = match create_descriptor_set(device, descriptor_set_layout, capacity) {
            Ok(pair) => pair,
            Err(error) => {
                unsafe {
                    device.destroy_pipeline(pipeline, None);
                    device.destroy_pipeline_layout(layout, None);
                }
                return Err(error);
            }
        };
        Ok((layout, pipeline, pool, set))
    })();
    match built {
        Ok((layout, pipeline, pool, set)) => {
            Ok((descriptor_set_layout, layout, pipeline, pool, set))
        }
        Err(error) => {
            unsafe { device.destroy_descriptor_set_layout(descriptor_set_layout, None) };
            Err(error)
        }
    }
}

/// Set 0: a bindless array of images (binding 0, `capacity` slots, only
/// partially filled — slot 0 atlas, the rest registered RGBA images) plus the
/// atlas sampler (binding 1, nearest) and the image sampler (binding 2, linear),
/// all read in the fragment stage.
fn create_descriptor_set_layout(
    device: &ash::Device,
    capacity: u32,
) -> Result<vk::DescriptorSetLayout> {
    let bindings = [
        vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .descriptor_count(capacity)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(1)
            .descriptor_type(vk::DescriptorType::SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(2)
            .descriptor_type(vk::DescriptorType::SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
    ];
    // PARTIALLY_BOUND: only the atlas slot (and any registered images) are
    // filled; the rest of the array stays unbound and is never indexed.
    // UPDATE_AFTER_BIND (+ UNUSED_WHILE_PENDING): slots are rebound at runtime
    // as 2D layers come and go, while other slots of this binding are read by
    // in-flight frames — without these flags, updating *any* element of a
    // binding statically used by a pending command buffer is invalid
    // (VUID-vkUpdateDescriptorSets-None-03047). With them, only the slots a
    // pending frame *dynamically samples* must stay untouched, which the
    // renderer's layer retire queue guarantees.
    let binding_flags = [
        vk::DescriptorBindingFlags::PARTIALLY_BOUND
            | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND
            | vk::DescriptorBindingFlags::UPDATE_UNUSED_WHILE_PENDING,
        vk::DescriptorBindingFlags::empty(),
        vk::DescriptorBindingFlags::empty(),
    ];
    let mut flags_info =
        vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&binding_flags);
    let info = vk::DescriptorSetLayoutCreateInfo::default()
        .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
        .bindings(&bindings)
        .push(&mut flags_info);
    unsafe {
        device
            .create_descriptor_set_layout(&info, None)
            .context("failed to create the UI descriptor set layout")
    }
}

fn create_descriptor_set(
    device: &ash::Device,
    layout: vk::DescriptorSetLayout,
    capacity: u32,
) -> Result<(vk::DescriptorPool, vk::DescriptorSet)> {
    let pool_sizes = [
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::SAMPLED_IMAGE)
            .descriptor_count(capacity),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::SAMPLER)
            .descriptor_count(2),
    ];
    // UPDATE_AFTER_BIND to match the layout (it was created with
    // UPDATE_AFTER_BIND_POOL); required for the runtime slot rebinds.
    let pool_info = vk::DescriptorPoolCreateInfo::default()
        .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
        .max_sets(1)
        .pool_sizes(&pool_sizes);
    let pool = unsafe {
        device
            .create_descriptor_pool(&pool_info, None)
            .context("failed to create the UI descriptor pool")?
    };

    let set_layouts = [layout];
    let alloc_info = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(pool)
        .set_layouts(&set_layouts);
    let set = unsafe {
        match device.allocate_descriptor_sets(&alloc_info) {
            Ok(sets) => sets[0],
            Err(err) => {
                device.destroy_descriptor_pool(pool, None);
                return Err(anyhow::anyhow!(
                    "failed to allocate the UI descriptor set: {err:?}"
                ));
            }
        }
    };
    Ok((pool, set))
}

/// Binds `view` into bindless image slot `index` of binding 0.
fn write_image_descriptor(
    device: &ash::Device,
    set: vk::DescriptorSet,
    index: u32,
    view: vk::ImageView,
) {
    let image_info = [vk::DescriptorImageInfo::default()
        .image_view(view)
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
    let writes = [vk::WriteDescriptorSet::default()
        .dst_set(set)
        .dst_binding(0)
        .dst_array_element(index)
        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
        .image_info(&image_info)];
    unsafe { device.update_descriptor_sets(&writes, &[]) };
}

/// Binds the two samplers (binding 1 = atlas/nearest, binding 2 = image/linear).
fn write_sampler_descriptors(
    device: &ash::Device,
    set: vk::DescriptorSet,
    atlas_sampler: vk::Sampler,
    image_sampler: vk::Sampler,
) {
    let atlas_info = [vk::DescriptorImageInfo::default().sampler(atlas_sampler)];
    let image_info = [vk::DescriptorImageInfo::default().sampler(image_sampler)];
    let writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::SAMPLER)
            .image_info(&atlas_info),
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(2)
            .descriptor_type(vk::DescriptorType::SAMPLER)
            .image_info(&image_info),
    ];
    unsafe { device.update_descriptor_sets(&writes, &[]) };
}

fn create_atlas_sampler(device: &ash::Device) -> Result<vk::Sampler> {
    // Nearest filtering: text is rendered at its baked native size, so 1 texel
    // maps to 1 pixel and stays crisp; it also makes the reserved white texel
    // sample exactly for solid quads.
    let info = vk::SamplerCreateInfo::default()
        .mag_filter(vk::Filter::NEAREST)
        .min_filter(vk::Filter::NEAREST)
        .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);
    unsafe {
        device
            .create_sampler(&info, None)
            .context("failed to create the UI atlas sampler")
    }
}

fn create_image_sampler(device: &ash::Device) -> Result<vk::Sampler> {
    // Linear, clamp-to-edge: an RTT viewport / cached layer may be composited at
    // a size different from its texture (HiDPI, scaled panels), so bilinear
    // keeps it smooth; clamp avoids bleeding the opposite edge.
    let info = vk::SamplerCreateInfo::default()
        .mag_filter(vk::Filter::LINEAR)
        .min_filter(vk::Filter::LINEAR)
        .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);
    unsafe {
        device
            .create_sampler(&info, None)
            .context("failed to create the UI image sampler")
    }
}

/// Ensures `slot` holds a host-visible buffer large enough for `bytes`, then
/// copies the data in. Reallocates (the next power of two, from a `floor`)
/// when too small.
///
/// These are the per-frame UI vertex/index buffers — rewritten every frame and
/// read by the GPU as it draws — so they use [`MemoryUsage::DynamicUpload`]:
/// always mapped for the direct write below, but on a UMA/ReBAR device the GPU
/// reads them from device-local memory instead of across the host bus.
fn upload(
    allocator: &mut MemoryAllocator,
    slot: &mut Option<Buffer>,
    bytes: &[u8],
    floor: vk::DeviceSize,
    usage: vk::BufferUsageFlags,
) -> Result<()> {
    let needed = bytes.len() as vk::DeviceSize;
    let fits = slot
        .as_ref()
        .is_some_and(|buffer| buffer.allocation.size >= needed);
    if !fits {
        if let Some(old) = slot.take() {
            allocator.destroy_buffer(old);
        }
        let capacity = needed.next_power_of_two().max(floor.max(1));
        *slot = Some(allocator.create_buffer(capacity, usage, MemoryUsage::DynamicUpload)?);
    }

    let buffer = slot.as_mut().expect("buffer was just ensured");
    let mapped = buffer
        .allocation
        .mapped_slice_mut()
        .context("UI buffer was not host-visible")?;
    mapped[..bytes.len()].write_copy_of_slice(bytes);
    Ok(())
}

/// Converts a logical-pixel clip rectangle to a physical scissor, clamped to the
/// framebuffer; `None` if it collapses. Each *edge* is rounded to the nearest
/// physical pixel independently (not offset and width separately), so two panels
/// sharing a fractional boundary round to the *same* column and tile with no gap —
/// `floor(x1 - x0)` over a floored offset could leave a 1px column in neither
/// scissor (the seam a slow splitter drag exposed).
fn clip_to_scissor(
    clip: default_draw::Rect,
    extent: vk::Extent2D,
    scale: f32,
) -> Option<vk::Rect2D> {
    let x0 = (clip.x * scale).max(0.0).round() as i32;
    let y0 = (clip.y * scale).max(0.0).round() as i32;
    let x1 = ((clip.x + clip.size.x) * scale)
        .min(extent.width as f32)
        .round() as i32;
    let y1 = ((clip.y + clip.size.y) * scale)
        .min(extent.height as f32)
        .round() as i32;
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    Some(vk::Rect2D {
        offset: vk::Offset2D { x: x0, y: y0 },
        extent: vk::Extent2D {
            width: (x1 - x0) as u32,
            height: (y1 - y0) as u32,
        },
    })
}

fn vertex2d_binding() -> vk::VertexInputBindingDescription {
    vk::VertexInputBindingDescription::default()
        .binding(0)
        .stride(size_of::<Vertex2d>() as u32)
        .input_rate(vk::VertexInputRate::VERTEX)
}

fn vertex2d_attributes() -> [vk::VertexInputAttributeDescription; 3] {
    // The vertex is packed (16B): position f32×2, uv unorm16×2 and color
    // unorm8×4 — the GPU expands both back to the `0..=1` floats the shader
    // reads (see `default_draw::Vertex2d`).
    [
        vk::VertexInputAttributeDescription::default()
            .location(0)
            .binding(0)
            .format(vk::Format::R32G32_SFLOAT)
            .offset(0),
        vk::VertexInputAttributeDescription::default()
            .location(1)
            .binding(0)
            .format(vk::Format::R16G16_UNORM)
            .offset(std::mem::offset_of!(Vertex2d, uv) as u32),
        vk::VertexInputAttributeDescription::default()
            .location(2)
            .binding(0)
            .format(vk::Format::R8G8B8A8_UNORM)
            .offset(std::mem::offset_of!(Vertex2d, color) as u32),
    ]
}

fn build_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    color_format: vk::Format,
    cache: vk::PipelineCache,
) -> Result<vk::Pipeline> {
    build_graphics_pipeline(
        device,
        COMPOSITE_SPV.words(),
        &PipelineDescription {
            layout,
            bindings: &[vertex2d_binding()],
            attributes: &vertex2d_attributes(),
            vertex_entry: c"vs_main",
            fragment_entry: c"fs_main",
            // Standard straight-alpha blending: src.rgb over dst.
            blend: vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(vk::ColorComponentFlags::RGBA)
                .blend_enable(true)
                .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
                .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                .color_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ONE)
                .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                .alpha_blend_op(vk::BlendOp::ADD),
            depth: None,
            color_format,
            cache,
            label: "UI",
        },
    )
}

#[cfg(test)]
#[path = "pass2d_test.rs"]
mod pass2d_test;
