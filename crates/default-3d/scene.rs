mod material_pass;

#[cfg(test)]
mod scene_test;

use std::ffi::CStr;

use anyhow::{Context, Result, bail};
use ash::vk::{self, TaggedStructure};
use default_vulkan::{
    Buffer, CLEAR_COLOR, DEPTH_FORMAT, Device, FRAMES_IN_FLIGHT, MemoryAllocator, MemoryUsage,
    PipelineDescription, RenderContext, RenderTarget, ResourceState, SharedQueue, Spirv, Texture,
    UploadBatch, begin_color_pass, begin_color_pass_at, begin_color_pass_load,
    build_graphics_pipeline, capture_scene, shader_module, transition,
};
use glam::{
    Mat4, Vec3, Vec4,
    camera::rh::{proj::directx, view},
};
pub use material_pass::{
    BlendMode, CaptureKind, MaterialDescription, MaterialDraw, MaterialMesh, MaterialPass,
    MaterialRenderState, MaterialSetup, MaterialVertex, VertexAttr,
};

/// A renderer vertex: position, normal, and a texture coordinate (interleaved).
/// This is the generic geometry the scene pass consumes — callers build it from
/// whatever mesh format they use, keeping the renderer free of any asset layer.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Vertex3d {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
}

/// The GPU vertex layout: the public [`Vertex3d`] packed to 20 bytes — position
/// stays full precision, the unit normal is octahedral-encoded into a snorm16
/// pair, and the uv into two f16. This cuts vertex-fetch bandwidth ~37% (the
/// scene is vertex-bound), with the shader decoding the normal.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct GpuVertex {
    position: [f32; 3],
    normal: [i16; 2],
    uv: [u16; 2],
}

impl GpuVertex {
    fn pack(v: &Vertex3d) -> Self {
        Self {
            position: v.position,
            normal: oct_encode(v.normal),
            uv: [
                half::f16::from_f32(v.uv[0]).to_bits(),
                half::f16::from_f32(v.uv[1]).to_bits(),
            ],
        }
    }
}

/// Octahedral-encodes a (near-)unit normal into a snorm16 pair in `[-1, 1]`.
fn oct_encode(n: [f32; 3]) -> [i16; 2] {
    let inv = 1.0 / (n[0].abs() + n[1].abs() + n[2].abs()).max(1e-8);
    let (mut x, mut y) = (n[0] * inv, n[1] * inv);
    if n[2] < 0.0 {
        let sign = |v: f32| if v >= 0.0 { 1.0 } else { -1.0 };
        (x, y) = ((1.0 - y.abs()) * sign(x), (1.0 - x.abs()) * sign(y));
    }
    let snorm = |v: f32| (v.clamp(-1.0, 1.0) * 32767.0).round() as i16;
    [snorm(x), snorm(y)]
}

/// The 3D scene shaders, precompiled from `shaders/scene.slang` and
/// `shaders/cull.slang` by `build.rs`. `scene.spv` holds three entry points over
/// one vertex stage: `vs_main` (MVP transform, octahedral normal, per-instance
/// bindless texture index), `fs_opaque` (directional light over alpha-tested
/// diffuse) and `fs_water` (same shading, semi-transparent, no alpha test); the
/// bindless array (set 0, binding 0) is runtime-sized. `cull.spv` is the
/// GPU-driven culling compute: one thread per instance frustum-tests its sphere
/// and atomically compacts the visible into each draw's slice (its layouts mirror
/// the Rust side exactly).
static SCENE_SPV: &Spirv<[u8]> =
    &Spirv::new(*include_bytes!(concat!(env!("OUT_DIR"), "/scene.spv")));
static CULL_SPV: &Spirv<[u8]> = &Spirv::new(*include_bytes!(concat!(env!("OUT_DIR"), "/cull.spv")));

/// An explicit camera for the scene pass. The projection's aspect ratio is
/// filled in from the render target each frame; everything else comes from here.
#[derive(Clone, Copy, PartialEq)]
pub struct Camera {
    pub eye: [f32; 3],
    pub target: [f32; 3],
    pub fov_y: f32,
    pub near: f32,
    pub far: f32,
}

/// A decoded RGBA8 texture, tightly packed `width * height * 4`.
pub struct SceneTexture {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// A submesh drawn as one indexed call: a contiguous index range whose values get
/// `base_vertex` added (`vkCmdDrawIndexed`'s `vertexOffset`), so callers map their
/// own sections onto draws. Data with absolute index values passes `0` (e.g. NVX2,
/// whose first-vertex field is a D3D9 `MinIndex` *hint*, not an offset).
#[derive(Clone, Copy)]
pub struct MeshGroup {
    pub base_vertex: i32,
    pub base_index: u32,
    pub num_indices: u32,
}

/// A unique piece of geometry, uploaded to the GPU once: interleaved vertices,
/// `u32` indices, and the draw groups over them. Many [`SceneInstance`]s can
/// reference the same mesh, so shared geometry is stored a single time.
pub struct SceneMesh {
    pub vertices: Vec<Vertex3d>,
    pub indices: Vec<u32>,
    pub groups: Vec<MeshGroup>,
}

/// Places a [`SceneMesh`] in the world: an index into the meshes slice, a
/// column-major world matrix, and an optional diffuse texture (an index into the
/// textures slice; `None` renders with a flat white default).
pub struct SceneInstance {
    pub mesh: usize,
    pub transform: [f32; 16],
    pub texture: Option<usize>,
    /// Multiplier applied to the mesh's texture coordinates (multilayer terrain
    /// tiles its detail texture; everything else uses `1.0`).
    pub uv_scale: f32,
    /// Whether this instance is translucent (water): drawn alpha-blended and
    /// depth-tested but not depth-writing, after every opaque instance. The pass
    /// sorts translucent instances to the end and draws them with the water
    /// pipeline; `false` is ordinary solid geometry.
    pub translucent: bool,
}

/// A unique mesh's draw range within the shared index buffer. The vertex offset
/// is baked into the indices at upload (they are absolute into the shared vertex
/// buffer), so the whole mesh — every submesh group — is one contiguous indexed
/// draw with `vertex_offset = 0`.
#[derive(Clone, Copy)]
pub(crate) struct MeshRange {
    pub(crate) first_index: u32,
    pub(crate) index_count: u32,
}

/// One placement of a mesh: its world transform, world-space bounding sphere,
/// mesh index, and bindless texture slot. Retained in [`Scene::instances`]
/// so the draw-state can be regenerated incrementally.
#[derive(Clone)]
struct Instance {
    model: Mat4,
    center: Vec3,
    radius: f32,
    mesh: u32,
    tex: u32,
    uv_scale: f32,
    /// Translucent (water) instance — sorted after every opaque one and drawn
    /// with the water pipeline (see [`SceneInstance::translucent`]).
    translucent: bool,
}

/// A contiguous run of instances sharing a mesh *and* texture — the unit of one
/// indirect draw (`first_instance` is its slice of the output buffer). One texture
/// per group is a **correctness requirement**: the shader indexes the bindless
/// array by per-instance `tex`, valid only because it is dynamically uniform per
/// draw. `record_scene`'s `chunk_by` cuts runs where (mesh, tex) changes, so the
/// invariant holds by construction.
struct DrawGroup {
    mesh: u32,
    first_instance: u32,
}

/// Per-instance input the cull compute reads (std430, 96B): model, bounding
/// sphere `(center.xyz, radius)`, bindless texture index, and the draw-command
/// index this instance compacts into.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct InstanceInput {
    model: [f32; 16],
    sphere: [f32; 4],
    tex: u32,
    draw: u32,
    uv_scale: f32,
    _pad: u32,
}

/// Per-instance data the vertex shader reads from the compute-compacted output
/// buffer (std430, 80B): model matrix + bindless texture index.
#[repr(C)]
#[derive(Clone, Copy)]
struct InstanceData {
    model: [f32; 16],
    tex: u32,
    uv_scale: f32,
    _pad: [u32; 2],
}

/// Matches `VkDrawIndexedIndirectCommand` (20B). The cull compute resets
/// `instance_count` to 0 and atomically counts visible instances into it; the
/// other fields are static per draw group.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DrawCmd {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    vertex_offset: i32,
    first_instance: u32,
}

/// Push constants for the cull compute: the six frustum planes and the instance
/// count (padded to a 16-byte boundary).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CullPush {
    planes: [[f32; 4]; 6],
    count: u32,
    _pad: [u32; 3],
}

/// Starting capacity of the bindless scene texture array. This is a floor, not
/// a budget: `set_scene` grows the capacity (rebuilding the descriptor layout
/// and pipeline) to whatever the scene actually needs, bounded only by the
/// device's sampled-image descriptor limits — a scene may use any number of
/// textures the hardware can address.
const INITIAL_SCENE_TEXTURE_CAPACITY: u32 = 16;

/// How many idle draw-state generations to keep for reuse. A generation frees
/// `FRAMES_IN_FLIGHT` frames after it stops being live, and a regeneration can
/// be kicked the same frame an old one promotes, so steady-state continuous
/// editing cycles through `FRAMES_IN_FLIGHT + 2` generations; beyond that a
/// generation would never be reused before the next is free, so it is retired.
const DRAW_RECYCLE_MAX: usize = FRAMES_IN_FLIGHT + 2;

/// Staging bytes accumulated before `set_scene` flushes its [`UploadBatch`]
/// mid-recording. A chunk size bounding *peak staging memory*, not a content
/// limit — a scene of any size uploads in `ceil(size / chunk)` submits instead
/// of one per resource.
const UPLOAD_FLUSH_BYTES: vk::DeviceSize = 64 * 1024 * 1024;

/// Renders a flattened scene (unique meshes as instanced batches) with depth
/// testing and an auto-framing camera. Geometry is one shared vertex/index buffer;
/// per-instance transforms live in a storage buffer indexed by instance, so the
/// GPU cull writes only the visible transforms each frame.
pub struct Scene {
    pipeline: vk::Pipeline,
    /// The translucent-water pipeline: the same `layout`, descriptor sets and
    /// vertex stage as `pipeline`, but alpha-blended and depth-tested without
    /// writing depth, and the `fs_water` fragment stage (see [`SCENE_SPV`]).
    /// [`record`](Self::record) draws the scene's translucent draw groups (which
    /// `build_draw_state` sorts to the end) with it, after the opaque ones.
    water_pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    descriptor_set_layout: vk::DescriptorSetLayout,
    /// Layout for set 1: the per-instance transform storage buffer.
    instance_set_layout: vk::DescriptorSetLayout,
    /// Current size of the bindless texture array (set 0, binding 0). Grown by
    /// [`ensure_texture_capacity`](Self::ensure_texture_capacity) to fit each
    /// scene — the shader, descriptor layout and pipeline are rebuilt together.
    texture_capacity: u32,
    /// The device's sampled-image descriptor ceiling (per stage / per set, the
    /// stricter of the two) — the only hard bound on scene texture count.
    max_sampled_images: u32,
    /// Whether the device can blit-generate sRGB mip chains
    /// ([`PhysicalDevice::rgba8_srgb_blit_mips`]); without it textures upload
    /// with a single level instead of tripping validation on exotic hardware.
    mip_textures: bool,
    /// Color format the pipeline renders to, kept for capacity rebuilds.
    color_format: vk::Format,
    /// The shared on-disk pipeline cache (owned by `RenderContext`), used by
    /// every pipeline build here — including capacity-growth rebuilds.
    cache: vk::PipelineCache,
    sampler: vk::Sampler,
    /// Pool the bindless texture set and the per-frame instance/cull sets are
    /// allocated from; rebuilt on every `set_scene`. Null until the first
    /// scene is uploaded.
    descriptor_pool: vk::DescriptorPool,
    /// One per scene texture (index 0 is a flat white default), kept alive for
    /// as long as the bindless set references them.
    textures: Vec<Texture>,
    /// The single bindless set 0 (texture array + sampler), bound once per frame.
    texture_set: vk::DescriptorSet,
    /// All unique meshes' geometry, concatenated into one shared vertex/index
    /// buffer (indices are absolute, so a draw needs no vertex offset).
    vertex_buffer: Option<Buffer>,
    index_buffer: Option<Buffer>,

    // --- GPU-driven culling (compute) + indirect draws ---
    /// Compute pipeline that frustum-culls instances and compacts the visible ones
    /// into `output_buffers`, writing the indirect draw commands' instance counts.
    cull_pipeline: vk::Pipeline,
    cull_layout: vk::PipelineLayout,
    cull_set_layout: vk::DescriptorSetLayout,
    /// The live draw-state generation: the instance/indirect/output buffers, the
    /// per-frame instance + cull sets, and their counts. `None` for an empty
    /// scene. Built from `instances` by [`regenerate_draw_state`]; swapped on the
    /// frame boundary, the replaced generation parked in `recycle` for reuse.
    live_draw: Option<DrawResources>,
    /// Idle draw-state generations, kept to be reused by a later regeneration
    /// instead of reallocating buffers + sets on every instance edit. Each is
    /// free once its `safe_at` frame passes (the frames that referenced it have
    /// retired); the pool is bounded, the overflow retired to be freed.
    recycle: Vec<RecycledDraw>,

    /// World-space bounding sphere of the scene, for camera framing.
    center: Vec3,
    radius: f32,
    /// Explicit camera; when `None` the pass auto-frames the bounding sphere.
    camera: Option<Camera>,
    /// Per-viewport cameras for a multi-viewport draw: `cameras[i]` frames the
    /// scene for the viewport bound to camera index `i` (see
    /// [`record_offscreen`](default_vulkan::Pass3d::record_offscreen)). Set by the
    /// app each frame; empty for the single-camera path ([`camera`](Self::camera)).
    cameras: Vec<Camera>,

    /// The in-flight upload of the freshly recorded scene, if any. While it is
    /// `Some`, `self`'s scene resources hold the new scene but it is **not yet
    /// drawable** ([`ready`](Self::ready) is `false`, so [`cull`](Self::cull) /
    /// [`record`](Self::record) skip it) — the GPU is still executing the copy.
    /// Polled by [`poll_upload`](Self::poll_upload); reclaimed once its fence
    /// signals.
    pending_upload: Option<UploadBatch>,
    /// Whether the current scene's upload has completed, so it may be drawn. A
    /// `set_scene` clears it; the upload's fence sets it.
    ready: bool,
    /// Scenes replaced by a newer [`set_scene`], freed once the in-flight
    /// frames that may still reference them have retired — the same frame-fence
    /// window the renderer's UI resources use, so a scene swap never drains the
    /// device.
    retiring: Vec<RetiredScene>,
    /// Textures streamed in by [`add_textures`] whose upload is still in flight.
    /// Each entry's slots are already reserved (so the returned ids are stable),
    /// but its descriptors are written into the live set only once its fence
    /// signals — promoted in FIFO order by [`poll`](Self::poll).
    pending_textures: Vec<PendingTextures>,

    // --- live geometry state, retained so meshes can be appended incrementally ---
    /// Vertices currently used in `vertex_buffer` and indices in `index_buffer`
    /// (the high-water marks geometry appends grow from).
    vertex_count: u32,
    index_used: u32,
    /// Allocated element capacities of the geometry buffers (grow geometrically).
    vertex_capacity: u32,
    index_capacity: u32,
    /// Each unique mesh's draw range within the shared index buffer, and its
    /// local-space AABB — retained (not just transient in `merge_meshes`) so
    /// [`add_meshes`] appends to them and instances can look them up.
    ranges: Vec<MeshRange>,
    mesh_aabbs: Vec<(Vec3, Vec3)>,
    /// A geometry append whose upload is still in flight: the grown buffers (old
    /// data copied + new appended) swap in when its fence signals.
    /// Geometry appends in flight, FIFO. Back-to-back appends chain (each builds
    /// on the previous one's tip) instead of stalling — only an append that
    /// outgrows the current tip's capacity flushes them first (its grow-copy
    /// would otherwise read a still-uploading buffer).
    pending_meshes: Vec<PendingMeshes>,

    // --- CPU-authoritative instance list, for incremental add/update/remove ---
    /// Every live instance, addressed by [`InstanceId`] (its index). `None`
    /// holes are removed slots, reused via `instance_free`. The GPU draw-state
    /// (the `instance_input`/indirect/output buffers + sets) is regenerated from
    /// this list whenever it changes, double-buffered through `pending_draw`.
    instances: Vec<Option<Instance>>,
    /// Freed instance slots, reused so ids stay dense-ish and stable.
    instance_free: Vec<u32>,
    /// Set when `instances` changed since the live draw-state was built; a
    /// regeneration is kicked off (and the flag cleared) on the next idle frame.
    draw_dirty: bool,
    /// A draw-state regeneration whose `instance_input` upload is still in
    /// flight; its generation swaps in when the fence signals.
    pending_draw: Option<PendingDraw>,

    /// The original-shader material pass, drawn into the viewport after the
    /// bindless scene (opaque families) and, for water, after the scene capture.
    /// Owned by `Scene` so the whole 3D viewport block records through one type.
    material: MaterialPass,
    /// Latest per-draw uniform-block bytes for [`material`](Self::material), one
    /// `(vertex, pixel)` pair per draw, refreshed each frame by the app (they
    /// carry the camera-dependent transform). Applied to the current frame's
    /// buffers inside [`record`](default_vulkan::Pass3d::record).
    material_uniforms: Vec<Vec<(Vec<u8>, Vec<u8>)>>,
    /// Whether the viewport must be re-rendered this frame — set by a scene edit
    /// (`set_scene`/`set_camera`/`add_*`/material load/update) and by [`poll`]
    /// promoting streamed work; cleared by [`record`](default_vulkan::Pass3d::record).
    dirty: bool,
}

/// One draw-state generation's GPU resources, sized to its capacities so a later
/// regeneration can reuse them in place (re-uploading the instance data, growing
/// only the buffers that no longer fit) instead of reallocating buffers, a pool
/// and sets on every instance edit. Cycled live → `recycle` → reuse.
struct DrawResources {
    /// All instances, read by the cull compute (cull set binding 0).
    instance_input: Buffer,
    /// Reset template for the indirect commands (instance counts 0), copied into
    /// `indirect_buffers[frame]` at the start of each cull.
    indirect_template: Buffer,
    /// Per-frame indirect draw commands (cull fills counts, the draw reads them).
    indirect_buffers: Vec<Buffer>,
    /// Per-frame compute-compacted visible instances, bound as set 1 (the draw).
    output_buffers: Vec<Buffer>,
    /// Pool for this generation's per-frame instance + cull sets.
    frame_pool: vk::DescriptorPool,
    instance_sets: Vec<vk::DescriptorSet>,
    cull_sets: Vec<vk::DescriptorSet>,
    /// Element capacities the buffers were allocated for: `instance_input` and
    /// `output_buffers` hold `input_cap`/`output_cap` instances, `indirect_*`
    /// hold `cmd_cap` draw commands. A regeneration reuses this generation when
    /// its counts fit these, else grows the deficient buffers first.
    input_cap: u32,
    cmd_cap: u32,
    output_cap: u32,
    /// Valid draw-command and instance counts from the last build.
    draw_count: u32,
    instance_count: u32,
    /// How many of the `draw_count` commands are opaque. The build sorts opaque
    /// draw groups before translucent ones, so commands `[0, opaque_draw_count)`
    /// are drawn with the opaque pipeline and `[opaque_draw_count, draw_count)`
    /// with the water pipeline — see [`record`](Scene::record).
    opaque_draw_count: u32,
}

/// An idle draw-state generation parked for reuse, free once `frame_counter`
/// reaches `safe_at` (the in-flight frames that referenced it have retired).
struct RecycledDraw {
    res: DrawResources,
    safe_at: u64,
}

/// A regenerated draw-state in flight — see [`Scene::regenerate_draw_state`].
/// Built from the current instance list (reusing a recycled generation when one
/// is free); replaces the live draw-state once its upload completes.
struct PendingDraw {
    res: DrawResources,
    center: Vec3,
    radius: f32,
    batch: UploadBatch,
}

impl DrawResources {
    // The four buffer kinds, each with its fixed usage/memory and per-element
    // stride, sized for `cap` elements — the single spec both `allocate` and
    // `grow_to` build from, so their usage flags can never drift apart.
    fn instance_input_buffer(allocator: &mut MemoryAllocator, cap: u32) -> Result<Buffer> {
        allocator.create_buffer(
            cap as vk::DeviceSize * size_of::<InstanceInput>() as vk::DeviceSize,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            MemoryUsage::DeviceUpload,
        )
    }
    fn indirect_template_buffer(allocator: &mut MemoryAllocator, cap: u32) -> Result<Buffer> {
        allocator.create_buffer(
            cap as vk::DeviceSize * size_of::<DrawCmd>() as vk::DeviceSize,
            vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
            MemoryUsage::DeviceUpload,
        )
    }
    fn indirect_buffer(allocator: &mut MemoryAllocator, cap: u32) -> Result<Buffer> {
        allocator.create_buffer(
            cap as vk::DeviceSize * size_of::<DrawCmd>() as vk::DeviceSize,
            vk::BufferUsageFlags::INDIRECT_BUFFER
                | vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_DST,
            MemoryUsage::GpuOnly,
        )
    }
    fn output_buffer(allocator: &mut MemoryAllocator, cap: u32) -> Result<Buffer> {
        allocator.create_buffer(
            cap as vk::DeviceSize * size_of::<InstanceData>() as vk::DeviceSize,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            MemoryUsage::GpuOnly,
        )
    }

    /// Allocates a generation's buffers (at the given element capacities), its
    /// descriptor pool and per-frame sets, wired together. Counts start at 0 —
    /// the caller records the instance data and sets `draw_count`/`instance_count`.
    fn allocate(
        device: &Device,
        allocator: &mut MemoryAllocator,
        instance_layout: vk::DescriptorSetLayout,
        cull_layout: vk::DescriptorSetLayout,
        input_cap: u32,
        cmd_cap: u32,
        output_cap: u32,
    ) -> Result<Self> {
        let instance_input = Self::instance_input_buffer(allocator, input_cap)?;
        let indirect_template = Self::indirect_template_buffer(allocator, cmd_cap)?;
        let mut indirect_buffers = Vec::with_capacity(FRAMES_IN_FLIGHT);
        let mut output_buffers = Vec::with_capacity(FRAMES_IN_FLIGHT);
        for _ in 0..FRAMES_IN_FLIGHT {
            indirect_buffers.push(Self::indirect_buffer(allocator, cmd_cap)?);
            output_buffers.push(Self::output_buffer(allocator, output_cap)?);
        }
        let (frame_pool, instance_sets, cull_sets) = Scene::allocate_frame_sets(
            device,
            instance_layout,
            cull_layout,
            &instance_input,
            &indirect_buffers,
            &output_buffers,
        )?;
        Ok(Self {
            instance_input,
            indirect_template,
            indirect_buffers,
            output_buffers,
            frame_pool,
            instance_sets,
            cull_sets,
            input_cap,
            cmd_cap,
            output_cap,
            draw_count: 0,
            instance_count: 0,
            opaque_draw_count: 0,
        })
    }

    /// Whether this generation's buffers can hold `draw_count` commands and
    /// `instance_count` instances without growing.
    fn fits(&self, draw_count: u32, instance_count: u32) -> bool {
        self.input_cap >= instance_count
            && self.cmd_cap >= draw_count
            && self.output_cap >= instance_count
    }

    /// Grows the buffers that no longer fit (geometric, so reuse amortizes) and
    /// re-points the affected descriptors at the new buffers. The caller has
    /// ensured this generation is idle, so updating its sets in place is safe.
    fn grow_to(
        &mut self,
        device: &Device,
        allocator: &mut MemoryAllocator,
        draw_count: u32,
        instance_count: u32,
    ) -> Result<()> {
        if self.input_cap < instance_count {
            let cap = instance_count.max(self.input_cap.saturating_mul(2));
            let buffer = Self::instance_input_buffer(allocator, cap)?;
            allocator.destroy_buffer(std::mem::replace(&mut self.instance_input, buffer));
            self.input_cap = cap;
            for &set in &self.cull_sets {
                write_storage(device, set, 0, &self.instance_input);
            }
        }
        if self.cmd_cap < draw_count {
            let cap = draw_count.max(self.cmd_cap.saturating_mul(2));
            let template = Self::indirect_template_buffer(allocator, cap)?;
            allocator.destroy_buffer(std::mem::replace(&mut self.indirect_template, template));
            for i in 0..self.indirect_buffers.len() {
                let buffer = Self::indirect_buffer(allocator, cap)?;
                allocator.destroy_buffer(std::mem::replace(&mut self.indirect_buffers[i], buffer));
                write_storage(device, self.cull_sets[i], 1, &self.indirect_buffers[i]);
            }
            self.cmd_cap = cap;
        }
        if self.output_cap < instance_count {
            let cap = instance_count.max(self.output_cap.saturating_mul(2));
            for i in 0..self.output_buffers.len() {
                let buffer = Self::output_buffer(allocator, cap)?;
                allocator.destroy_buffer(std::mem::replace(&mut self.output_buffers[i], buffer));
                write_storage(device, self.cull_sets[i], 2, &self.output_buffers[i]);
                write_storage(device, self.instance_sets[i], 0, &self.output_buffers[i]);
            }
            self.output_cap = cap;
        }
        Ok(())
    }

    /// Frees every buffer and the descriptor pool (which frees its sets). The
    /// caller guarantees this generation is idle.
    fn destroy(self, device: &Device, allocator: &mut MemoryAllocator) {
        allocator.destroy_buffer(self.instance_input);
        allocator.destroy_buffer(self.indirect_template);
        for buffer in self.indirect_buffers {
            allocator.destroy_buffer(buffer);
        }
        for buffer in self.output_buffers {
            allocator.destroy_buffer(buffer);
        }
        if self.frame_pool != vk::DescriptorPool::null() {
            unsafe { device.destroy_descriptor_pool(self.frame_pool, None) };
        }
    }

    /// Packs this generation into a [`RetiredScene`] due at `safe_at`, for the
    /// frame-fence retire path (a scene swap, or recycle-pool overflow).
    fn into_retired(self, safe_at: u64) -> RetiredScene {
        let mut buffers = vec![self.instance_input, self.indirect_template];
        buffers.extend(self.indirect_buffers);
        buffers.extend(self.output_buffers);
        RetiredScene::at(safe_at)
            .with_buffers(buffers)
            .with_pool(self.frame_pool)
    }
}

/// [`Scene::add_instances`] and accepted by
/// `update`/`remove`. Ids are not reused while the instance lives; a removed
/// id's slot may later back a different instance.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct InstanceId(pub u32);

/// A geometry append in flight — see [`Scene::add_meshes`]. The grown
/// vertex/index buffers (existing geometry copied + the new meshes appended)
/// replace the live ones once the upload completes.
struct PendingMeshes {
    /// Grown buffers for a realloc (capacity exceeded), swapped in at promote;
    /// `None` when the new geometry was appended into the tip's tail in place (it
    /// fit the spare capacity) — nothing to swap or retire.
    new_buffers: Option<(Buffer, Buffer)>,
    /// The vertex/index buffers this append's data lives in — its own grown
    /// buffers, or the buffers a tail-append wrote into. The next chained append
    /// targets these (writing further into the tail, or copying out of them on a
    /// grow). Handles only; ownership is `new_buffers` (grow) or the live/earlier
    /// pending generation (tail-append).
    tip: (vk::Buffer, vk::Buffer),
    vertex_count: u32,
    index_used: u32,
    vertex_capacity: u32,
    index_capacity: u32,
    /// The new meshes' ranges + AABBs, appended at promote.
    ranges: Vec<MeshRange>,
    aabbs: Vec<(Vec3, Vec3)>,
    batch: UploadBatch,
}

/// A batch of streamed textures whose upload has been submitted but not yet
/// completed — see [`Scene::add_textures`].
struct PendingTextures {
    /// The new textures, in reserved-slot order, awaiting their descriptor write.
    textures: Vec<Texture>,
    /// The bindless array slot the first of `textures` lands at.
    base_slot: u32,
    /// The non-blocking upload feeding `textures`; reclaimed once it signals.
    batch: UploadBatch,
}

/// A scene's GPU resources taken out of service by a newer load, freed together
/// once `frame_counter` reaches `safe_at` (every frame that may still sample
/// them has completed). Mirrors the renderer's UI-resource retire window.
struct RetiredScene {
    buffers: Vec<Buffer>,
    textures: Vec<Texture>,
    /// Freeing the pool frees every descriptor set allocated from it.
    descriptor_pool: vk::DescriptorPool,
    /// The previous pipeline triple — present only when this scene's load grew
    /// the bindless capacity (so the old pipeline must outlive the frames that
    /// used it); `None` when capacity was unchanged and the pipeline is shared.
    pipeline: Option<(vk::Pipeline, vk::PipelineLayout, vk::DescriptorSetLayout)>,
    /// A previous pipeline that shares another retired entry's layout (the water
    /// pipeline, which reuses the scene layout retired in `pipeline`) — only the
    /// `vk::Pipeline` is freed here; its layout/set-layout are freed via
    /// `pipeline` above. Present on the same capacity-grow path.
    extra_pipeline: Option<vk::Pipeline>,
    safe_at: u64,
}

impl RetiredScene {
    /// An empty retirement due at `safe_at` — fill it with the `with_*` builders
    /// so a site states only what it actually retires (a capacity grow retires a
    /// pipeline; a draw regen retires buffers + a pool; etc.).
    fn at(safe_at: u64) -> Self {
        Self {
            buffers: Vec::new(),
            textures: Vec::new(),
            descriptor_pool: vk::DescriptorPool::null(),
            pipeline: None,
            extra_pipeline: None,
            safe_at,
        }
    }

    fn with_buffers(mut self, buffers: Vec<Buffer>) -> Self {
        self.buffers = buffers;
        self
    }

    fn with_textures(mut self, textures: Vec<Texture>) -> Self {
        self.textures = textures;
        self
    }

    fn with_pool(mut self, pool: vk::DescriptorPool) -> Self {
        self.descriptor_pool = pool;
        self
    }

    fn with_pipeline(
        mut self,
        pipeline: (vk::Pipeline, vk::PipelineLayout, vk::DescriptorSetLayout),
    ) -> Self {
        self.pipeline = Some(pipeline);
        self
    }

    /// Retires a pipeline whose layout/set-layout are freed via [`with_pipeline`]
    /// (the water pipeline, which shares the scene layout) — only the pipeline
    /// object is freed here.
    fn with_extra_pipeline(mut self, pipeline: vk::Pipeline) -> Self {
        self.extra_pipeline = Some(pipeline);
        self
    }

    /// Frees every resource. The caller guarantees no in-flight frame still
    /// references them (the retire window passed, or the device is idle).
    unsafe fn destroy(self, device: &Device, allocator: &mut MemoryAllocator) {
        for buffer in self.buffers {
            allocator.destroy_buffer(buffer);
        }
        for texture in self.textures {
            unsafe { texture.destroy(device, allocator) };
        }
        if self.descriptor_pool != vk::DescriptorPool::null() {
            unsafe { device.destroy_descriptor_pool(self.descriptor_pool, None) };
        }
        if let Some(pipeline) = self.extra_pipeline {
            unsafe { device.destroy_pipeline(pipeline, None) };
        }
        if let Some((pipeline, layout, set_layout)) = self.pipeline {
            unsafe {
                device.destroy_pipeline(pipeline, None);
                device.destroy_pipeline_layout(layout, None);
                device.destroy_descriptor_set_layout(set_layout, None);
            }
        }
    }
}

/// The frame a resource retired *now* (at `frame_counter`) is safe to free: once
/// the counter reaches it, every frame that may still reference the resource has
/// completed (the swapchain's `FRAMES_IN_FLIGHT` window). The one place the
/// retire window is defined.
fn retire_at(frame_counter: u64) -> u64 {
    frame_counter + FRAMES_IN_FLIGHT as u64
}

impl Scene {
    pub fn new(
        device: &Device,
        color_format: vk::Format,
        max_anisotropy: f32,
        max_sampled_images: u32,
        mip_textures: bool,
        cache: vk::PipelineCache,
    ) -> Result<Self> {
        if !mip_textures {
            tracing::info!("device cannot blit sRGB mips; scene textures will upload single-level");
        }
        let texture_capacity = INITIAL_SCENE_TEXTURE_CAPACITY.min(max_sampled_images.max(1));
        let descriptor_set_layout = create_descriptor_set_layout(device, texture_capacity)?;
        let instance_set_layout =
            storage_set_layout(device, 1, vk::ShaderStageFlags::VERTEX, "scene instance")?;
        let sampler = create_sampler(device, max_anisotropy)?;

        let (layout, pipeline) = build_scene_pipeline(
            device,
            descriptor_set_layout,
            instance_set_layout,
            color_format,
            cache,
        )?;
        // The water pipeline shares that layout; if its build fails, free the
        // pipeline + layout we just made so `new` leaks nothing on the error.
        let water_pipeline = match build_water_pipeline(device, layout, color_format, cache) {
            Ok(pipeline) => pipeline,
            Err(error) => {
                unsafe {
                    device.destroy_pipeline(pipeline, None);
                    device.destroy_pipeline_layout(layout, None);
                }
                return Err(error);
            }
        };

        let cull_set_layout = storage_set_layout(device, 3, vk::ShaderStageFlags::COMPUTE, "cull")?;
        let cull_push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(size_of::<CullPush>() as u32)];
        let cull_set_layouts = [cull_set_layout];
        let cull_layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&cull_set_layouts)
            .push_constant_ranges(&cull_push);
        let cull_layout = unsafe {
            device
                .create_pipeline_layout(&cull_layout_info, None)
                .context("failed to create the cull pipeline layout")?
        };
        let cull_pipeline =
            build_compute_pipeline(device, cull_layout, CULL_SPV.words(), c"cull", cache)?;

        let material = MaterialPass::new(device, color_format, max_anisotropy, cache)?;

        Ok(Self {
            pipeline,
            water_pipeline,
            layout,
            descriptor_set_layout,
            instance_set_layout,
            texture_capacity,
            max_sampled_images,
            mip_textures,
            color_format,
            cache,
            sampler,
            descriptor_pool: vk::DescriptorPool::null(),
            textures: Vec::new(),
            texture_set: vk::DescriptorSet::null(),
            vertex_buffer: None,
            index_buffer: None,
            cull_pipeline,
            cull_layout,
            cull_set_layout,
            live_draw: None,
            recycle: Vec::new(),
            center: Vec3::ZERO,
            radius: 1.0,
            camera: None,
            cameras: Vec::new(),
            pending_upload: None,
            ready: false,
            retiring: Vec::new(),
            pending_textures: Vec::new(),
            vertex_count: 0,
            index_used: 0,
            vertex_capacity: 0,
            index_capacity: 0,
            ranges: Vec::new(),
            mesh_aabbs: Vec::new(),
            pending_meshes: Vec::new(),
            instances: Vec::new(),
            instance_free: Vec::new(),
            draw_dirty: false,
            pending_draw: None,
            material,
            material_uniforms: Vec::new(),
            dirty: false,
        })
    }

    /// World-space bounding sphere `(center, radius)` of the current scene, or
    /// `None` when empty — used to frame an initial camera.
    pub fn bounds(&self) -> Option<([f32; 3], f32)> {
        let drawn = self
            .live_draw
            .as_ref()
            .is_some_and(|live| live.instance_count > 0);
        drawn.then_some((self.center.to_array(), self.radius))
    }

    /// Sets an explicit camera, overriding the auto-framing. Returns whether
    /// it differs from the previous one — the caller's cue to re-render the
    /// viewport (the pass holds the one copy of the camera, so no caller
    /// needs to mirror it just to detect changes).
    pub fn set_camera(&mut self, camera: Camera) -> bool {
        let changed = self.camera != Some(camera);
        self.camera = Some(camera);
        self.dirty |= changed;
        changed
    }

    pub fn camera(&self) -> Option<Camera> {
        self.camera
    }

    /// Sets the per-viewport cameras: `cameras[i]` frames the scene for the
    /// viewport bound to camera index `i` (see
    /// [`record_offscreen`](default_vulkan::Pass3d::record_offscreen)). Marks the
    /// scene dirty.
    pub fn set_cameras(&mut self, cameras: Vec<Camera>) {
        self.dirty = true;
        self.cameras = cameras;
    }

    /// Loads the original-shader materials (one [`MaterialSetup`] per family)
    /// into the owned material pass, replacing any previous ones, and seeds each
    /// material's per-frame uniforms with its draws' initial bytes so the first
    /// frames are valid before the app's first [`update_materials`](Self::update_materials).
    /// A load-time path — the caller drains the device first (it rebuilds
    /// buffers/sets a frame in flight may still read). Marks the viewport dirty.
    pub fn set_materials(
        &mut self,
        device: &Device,
        allocator: &mut MemoryAllocator,
        queue: &SharedQueue,
        queue_family_index: u32,
        setups: &[MaterialSetup<'_>],
    ) -> Result<()> {
        self.material_uniforms = setups
            .iter()
            .map(|s| {
                s.draws
                    .iter()
                    .map(|d| (d.vertex_uniform.clone(), d.pixel_uniform.clone()))
                    .collect::<Vec<_>>()
            })
            .collect();
        self.dirty = true;
        self.material
            .set_materials(device, allocator, queue, queue_family_index, setups)
    }

    /// Replaces the per-material, per-draw uniform-block bytes the material pass
    /// uploads next frame (the app rebuilds them each frame with the camera).
    /// Marks the viewport dirty.
    pub fn update_materials(&mut self, per_material: Vec<Vec<(Vec<u8>, Vec<u8>)>>) {
        self.material_uniforms = per_material;
        self.dirty = true;
    }

    /// Grows the bindless texture array to at least `needed` entries, rebuilding
    /// the set-0 layout, pipeline layout and pipeline. Capacity doubles so repeated
    /// scene loads amortize the recompile; the only hard bound is the device's
    /// sampled-image descriptor limit. The caller must first drain frames that may
    /// sample the old scene (`set_scene` waits the in-flight frame fences).
    fn ensure_texture_capacity(
        &mut self,
        device: &Device,
        needed: u32,
        frame_counter: u64,
    ) -> Result<()> {
        if needed <= self.texture_capacity {
            return Ok(());
        }
        if needed > self.max_sampled_images {
            bail!(
                "scene needs {needed} bindless textures, but the device supports at most {} \
                 sampled-image descriptors per stage/set",
                self.max_sampled_images
            );
        }
        let capacity = needed.next_power_of_two().min(self.max_sampled_images);

        // Build the replacements first, so a failure leaves the pass intact.
        let descriptor_set_layout = create_descriptor_set_layout(device, capacity)?;
        let built = build_scene_pipeline(
            device,
            descriptor_set_layout,
            self.instance_set_layout,
            self.color_format,
            self.cache,
        );
        let (layout, pipeline) = match built {
            Ok(pair) => pair,
            Err(error) => {
                unsafe { device.destroy_descriptor_set_layout(descriptor_set_layout, None) };
                return Err(error);
            }
        };
        // The water pipeline shares the new layout and embeds the same capacity,
        // so it is rebuilt in lockstep; on failure free the just-built scene
        // pipeline triple so the pass is left intact.
        let water_pipeline =
            match build_water_pipeline(device, layout, self.color_format, self.cache) {
                Ok(pipeline) => pipeline,
                Err(error) => {
                    unsafe {
                        device.destroy_pipeline(pipeline, None);
                        device.destroy_pipeline_layout(layout, None);
                        device.destroy_descriptor_set_layout(descriptor_set_layout, None);
                    }
                    return Err(error);
                }
            };

        // The old pipelines may still be referenced by a previous scene's
        // in-flight frames (a grow happens while that scene is retiring), so they
        // are retired behind the frame-fence window, not destroyed in place. The
        // water pipeline shares the scene layout, so it rides along as the extra
        // pipeline (only its `vk::Pipeline` freed; layout via the triple).
        self.retiring.push(
            RetiredScene::at(retire_at(frame_counter))
                .with_pipeline((self.pipeline, self.layout, self.descriptor_set_layout))
                .with_extra_pipeline(self.water_pipeline),
        );
        self.descriptor_set_layout = descriptor_set_layout;
        self.layout = layout;
        self.pipeline = pipeline;
        self.water_pipeline = water_pipeline;
        self.texture_capacity = capacity;
        tracing::info!(capacity, "grew the scene bindless texture array");
        Ok(())
    }

    /// Uploads a scene as `textures` (RGBA8 diffuse) and `instances` (a mesh, its
    /// column-major world matrix, a `textures` index), replacing any previous scene
    /// and reframing the camera on the combined bounds. Textures go into the single
    /// bindless array; an untextured instance samples a white default at slot 0. All
    /// uploads share one [`UploadBatch`] (a single queue round-trip, chunk-flushed)
    /// instead of a submit + fence wait per resource.
    ///
    /// **Non-blocking**: the previous scene retires behind its in-flight frames (no
    /// device drain), the new upload is submitted without a fence wait, and the new
    /// scene is **not drawn until its upload completes** (a swap shows a few clear
    /// frames rather than stalling). The renderer drives completion + retirement via
    /// [`poll`](Self::poll). `frame_counter` is for the retire window.
    #[expect(clippy::too_many_arguments)]
    pub fn set_scene(
        &mut self,
        device: &Device,
        allocator: &mut MemoryAllocator,
        queue: &SharedQueue,
        queue_family_index: u32,
        frame_counter: u64,
        textures: &[SceneTexture],
        meshes: &[SceneMesh],
        instances: &[SceneInstance],
    ) -> Result<()> {
        // Any in-flight streaming adds targeted the scene we are about to
        // replace — wait them out and discard before swapping.
        self.drain_pending_textures(device, allocator);
        self.drain_pending_meshes(device, allocator);
        self.drain_pending_draw(device, allocator);
        // Take the live scene out of service first — it keeps the GPU handles
        // alive for any frame still in flight, freed once the retire window
        // passes — so the new scene records into fresh resources with nothing
        // sampling the old.
        if let Some(previous) = self.take_live(frame_counter) {
            self.retiring.push(previous);
        }
        self.ready = false;
        self.dirty = true;
        let mut batch = UploadBatch::begin(device, queue_family_index)?;
        let recorded = self.record_scene(
            device,
            allocator,
            queue,
            &mut batch,
            frame_counter,
            textures,
            meshes,
            instances,
        );
        match recorded.and_then(|()| batch.submit(device, queue)) {
            Ok(()) => {
                // The batch (and its staging) live until `poll` sees the fence
                // signalled; the scene draws only from that point.
                self.pending_upload = Some(batch);
                Ok(())
            }
            Err(error) => {
                batch.abort(device, allocator);
                // Some recorded copies never executed and the scene never drew
                // (not ready): free the half-built resources now — no in-flight
                // frame references them.
                self.clear(device, allocator);
                Err(error)
            }
        }
    }

    /// Polls the in-flight scene upload and frees retired scenes whose
    /// frame-fence window has passed — run once per frame by the renderer,
    /// alongside its own resource retirement. When the upload's fence signals,
    /// the new scene becomes drawable and the batch (with its staging) is
    /// reclaimed. Returns whether the scene *became* drawable this call, so the
    /// renderer re-renders the viewport that has been showing the backdrop.
    pub fn poll(
        &mut self,
        device: &Device,
        allocator: &mut MemoryAllocator,
        queue: &SharedQueue,
        queue_family_index: u32,
        frame_counter: u64,
    ) -> bool {
        let became_ready = matches!(
            self.pending_upload.as_ref(),
            Some(batch) if batch.is_signalled(device)
        );
        if became_ready {
            let batch = self.pending_upload.take().expect("checked Some above");
            batch.reclaim(device, allocator);
            self.ready = true;
        }
        for scene in self
            .retiring
            .extract_if(.., |scene| frame_counter >= scene.safe_at)
        {
            unsafe { scene.destroy(device, allocator) };
        }
        let textures_promoted = self.promote_textures(device, allocator, frame_counter);
        // Promote each completed geometry append in FIFO order, stopping at the
        // first still in flight (a later one must not promote before it).
        let mut meshes_promoted = false;
        while self.ready
            && self
                .pending_meshes
                .first()
                .is_some_and(|front| front.batch.is_signalled(device))
        {
            self.promote_meshes(device, allocator, frame_counter);
            meshes_promoted = true;
        }
        // Promote a completed draw-state regeneration, then kick off a new one if
        // the instance list changed and none is in flight.
        let draw_promoted = self.ready
            && self
                .pending_draw
                .as_ref()
                .is_some_and(|pending| pending.batch.is_signalled(device));
        if draw_promoted {
            self.promote_draw(device, allocator, frame_counter);
        }
        // Regenerate the draw-state only once every referenced asset could be
        // live: a still-pending mesh/texture stream means some instance may
        // reference an id not yet promoted, so wait for the streams to settle
        // (they promote first in this same `poll`) before rebuilding.
        if self.ready
            && self.draw_dirty
            && self.pending_draw.is_none()
            && self.pending_meshes.is_empty()
            && self.pending_textures.is_empty()
            && let Err(error) = self.regenerate_draw_state(
                device,
                allocator,
                queue,
                queue_family_index,
                frame_counter,
            )
        {
            tracing::error!(?error, "failed to regenerate the scene draw-state");
        }
        became_ready || textures_promoted || meshes_promoted || draw_promoted
    }

    /// Whether the scene has GPU work that has not yet reached the screen — its
    /// initial upload, a pending stream, or a queued draw-state rebuild.
    /// `poll` only advances inside a rendered frame, so an on-demand host must
    /// keep rendering while this is true or a slow upload would never promote.
    pub fn is_streaming(&self) -> bool {
        !self.ready
            || self.draw_dirty
            || self.pending_upload.is_some()
            || !self.pending_meshes.is_empty()
            || self.pending_draw.is_some()
            || !self.pending_textures.is_empty()
    }

    /// Promotes streamed textures whose uploads have completed into the live
    /// bindless array — only against a ready scene, in FIFO order so each lands
    /// at exactly its reserved slot. Within the array's capacity the new
    /// descriptors are written into the live set (UPDATE_AFTER_BIND); past it
    /// the layout/pipeline grow and the set is rebuilt with every texture.
    /// Returns whether any texture became visible (the renderer re-renders).
    fn promote_textures(
        &mut self,
        device: &Device,
        allocator: &mut MemoryAllocator,
        frame_counter: u64,
    ) -> bool {
        if !self.ready || self.pending_textures.is_empty() {
            return false;
        }
        let mut promoted: Option<(u32, usize)> = None;
        while self
            .pending_textures
            .first()
            .is_some_and(|front| front.batch.is_signalled(device))
        {
            let mut pending = self.pending_textures.remove(0);
            // Reserved slots are contiguous at the array's tail, so appending in
            // FIFO order keeps each texture at exactly the slot `add_textures`
            // promised.
            debug_assert_eq!(pending.base_slot as usize, self.textures.len());
            let (base, count) = (pending.base_slot, pending.textures.len());
            self.textures.append(&mut pending.textures);
            pending.batch.reclaim(device, allocator);
            promoted = Some(match promoted {
                None => (base, count),
                Some((first_base, total)) => (first_base, total + count),
            });
        }
        let Some((base, count)) = promoted else {
            return false;
        };
        let result = if self.textures.len() <= self.texture_capacity as usize {
            let slice = &self.textures[base as usize..base as usize + count];
            write_texture_descriptors(device, self.texture_set, base, slice);
            Ok(())
        } else {
            self.rebuild_descriptors_for_capacity(device, frame_counter)
        };
        if let Err(error) = result {
            tracing::error!(?error, "failed to promote streamed textures");
        }
        true
    }

    /// Streams `textures` into the live scene's bindless array without a stall:
    /// their upload is submitted non-blocking and their slots reserved at once
    /// (the returned range is what [`SceneInstance::texture`] references), but
    /// the descriptors go live only when the upload completes ([`Pass3d::poll`](default_vulkan::Pass3d::poll) promotes
    /// them). Requires a loaded scene (slot 0 is the white default). The array
    /// grows on demand, bounded only by the device's descriptor limit.
    pub fn add_textures(
        &mut self,
        device: &Device,
        allocator: &mut MemoryAllocator,
        queue: &SharedQueue,
        queue_family_index: u32,
        textures: &[SceneTexture],
    ) -> Result<std::ops::Range<usize>> {
        if self.textures.is_empty() {
            bail!("add_textures requires a loaded scene (call set_scene first)");
        }
        let base_slot = self.reserved_slots() as u32;
        // Slot `i` holds user texture `i - 1` (slot 0 is the white default).
        let base_user = base_slot as usize - 1;
        if textures.is_empty() {
            return Ok(base_user..base_user);
        }
        let total = base_slot as usize + textures.len();
        if total > self.max_sampled_images as usize {
            bail!(
                "streaming {} textures would need {total} bindless slots, but the device supports \
                 at most {} sampled-image descriptors per stage/set",
                textures.len(),
                self.max_sampled_images
            );
        }
        let mut batch = UploadBatch::begin(device, queue_family_index)?;
        let recorded = (|| -> Result<Vec<Texture>> {
            let mut out = Vec::with_capacity(textures.len());
            for texture in textures {
                out.push(Texture::record_rgba8_srgb(
                    device,
                    allocator,
                    &mut batch,
                    &texture.rgba,
                    texture.width,
                    texture.height,
                    self.mip_textures,
                )?);
                if batch.staged_bytes() >= UPLOAD_FLUSH_BYTES {
                    batch.flush(device, queue, allocator)?;
                }
            }
            Ok(out)
        })();
        let recorded = match recorded.and_then(|out| batch.submit(device, queue).map(|()| out)) {
            Ok(out) => out,
            Err(error) => {
                batch.abort(device, allocator);
                return Err(error);
            }
        };
        self.pending_textures.push(PendingTextures {
            textures: recorded,
            base_slot,
            batch,
        });
        Ok(base_user..base_user + textures.len())
    }

    /// Total bindless slots reserved — the live textures plus the slots held by
    /// not-yet-promoted streaming adds, so each [`add_textures`] hands out a
    /// fresh, stable range.
    fn reserved_slots(&self) -> usize {
        self.textures.len()
            + self
                .pending_textures
                .iter()
                .map(|pending| pending.textures.len())
                .sum::<usize>()
    }

    /// Grows the bindless layout/pipeline to fit `self.textures` and rebuilds the
    /// descriptor pool + sets for the new layout, retiring the old pool behind
    /// in-flight frames. The geometry/instance buffers are unchanged, so the
    /// rebuilt instance/cull sets just re-point at them.
    fn rebuild_descriptors_for_capacity(
        &mut self,
        device: &Device,
        frame_counter: u64,
    ) -> Result<()> {
        self.ensure_texture_capacity(device, self.textures.len() as u32, frame_counter)?;
        // Only the texture set's pool is rebuilt — the instance/cull sets live in
        // a separate `frame_pool` that the bindless capacity does not affect.
        let old_pool = std::mem::replace(&mut self.descriptor_pool, vk::DescriptorPool::null());
        self.retiring
            .push(RetiredScene::at(retire_at(frame_counter)).with_pool(old_pool));
        self.texture_set = self.allocate_texture_set(device)?;
        Ok(())
    }

    /// Waits out and discards every in-flight streaming texture add — for a
    /// `set_scene` that replaces the array the adds were targeting. The uploads
    /// are in flight (no frame references them yet), so a bounded fence wait
    /// makes freeing them safe.
    fn drain_pending_textures(&mut self, device: &Device, allocator: &mut MemoryAllocator) {
        for pending in self.pending_textures.drain(..) {
            let _ = pending.batch.wait(device);
            pending.batch.reclaim(device, allocator);
            for texture in pending.textures {
                unsafe { texture.destroy(device, allocator) };
            }
        }
    }

    /// Streams `meshes` into the live scene's shared geometry buffers without a
    /// stall: the existing geometry is carried into freshly grown buffers and
    /// the new meshes appended, all on a non-blocking upload. The returned range
    /// references); they become drawable once the upload completes ([`Pass3d::poll`](default_vulkan::Pass3d::poll)
    /// promotes them). Requires a scene loaded with geometry.
    pub fn add_meshes(
        &mut self,
        device: &Device,
        allocator: &mut MemoryAllocator,
        queue: &SharedQueue,
        queue_family_index: u32,
        frame_counter: u64,
        meshes: &[SceneMesh],
    ) -> Result<std::ops::Range<usize>> {
        if self.vertex_buffer.is_none() || self.index_buffer.is_none() {
            bail!("add_meshes requires a loaded scene with geometry (call set_scene first)");
        }
        if meshes.is_empty() {
            return Ok(self.mesh_count()..self.mesh_count());
        }
        let added_vertices: u32 = meshes.iter().map(|m| m.vertices.len() as u32).sum();
        let added_indices: u32 = meshes.iter().map(|m| m.indices.len() as u32).sum();

        // Chain onto the most recent append's tip (or the live state when none is
        // pending). An append that outgrows the tip's capacity must flush first:
        // its grow path copies the tip's geometry, which a still-uploading pending
        // append may not have finished writing.
        let (tip_v, tip_i, tip_vcap, tip_icap, ..) = self.mesh_tip();
        let fits = tip_v + added_vertices <= tip_vcap && tip_i + added_indices <= tip_icap;
        if !fits && !self.pending_meshes.is_empty() {
            self.flush_pending_meshes(device, allocator, frame_counter);
        }

        let base_mesh = self.mesh_count();
        let (base_v, base_i, tip_vcap, tip_icap, tip_vbuf, tip_ibuf) = self.mesh_tip();
        let new_vertex_count = base_v + added_vertices;
        let new_index_used = base_i + added_indices;
        let merged = merge_meshes_at(meshes, base_v, base_i)?;
        let vstride = size_of::<GpuVertex>() as vk::DeviceSize;
        let istride = size_of::<u32>() as vk::DeviceSize;
        let old_vbytes = base_v as vk::DeviceSize * vstride;
        let old_ibytes = base_i as vk::DeviceSize * istride;
        let added_vbytes = added_vertices as vk::DeviceSize * vstride;
        let added_ibytes = added_indices as vk::DeviceSize * istride;

        let mut batch = UploadBatch::begin(device, queue_family_index)?;

        // Fast path: the append fits the tip's spare capacity, so write it
        // straight into the tip's tail — the region [used..used+added], disjoint
        // from the [0..used] the in-flight draws read and unreferenced by any
        // mesh until this append promotes. No realloc, no carry-forward copy of
        // the existing geometry (the O(N)-per-add churn), no buffers to retire.
        if new_vertex_count <= tip_vcap && new_index_used <= tip_icap {
            let (old_vbuf, old_ibuf) = (tip_vbuf, tip_ibuf);
            let recorded = (|| -> Result<()> {
                let vstage = batch.stage(allocator, default_draw::slice_bytes(&merged.vertices))?;
                let istage = batch.stage(allocator, default_draw::slice_bytes(&merged.indices))?;
                let vtail = [vk::BufferCopy::default()
                    .dst_offset(old_vbytes)
                    .size(added_vbytes)];
                let itail = [vk::BufferCopy::default()
                    .dst_offset(old_ibytes)
                    .size(added_ibytes)];
                // Order the tail write after the in-flight draws' reads of these
                // live buffers (submission-order WAR on the shared queue). The
                // written range is disjoint, but indirect-draw vertex/index reads
                // are tracked at whole-buffer granularity, so this execution
                // dependency is what keeps both real hardware and the sync layer
                // correct without a frame-fence stall.
                buffer_barrier(
                    device,
                    batch.cmd(),
                    old_vbuf,
                    vk::PipelineStageFlags2::VERTEX_ATTRIBUTE_INPUT,
                    vk::AccessFlags2::VERTEX_ATTRIBUTE_READ,
                    vk::PipelineStageFlags2::ALL_TRANSFER,
                    vk::AccessFlags2::TRANSFER_WRITE,
                );
                buffer_barrier(
                    device,
                    batch.cmd(),
                    old_ibuf,
                    vk::PipelineStageFlags2::INDEX_INPUT,
                    vk::AccessFlags2::INDEX_READ,
                    vk::PipelineStageFlags2::ALL_TRANSFER,
                    vk::AccessFlags2::TRANSFER_WRITE,
                );
                unsafe {
                    device.cmd_copy_buffer(batch.cmd(), vstage, old_vbuf, &vtail);
                    device.cmd_copy_buffer(batch.cmd(), istage, old_ibuf, &itail);
                }
                Ok(())
            })();
            if let Err(error) = recorded.and_then(|()| batch.submit(device, queue)) {
                batch.abort(device, allocator);
                return Err(error);
            }
            self.pending_meshes.push(PendingMeshes {
                new_buffers: None,
                tip: (old_vbuf, old_ibuf),
                vertex_count: new_vertex_count,
                index_used: new_index_used,
                vertex_capacity: tip_vcap,
                index_capacity: tip_icap,
                ranges: merged.ranges,
                aabbs: merged.aabbs,
                batch,
            });
            return Ok(base_mesh..base_mesh + meshes.len());
        }

        // Grow path: capacity exceeded — geometric growth amortizes the copy of
        // the existing geometry into the larger buffers. The flush above ensured
        // no append is pending, so the tip is the live geometry: copying it is
        // safe (only races the draws' reads of it — two reads).
        let (old_vbuf, old_ibuf) = (tip_vbuf, tip_ibuf);
        let new_vcap = new_vertex_count.max(tip_vcap.saturating_mul(2));
        let new_icap = new_index_used.max(tip_icap.saturating_mul(2));
        let new_vbuf = match allocator.create_buffer(
            new_vcap as vk::DeviceSize * vstride,
            vk::BufferUsageFlags::VERTEX_BUFFER
                | vk::BufferUsageFlags::TRANSFER_DST
                | vk::BufferUsageFlags::TRANSFER_SRC,
            MemoryUsage::GpuOnly,
        ) {
            Ok(buffer) => buffer,
            Err(error) => {
                batch.abort(device, allocator);
                return Err(error);
            }
        };
        let new_ibuf = match allocator.create_buffer(
            new_icap as vk::DeviceSize * istride,
            vk::BufferUsageFlags::INDEX_BUFFER
                | vk::BufferUsageFlags::TRANSFER_DST
                | vk::BufferUsageFlags::TRANSFER_SRC,
            MemoryUsage::GpuOnly,
        ) {
            Ok(buffer) => buffer,
            Err(error) => {
                allocator.destroy_buffer(new_vbuf);
                batch.abort(device, allocator);
                return Err(error);
            }
        };

        let (nv, ni) = (new_vbuf.handle, new_ibuf.handle);
        let recorded = (|| -> Result<()> {
            // Carry the existing geometry forward (GPU→GPU; reading the old
            // buffers only races the draws' reads of them — two reads, safe).
            if old_vbytes > 0 {
                let vcopy = [vk::BufferCopy::default().size(old_vbytes)];
                let icopy = [vk::BufferCopy::default().size(old_ibytes)];
                unsafe {
                    device.cmd_copy_buffer(batch.cmd(), old_vbuf, nv, &vcopy);
                    device.cmd_copy_buffer(batch.cmd(), old_ibuf, ni, &icopy);
                }
            }
            // Append the new meshes onto the tails via staging.
            let vstage = batch.stage(allocator, default_draw::slice_bytes(&merged.vertices))?;
            let istage = batch.stage(allocator, default_draw::slice_bytes(&merged.indices))?;
            let vtail = [vk::BufferCopy::default()
                .dst_offset(old_vbytes)
                .size(added_vertices as vk::DeviceSize * vstride)];
            let itail = [vk::BufferCopy::default()
                .dst_offset(old_ibytes)
                .size(added_indices as vk::DeviceSize * istride)];
            unsafe {
                device.cmd_copy_buffer(batch.cmd(), vstage, nv, &vtail);
                device.cmd_copy_buffer(batch.cmd(), istage, ni, &itail);
            }
            Ok(())
        })();
        if let Err(error) = recorded.and_then(|()| batch.submit(device, queue)) {
            batch.abort(device, allocator);
            allocator.destroy_buffer(new_vbuf);
            allocator.destroy_buffer(new_ibuf);
            return Err(error);
        }
        self.pending_meshes.push(PendingMeshes {
            new_buffers: Some((new_vbuf, new_ibuf)),
            tip: (nv, ni),
            vertex_count: new_vertex_count,
            index_used: new_index_used,
            vertex_capacity: new_vcap,
            index_capacity: new_icap,
            ranges: merged.ranges,
            aabbs: merged.aabbs,
            batch,
        });
        Ok(base_mesh..base_mesh + meshes.len())
    }

    /// The total mesh count: live ranges plus every pending append's, so a new
    /// append's ids and AABB lookups continue past the ones already in flight.
    fn mesh_count(&self) -> usize {
        self.ranges.len()
            + self
                .pending_meshes
                .iter()
                .map(|p| p.ranges.len())
                .sum::<usize>()
    }

    /// The geometry tip the next append builds on: vertex/index high-water marks,
    /// the current buffer capacities, and the buffers the data lives in — the
    /// most recent pending append's, or the live state when none is pending.
    fn mesh_tip(&self) -> (u32, u32, u32, u32, vk::Buffer, vk::Buffer) {
        match self.pending_meshes.last() {
            Some(p) => (
                p.vertex_count,
                p.index_used,
                p.vertex_capacity,
                p.index_capacity,
                p.tip.0,
                p.tip.1,
            ),
            None => (
                self.vertex_count,
                self.index_used,
                self.vertex_capacity,
                self.index_capacity,
                self.vertex_buffer
                    .as_ref()
                    .map_or(vk::Buffer::null(), |b| b.handle),
                self.index_buffer
                    .as_ref()
                    .map_or(vk::Buffer::null(), |b| b.handle),
            ),
        }
    }

    /// Swaps a completed geometry append into the live buffers, retiring the old
    /// ones behind in-flight frames and appending the new meshes' ranges/AABBs.
    fn promote_meshes(
        &mut self,
        device: &Device,
        allocator: &mut MemoryAllocator,
        frame_counter: u64,
    ) {
        if self.pending_meshes.is_empty() {
            return;
        }
        // FIFO: promote the front append. A grow promotes before any tail-append
        // that chained onto its buffer, so by the time those promote their data
        // is already in the live buffer.
        let pending = self.pending_meshes.remove(0);
        // A grow swaps the larger buffers in and retires the old ones; a
        // tail-append wrote the live buffers in place, so there is nothing to
        // swap or retire — only the counts/ranges below advance.
        if let Some((vbuf, ibuf)) = pending.new_buffers {
            let mut old = Vec::new();
            old.extend(self.vertex_buffer.replace(vbuf));
            old.extend(self.index_buffer.replace(ibuf));
            self.retiring
                .push(RetiredScene::at(retire_at(frame_counter)).with_buffers(old));
        }
        self.vertex_count = pending.vertex_count;
        self.index_used = pending.index_used;
        self.vertex_capacity = pending.vertex_capacity;
        self.index_capacity = pending.index_capacity;
        self.ranges.extend(pending.ranges);
        self.mesh_aabbs.extend(pending.aabbs);
        pending.batch.reclaim(device, allocator);
    }

    /// Waits the in-flight geometry append out and promotes it now — for a
    /// back-to-back [`add_meshes`] that must build on the appended geometry.
    fn flush_pending_meshes(
        &mut self,
        device: &Device,
        allocator: &mut MemoryAllocator,
        frame_counter: u64,
    ) {
        while let Some(front) = self.pending_meshes.first() {
            let _ = front.batch.wait(device);
            self.promote_meshes(device, allocator, frame_counter);
        }
    }

    /// Waits out and discards every in-flight geometry append — for a `set_scene`
    /// that replaces the buffers they were growing.
    fn drain_pending_meshes(&mut self, device: &Device, allocator: &mut MemoryAllocator) {
        for pending in std::mem::take(&mut self.pending_meshes) {
            let _ = pending.batch.wait(device);
            pending.batch.reclaim(device, allocator);
            if let Some((vbuf, ibuf)) = pending.new_buffers {
                allocator.destroy_buffer(vbuf);
                allocator.destroy_buffer(ibuf);
            }
        }
    }

    /// Validation context for [`build_instance`]: the reserved user-texture
    /// count, and pending appends' AABBs concatenated in FIFO (mesh-id) order —
    /// so an instance may reference a mesh whose stream is still in flight.
    fn instance_build_ctx(&self) -> (usize, Vec<(Vec3, Vec3)>) {
        let reserved = self.reserved_slots().saturating_sub(1);
        let pending = self
            .pending_meshes
            .iter()
            .flat_map(|p| p.aabbs.iter().copied())
            .collect();
        (reserved, pending)
    }

    /// Adds `scene` instances to the live scene, returning their stable ids. A
    /// pure CPU edit (validated against the loaded meshes/textures); the GPU
    /// draw-state is regenerated on the next idle frame. All-or-nothing: an
    /// out-of-range mesh/texture in any instance fails the whole call.
    pub fn add_instances(&mut self, scene: &[SceneInstance]) -> Result<Vec<InstanceId>> {
        let (reserved_textures, pending_aabbs) = self.instance_build_ctx();
        let built = scene
            .iter()
            .map(|s| build_instance(s, &self.mesh_aabbs, &pending_aabbs, reserved_textures))
            .collect::<Result<Vec<_>>>()?;
        let mut ids = Vec::with_capacity(built.len());
        for instance in built {
            let id = match self.instance_free.pop() {
                Some(id) => {
                    self.instances[id as usize] = Some(instance);
                    id
                }
                None => {
                    let id = self.instances.len() as u32;
                    self.instances.push(Some(instance));
                    id
                }
            };
            ids.push(InstanceId(id));
        }
        if !scene.is_empty() {
            self.draw_dirty = true;
        }
        Ok(ids)
    }

    /// Replaces the transform/texture/uv of existing instances. All-or-nothing.
    pub fn update_instances(&mut self, edits: &[(InstanceId, SceneInstance)]) -> Result<()> {
        let (reserved_textures, pending_aabbs) = self.instance_build_ctx();
        let rebuilt = edits
            .iter()
            .map(|(id, s)| {
                let slot = id.0 as usize;
                if !matches!(self.instances.get(slot), Some(Some(_))) {
                    bail!("update_instances: instance {} does not exist", id.0);
                }
                Ok((
                    slot,
                    build_instance(s, &self.mesh_aabbs, &pending_aabbs, reserved_textures)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        for (slot, instance) in rebuilt {
            self.instances[slot] = Some(instance);
        }
        if !edits.is_empty() {
            self.draw_dirty = true;
        }
        Ok(())
    }

    /// Removes instances by id (unknown/already-removed ids are ignored). The id
    /// is freed for reuse by a later [`add_instances`](Self::add_instances).
    pub fn remove_instances(&mut self, ids: &[InstanceId]) {
        let mut removed = false;
        for id in ids {
            let slot = id.0 as usize;
            if matches!(self.instances.get(slot), Some(Some(_))) {
                self.instances[slot] = None;
                self.instance_free.push(id.0);
                removed = true;
            }
        }
        if removed {
            self.draw_dirty = true;
        }
    }

    /// Rebuilds the GPU draw-state from the current instance list into a
    /// generation (a recycled idle one when free, else freshly allocated),
    /// uploaded non-blocking. It swaps in once the upload completes ([`poll`]
    /// promotes it); the geometry and texture set are untouched. An emptied
    /// scene parks the live draw-state and draws nothing.
    fn regenerate_draw_state(
        &mut self,
        device: &Device,
        allocator: &mut MemoryAllocator,
        queue: &SharedQueue,
        queue_family_index: u32,
        frame_counter: u64,
    ) -> Result<()> {
        self.draw_dirty = false;
        if self.instances.iter().flatten().next().is_none() {
            self.park_live_draw(frame_counter);
            return Ok(());
        }
        let data = build_draw_state(&self.instances, &self.ranges);
        self.pending_draw = Some(self.build_pending_draw(
            device,
            allocator,
            queue,
            queue_family_index,
            frame_counter,
            &data,
        )?);
        Ok(())
    }

    /// Builds a draw-state generation from `data`: reuses an idle recycled
    /// generation (growing it if `data` outgrew it) or allocates a fresh one,
    /// records the instance/template uploads and submits non-blocking. On
    /// failure the generation is freed (a rare mid-build OOM may leak what was
    /// already allocated, the device being out of memory anyway).
    fn build_pending_draw(
        &mut self,
        device: &Device,
        allocator: &mut MemoryAllocator,
        queue: &SharedQueue,
        queue_family_index: u32,
        frame_counter: u64,
        data: &DrawStateData,
    ) -> Result<PendingDraw> {
        let mut batch = UploadBatch::begin(device, queue_family_index)?;
        let mut res =
            match self.take_recyclable(frame_counter, data.draw_count, data.instance_count) {
                Some(res) => res,
                None => match DrawResources::allocate(
                    device,
                    allocator,
                    self.instance_set_layout,
                    self.cull_set_layout,
                    data.instance_count,
                    data.draw_count,
                    data.instance_count,
                ) {
                    Ok(res) => res,
                    Err(error) => {
                        batch.abort(device, allocator);
                        return Err(error);
                    }
                },
            };
        let filled = (|| -> Result<()> {
            if !res.fits(data.draw_count, data.instance_count) {
                res.grow_to(device, allocator, data.draw_count, data.instance_count)?;
            }
            res.draw_count = data.draw_count;
            res.opaque_draw_count = data.opaque_draw_count;
            res.instance_count = data.instance_count;
            write_into(
                device,
                allocator,
                &mut batch,
                &mut res.instance_input,
                default_draw::slice_bytes(&data.input),
            )?;
            write_into(
                device,
                allocator,
                &mut batch,
                &mut res.indirect_template,
                default_draw::slice_bytes(&data.template),
            )?;
            batch.submit(device, queue)
        })();
        if let Err(error) = filled {
            batch.abort(device, allocator);
            res.destroy(device, allocator);
            return Err(error);
        }
        Ok(PendingDraw {
            res,
            center: data.center,
            radius: data.radius,
            batch,
        })
    }

    /// Takes an idle recycled generation for reuse, preferring one that already
    /// fits (no grow); `None` when the pool is empty or every entry is still
    /// referenced by an in-flight frame.
    fn take_recyclable(
        &mut self,
        frame_counter: u64,
        draw_count: u32,
        instance_count: u32,
    ) -> Option<DrawResources> {
        let free = |r: &RecycledDraw| frame_counter >= r.safe_at;
        let index = self
            .recycle
            .iter()
            .position(|r| free(r) && r.res.fits(draw_count, instance_count))
            .or_else(|| self.recycle.iter().position(free))?;
        Some(self.recycle.remove(index).res)
    }

    /// Swaps a completed draw-state regeneration into the live state, parking the
    /// replaced generation for reuse behind the in-flight frames that referenced it.
    fn promote_draw(
        &mut self,
        device: &Device,
        allocator: &mut MemoryAllocator,
        frame_counter: u64,
    ) {
        let Some(pending) = self.pending_draw.take() else {
            return;
        };
        if let Some(old) = self.live_draw.replace(pending.res) {
            self.park_recycled(old, frame_counter);
        }
        self.center = pending.center;
        self.radius = pending.radius;
        pending.batch.reclaim(device, allocator);
    }

    /// Parks the live draw-state (an emptied scene) for reuse and leaves the pass
    /// with nothing to draw.
    fn park_live_draw(&mut self, frame_counter: u64) {
        if let Some(res) = self.live_draw.take() {
            self.park_recycled(res, frame_counter);
        }
    }

    /// Parks an idle generation for reuse once the in-flight frames retire,
    /// bounding the pool: the oldest overflow is sent to the frame-fence retire
    /// path to be freed rather than kept around forever.
    fn park_recycled(&mut self, res: DrawResources, frame_counter: u64) {
        self.recycle.push(RecycledDraw {
            res,
            safe_at: retire_at(frame_counter),
        });
        while self.recycle.len() > DRAW_RECYCLE_MAX {
            let evicted = self.recycle.remove(0);
            self.retiring
                .push(evicted.res.into_retired(evicted.safe_at));
        }
    }

    /// Waits out and discards an in-flight draw-state regeneration, plus every
    /// recycled generation — for a `set_scene` that replaces them all.
    fn drain_pending_draw(&mut self, device: &Device, allocator: &mut MemoryAllocator) {
        if let Some(pending) = self.pending_draw.take() {
            let _ = pending.batch.wait(device);
            pending.batch.reclaim(device, allocator);
            pending.res.destroy(device, allocator);
        }
        for recycled in std::mem::take(&mut self.recycle) {
            recycled.res.destroy(device, allocator);
        }
    }

    /// Moves the live scene's per-scene resources out for retirement behind
    /// in-flight frames, leaving the pass scene-empty (the pipeline and sampler
    /// stay). Returns `None` when there is no scene. The pipeline is not moved
    /// — it changes only on a capacity grow, which retires the old one itself
    /// (see [`ensure_texture_capacity`](Self::ensure_texture_capacity)).
    fn take_live(&mut self, frame_counter: u64) -> Option<RetiredScene> {
        if self.descriptor_pool == vk::DescriptorPool::null() && self.textures.is_empty() {
            return None;
        }
        let mut buffers = Vec::new();
        buffers.extend(self.vertex_buffer.take());
        buffers.extend(self.index_buffer.take());
        // The live draw-state generation and every recycled one retire on the
        // same frame-fence window (their buffers + pools), separately from the
        // geometry/texture bundle this returns.
        if let Some(res) = self.live_draw.take() {
            self.retiring
                .push(res.into_retired(retire_at(frame_counter)));
        }
        for recycled in std::mem::take(&mut self.recycle) {
            self.retiring
                .push(recycled.res.into_retired(recycled.safe_at));
        }
        let textures = std::mem::take(&mut self.textures);
        let descriptor_pool =
            std::mem::replace(&mut self.descriptor_pool, vk::DescriptorPool::null());
        self.texture_set = vk::DescriptorSet::null();
        self.vertex_count = 0;
        self.index_used = 0;
        self.vertex_capacity = 0;
        self.index_capacity = 0;
        self.ranges.clear();
        self.mesh_aabbs.clear();
        self.instances.clear();
        self.instance_free.clear();
        self.draw_dirty = false;
        self.center = Vec3::ZERO;
        self.radius = 1.0;
        Some(
            RetiredScene::at(retire_at(frame_counter))
                .with_buffers(buffers)
                .with_textures(textures)
                .with_pool(descriptor_pool),
        )
    }

    /// Records the scene's uploads into `batch` and builds the descriptor /
    /// draw state. The caller submits the batch (or aborts it on error).
    #[expect(clippy::too_many_arguments)]
    fn record_scene(
        &mut self,
        device: &Device,
        allocator: &mut MemoryAllocator,
        queue: &SharedQueue,
        batch: &mut UploadBatch,
        frame_counter: u64,
        textures: &[SceneTexture],
        meshes: &[SceneMesh],
        instances: &[SceneInstance],
    ) -> Result<()> {
        // Make sure the bindless array fits this scene (slot 0 is the white
        // default) before anything is uploaded. Grows on demand — the only
        // ceiling is the hardware descriptor limit.
        let needed = u32::try_from(textures.len() + 1)
            .ok()
            .context("scene texture count overflows u32")?;
        self.ensure_texture_capacity(device, needed, frame_counter)?;

        // Texture 0 is a 1×1 white default for untextured meshes; game textures
        // follow, so `SceneInstance::texture` index `i` maps to array slot `i + 1`.
        self.textures.push(Texture::record_rgba8_srgb(
            device,
            allocator,
            batch,
            &[255, 255, 255, 255],
            1,
            1,
            false,
        )?);
        for texture in textures {
            self.textures.push(Texture::record_rgba8_srgb(
                device,
                allocator,
                batch,
                &texture.rgba,
                texture.width,
                texture.height,
                self.mip_textures,
            )?);
            // Submit a chunk once enough staging has accumulated, so a
            // texture-heavy scene never holds its whole decoded size in
            // staging at once. A chunk bound, not a content limit — the scene
            // itself can be any size.
            if batch.staged_bytes() >= UPLOAD_FLUSH_BYTES {
                batch.flush(device, queue, allocator)?;
            }
        }

        self.texture_set = self.allocate_texture_set(device)?;

        let merged = merge_meshes(meshes)?;
        if merged.vertices.is_empty() {
            return Ok(());
        }
        // TRANSFER_SRC so a later `add_meshes` can copy this geometry into a
        // grown buffer; the buffers are exact-sized, so the first append grows.
        self.vertex_buffer = Some(record_device_local(
            device,
            allocator,
            batch,
            default_draw::slice_bytes(&merged.vertices),
            vk::BufferUsageFlags::VERTEX_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
        )?);
        self.index_buffer = Some(record_device_local(
            device,
            allocator,
            batch,
            default_draw::slice_bytes(&merged.indices),
            vk::BufferUsageFlags::INDEX_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
        )?);
        // Retain the geometry high-water marks and per-mesh ranges/AABBs so
        // `add_meshes` can append and instances can look meshes up.
        self.vertex_count = merged.vertices.len() as u32;
        self.index_used = merged.indices.len() as u32;
        self.vertex_capacity = self.vertex_count;
        self.index_capacity = self.index_used;
        self.ranges = merged.ranges.clone();
        self.mesh_aabbs = merged.aabbs.clone();

        let mut min = Vec3::INFINITY;
        let mut max = Vec3::NEG_INFINITY;
        let mut built: Vec<Instance> = Vec::with_capacity(instances.len());
        for instance in instances {
            let Some(&(lo, hi)) = merged.aabbs.get(instance.mesh) else {
                continue; // out-of-range mesh index; skip defensively.
            };
            let model = Mat4::from_cols_array(&instance.transform);
            let mut imin = Vec3::INFINITY;
            let mut imax = Vec3::NEG_INFINITY;
            for corner in aabb_corners(lo, hi) {
                let world = model.transform_point3(corner);
                imin = imin.min(world);
                imax = imax.max(world);
            }
            min = min.min(imin);
            max = max.max(imax);
            let center = (imin + imax) * 0.5;
            // `None` → white default at array slot 0; `Some(i)` → slot `i + 1`.
            // The index feeds straight into the bindless array on the GPU, so
            // an out-of-range value would sample an unwritten descriptor (UB);
            // reject it here like `merge_meshes` rejects malformed geometry.
            let tex = match instance.texture {
                None => 0u32,
                Some(i) if i < textures.len() => i as u32 + 1,
                Some(i) => bail!(
                    "scene instance of mesh {} references texture {i}, but only {} textures were supplied",
                    instance.mesh,
                    textures.len()
                ),
            };
            built.push(Instance {
                model,
                center,
                radius: (imax - center).length(),
                mesh: instance.mesh as u32,
                tex,
                uv_scale: instance.uv_scale,
                translucent: instance.translucent,
            });
        }
        if built.is_empty() {
            return Ok(());
        }
        let instance_count = built.len();
        // Retain the instances (addressed by id) for incremental add/update/
        // remove; the draw-state is built by the same `build_draw_state` a later
        // edit uses (opaque draw groups first, then water; (mesh, tex) grouped
        // within each), so the initial load and incremental regen never diverge.
        self.instances = built.into_iter().map(Some).collect();
        let data = build_draw_state(&self.instances, &merged.ranges);

        // The live draw-state generation, exact-sized for this scene: instance
        // input, the indirect reset template, the per-frame indirect/output
        // buffers and their sets — the same bundle a later edit regenerates (and
        // recycles), here built once from scratch. The per-frame buffers are
        // wholly GPU-driven (cull fills them, the draw/vertex shader read them
        // the same frame), so they need no upload; the input and template are
        // written through `batch`.
        let mut res = DrawResources::allocate(
            device,
            allocator,
            self.instance_set_layout,
            self.cull_set_layout,
            data.instance_count,
            data.draw_count,
            data.instance_count,
        )?;
        res.draw_count = data.draw_count;
        res.opaque_draw_count = data.opaque_draw_count;
        res.instance_count = data.instance_count;
        write_into(
            device,
            allocator,
            batch,
            &mut res.instance_input,
            default_draw::slice_bytes(&data.input),
        )?;
        write_into(
            device,
            allocator,
            batch,
            &mut res.indirect_template,
            default_draw::slice_bytes(&data.template),
        )?;
        let draws = res.draw_count;
        self.live_draw = Some(res);

        self.center = (min + max) * 0.5;
        self.radius = (max - self.center).length().max(1.0);
        tracing::info!(
            instances = instance_count,
            meshes = merged.ranges.len(),
            draws = draws,
            vertices = merged.vertices.len(),
            textures = self.textures.len() - 1,
            "uploaded scene"
        );
        Ok(())
    }

    /// Creates the scene descriptor pool and allocates the single bindless set 0:
    /// every scene texture written into the binding-0 array (slot `i` = texture
    /// `i`), plus the shared sampler. Returns the set.
    fn allocate_texture_set(&mut self, device: &Device) -> Result<vk::DescriptorSet> {
        // The texture set lives in its own pool — the instance/cull sets are in a
        // separate `frame_pool` a draw-state regeneration can rebuild without
        // disturbing the textures `add_textures` streams into this set.
        let pool_sizes = [
            // The set's binding-0 array has `texture_capacity` slots, so the pool
            // must reserve that many even though only some are written.
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(self.texture_capacity),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::SAMPLER)
                .descriptor_count(1),
        ];
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            // The texture set's layout is UPDATE_AFTER_BIND, so the pool it is
            // allocated from must carry the matching flag.
            .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
            .max_sets(1)
            .pool_sizes(&pool_sizes);
        self.descriptor_pool = unsafe {
            device
                .create_descriptor_pool(&pool_info, None)
                .context("failed to create the scene descriptor pool")?
        };

        let set_layouts = [self.descriptor_set_layout];
        let alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(self.descriptor_pool)
            .set_layouts(&set_layouts);
        let set = unsafe {
            device
                .allocate_descriptor_sets(&alloc_info)
                .context("failed to allocate the scene texture set")?[0]
        };

        let image_info: Vec<_> = self
            .textures
            .iter()
            .map(|texture| {
                vk::DescriptorImageInfo::default()
                    .image_view(texture.view)
                    .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            })
            .collect();
        let sampler_info = [vk::DescriptorImageInfo::default().sampler(self.sampler)];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(0)
                .dst_array_element(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(&image_info),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .image_info(&sampler_info),
        ];
        unsafe { device.update_descriptor_sets(&writes, &[]) };
        Ok(set)
    }

    /// Creates the per-draw-state `frame_pool` and allocates its sets — set 1 (the
    /// vertex shader's instance data, one per frame pointing at that frame's
    /// compacted output) and the cull compute's set 0 per frame (the static
    /// instance input plus that frame's indirect + output buffers). Returned by
    /// value so a draw-state regeneration can build a fresh generation without
    /// disturbing the live one or the texture set's pool.
    fn allocate_frame_sets(
        device: &Device,
        instance_layout: vk::DescriptorSetLayout,
        cull_layout: vk::DescriptorSetLayout,
        instance_input: &Buffer,
        indirect_buffers: &[Buffer],
        output_buffers: &[Buffer],
    ) -> Result<(
        vk::DescriptorPool,
        Vec<vk::DescriptorSet>,
        Vec<vk::DescriptorSet>,
    )> {
        // Per frame in flight: one instance set (1 storage) + one cull set (3
        // storage) = 4 storage descriptors.
        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(4 * FRAMES_IN_FLIGHT as u32)];
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(2 * FRAMES_IN_FLIGHT as u32)
            .pool_sizes(&pool_sizes);
        let pool = unsafe {
            device
                .create_descriptor_pool(&pool_info, None)
                .context("failed to create the scene frame descriptor pool")?
        };
        let build = (|| -> Result<(Vec<vk::DescriptorSet>, Vec<vk::DescriptorSet>)> {
            let instance_layouts = vec![instance_layout; output_buffers.len()];
            let instance_sets = unsafe {
                device
                    .allocate_descriptor_sets(
                        &vk::DescriptorSetAllocateInfo::default()
                            .descriptor_pool(pool)
                            .set_layouts(&instance_layouts),
                    )
                    .context("failed to allocate the scene instance descriptor sets")?
            };
            for (set, buffer) in instance_sets.iter().zip(output_buffers) {
                write_storage(device, *set, 0, buffer);
            }
            let cull_layouts = vec![cull_layout; FRAMES_IN_FLIGHT];
            let cull_sets = unsafe {
                device
                    .allocate_descriptor_sets(
                        &vk::DescriptorSetAllocateInfo::default()
                            .descriptor_pool(pool)
                            .set_layouts(&cull_layouts),
                    )
                    .context("failed to allocate the cull descriptor sets")?
            };
            for (frame, set) in cull_sets.iter().enumerate() {
                write_storage(device, *set, 0, instance_input);
                write_storage(device, *set, 1, &indirect_buffers[frame]);
                write_storage(device, *set, 2, &output_buffers[frame]);
            }
            Ok((instance_sets, cull_sets))
        })();
        match build {
            Ok((instance_sets, cull_sets)) => Ok((pool, instance_sets, cull_sets)),
            Err(error) => {
                unsafe { device.destroy_descriptor_pool(pool, None) };
                Err(error)
            }
        }
    }

    /// Releases all per-scene resources (geometry, instances, textures, descriptor
    /// pool), leaving the pipeline and sampler intact for the next scene.
    fn clear(&mut self, device: &Device, allocator: &mut MemoryAllocator) {
        for buffer in [self.vertex_buffer.take(), self.index_buffer.take()]
            .into_iter()
            .flatten()
        {
            allocator.destroy_buffer(buffer);
        }
        // The live draw-state generation and every recycled one own their
        // buffers + pools (sets freed with the pool).
        if let Some(res) = self.live_draw.take() {
            res.destroy(device, allocator);
        }
        for recycled in std::mem::take(&mut self.recycle) {
            recycled.res.destroy(device, allocator);
        }
        self.vertex_count = 0;
        self.index_used = 0;
        self.vertex_capacity = 0;
        self.index_capacity = 0;
        self.ranges.clear();
        self.mesh_aabbs.clear();
        self.instances.clear();
        self.instance_free.clear();
        self.draw_dirty = false;
        self.center = Vec3::ZERO;
        self.radius = 1.0;
        self.texture_set = vk::DescriptorSet::null();
        for texture in self.textures.drain(..) {
            unsafe { texture.destroy(device, allocator) };
        }
        // Destroying a pool frees every set allocated from it.
        if self.descriptor_pool != vk::DescriptorPool::null() {
            unsafe { device.destroy_descriptor_pool(self.descriptor_pool, None) };
            self.descriptor_pool = vk::DescriptorPool::null();
        }
    }

    /// The view-projection matrix for the current camera and target `extent`
    /// (explicit camera when set, else auto-framed from a fixed three-quarter
    /// angle). `[0, 1]` depth with Y flipped for Vulkan clip space. Computed
    /// once per frame by the renderer and handed to both [`cull`](Self::cull)
    /// and [`record`](Self::record), so the frustum and the draw always agree.
    pub fn view_proj(&self, extent: vk::Extent2D) -> Mat4 {
        self.view_proj_with(self.camera, extent)
    }

    /// [`view_proj`](Self::view_proj) for an explicit `camera` (or auto-framing
    /// when `None`) — a multi-viewport panel frames the scene from its own camera.
    pub fn view_proj_with(&self, camera: Option<Camera>, extent: vk::Extent2D) -> Mat4 {
        let aspect = extent.width as f32 / extent.height.max(1) as f32;
        let (eye, target, fovy, near, far) = match camera {
            Some(c) => (
                Vec3::from_array(c.eye),
                Vec3::from_array(c.target),
                c.fov_y,
                c.near,
                c.far,
            ),
            None => {
                let fovy = 60.0_f32.to_radians();
                let distance = self.radius / (fovy * 0.5).sin() * 1.3;
                let direction = Vec3::new(1.0, 0.7, 1.0).normalize();
                (
                    self.center + direction * distance,
                    self.center,
                    fovy,
                    distance * 0.05,
                    distance + self.radius * 2.0,
                )
            }
        };
        let view = view::look_at_mat4(eye, target, Vec3::Y);
        let mut proj = directx::perspective(fovy, aspect, near, far);
        proj.y_axis.y *= -1.0;
        proj * view
    }

    /// GPU culling pass — must run *before* `cmd_begin_rendering`. Resets this
    /// frame's indirect commands from the static template, then dispatches the
    /// cull compute (frustum-test every instance, atomically compact the visible
    /// ones per draw group and fill each command's instance count), and barriers
    /// the results for the indirect draw + vertex shader.
    pub fn cull(
        &mut self,
        device: &Device,
        cmd: vk::CommandBuffer,
        frame_index: usize,
        view_proj: Mat4,
    ) {
        // A scene whose upload is still in flight is not yet drawable — its
        // buffers/descriptors exist but the GPU may not have finished writing
        // them. `poll` flips `ready` once the upload fence signals.
        if !self.ready {
            return;
        }
        let Some(live) = self.live_draw.as_ref() else {
            return;
        };
        if live.instance_count == 0 {
            return;
        }
        let template = live.indirect_template.handle;
        let indirect = live.indirect_buffers[frame_index].handle;
        let output = live.output_buffers[frame_index].handle;
        let cmd_bytes = (live.draw_count as usize * size_of::<DrawCmd>()) as vk::DeviceSize;

        let push = CullPush {
            planes: frustum_planes(view_proj).map(|plane| plane.to_array()),
            count: live.instance_count,
            _pad: [0; 3],
        };

        unsafe {
            buffer_barrier(
                device,
                cmd,
                indirect,
                vk::PipelineStageFlags2::DRAW_INDIRECT,
                vk::AccessFlags2::INDIRECT_COMMAND_READ,
                vk::PipelineStageFlags2::COPY,
                vk::AccessFlags2::TRANSFER_WRITE,
            );
            buffer_barrier(
                device,
                cmd,
                output,
                vk::PipelineStageFlags2::VERTEX_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_READ,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
            );
            // Reset the indirect commands (instance counts → 0) from the template.
            let copy = [vk::BufferCopy::default().size(cmd_bytes)];
            device.cmd_copy_buffer(cmd, template, indirect, &copy);
            buffer_barrier(
                device,
                cmd,
                indirect,
                vk::PipelineStageFlags2::COPY,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE,
            );

            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.cull_pipeline);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.cull_layout,
                0,
                &[live.cull_sets[frame_index]],
                &[],
            );
            device.cmd_push_constants(
                cmd,
                self.cull_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                default_draw::slice_bytes(std::slice::from_ref(&push)),
            );
            device.cmd_dispatch(cmd, live.instance_count.div_ceil(64), 1, 1);

            buffer_barrier(
                device,
                cmd,
                indirect,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
                vk::PipelineStageFlags2::DRAW_INDIRECT,
                vk::AccessFlags2::INDIRECT_COMMAND_READ,
            );
            buffer_barrier(
                device,
                cmd,
                output,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
                vk::PipelineStageFlags2::VERTEX_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_READ,
            );
        }
    }

    /// Records the indirect scene draw. Must run inside a `cmd_begin_rendering`
    /// scope with a color and a depth attachment, after [`cull`](Self::cull).
    pub fn record(
        &mut self,
        device: &Device,
        cmd: vk::CommandBuffer,
        frame_index: usize,
        region: vk::Rect2D,
        view_proj: Mat4,
    ) {
        // Not drawable until the upload completes — see `cull`.
        if !self.ready {
            return;
        }
        let (Some(vertex_buffer), Some(index_buffer), Some(live)) = (
            self.vertex_buffer.as_ref(),
            self.index_buffer.as_ref(),
            self.live_draw.as_ref(),
        ) else {
            return;
        };
        if live.instance_count == 0 {
            return;
        }
        let (vertex_handle, index_handle) = (vertex_buffer.handle, index_buffer.handle);
        let view_proj_cols = view_proj.to_cols_array();

        // Draw into `region` of the attachment (the whole image for an offscreen
        // viewport or a full-window direct scene; a panel rectangle for a scene
        // nested in a 2D layout).
        let viewport = [vk::Viewport {
            x: region.offset.x as f32,
            y: region.offset.y as f32,
            width: region.extent.width as f32,
            height: region.extent.height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }];
        let scissor = [region];
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
            device.cmd_set_viewport(cmd, 0, &viewport);
            device.cmd_set_scissor(cmd, 0, &scissor);
            device.cmd_push_constants(
                cmd,
                self.layout,
                vk::ShaderStageFlags::VERTEX,
                0,
                default_draw::slice_bytes(&view_proj_cols),
            );
            device.cmd_bind_vertex_buffers(cmd, 0, &[vertex_handle], &[0]);
            device.cmd_bind_index_buffer(cmd, index_handle, 0, vk::IndexType::UINT32);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.layout,
                0,
                &[self.texture_set, live.instance_sets[frame_index]],
                &[],
            );
            // One indirect draw per command; the GPU reads the per-command instance
            // counts the cull compute filled in (0 = nothing drawn). The draw
            // commands are ordered opaque-first (`build_draw_state` sorts water
            // last), so the scene splits into two contiguous ranges drawn by two
            // pipelines: the opaque range writes depth, then the water range
            // (alpha-blended, depth-tested but not depth-writing) blends over it.
            // Both share the layout/sets/push/geometry bound above — only the
            // pipeline is rebound. Bound buffers, descriptors and push constants
            // survive a pipeline rebind with a compatible layout.
            let stride = size_of::<DrawCmd>() as u32;
            let indirect = live.indirect_buffers[frame_index].handle;
            let opaque = live.opaque_draw_count;
            if opaque > 0 {
                device.cmd_draw_indexed_indirect(cmd, indirect, 0, opaque, stride);
            }
            let water = live.draw_count - opaque;
            if water > 0 {
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.water_pipeline);
                let offset = opaque as vk::DeviceSize * stride as vk::DeviceSize;
                device.cmd_draw_indexed_indirect(cmd, indirect, offset, water, stride);
            }
        }
    }

    pub fn destroy(&mut self, device: &Device, allocator: &mut MemoryAllocator) {
        // The caller waits the device idle before this, so the in-flight upload
        // (if any), every retired scene, and any streaming texture add are done
        // — free them outright.
        if let Some(batch) = self.pending_upload.take() {
            batch.reclaim(device, allocator);
        }
        for pending in self.pending_textures.drain(..) {
            pending.batch.reclaim(device, allocator);
            for texture in pending.textures {
                unsafe { texture.destroy(device, allocator) };
            }
        }
        for pending in std::mem::take(&mut self.pending_meshes) {
            pending.batch.reclaim(device, allocator);
            if let Some((vbuf, ibuf)) = pending.new_buffers {
                allocator.destroy_buffer(vbuf);
                allocator.destroy_buffer(ibuf);
            }
        }
        if let Some(pending) = self.pending_draw.take() {
            pending.batch.reclaim(device, allocator);
            pending.res.destroy(device, allocator);
        }
        // The live draw-state and recycle pool are freed by `clear` below.
        for scene in self.retiring.drain(..) {
            unsafe { scene.destroy(device, allocator) };
        }
        self.material.destroy(device, allocator);
        self.clear(device, allocator);
        unsafe {
            device.destroy_sampler(self.sampler, None);
            device.destroy_descriptor_set_layout(self.descriptor_set_layout, None);
            device.destroy_descriptor_set_layout(self.instance_set_layout, None);
            device.destroy_descriptor_set_layout(self.cull_set_layout, None);
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline(self.water_pipeline, None);
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_pipeline(self.cull_pipeline, None);
            device.destroy_pipeline_layout(self.cull_layout, None);
        }
    }
}

impl default_vulkan::Pass3d for Scene {
    /// Records the whole 3D viewport block for this frame: transition the
    /// viewport color and depth to attachments, GPU-cull, draw the bindless
    /// scene and the opaque material families, optionally capture the scene and
    /// draw the water materials, then transition the viewport color to sampled.
    /// Clears the dirty flag at the end. Called by the renderer only when
    /// [`Pass3d::is_dirty`](default_vulkan::Pass3d::is_dirty).
    fn record_offscreen(
        &mut self,
        ctx: &RenderContext,
        command_buffer: vk::CommandBuffer,
        frame_index: usize,
        viewport: &mut RenderTarget,
        camera_index: usize,
    ) {
        let device = &ctx.device;
        let v_extent = viewport.extent;
        // Declare the viewport's color + depth as written this pass; the graph
        // derives the barriers, including the cross-frame WAR after the previous
        // frame's composite read. Contents are cleared below, so the old layout
        // (sampled, from last frame) need not be preserved.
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

        // One view-projection per frame, shared by the cull and the draw so the
        // frustum and the rendered camera always agree. The viewport extent drives
        // the aspect so it matches the target. Frame from this viewport's camera
        // (the per-viewport set), falling back to the single camera (`set_camera`).
        let camera = self.cameras.get(camera_index).copied().or(self.camera);
        let view_proj = self.view_proj_with(camera, v_extent);
        // GPU frustum culling (compute) — produces this frame's indirect draw
        // commands; must run before the render pass begins.
        self.cull(device, command_buffer, frame_index, view_proj);

        // Opaque segment: bindless scene + the opaque material families, into the
        // viewport color + depth.
        begin_color_pass(
            device,
            command_buffer,
            viewport.color_view,
            v_extent,
            CLEAR_COLOR,
            Some(viewport.depth_view),
        );
        self.record(
            device,
            command_buffer,
            frame_index,
            vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: v_extent,
            },
            view_proj,
        );
        // The frame fence is already waited (at frame start), so refreshing this
        // frame's uniform buffers here is free of any in-flight read.
        self.material.update(frame_index, &self.material_uniforms);
        self.material.record_opaque(
            device,
            command_buffer,
            frame_index,
            vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: v_extent,
            },
        );
        unsafe { device.cmd_end_rendering(command_buffer) };

        // Water (refraction) samples the opaque scene behind it. Capture the
        // colour + depth into the sampled scene-capture images, then draw the
        // water materials in a second pass that loads (not clears) the opaque
        // result. Skipped when the scene has no water.
        if self.material.has_water() {
            capture_scene(device, command_buffer, viewport);
            self.material.bind_captured(
                device,
                frame_index,
                viewport.scene_color_view,
                viewport.scene_depth_view,
            );
            begin_color_pass_load(
                device,
                command_buffer,
                viewport.color_view,
                v_extent,
                Some(viewport.depth_view),
            );
            self.material.record_water(
                device,
                command_buffer,
                frame_index,
                vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: v_extent,
                },
            );
            unsafe { device.cmd_end_rendering(command_buffer) };
        }

        transition(
            device,
            command_buffer,
            viewport.color.handle,
            vk::ImageAspectFlags::COLOR,
            &mut viewport.color_state,
            ResourceState::sampled(),
        );
        self.dirty = false;
    }

    /// The **direct** path: record the scene straight into `color_view` +
    /// `depth_view` (a 3D-root window's swapchain + window depth) — cull, then the
    /// bindless scene and opaque material families. No water (it needs the
    /// offscreen scene-capture buffers) and no attachment transitions (the
    /// renderer owns the swapchain/depth layouts). Clears the dirty flag.
    fn record_direct(
        &mut self,
        ctx: &RenderContext,
        command_buffer: vk::CommandBuffer,
        frame_index: usize,
        color_view: vk::ImageView,
        depth_view: vk::ImageView,
        region: vk::Rect2D,
    ) {
        let device = &ctx.device;
        // One view-projection per frame, shared by cull and draw (the region's
        // extent drives the aspect). Cull (compute) must run before the pass.
        let view_proj = self.view_proj(region.extent);
        self.cull(device, command_buffer, frame_index, view_proj);
        begin_color_pass_at(
            device,
            command_buffer,
            color_view,
            region,
            CLEAR_COLOR,
            Some(depth_view),
        );
        self.record(device, command_buffer, frame_index, region, view_proj);
        self.material.update(frame_index, &self.material_uniforms);
        // Opaque material families fill the same region (honouring its offset).
        self.material
            .record_opaque(device, command_buffer, frame_index, region);
        unsafe { device.cmd_end_rendering(command_buffer) };
        self.dirty = false;
    }

    fn is_dirty(&self) -> bool {
        self.dirty
    }

    fn poll(
        &mut self,
        device: &Device,
        allocator: &mut MemoryAllocator,
        queue: &SharedQueue,
        queue_family_index: u32,
        frame_counter: u64,
    ) -> bool {
        let advanced = Scene::poll(
            self,
            device,
            allocator,
            queue,
            queue_family_index,
            frame_counter,
        );
        self.dirty |= advanced;
        advanced
    }

    fn destroy(&mut self, device: &Device, allocator: &mut MemoryAllocator) {
        Scene::destroy(self, device, allocator);
    }
}

/// The unique meshes' geometry merged for upload: packed vertices, indices
/// made absolute into the shared vertex buffer, each mesh's contiguous draw
/// range, and its local-space AABB (to give instances bounding spheres).
pub(crate) struct MergedMeshes {
    pub(crate) vertices: Vec<GpuVertex>,
    pub(crate) indices: Vec<u32>,
    pub(crate) ranges: Vec<MeshRange>,
    pub(crate) aabbs: Vec<(Vec3, Vec3)>,
}

/// Concatenates every unique mesh into one shared vertex/index stream. Each group's
/// `base_vertex` and the mesh's base in the shared buffer are baked into its index
/// values, so a whole mesh is one contiguous indexed draw with `vertex_offset = 0`.
/// Group ranges and resulting indices are validated against the mesh bounds, so
/// malformed geometry fails here instead of making the GPU read garbage.
pub(crate) fn merge_meshes(meshes: &[SceneMesh]) -> Result<MergedMeshes> {
    merge_meshes_at(meshes, 0, 0)
}

/// Like [`merge_meshes`], but rebasing the produced (new-only) vertices/indices
/// onto an existing shared buffer: indices become absolute past `vertex_offset`
/// and each range's `first_index` past `index_offset`. `merge_meshes` is the
/// `(0, 0)` case; [`Scene::add_meshes`] appends at the current high-water
/// marks so the result drops straight onto the buffers' tails.
pub(crate) fn merge_meshes_at(
    meshes: &[SceneMesh],
    vertex_offset: u32,
    index_offset: u32,
) -> Result<MergedMeshes> {
    let total_vertices: usize = meshes.iter().map(|m| m.vertices.len()).sum();
    let total_indices: usize = meshes
        .iter()
        .map(|m| {
            m.groups
                .iter()
                .map(|g| g.num_indices as usize)
                .sum::<usize>()
        })
        .sum();
    let mut merged = MergedMeshes {
        vertices: Vec::with_capacity(total_vertices),
        indices: Vec::with_capacity(total_indices),
        ranges: Vec::with_capacity(meshes.len()),
        aabbs: Vec::with_capacity(meshes.len()),
    };
    for (mesh_index, mesh) in meshes.iter().enumerate() {
        let vertex_base = vertex_offset + merged.vertices.len() as u32;
        // `first_index` is absolute (past `index_offset`); the count is measured
        // against the local accumulator start so the two never mix.
        let local_first = merged.indices.len() as u32;
        let first_index = index_offset + local_first;
        merged
            .vertices
            .extend(mesh.vertices.iter().map(GpuVertex::pack));
        merged.aabbs.push(local_aabb(&mesh.vertices));
        for group in &mesh.groups {
            let start = group.base_index as usize;
            let end = start + group.num_indices as usize;
            let Some(range) = mesh.indices.get(start..end) else {
                bail!(
                    "mesh {mesh_index}: group index range {start}..{end} exceeds its {} indices",
                    mesh.indices.len()
                );
            };
            for &index in range {
                let vertex = index as i64 + group.base_vertex as i64;
                if vertex < 0 || vertex >= mesh.vertices.len() as i64 {
                    bail!(
                        "mesh {mesh_index}: index {index} with base_vertex {} lands outside its {} vertices",
                        group.base_vertex,
                        mesh.vertices.len()
                    );
                }
                merged.indices.push(vertex as u32 + vertex_base);
            }
        }
        merged.ranges.push(MeshRange {
            first_index,
            index_count: merged.indices.len() as u32 - local_first,
        });
    }
    Ok(merged)
}

/// Builds a renderer-side [`Instance`] from a [`SceneInstance`]: its world-space
/// bounding sphere (from the mesh's local AABB transformed by the model) and its
/// bindless texture slot (`None` → white default 0; `Some(i)` → slot `i + 1`).
/// Rejects an out-of-range mesh or texture — an out-of-range slot would sample
/// an unwritten bindless descriptor (UB). `user_textures` is the count of
/// game textures (excluding the white default).
fn build_instance(
    scene: &SceneInstance,
    mesh_aabbs: &[(Vec3, Vec3)],
    pending_aabbs: &[(Vec3, Vec3)],
    reserved_user_textures: usize,
) -> Result<Instance> {
    // A mesh/texture an instance references may still be streaming in: validate
    // against live + reserved ids (so the ids `add_meshes`/`add_textures` just
    // returned are usable immediately) and look the AABB up across the live
    // meshes and the in-flight append. The draw-state regen waits for every
    // stream to settle before building, so by draw time each id is live.
    let live = mesh_aabbs.len();
    let (lo, hi) = if scene.mesh < live {
        mesh_aabbs[scene.mesh]
    } else if scene.mesh - live < pending_aabbs.len() {
        pending_aabbs[scene.mesh - live]
    } else {
        bail!(
            "instance references mesh {}, but only {live} live + {} streaming meshes exist",
            scene.mesh,
            pending_aabbs.len()
        );
    };
    let model = Mat4::from_cols_array(&scene.transform);
    let mut imin = Vec3::INFINITY;
    let mut imax = Vec3::NEG_INFINITY;
    for corner in aabb_corners(lo, hi) {
        let world = model.transform_point3(corner);
        imin = imin.min(world);
        imax = imax.max(world);
    }
    let center = (imin + imax) * 0.5;
    let tex = match scene.texture {
        None => 0,
        Some(i) if i < reserved_user_textures => i as u32 + 1,
        Some(i) => bail!(
            "instance of mesh {} references texture {i}, but only {reserved_user_textures} \
             textures are reserved",
            scene.mesh
        ),
    };
    Ok(Instance {
        model,
        center,
        radius: (imax - center).length(),
        mesh: scene.mesh as u32,
        tex,
        uv_scale: scene.uv_scale,
        translucent: scene.translucent,
    })
}

/// The CPU-built draw-state for a set of instances: the cull input, the indirect
/// draw template, the group/instance counts, and the bounding sphere.
struct DrawStateData {
    input: Vec<InstanceInput>,
    template: Vec<DrawCmd>,
    draw_count: u32,
    /// How many leading `template` commands are opaque (the rest are water) —
    /// the split point `record` draws each pipeline's command range from.
    opaque_draw_count: u32,
    instance_count: u32,
    center: Vec3,
    radius: f32,
}

/// Builds the draw-state from `instances`: sort and `chunk_by` (mesh, texture) into
/// single-texture draw groups (the bindless-uniformity invariant — see
/// [`DrawGroup`]), producing the cull input (each instance tagged with its group)
/// and the indirect template (one [`DrawCmd`] per group). Pure CPU; the caller
/// uploads `input`/`template`. Bounds are the union of the instance spheres, for
/// camera framing.
fn build_draw_state(instances: &[Option<Instance>], ranges: &[MeshRange]) -> DrawStateData {
    let mut sorted: Vec<&Instance> = instances.iter().flatten().collect();
    let mut min = Vec3::INFINITY;
    let mut max = Vec3::NEG_INFINITY;
    for inst in &sorted {
        min = min.min(inst.center - Vec3::splat(inst.radius));
        max = max.max(inst.center + Vec3::splat(inst.radius));
    }
    // Opaque first, then translucent (water): the opaque pass must write depth
    // before water tests against it, so the two pipelines draw contiguous command
    // ranges split at `opaque_draw_count`. Within each, (mesh, tex) groups the
    // draws and keeps one texture per draw (the bindless-uniformity invariant).
    sorted.sort_by_key(|i| (i.translucent, i.mesh, i.tex));

    let mut groups: Vec<DrawGroup> = Vec::new();
    let mut input: Vec<InstanceInput> = Vec::with_capacity(sorted.len());
    let mut opaque_draw_count = 0u32;
    for run in
        sorted.chunk_by(|a, b| a.translucent == b.translucent && a.mesh == b.mesh && a.tex == b.tex)
    {
        let draw = groups.len() as u32;
        if !run[0].translucent {
            opaque_draw_count = draw + 1;
        }
        groups.push(DrawGroup {
            mesh: run[0].mesh,
            first_instance: input.len() as u32,
        });
        input.extend(run.iter().map(|inst| InstanceInput {
            model: inst.model.to_cols_array(),
            sphere: [inst.center.x, inst.center.y, inst.center.z, inst.radius],
            tex: inst.tex,
            draw,
            uv_scale: inst.uv_scale,
            _pad: 0,
        }));
    }
    let template: Vec<DrawCmd> = groups
        .iter()
        .map(|group| {
            let mesh = ranges[group.mesh as usize];
            DrawCmd {
                index_count: mesh.index_count,
                instance_count: 0,
                first_index: mesh.first_index,
                vertex_offset: 0,
                first_instance: group.first_instance,
            }
        })
        .collect();
    let (center, radius) = if sorted.is_empty() {
        (Vec3::ZERO, 1.0)
    } else {
        let center = (min + max) * 0.5;
        (center, (max - center).length().max(1.0))
    };
    DrawStateData {
        input,
        template,
        draw_count: groups.len() as u32,
        opaque_draw_count,
        instance_count: sorted.len() as u32,
        center,
        radius,
    }
}

/// Records a buffer memory barrier on the whole buffer between two scopes.
fn buffer_barrier(
    device: &Device,
    cmd: vk::CommandBuffer,
    buffer: vk::Buffer,
    src_stage: vk::PipelineStageFlags2,
    src_access: vk::AccessFlags2,
    dst_stage: vk::PipelineStageFlags2,
    dst_access: vk::AccessFlags2,
) {
    let barriers = [vk::BufferMemoryBarrier2::default()
        .src_stage_mask(src_stage)
        .src_access_mask(src_access)
        .dst_stage_mask(dst_stage)
        .dst_access_mask(dst_access)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .buffer(buffer)
        .offset(0)
        .size(vk::WHOLE_SIZE)];
    let dependency = vk::DependencyInfo::default().buffer_memory_barriers(&barriers);
    unsafe { device.cmd_pipeline_barrier2(cmd, &dependency) };
}

/// Writes a whole `buffer` as a storage-buffer descriptor at `(set, binding)`.
/// Writes `textures` into the bindless array set (binding 0) starting at
/// `base_slot` — the live-set update `add_textures` uses for a within-capacity
/// streaming promote. Legal while frames are in flight because the slots are
/// fresh (no pending submission samples them) and the binding is
/// UPDATE_AFTER_BIND.
fn write_texture_descriptors(
    device: &Device,
    set: vk::DescriptorSet,
    base_slot: u32,
    textures: &[Texture],
) {
    if textures.is_empty() {
        return;
    }
    let image_info: Vec<_> = textures
        .iter()
        .map(|texture| {
            vk::DescriptorImageInfo::default()
                .image_view(texture.view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        })
        .collect();
    let writes = [vk::WriteDescriptorSet::default()
        .dst_set(set)
        .dst_binding(0)
        .dst_array_element(base_slot)
        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
        .image_info(&image_info)];
    unsafe { device.update_descriptor_sets(&writes, &[]) };
}

fn write_storage(device: &Device, set: vk::DescriptorSet, binding: u32, buffer: &Buffer) {
    let buffer_info = [vk::DescriptorBufferInfo::default()
        .buffer(buffer.handle)
        .offset(0)
        .range(vk::WHOLE_SIZE)];
    let writes = [vk::WriteDescriptorSet::default()
        .dst_set(set)
        .dst_binding(binding)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .buffer_info(&buffer_info)];
    unsafe { device.update_descriptor_sets(&writes, &[]) };
}

/// A set layout of `count` storage-buffer bindings (`0..count`) read in
/// `stages` — the one shape both scene-side sets share: set 1 (one binding,
/// the per-instance data, vertex stage) and the cull compute's set 0 (three
/// bindings — instance input, indirect commands, compacted output).
fn storage_set_layout(
    device: &Device,
    count: u32,
    stages: vk::ShaderStageFlags,
    label: &str,
) -> Result<vk::DescriptorSetLayout> {
    let bindings: Vec<_> = (0..count)
        .map(|binding| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(binding)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(stages)
        })
        .collect();
    let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
    unsafe {
        device
            .create_descriptor_set_layout(&info, None)
            .with_context(|| format!("failed to create the {label} descriptor set layout"))
    }
}

/// Builds a compute pipeline from a precompiled SPIR-V module with the given
/// entry point.
fn build_compute_pipeline(
    device: &Device,
    layout: vk::PipelineLayout,
    spirv: &[u32],
    entry: &CStr,
    cache: vk::PipelineCache,
) -> Result<vk::Pipeline> {
    let module = shader_module(device, spirv)?;
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(entry);
    let info = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(layout);
    let result = unsafe { device.create_compute_pipelines(cache, &[info], None) };
    unsafe { device.destroy_shader_module(module, None) };
    let pipelines = result
        .map_err(|(_, err)| err)
        .context("failed to create the cull pipeline")?;
    Ok(pipelines[0])
}

/// Set 0: a bindless array of diffuse images (binding 0, sized to
/// `texture_capacity` but only partially filled) and one shared sampler
/// (binding 1), both read in the fragment stage.
fn create_descriptor_set_layout(
    device: &Device,
    texture_capacity: u32,
) -> Result<vk::DescriptorSetLayout> {
    let bindings = [
        vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .descriptor_count(texture_capacity)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(1)
            .descriptor_type(vk::DescriptorType::SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
    ];
    // The texture array is only filled up to the scene's texture count; the rest
    // of its slots stay unbound and are never indexed (PARTIALLY_BOUND).
    // UPDATE_AFTER_BIND (+ UNUSED_WHILE_PENDING) lets `add_textures` write a
    // freshly streamed texture's descriptor into the live set even while frames
    // are in flight — the new slot is not referenced by any pending submission,
    // so no in-flight draw observes the update (the same flags the UI bindless
    // array uses).
    let binding_flags = [
        vk::DescriptorBindingFlags::PARTIALLY_BOUND
            | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND
            | vk::DescriptorBindingFlags::UPDATE_UNUSED_WHILE_PENDING,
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
            .context("failed to create the scene descriptor set layout")
    }
}

/// Trilinear, anisotropic, repeating sampler — diffuse maps tile across surfaces
/// and are minified at distance. `max_anisotropy` is the device limit (`1.0`
/// disables anisotropy); we cap the requested ratio at 16× as the practical
/// quality ceiling.
fn create_sampler(device: &Device, max_anisotropy: f32) -> Result<vk::Sampler> {
    let anisotropy = max_anisotropy.min(16.0);
    let mut info = vk::SamplerCreateInfo::default()
        .mag_filter(vk::Filter::LINEAR)
        .min_filter(vk::Filter::LINEAR)
        .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
        .address_mode_u(vk::SamplerAddressMode::REPEAT)
        .address_mode_v(vk::SamplerAddressMode::REPEAT)
        .address_mode_w(vk::SamplerAddressMode::REPEAT)
        // Sample across the whole mip chain (trilinear) — the textures now carry
        // mips, so minified surfaces read a cheap, cache-friendly small level.
        .max_lod(vk::LOD_CLAMP_NONE);
    // Anisotropic filtering keeps grazing-angle surfaces (a pier deck, a road
    // seen edge-on) crisp instead of collapsing to a blurry coarse mip.
    if anisotropy > 1.0 {
        info = info.anisotropy_enable(true).max_anisotropy(anisotropy);
    }
    unsafe {
        device
            .create_sampler(&info, None)
            .context("failed to create the scene sampler")
    }
}

/// Extracts the six normalized frustum planes from a `view_proj` matrix
/// (Gribb–Hartmann). Each plane's `xyz` is the inward normal and `w` the offset,
/// so `dot(xyz, point) + w` is the signed distance into the frustum. Works for
/// Vulkan's `[0, 1]` depth and any handedness, since it reads the matrix rows
/// directly (a Y-flip in `view_proj` just swaps the top/bottom planes).
pub(crate) fn frustum_planes(view_proj: Mat4) -> [Vec4; 6] {
    let r0 = view_proj.row(0);
    let r1 = view_proj.row(1);
    let r2 = view_proj.row(2);
    let r3 = view_proj.row(3);
    // left, right, bottom, top, near, far.
    [r3 + r0, r3 - r0, r3 + r1, r3 - r1, r2, r3 - r2].map(normalize_plane)
}

/// Normalizes a plane by the length of its `xyz` so the `w` term is a true
/// world-space distance (degenerate planes are left unchanged).
fn normalize_plane(p: Vec4) -> Vec4 {
    let len = p.truncate().length();
    if len > 0.0 { p / len } else { p }
}

/// Whether a world-space bounding sphere is at least partially inside `frustum`.
/// Conservative: a sphere straddling a plane counts as inside. The shipping cull
/// runs this same test on the GPU (`cull.slang`); this CPU mirror is kept as the
/// reference the unit tests exercise.
#[cfg(test)]
pub(crate) fn sphere_in_frustum(frustum: &[Vec4; 6], center: Vec3, radius: f32) -> bool {
    frustum
        .iter()
        .all(|plane| plane.truncate().dot(center) + plane.w >= -radius)
}

/// The eight corners of an axis-aligned box.
fn aabb_corners(lo: Vec3, hi: Vec3) -> [Vec3; 8] {
    [
        Vec3::new(lo.x, lo.y, lo.z),
        Vec3::new(hi.x, lo.y, lo.z),
        Vec3::new(lo.x, hi.y, lo.z),
        Vec3::new(hi.x, hi.y, lo.z),
        Vec3::new(lo.x, lo.y, hi.z),
        Vec3::new(hi.x, lo.y, hi.z),
        Vec3::new(lo.x, hi.y, hi.z),
        Vec3::new(hi.x, hi.y, hi.z),
    ]
}

/// Local-space axis-aligned bounds `(min, max)` of a vertex set.
fn local_aabb(vertices: &[Vertex3d]) -> (Vec3, Vec3) {
    let mut min = Vec3::INFINITY;
    let mut max = Vec3::NEG_INFINITY;
    for vertex in vertices {
        let v = Vec3::from_array(vertex.position);
        min = min.min(v);
        max = max.max(v);
    }
    (min, max)
}

/// Uploads `data` into a fresh **device-local** buffer the GPU reads every frame
/// but the CPU never touches again (static geometry / instance data). On UMA/ReBAR
/// the buffer is a mappable device-local type ([`MemoryUsage::DeviceUpload`])
/// written straight in (no staging/copy); on a discrete card without such a heap it
/// comes back unmapped and falls back to a batch-owned staging copy. Either way
/// `usage` gains `TRANSFER_DST` and the contents are valid once the batch submits.
fn record_device_local(
    device: &Device,
    allocator: &mut MemoryAllocator,
    batch: &mut UploadBatch,
    data: &[u8],
    usage: vk::BufferUsageFlags,
) -> Result<Buffer> {
    let mut buffer = allocator.create_buffer(
        data.len() as vk::DeviceSize,
        usage | vk::BufferUsageFlags::TRANSFER_DST,
        MemoryUsage::DeviceUpload,
    )?;
    write_into(device, allocator, batch, &mut buffer, data)?;
    Ok(buffer)
}

/// Writes `data` into the front of an existing buffer: a direct memcpy when the
/// allocation is host-mapped (a BAR `DeviceUpload`), else a staged copy recorded
/// into `batch`. `data` must fit the buffer. Lets a recycled draw generation be
/// re-filled without reallocating it.
fn write_into(
    device: &Device,
    allocator: &mut MemoryAllocator,
    batch: &mut UploadBatch,
    buffer: &mut Buffer,
    data: &[u8],
) -> Result<()> {
    if buffer.allocation.is_mapped() {
        let mapped = buffer
            .allocation
            .mapped_slice_mut()
            .expect("host-visible allocation maps");
        mapped[..data.len()].write_copy_of_slice(data);
        return Ok(());
    }
    let staging = batch.stage(allocator, data)?;
    let copy = [vk::BufferCopy::default().size(data.len() as vk::DeviceSize)];
    unsafe { device.cmd_copy_buffer(batch.cmd(), staging, buffer.handle, &copy) };
    Ok(())
}

fn vertex_binding() -> vk::VertexInputBindingDescription {
    vk::VertexInputBindingDescription::default()
        .binding(0)
        .stride(size_of::<GpuVertex>() as u32)
        .input_rate(vk::VertexInputRate::VERTEX)
}

fn vertex_attributes() -> [vk::VertexInputAttributeDescription; 3] {
    [
        vk::VertexInputAttributeDescription::default()
            .location(0)
            .binding(0)
            .format(vk::Format::R32G32B32_SFLOAT)
            .offset(std::mem::offset_of!(GpuVertex, position) as u32),
        // Octahedral normal: snorm16 pair the GPU expands to [-1, 1] floats.
        vk::VertexInputAttributeDescription::default()
            .location(1)
            .binding(0)
            .format(vk::Format::R16G16_SNORM)
            .offset(std::mem::offset_of!(GpuVertex, normal) as u32),
        // uv: f16 pair the GPU expands to f32.
        vk::VertexInputAttributeDescription::default()
            .location(2)
            .binding(0)
            .format(vk::Format::R16G16_SFLOAT)
            .offset(std::mem::offset_of!(GpuVertex, uv) as u32),
    ]
}

/// Creates the scene pipeline layout (set 0 textures + set 1 instances, one
/// view-projection push constant) and the graphics pipeline whose shader is
/// instantiated for `texture_capacity`. Shared by [`Scene::new`] and the
/// capacity-growth rebuild; on pipeline failure the fresh layout is destroyed
/// so the caller never receives a half-built pair.
fn build_scene_pipeline(
    device: &Device,
    texture_set_layout: vk::DescriptorSetLayout,
    instance_set_layout: vk::DescriptorSetLayout,
    color_format: vk::Format,
    cache: vk::PipelineCache,
) -> Result<(vk::PipelineLayout, vk::Pipeline)> {
    let set_layouts = [texture_set_layout, instance_set_layout];
    let push_constant_ranges = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::VERTEX)
        .offset(0)
        .size(size_of::<Mat4>() as u32)];
    let layout_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(&set_layouts)
        .push_constant_ranges(&push_constant_ranges);
    let layout = unsafe {
        device
            .create_pipeline_layout(&layout_info, None)
            .context("failed to create the scene pipeline layout")?
    };
    match build_pipeline(device, layout, color_format, cache) {
        Ok(pipeline) => Ok((layout, pipeline)),
        Err(error) => {
            unsafe { device.destroy_pipeline_layout(layout, None) };
            Err(error)
        }
    }
}

fn build_pipeline(
    device: &Device,
    layout: vk::PipelineLayout,
    color_format: vk::Format,
    cache: vk::PipelineCache,
) -> Result<vk::Pipeline> {
    // Opaque geometry: no blending, depth-tested and -written.
    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(true)
        .depth_compare_op(vk::CompareOp::LESS);
    build_graphics_pipeline(
        device,
        SCENE_SPV.words(),
        &PipelineDescription {
            layout,
            bindings: &[vertex_binding()],
            attributes: &vertex_attributes(),
            vertex_entry: c"vs_main",
            fragment_entry: c"fs_opaque",
            blend: vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(vk::ColorComponentFlags::RGBA)
                .blend_enable(false),
            depth: Some((depth_stencil, DEPTH_FORMAT)),
            color_format,
            cache,
            label: "scene",
        },
    )
}

/// Builds the translucent-water pipeline, sharing the opaque `layout`. It differs
/// only in the fragment stage (`fs_water`, see [`SCENE_SPV`]) and two fixed-function
/// bits: standard `src_alpha`/`1 - src_alpha` blending, and a depth test that reads
/// (opaque geometry occludes water behind it) but does **not** write — so
/// overlapping water blends instead of z-fighting.
fn build_water_pipeline(
    device: &Device,
    layout: vk::PipelineLayout,
    color_format: vk::Format,
    cache: vk::PipelineCache,
) -> Result<vk::Pipeline> {
    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(false)
        .depth_compare_op(vk::CompareOp::LESS);
    build_graphics_pipeline(
        device,
        SCENE_SPV.words(),
        &PipelineDescription {
            layout,
            bindings: &[vertex_binding()],
            attributes: &vertex_attributes(),
            vertex_entry: c"vs_main",
            fragment_entry: c"fs_water",
            blend: vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(vk::ColorComponentFlags::RGBA)
                .blend_enable(true)
                .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
                .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                .color_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ONE)
                .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                .alpha_blend_op(vk::BlendOp::ADD),
            depth: Some((depth_stencil, DEPTH_FORMAT)),
            color_format,
            cache,
            label: "water",
        },
    )
}
