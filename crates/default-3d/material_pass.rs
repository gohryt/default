//! Original-shader material pass: draws geometry with externally-supplied SPIR-V
//! (the game's D3D shaders, MojoShader-translated) instead of the renderer's own.
//! Game-agnostic: it knows the MojoShader descriptor model (set 0 vertex
//! samplers, set 1 vertex UBO, set 2 pixel samplers, set 3 pixel UBO) and the
//! `position/normal/uv` layout, but takes the per-draw uniform blocks as opaque
//! bytes. Resources are rebuilt wholesale by `set_materials`; per-draw uniforms
//! are double-buffered across [`FRAMES_IN_FLIGHT`] and refreshed each frame by
//! [`update`](MaterialPass::update) (they carry the camera-dependent MVP).

use anyhow::{Context, Result, bail};
use ash::vk::{self, TaggedStructure};
use default_vulkan::{
    Buffer, DEPTH_FORMAT, Device, FRAMES_IN_FLIGHT, MemoryAllocator, MemoryUsage, SharedQueue,
    Texture,
};

use crate::SceneTexture;

const VS_SAMPLER_SET: u32 = 0;
const VS_UNIFORM_SET: u32 = 1;
const PS_SAMPLER_SET: u32 = 2;
const PS_UNIFORM_SET: u32 = 3;
const UNIFORM_BINDING: u32 = 0;

/// A full-float vertex for original-shader materials. Carries every field any
/// supported family reads; each family's pipeline binds only the attributes its
/// shader consumes (see [`VertexAttr`]), so unused fields cost a little memory
/// but no bandwidth.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MaterialVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    /// Second UV set (lightmap coordinates for the lightmapped family).
    pub uv1: [f32; 2],
    /// Vertex colour (RGBA); used by the river/water family.
    pub color: [f32; 4],
    /// Tangent (xyz) + handedness (w); the river family's bump-mapping basis.
    pub tangent: [f32; 4],
    /// Binormal (xyz); river bump-mapping basis (synthesised when absent).
    pub binormal: [f32; 4],
}

/// Geometry for one material draw: interleaved vertices and `u32` indices.
pub struct MaterialMesh {
    pub vertices: Vec<MaterialVertex>,
    pub indices: Vec<u32>,
}

/// One vertex attribute the shader consumes, mapped to a field of
/// [`MaterialVertex`]. The caller lists these in the order the shader's
/// reflected inputs appear, because the MojoShader SPIR-V assigns input
/// locations sequentially to the *used* inputs (so an opaque shader that reads
/// only position + uv binds them at locations 0 and 1, with no normal slot).
#[derive(Clone, Copy, Debug)]
pub enum VertexAttr {
    Position,
    Normal,
    Uv,
    Uv1,
    Color,
    Tangent,
    Binormal,
}

impl VertexAttr {
    fn format(self) -> vk::Format {
        match self {
            VertexAttr::Position | VertexAttr::Normal => vk::Format::R32G32B32_SFLOAT,
            VertexAttr::Uv | VertexAttr::Uv1 => vk::Format::R32G32_SFLOAT,
            VertexAttr::Color | VertexAttr::Tangent | VertexAttr::Binormal => {
                vk::Format::R32G32B32A32_SFLOAT
            }
        }
    }

    /// Byte offset of the field within [`MaterialVertex`].
    fn offset(self) -> u32 {
        match self {
            VertexAttr::Position => 0,
            VertexAttr::Normal => 12,
            VertexAttr::Uv => 24,
            VertexAttr::Uv1 => 32,
            VertexAttr::Color => 40,
            VertexAttr::Tangent => 56,
            VertexAttr::Binormal => 72,
        }
    }
}

/// What a pixel sampler reads from the per-frame scene capture, if anything. A
/// water material samples the opaque scene rendered behind it (refraction / soft
/// edges); these bindings are pointed at the captured color/depth images each
/// frame by `MaterialPass::bind_captured`.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum CaptureKind {
    /// A normal texture/cube binding — not from the scene capture.
    #[default]
    None,
    /// The captured scene colour (the opaque scene behind the water).
    Color,
    /// The captured scene depth.
    Depth,
}

/// Colour-blend preset for a material, decoded from the effect's render states.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum BlendMode {
    /// Opaque: blending off.
    #[default]
    Opaque,
    /// `src_alpha · src + (1 - src_alpha) · dst`.
    Alpha,
    /// `src + (1 - src_alpha) · dst` (premultiplied).
    AlphaPremultiplied,
    /// `src + dst`.
    Additive,
}

/// The fixed-function render state for a material, decoded by the caller from
/// the artifact's pass states (MojoShader render-state codes). Plain flags so no
/// `vk` types leak into the game layer.
#[derive(Clone, Copy, Debug)]
pub struct MaterialRenderState {
    /// Cull back faces (`false` = double-sided).
    pub cull_back: bool,
    /// Winding of a front face: clockwise when `true`, else counter-clockwise.
    pub front_face_clockwise: bool,
    pub depth_test: bool,
    pub depth_write: bool,
    pub blend: BlendMode,
}

impl Default for MaterialRenderState {
    /// Opaque double-sided geometry, depth-tested and -written.
    fn default() -> Self {
        Self {
            cull_back: false,
            front_face_clockwise: true,
            depth_test: true,
            depth_write: true,
            blend: BlendMode::Opaque,
        }
    }
}

/// How to build the material pipeline, derived by the caller from a shader
/// artifact's metadata: the two SPIR-V modules and their entry-point names
/// (MojoShader names them `ShaderFunctionNN`, not `main`), the pixel sampler
/// count, the per-stage uniform-block sizes in bytes (0 = no block), and the
/// decoded render state.
pub struct MaterialDescription<'a> {
    pub vertex_spv: &'a [u32],
    pub pixel_spv: &'a [u32],
    pub vertex_entry: &'a str,
    pub pixel_entry: &'a str,
    pub sampler_count: u32,
    pub vertex_uniform_size: u64,
    pub pixel_uniform_size: u64,
    pub render_state: MaterialRenderState,
    /// Vertex attributes the shader consumes, in reflected-input order (they bind
    /// to sequential locations 0, 1, … — see [`VertexAttr`]).
    pub vertex_attrs: &'a [VertexAttr],
    /// Per-sampler flag (length `sampler_count`): `true` where the shader declares
    /// the sampler as a cube map. Such a binding needs a cube image view; the pass
    /// binds a fallback cube for any cube sampler a draw leaves unset.
    pub cube_samplers: &'a [bool],
    /// Per-sampler scene-capture source (length `sampler_count`): which bindings
    /// read the captured scene colour/depth, pointed at the capture images each
    /// frame by `MaterialPass::bind_captured`.
    pub captured_samplers: &'a [CaptureKind],
}

/// One placement: which mesh, the textures bound to the pixel samplers (one per
/// sampler, in binding order; `None` = white default), and the initial per-stage
/// uniform-block bytes. The bytes are replaced every frame via
/// `MaterialPass::update`.
pub struct MaterialDraw {
    pub mesh: usize,
    pub textures: Vec<Option<usize>>,
    pub vertex_uniform: Vec<u8>,
    pub pixel_uniform: Vec<u8>,
}

/// One material to load: its pipeline description plus the geometry, textures and
/// draws that use it. `MaterialPass::set_materials` builds a pipeline per
/// setup and draws each setup's draws with it.
pub struct MaterialSetup<'a> {
    pub desc: MaterialDescription<'a>,
    pub meshes: &'a [MaterialMesh],
    pub textures: &'a [SceneTexture],
    pub draws: &'a [MaterialDraw],
    /// Whether this material draws in the water segment (after the scene capture)
    /// rather than the opaque segment. Water materials may sample the capture.
    pub water: bool,
}

/// The compiled material pipeline and its descriptor-set layouts. Built once per
/// material (the `static` artifact), reused across scene rebuilds.
struct MaterialPipeline {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    set_layouts: [vk::DescriptorSetLayout; 4],
    sampler_count: u32,
    /// Per-sampler cube flag (see [`MaterialDescription::cube_samplers`]).
    cube_samplers: Vec<bool>,
    /// Per-sampler scene-capture source (see [`MaterialDescription::captured_samplers`]).
    captured_samplers: Vec<CaptureKind>,
    vertex_uniform_size: u64,
    pixel_uniform_size: u64,
}

/// One mesh's host-visible vertex/index buffers and its index count.
struct MeshBuffers {
    vertex: Buffer,
    index: Buffer,
    index_count: u32,
}

struct DrawResources {
    mesh: usize,
    vertex_ubo: Vec<Buffer>,
    pixel_ubo: Vec<Buffer>,
    /// Per-frame sets for set 1 (vertex uniform) and set 3 (pixel uniform).
    vertex_uniform_sets: Vec<vk::DescriptorSet>,
    pixel_uniform_sets: Vec<vk::DescriptorSet>,
    /// Per-frame sets for set 2 (the pixel samplers / texture).
    sampler_sets: Vec<vk::DescriptorSet>,
}

/// The uploaded scene for one material: geometry, textures, the per-draw
/// resources and the shared empty set 0.
struct Scene {
    meshes: Vec<MeshBuffers>,
    textures: Vec<Texture>,
    draws: Vec<DrawResources>,
    pool: vk::DescriptorPool,
    empty_set: vk::DescriptorSet,
}

/// One loaded material: its pipeline and the scene drawn with it.
struct MaterialInstance {
    pipeline: MaterialPipeline,
    scene: Scene,
    /// Draws in the water segment (after the scene capture) when `true`.
    water: bool,
}

/// Draws original-shader materials into the viewport, after the bindless
/// [`default_vulkan::Pass3d`]. Holds one pipeline + scene per material family.
pub struct MaterialPass {
    color_format: vk::Format,
    cache: vk::PipelineCache,
    sampler: vk::Sampler,
    /// NEAREST/clamp sampler for the captured scene depth (a `D32_SFLOAT` image
    /// should not be filtered linearly).
    depth_sampler: vk::Sampler,
    instances: Vec<MaterialInstance>,
}

impl MaterialPass {
    pub(crate) fn new(
        device: &Device,
        color_format: vk::Format,
        max_anisotropy: f32,
        cache: vk::PipelineCache,
    ) -> Result<Self> {
        Ok(Self {
            color_format,
            cache,
            sampler: create_material_sampler(device, max_anisotropy)?,
            depth_sampler: create_depth_sampler(device)?,
            instances: Vec::new(),
        })
    }

    /// Builds a pipeline + scene for each material in `setups`, replacing all
    /// previously loaded materials. The caller waits the device idle first (a
    /// load-time path).
    pub(crate) fn set_materials(
        &mut self,
        device: &Device,
        allocator: &mut MemoryAllocator,
        queue: &SharedQueue,
        queue_family_index: u32,
        setups: &[MaterialSetup<'_>],
    ) -> Result<()> {
        self.clear(device, allocator);
        for setup in setups {
            let instance =
                self.build_instance(device, allocator, queue, queue_family_index, setup)?;
            self.instances.push(instance);
        }
        tracing::info!(materials = self.instances.len(), "uploaded material scene");
        Ok(())
    }

    /// Builds one material's pipeline, geometry, textures and per-draw resources.
    fn build_instance(
        &self,
        device: &Device,
        allocator: &mut MemoryAllocator,
        queue: &SharedQueue,
        queue_family_index: u32,
        setup: &MaterialSetup<'_>,
    ) -> Result<MaterialInstance> {
        let pipeline = self.build_pipeline(device, &setup.desc)?;

        // --- geometry (host-visible; written through the mapping) ---
        let mut mesh_buffers = Vec::with_capacity(setup.meshes.len());
        for mesh in setup.meshes {
            let vertex = upload_buffer(
                allocator,
                default_draw::slice_bytes(&mesh.vertices),
                vk::BufferUsageFlags::VERTEX_BUFFER,
            )?;
            let index = upload_buffer(
                allocator,
                default_draw::slice_bytes(&mesh.indices),
                vk::BufferUsageFlags::INDEX_BUFFER,
            )?;
            mesh_buffers.push(MeshBuffers {
                vertex,
                index,
                index_count: mesh.indices.len() as u32,
            });
        }

        // --- textures (slot 0 is a 1×1 white default; user textures follow) ---
        let mut gpu_textures = Vec::with_capacity(setup.textures.len() + 1);
        gpu_textures.push(Texture::upload(
            device,
            allocator,
            queue,
            queue_family_index,
            &[255, 255, 255, 255],
            1,
            1,
            vk::Format::R8G8B8A8_SRGB,
        )?);
        for texture in setup.textures {
            // The original shaders target the engine's gamma-space (non-colour-
            // managed) renderer — textures were sampled raw and the lighting math
            // done in gamma space. Upload them UNORM so they sample raw; an sRGB→
            // linear decode here would crush the dim lightmaps' lit surfaces to
            // black. (Normal/bump/depth maps are linear data and want UNORM too.)
            gpu_textures.push(Texture::upload(
                device,
                allocator,
                queue,
                queue_family_index,
                &texture.rgba,
                texture.width,
                texture.height,
                vk::Format::R8G8B8A8_UNORM,
            )?);
        }

        // A 1×1 white fallback cube for cube-typed samplers a draw leaves unset
        // (e.g. the water effect's environment slot). A cube binding needs a cube
        // image view, so the 2D white default can't stand in. Built only when the
        // material actually declares a cube sampler.
        let cube_default = if pipeline.cube_samplers.iter().any(|&c| c) {
            Some(Texture::upload_cube(
                device,
                allocator,
                queue,
                queue_family_index,
                [255, 255, 255, 255],
            )?)
        } else {
            None
        };

        let pool = create_pool(device, &pipeline, setup.draws.len() as u32)?;
        let empty_set = allocate_set(device, pool, pipeline.set_layouts[VS_SAMPLER_SET as usize])?;

        let texture_slot = |t: Option<usize>| -> Result<usize> {
            match t {
                None => Ok(0),
                Some(i) if i < setup.textures.len() => Ok(i + 1),
                Some(i) => bail!(
                    "material draw references texture {i} of {}",
                    setup.textures.len()
                ),
            }
        };
        let mut draw_resources = Vec::with_capacity(setup.draws.len());
        for draw in setup.draws {
            if draw.mesh >= mesh_buffers.len() {
                bail!(
                    "material draw references mesh {} of {}",
                    draw.mesh,
                    mesh_buffers.len()
                );
            }
            // Resolve each sampler's texture (the white default fills any the
            // shader declares but the draw leaves unset). Cube-typed samplers bind
            // the fallback cube — a cube binding can't take a 2D view.
            let mut views = Vec::with_capacity(pipeline.sampler_count as usize);
            for i in 0..pipeline.sampler_count as usize {
                if pipeline.cube_samplers.get(i).copied().unwrap_or(false) {
                    let cube = cube_default
                        .as_ref()
                        .context("cube sampler without a fallback cube")?;
                    views.push(cube.view);
                } else {
                    let slot = texture_slot(draw.textures.get(i).copied().flatten())?;
                    views.push(gpu_textures[slot].view);
                }
            }
            let resources = self.build_draw(device, allocator, &pipeline, pool, &views)?;
            draw_resources.push(DrawResources {
                mesh: draw.mesh,
                ..resources
            });
        }
        // Keep the fallback cube alive alongside the 2D textures so it's freed
        // with the scene (its view was already bound into the draws above).
        if let Some(cube) = cube_default {
            gpu_textures.push(cube);
        }

        Ok(MaterialInstance {
            pipeline,
            scene: Scene {
                meshes: mesh_buffers,
                textures: gpu_textures,
                draws: draw_resources,
                pool,
                empty_set,
            },
            water: setup.water,
        })
    }

    /// Rewrites the current frame's per-draw uniform blocks for every material.
    /// `per_material[m]` holds material `m`'s `(vertex, pixel)` byte pairs in
    /// draw order; call once per frame before [`record`](Self::record) (the
    /// camera-dependent MVP lives in these bytes).
    pub(crate) fn update(&mut self, frame_index: usize, per_material: &[Vec<(Vec<u8>, Vec<u8>)>]) {
        for (instance, uniforms) in self.instances.iter_mut().zip(per_material) {
            for (resources, (vertex, pixel)) in instance.scene.draws.iter_mut().zip(uniforms) {
                write_mapped(&mut resources.vertex_ubo[frame_index], vertex);
                write_mapped(&mut resources.pixel_ubo[frame_index], pixel);
            }
        }
    }

    /// Records the material draws into the current render pass (the viewport's
    /// color + depth), after the bindless scene pass.
    /// Records the opaque-segment materials (before the scene capture).
    pub(crate) fn record_opaque(
        &self,
        device: &Device,
        cmd: vk::CommandBuffer,
        frame_index: usize,
        region: vk::Rect2D,
    ) {
        self.record_filtered(device, cmd, frame_index, region, false);
    }

    /// Records the water-segment materials (after the scene capture); these may
    /// sample the captured scene colour/depth, bound by [`bind_captured`].
    pub(crate) fn record_water(
        &self,
        device: &Device,
        cmd: vk::CommandBuffer,
        frame_index: usize,
        region: vk::Rect2D,
    ) {
        self.record_filtered(device, cmd, frame_index, region, true);
    }

    /// Whether any loaded material draws in the water segment — lets the renderer
    /// skip the capture + second pass when the scene has no water.
    pub(crate) fn has_water(&self) -> bool {
        self.instances
            .iter()
            .any(|i| i.water && !i.scene.draws.is_empty())
    }

    fn record_filtered(
        &self,
        device: &Device,
        cmd: vk::CommandBuffer,
        frame_index: usize,
        region: vk::Rect2D,
        water: bool,
    ) {
        if self.instances.is_empty() {
            return;
        }
        // Draw into `region` of the attachment — its offset matters when the scene
        // renders into a panel rectangle rather than the whole image.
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
            device.cmd_set_viewport(cmd, 0, &viewport);
            device.cmd_set_scissor(cmd, 0, &scissor);
            for instance in &self.instances {
                if instance.water != water {
                    continue;
                }
                let (pipeline, scene) = (&instance.pipeline, &instance.scene);
                if scene.draws.is_empty() {
                    continue;
                }
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline.pipeline);
                for resources in &scene.draws {
                    let mesh = &scene.meshes[resources.mesh];
                    device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        pipeline.layout,
                        0,
                        &[
                            scene.empty_set,
                            resources.vertex_uniform_sets[frame_index],
                            resources.sampler_sets[frame_index],
                            resources.pixel_uniform_sets[frame_index],
                        ],
                        &[],
                    );
                    device.cmd_bind_vertex_buffers(cmd, 0, &[mesh.vertex.handle], &[0]);
                    device.cmd_bind_index_buffer(cmd, mesh.index.handle, 0, vk::IndexType::UINT32);
                    device.cmd_draw_indexed(cmd, mesh.index_count, 1, 0, 0, 0);
                }
            }
        }
    }

    /// Points every water draw's capture samplers at the current scene-capture
    /// views: `Color` bindings at `color_view` (linear), `Depth` bindings at
    /// `depth_view` (nearest). Call each frame after the capture, before
    /// [`record_water`](Self::record_water). The sampler sets are static per draw,
    /// so rewriting them outside a render pass is safe.
    pub(crate) fn bind_captured(
        &self,
        device: &Device,
        frame_index: usize,
        color_view: vk::ImageView,
        depth_view: vk::ImageView,
    ) {
        for instance in &self.instances {
            if !instance.water {
                continue;
            }
            let captured = &instance.pipeline.captured_samplers;
            if captured.iter().all(|&k| k == CaptureKind::None) {
                continue;
            }
            for resources in &instance.scene.draws {
                let sampler_set = resources.sampler_sets[frame_index];
                for (binding, kind) in captured.iter().enumerate() {
                    match kind {
                        CaptureKind::None => {}
                        CaptureKind::Color => write_sampler(
                            device,
                            sampler_set,
                            binding as u32,
                            color_view,
                            self.sampler,
                        ),
                        CaptureKind::Depth => write_sampler(
                            device,
                            sampler_set,
                            binding as u32,
                            depth_view,
                            self.depth_sampler,
                        ),
                    }
                }
            }
        }
    }

    /// Builds the pipeline + four set layouts for `desc`.
    fn build_pipeline(
        &self,
        device: &Device,
        desc: &MaterialDescription<'_>,
    ) -> Result<MaterialPipeline> {
        let set_layouts = [
            // set 0: vertex samplers — none for the opaque families (empty).
            create_set_layout(device, &[])?,
            // set 1: vertex uniform block (binding 0), if any.
            uniform_set_layout(
                device,
                desc.vertex_uniform_size,
                vk::ShaderStageFlags::VERTEX,
            )?,
            // set 2: pixel samplers (binding 0..sampler_count).
            sampler_set_layout(device, desc.sampler_count)?,
            // set 3: pixel uniform block (binding 0), if any.
            uniform_set_layout(
                device,
                desc.pixel_uniform_size,
                vk::ShaderStageFlags::FRAGMENT,
            )?,
        ];
        let layout_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
        let layout = unsafe {
            device
                .create_pipeline_layout(&layout_info, None)
                .context("failed to create the material pipeline layout")?
        };
        let vertex_entry = std::ffi::CString::new(desc.vertex_entry)?;
        let pixel_entry = std::ffi::CString::new(desc.pixel_entry)?;
        let pipeline = match build_material_pipeline(
            device,
            layout,
            &vertex_entry,
            &pixel_entry,
            desc,
            self.color_format,
            self.cache,
        ) {
            Ok(pipeline) => pipeline,
            Err(error) => {
                unsafe {
                    device.destroy_pipeline_layout(layout, None);
                    for set_layout in set_layouts {
                        device.destroy_descriptor_set_layout(set_layout, None);
                    }
                }
                return Err(error);
            }
        };
        Ok(MaterialPipeline {
            pipeline,
            layout,
            set_layouts,
            sampler_count: desc.sampler_count,
            cube_samplers: desc.cube_samplers.to_vec(),
            captured_samplers: desc.captured_samplers.to_vec(),
            vertex_uniform_size: desc.vertex_uniform_size,
            pixel_uniform_size: desc.pixel_uniform_size,
        })
    }

    /// Allocates one draw's per-frame uniform buffers and descriptor sets,
    /// binding each pixel sampler to the matching texture `view`. The returned
    /// `mesh` is a placeholder (0) — the caller sets the real mesh index.
    fn build_draw(
        &self,
        device: &Device,
        allocator: &mut MemoryAllocator,
        pipeline: &MaterialPipeline,
        pool: vk::DescriptorPool,
        views: &[vk::ImageView],
    ) -> Result<DrawResources> {
        let mut vertex_ubo = Vec::new();
        let mut pixel_ubo = Vec::new();
        let mut vertex_uniform_sets = Vec::new();
        let mut pixel_uniform_sets = Vec::new();
        for _ in 0..FRAMES_IN_FLIGHT {
            let vs = uniform_buffer(allocator, pipeline.vertex_uniform_size)?;
            let ps = uniform_buffer(allocator, pipeline.pixel_uniform_size)?;
            let vs_set = allocate_set(device, pool, pipeline.set_layouts[VS_UNIFORM_SET as usize])?;
            let ps_set = allocate_set(device, pool, pipeline.set_layouts[PS_UNIFORM_SET as usize])?;
            if pipeline.vertex_uniform_size > 0 {
                write_uniform(device, vs_set, &vs);
            }
            if pipeline.pixel_uniform_size > 0 {
                write_uniform(device, ps_set, &ps);
            }
            vertex_ubo.push(vs);
            pixel_ubo.push(ps);
            vertex_uniform_sets.push(vs_set);
            pixel_uniform_sets.push(ps_set);
        }
        let mut sampler_sets = Vec::new();
        for _ in 0..FRAMES_IN_FLIGHT {
            let sampler_set =
                allocate_set(device, pool, pipeline.set_layouts[PS_SAMPLER_SET as usize])?;
            for (binding, &view) in views.iter().enumerate() {
                write_sampler(device, sampler_set, binding as u32, view, self.sampler);
            }
            sampler_sets.push(sampler_set);
        }
        Ok(DrawResources {
            mesh: 0,
            vertex_ubo,
            pixel_ubo,
            vertex_uniform_sets,
            pixel_uniform_sets,
            sampler_sets,
        })
    }

    /// Frees the uploaded scene (geometry, textures, pool) but keeps the
    /// Frees every loaded material (geometry, textures, pools, pipelines) but
    /// keeps the shared sampler. Called by `set_materials` before a rebuild and
    /// by `destroy`.
    fn clear(&mut self, device: &Device, allocator: &mut MemoryAllocator) {
        for instance in std::mem::take(&mut self.instances) {
            let scene = instance.scene;
            for mesh in scene.meshes {
                allocator.destroy_buffer(mesh.vertex);
                allocator.destroy_buffer(mesh.index);
            }
            for texture in scene.textures {
                unsafe { texture.destroy(device, allocator) };
            }
            for draw in scene.draws {
                for buffer in draw.vertex_ubo.into_iter().chain(draw.pixel_ubo) {
                    allocator.destroy_buffer(buffer);
                }
            }
            let pipeline = instance.pipeline;
            unsafe {
                device.destroy_descriptor_pool(scene.pool, None);
                device.destroy_pipeline(pipeline.pipeline, None);
                device.destroy_pipeline_layout(pipeline.layout, None);
                for set_layout in pipeline.set_layouts {
                    device.destroy_descriptor_set_layout(set_layout, None);
                }
            }
        }
    }

    pub(crate) fn destroy(&mut self, device: &Device, allocator: &mut MemoryAllocator) {
        self.clear(device, allocator);
        unsafe {
            device.destroy_sampler(self.sampler, None);
            device.destroy_sampler(self.depth_sampler, None);
        }
    }
}

/// Creates the graphics pipeline from the two SPIR-V modules. Mirrors the shared
/// template (triangle list, dynamic viewport/scissor, no multisampling) but uses
/// the artifact's entry-point names, the `position/normal/uv` vertex layout, and
/// an opaque depth state. Modules are transient — destroyed before returning.
fn build_material_pipeline(
    device: &Device,
    layout: vk::PipelineLayout,
    vertex_entry: &std::ffi::CStr,
    pixel_entry: &std::ffi::CStr,
    desc: &MaterialDescription<'_>,
    color_format: vk::Format,
    cache: vk::PipelineCache,
) -> Result<vk::Pipeline> {
    let vertex_module = create_spv_module(device, desc.vertex_spv)?;
    let pixel_module = match create_spv_module(device, desc.pixel_spv) {
        Ok(module) => module,
        Err(error) => {
            unsafe { device.destroy_shader_module(vertex_module, None) };
            return Err(error);
        }
    };
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vertex_module)
            .name(vertex_entry),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(pixel_module)
            .name(pixel_entry),
    ];

    let bindings = [vk::VertexInputBindingDescription::default()
        .binding(0)
        .stride(size_of::<MaterialVertex>() as u32)
        .input_rate(vk::VertexInputRate::VERTEX)];
    // One attribute per shader-consumed input, at sequential locations matching
    // the MojoShader SPIR-V's compacted input assignment, each reading its field
    // out of the interleaved `MaterialVertex`.
    let attributes: Vec<_> = desc
        .vertex_attrs
        .iter()
        .enumerate()
        .map(|(location, attr)| {
            vk::VertexInputAttributeDescription::default()
                .location(location as u32)
                .binding(0)
                .format(attr.format())
                .offset(attr.offset())
        })
        .collect();
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&bindings)
        .vertex_attribute_descriptions(&attributes);

    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let rasterization = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(if desc.render_state.cull_back {
            vk::CullModeFlags::BACK
        } else {
            vk::CullModeFlags::NONE
        })
        .front_face(if desc.render_state.front_face_clockwise {
            vk::FrontFace::CLOCKWISE
        } else {
            vk::FrontFace::COUNTER_CLOCKWISE
        })
        .line_width(1.0);
    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(desc.render_state.depth_test)
        .depth_write_enable(desc.render_state.depth_write)
        .depth_compare_op(vk::CompareOp::LESS_OR_EQUAL);
    let blend_attachments = [material_blend_attachment(desc.render_state.blend)];
    let color_blend =
        vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachments);
    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

    let color_formats = [color_format];
    let mut rendering_info = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(&color_formats)
        .depth_attachment_format(DEPTH_FORMAT);

    let pipeline_info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterization)
        .multisample_state(&multisample)
        .depth_stencil_state(&depth_stencil)
        .color_blend_state(&color_blend)
        .dynamic_state(&dynamic_state)
        .layout(layout)
        .push(&mut rendering_info);

    let pipelines = unsafe {
        let result = device
            .create_graphics_pipelines(cache, &[pipeline_info], None)
            .map_err(|(_, err)| err)
            .context("failed to create the material pipeline");
        device.destroy_shader_module(vertex_module, None);
        device.destroy_shader_module(pixel_module, None);
        result?
    };
    Ok(pipelines[0])
}

/// The colour-blend attachment state for a [`BlendMode`].
fn material_blend_attachment(blend: BlendMode) -> vk::PipelineColorBlendAttachmentState {
    let base = vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA);
    let (src, dst) = match blend {
        BlendMode::Opaque => return base.blend_enable(false),
        BlendMode::Alpha => (
            vk::BlendFactor::SRC_ALPHA,
            vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
        ),
        BlendMode::AlphaPremultiplied => {
            (vk::BlendFactor::ONE, vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
        }
        BlendMode::Additive => (vk::BlendFactor::ONE, vk::BlendFactor::ONE),
    };
    base.blend_enable(true)
        .src_color_blend_factor(src)
        .dst_color_blend_factor(dst)
        .color_blend_op(vk::BlendOp::ADD)
        .src_alpha_blend_factor(vk::BlendFactor::ONE)
        .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
        .alpha_blend_op(vk::BlendOp::ADD)
}

fn create_spv_module(device: &Device, words: &[u32]) -> Result<vk::ShaderModule> {
    let info = vk::ShaderModuleCreateInfo::default().code(words);
    unsafe {
        device
            .create_shader_module(&info, None)
            .context("failed to create a SPIR-V shader module")
    }
}

/// A descriptor set layout with the given bindings (empty = a valid zero-binding
/// layout, used for set 0 and for absent uniform blocks).
fn create_set_layout(
    device: &Device,
    bindings: &[vk::DescriptorSetLayoutBinding],
) -> Result<vk::DescriptorSetLayout> {
    let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(bindings);
    unsafe {
        device
            .create_descriptor_set_layout(&info, None)
            .context("failed to create a material descriptor set layout")
    }
}

/// Layout for a uniform-block set: one UBO at binding 0 in `stage`, or empty
/// when the stage declares no uniform block.
fn uniform_set_layout(
    device: &Device,
    size: u64,
    stage: vk::ShaderStageFlags,
) -> Result<vk::DescriptorSetLayout> {
    if size == 0 {
        return create_set_layout(device, &[]);
    }
    let bindings = [vk::DescriptorSetLayoutBinding::default()
        .binding(UNIFORM_BINDING)
        .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
        .descriptor_count(1)
        .stage_flags(stage)];
    create_set_layout(device, &bindings)
}

/// Layout for the pixel sampler set: `count` combined image samplers at bindings
/// `0..count`, read in the fragment stage.
fn sampler_set_layout(device: &Device, count: u32) -> Result<vk::DescriptorSetLayout> {
    let bindings: Vec<_> = (0..count)
        .map(|i| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(i)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)
        })
        .collect();
    create_set_layout(device, &bindings)
}

/// A pool sized for `draws` draws: per-frame uniform sets (set 1 + set 3) and one
/// sampler set (set 2) each, plus the shared empty set 0.
fn create_pool(
    device: &Device,
    pipeline: &MaterialPipeline,
    draws: u32,
) -> Result<vk::DescriptorPool> {
    let frames = FRAMES_IN_FLIGHT as u32;
    let max_sets = draws * (frames * 3) + 1;
    let pool_sizes = [
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::UNIFORM_BUFFER)
            .descriptor_count((draws * frames * 2).max(1)),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count((draws * pipeline.sampler_count * frames).max(1)),
    ];
    let info = vk::DescriptorPoolCreateInfo::default()
        .max_sets(max_sets.max(1))
        .pool_sizes(&pool_sizes);
    unsafe {
        device
            .create_descriptor_pool(&info, None)
            .context("failed to create the material descriptor pool")
    }
}

fn allocate_set(
    device: &Device,
    pool: vk::DescriptorPool,
    layout: vk::DescriptorSetLayout,
) -> Result<vk::DescriptorSet> {
    let layouts = [layout];
    let info = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(pool)
        .set_layouts(&layouts);
    Ok(unsafe {
        device
            .allocate_descriptor_sets(&info)
            .context("failed to allocate a material descriptor set")?[0]
    })
}

/// A host-visible uniform buffer of `size` bytes (min 4 so a zero-size block
/// still has a valid buffer to bind). [`MemoryUsage::DynamicUpload`]: mapped for
/// CPU writes, but device-local on a UMA/ReBAR device so shader reads come from
/// the GPU's preferred memory.
fn uniform_buffer(allocator: &mut MemoryAllocator, size: u64) -> Result<Buffer> {
    allocator.create_buffer(
        size.max(4),
        vk::BufferUsageFlags::UNIFORM_BUFFER,
        MemoryUsage::DynamicUpload,
    )
}

/// A host-visible buffer of `usage`, initialised from `bytes` through the map.
/// [`MemoryUsage::DynamicUpload`] for the same reason as [`uniform_buffer`].
fn upload_buffer(
    allocator: &mut MemoryAllocator,
    bytes: &[u8],
    usage: vk::BufferUsageFlags,
) -> Result<Buffer> {
    let mut buffer =
        allocator.create_buffer(bytes.len().max(4) as u64, usage, MemoryUsage::DynamicUpload)?;
    write_mapped(&mut buffer, bytes);
    Ok(buffer)
}

/// Copies `bytes` into a mapped `Upload` buffer's start.
fn write_mapped(buffer: &mut Buffer, bytes: &[u8]) {
    if bytes.is_empty() {
        return;
    }
    if let Some(mapped) = buffer.allocation.mapped_slice_mut() {
        let n = bytes.len().min(mapped.len());
        // SAFETY: `bytes` is initialised; writing it into the mapped range only
        // initialises bytes, never reads the uninit destination.
        let src = unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast(), n) };
        mapped[..n].copy_from_slice(src);
    }
}

fn write_uniform(device: &Device, set: vk::DescriptorSet, buffer: &Buffer) {
    let info = [vk::DescriptorBufferInfo::default()
        .buffer(buffer.handle)
        .offset(0)
        .range(vk::WHOLE_SIZE)];
    let writes = [vk::WriteDescriptorSet::default()
        .dst_set(set)
        .dst_binding(UNIFORM_BINDING)
        .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
        .buffer_info(&info)];
    unsafe { device.update_descriptor_sets(&writes, &[]) };
}

fn write_sampler(
    device: &Device,
    set: vk::DescriptorSet,
    binding: u32,
    view: vk::ImageView,
    sampler: vk::Sampler,
) {
    let info = [vk::DescriptorImageInfo::default()
        .image_view(view)
        .sampler(sampler)
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
    let writes = [vk::WriteDescriptorSet::default()
        .dst_set(set)
        .dst_binding(binding)
        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
        .image_info(&info)];
    unsafe { device.update_descriptor_sets(&writes, &[]) };
}

fn create_material_sampler(device: &Device, max_anisotropy: f32) -> Result<vk::Sampler> {
    let mut info = vk::SamplerCreateInfo::default()
        .mag_filter(vk::Filter::LINEAR)
        .min_filter(vk::Filter::LINEAR)
        .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
        .address_mode_u(vk::SamplerAddressMode::REPEAT)
        .address_mode_v(vk::SamplerAddressMode::REPEAT)
        .address_mode_w(vk::SamplerAddressMode::REPEAT)
        .max_lod(vk::LOD_CLAMP_NONE);
    if max_anisotropy > 1.0 {
        info = info
            .anisotropy_enable(true)
            .max_anisotropy(max_anisotropy.min(16.0));
    }
    unsafe {
        device
            .create_sampler(&info, None)
            .context("failed to create the material sampler")
    }
}

/// A NEAREST, clamp-to-edge sampler for the captured scene depth (a depth image
/// must not be filtered, and clamping avoids wrapping at the screen edges).
fn create_depth_sampler(device: &Device) -> Result<vk::Sampler> {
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
            .context("failed to create the depth sampler")
    }
}
