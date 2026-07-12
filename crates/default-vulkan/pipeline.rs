//! The shared graphics-pipeline template: triangle list, dynamic viewport/scissor,
//! solid fill, no multisampling. [`build_graphics_pipeline`] builds it from a
//! [`PipelineDescription`] carrying only what differs (vertex layout, blend, an
//! optional depth state/format).

use std::ffi::CStr;

use crate::{
    Context, Result, shader_module,
    vk::{self, TaggedStructure},
};

/// Viewport and scissor are dynamic, so every pipeline here uses these two
/// dynamic states (and never rebuilds on resize).
const DYNAMIC_VIEWPORT_SCISSOR: [vk::DynamicState; 2] =
    [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];

/// What differs between the scene and UI pipelines — everything else is the
/// shared fixed-function template (see the module docs).
pub struct PipelineDescription<'a> {
    pub layout: vk::PipelineLayout,
    pub bindings: &'a [vk::VertexInputBindingDescription],
    pub attributes: &'a [vk::VertexInputAttributeDescription],
    /// Entry-point names in the SPIR-V module for the vertex and fragment
    /// stages. One module can hold several (the scene's `fs_opaque` / `fs_water`
    /// share one `vs_main`); each pipeline picks its pair here.
    pub vertex_entry: &'a CStr,
    pub fragment_entry: &'a CStr,
    pub blend: vk::PipelineColorBlendAttachmentState,
    /// Depth test/write state plus the depth attachment format; `None` for a
    /// depthless pass (the UI).
    pub depth: Option<(vk::PipelineDepthStencilStateCreateInfo<'a>, vk::Format)>,
    pub color_format: vk::Format,
    pub cache: vk::PipelineCache,
    /// Names the pass in the creation error ("scene", "UI").
    pub label: &'static str,
}

/// Builds the graphics pipeline `desc` describes from a precompiled SPIR-V
/// module (`desc.vertex_entry` / `desc.fragment_entry` select its stages). The
/// shader module is transient — destroyed before returning either way.
pub fn build_graphics_pipeline(
    device: &ash::Device,
    spirv: &[u32],
    desc: &PipelineDescription<'_>,
) -> Result<vk::Pipeline> {
    let module = shader_module(device, spirv)?;
    let result = build_with_module(device, module, desc);
    unsafe { device.destroy_shader_module(module, None) };
    result
}

fn build_with_module(
    device: &ash::Device,
    module: vk::ShaderModule,
    desc: &PipelineDescription<'_>,
) -> Result<vk::Pipeline> {
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(module)
            .name(desc.vertex_entry),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(module)
            .name(desc.fragment_entry),
    ];

    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(desc.bindings)
        .vertex_attribute_descriptions(desc.attributes);

    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let rasterization = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0);
    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);

    let color_blend_attachments = [desc.blend];
    let color_blend =
        vk::PipelineColorBlendStateCreateInfo::default().attachments(&color_blend_attachments);
    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&DYNAMIC_VIEWPORT_SCISSOR);

    let color_formats = [desc.color_format];
    let mut rendering_info =
        vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&color_formats);
    if let Some((_, depth_format)) = desc.depth {
        rendering_info = rendering_info.depth_attachment_format(depth_format);
    }

    let mut pipeline_info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterization)
        .multisample_state(&multisample)
        .color_blend_state(&color_blend)
        .dynamic_state(&dynamic_state)
        .layout(desc.layout);
    if let Some((depth_stencil, _)) = desc.depth.as_ref() {
        pipeline_info = pipeline_info.depth_stencil_state(depth_stencil);
    }
    let pipeline_info = pipeline_info.push(&mut rendering_info);

    let pipelines = unsafe {
        device
            .create_graphics_pipelines(desc.cache, &[pipeline_info], None)
            .map_err(|(_, err)| err)
            .with_context(|| format!("failed to create the {} pipeline", desc.label))?
    };
    Ok(pipelines[0])
}
