//! Vulkan 1.4 renderer (dynamic rendering + synchronization2). Crate root: shared
//! imports/constants, module declarations, and the public surface
//! ([`RenderContext`] + one [`WindowRenderer`] per window). Submodules glob the
//! shared imports via `use crate::*;`.

// Internal engine crate (never published), so intra-doc links into `pub(crate)`
// items are intentional, not dead links in a shipped API.

mod allocator;
mod command;
mod device;
mod queue;
pub use queue::SharedQueue;
// Wayland dmabuf present: export a rendered image as a dmabuf instead of presenting via
// a swapchain (`VK_KHR_wayland_surface` needs libwayland). Linux-only.
#[cfg(target_os = "linux")]
mod dmabuf;
// The Wayland present renderer: draws the UI into a dmabuf pool. Linux-only.
#[cfg(target_os = "linux")]
mod dmabuf_render;
mod graph;
mod instance;
mod layer;
mod pacer;
mod pass2d;
mod pass3d;
mod pipeline;
mod pipeline_cache;
mod render_target;
mod renderer;
mod screenshot;
mod shader;
mod swapchain;
mod texture;

#[cfg(test)]
mod allocator_test;
#[cfg(all(test, target_os = "linux"))]
mod dmabuf_test;
#[cfg(test)]
mod pipeline_cache_test;

pub use allocator::{Buffer, Image, MemoryAllocator, MemoryUsage};
pub(crate) use anyhow::{Context, Result, bail};
pub(crate) use ash::{Entry, vk};
pub use command::UploadBatch;
pub(crate) use command::*;
pub use default_draw::ImageId;
pub use device::Device;
pub(crate) use device::*;
#[cfg(target_os = "linux")]
pub use dmabuf_render::{DmabufFrame, DmabufRenderer};
pub use graph::{ResourceState, transition};
pub(crate) use instance::*;
pub(crate) use layer::*;
pub(crate) use pacer::*;
pub(crate) use pass2d::*;
pub use pass3d::Pass3d;
pub use pipeline::{PipelineDescription, build_graphics_pipeline};
pub(crate) use raw_window_handle::RawDisplayHandle;
pub use render_target::{DEPTH_FORMAT, RenderTarget};
pub use renderer::{
    CLEAR_COLOR, Direct, RenderContext, Renderer, WindowRenderer, begin_color_pass,
    begin_color_pass_at, begin_color_pass_load, capture_scene,
};
pub use shader::{Spirv, shader_module};
pub(crate) use swapchain::*;
pub use texture::Texture;

#[cfg(feature = "vulkan-1-1")]
pub(crate) const REQUIRED_API_VERSION: u32 = vk::API_VERSION_1_1;

#[cfg(not(feature = "vulkan-1-1"))]
pub(crate) const REQUIRED_API_VERSION: u32 = vk::API_VERSION_1_3;
/// Number of frames the CPU is allowed to record ahead of the GPU.
pub const FRAMES_IN_FLIGHT: usize = 2;

/// Whether validation layers and the debug messenger should be requested.
pub(crate) const ENABLE_VALIDATION: bool = cfg!(debug_assertions);

/// Base of the stable *image-name* space [`WindowRenderer::create_layer`] /
/// [`WindowRenderer::create_scene_viewport`] hand out: a 2D layer or a 3D scene
/// viewport id is an API *name* the UI pass remaps to the image's current slot at
/// record time, so a resize swaps the texture under a stable id with no one-frame
/// stretch. The high bit keeps names disjoint from raw bindless slots (the atlas's
/// id `0`).
pub(crate) const LAYER_ID_BASE: u32 = 1 << 31;
