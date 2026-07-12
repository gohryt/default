//! A minimal render-graph: automatic barriers from declared resource usage. Each
//! image carries a [`ResourceState`] (layout + last stage/access, tracked across
//! frames); a pass declares its use (`color_attachment`, `sampled`, …) and
//! [`transition`] derives the barrier from the diff (a layout change or a
//! read↔write hazard; two same-layout reads emit none). So barriers are correct
//! by construction. Deliberately *mini*: no pass reordering, async compute,
//! compiled plan, or transient aliasing (unneeded at this frame's scale).

use crate::{Device, subresource_range, transition_image, vk};

/// The synchronization state of an image: its layout and the stage/access of the
/// last operation, plus whether that operation wrote. Opaque — resources hold one
/// and hand it to [`transition`]; only the constructors below set it.
#[derive(Clone, Copy)]
pub struct ResourceState {
    layout: vk::ImageLayout,
    stage: vk::PipelineStageFlags2,
    access: vk::AccessFlags2,
    writes: bool,
}

impl ResourceState {
    /// A freshly created (or don't-care) image with no prior access.
    pub fn undefined() -> Self {
        Self {
            layout: vk::ImageLayout::UNDEFINED,
            stage: vk::PipelineStageFlags2::TOP_OF_PIPE,
            access: vk::AccessFlags2::NONE,
            writes: false,
        }
    }

    /// A swapchain image just returned by `acquire_next_image`: its contents are
    /// not preserved (treated as undefined), and the next barrier's `src` stage is
    /// `COLOR_ATTACHMENT_OUTPUT` so it chains with the image-available semaphore
    /// (which is waited at that stage), avoiding a race with the acquire.
    pub fn swapchain_acquired() -> Self {
        Self {
            layout: vk::ImageLayout::UNDEFINED,
            stage: vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            access: vk::AccessFlags2::NONE,
            writes: false,
        }
    }

    /// Written as a color attachment.
    pub fn color_attachment() -> Self {
        Self {
            layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            stage: vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            access: vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            writes: true,
        }
    }

    /// Written as a depth attachment (early + late fragment tests).
    pub fn depth_attachment() -> Self {
        Self {
            layout: vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
            stage: vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
            access: vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
            writes: true,
        }
    }

    /// Sampled in a fragment shader (the composite / nested-layer read).
    pub fn sampled() -> Self {
        Self {
            layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            stage: vk::PipelineStageFlags2::FRAGMENT_SHADER,
            access: vk::AccessFlags2::SHADER_READ,
            writes: false,
        }
    }

    /// Read as a transfer source (screenshot copy).
    pub fn transfer_src() -> Self {
        Self {
            layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            stage: vk::PipelineStageFlags2::COPY,
            access: vk::AccessFlags2::TRANSFER_READ,
            writes: false,
        }
    }

    /// Written as a transfer destination (the scene color/depth capture copy).
    pub fn transfer_dst() -> Self {
        Self {
            layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            stage: vk::PipelineStageFlags2::COPY,
            access: vk::AccessFlags2::TRANSFER_WRITE,
            writes: true,
        }
    }

    /// Handed to the presentation engine.
    pub fn present() -> Self {
        Self {
            layout: vk::ImageLayout::PRESENT_SRC_KHR,
            stage: vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
            access: vk::AccessFlags2::NONE,
            writes: false,
        }
    }
}

/// Transitions `image` to `target`, emitting a barrier only when one is needed
/// (the layout changes, or either side writes — two reads in the same layout need
/// none), then records `target` as the image's new state. `src` comes from the
/// tracked `state`, so cross-frame hazards (next frame's write after this frame's
/// composite read) are ordered automatically.
pub fn transition(
    device: &Device,
    command_buffer: vk::CommandBuffer,
    image: vk::Image,
    aspect: vk::ImageAspectFlags,
    state: &mut ResourceState,
    target: ResourceState,
) {
    if state.layout != target.layout || state.writes || target.writes {
        transition_image(
            device,
            command_buffer,
            image,
            state.layout,
            target.layout,
            state.stage,
            state.access,
            target.stage,
            target.access,
            subresource_range(aspect, 0, 1),
        );
    }
    *state = target;
}
