use default_draw::DrawList;

use crate::{
    FRAMES_IN_FLIGHT, Image, MemoryAllocator, ResourceState, Result, UiFrame,
    create_sampled_color_target, vk,
};

/// A 2D content layer: a [`DrawList`] rendered into its own colour texture, then
/// composited as a UI image (Flutter's RepaintBoundary). Re-rendered only when
/// [`dirty`](Self::dirty), so a static panel composites its cache for free; an
/// animated one marks itself dirty each frame. Colour-only, single-buffered (the
/// renderer's barriers order the cross-frame hazards); geometry is
/// per-frame-in-flight so it can re-upload without racing an in-flight submission.
pub(crate) struct Layer {
    pub(crate) color: Image,
    pub(crate) color_view: vk::ImageView,
    pub(crate) extent: vk::Extent2D,
    /// The stable layer id (`LAYER_ID_BASE | n`) draw lists composite by —
    /// resolved to [`slot`](Self::slot) at record time, so the texture can
    /// rotate under it (a resize) without the lists going stale.
    pub(crate) id: u32,
    /// Bindless UI slot the layer's *current* texture is bound to.
    pub(crate) slot: u32,
    /// Render-graph sync state for the color texture, tracked across frames.
    pub(crate) color_state: ResourceState,
    frames: Vec<UiFrame>,
    /// Content waiting to be uploaded. Kept on the CPU until the next
    /// `draw_frame` has waited on the frame fence — uploading immediately
    /// would overwrite mapped buffers a submission still in flight is
    /// reading (the window UI avoids this by uploading after the fence;
    /// layers get the same ordering via this deferral).
    pending: Option<DrawList>,
    /// Set when the content changed; cleared after a re-render.
    pub(crate) dirty: bool,
    /// Whether it has been rendered at least once (so the composite is valid).
    pub(crate) rendered: bool,
}

impl Layer {
    pub(crate) fn new(
        device: &ash::Device,
        allocator: &mut MemoryAllocator,
        extent: vk::Extent2D,
        color_format: vk::Format,
        id: u32,
        slot: u32,
    ) -> Result<Self> {
        let (color, color_view) =
            create_sampled_color_target(device, allocator, extent, color_format)?;
        let frames = (0..FRAMES_IN_FLIGHT).map(|_| UiFrame::empty()).collect();
        Ok(Self {
            color,
            color_view,
            extent,
            id,
            slot,
            color_state: ResourceState::undefined(),
            frames,
            pending: None,
            dirty: true,
            rendered: false,
        })
    }

    /// Swaps in a fresh `extent`-sized texture bound at `slot` (a resize
    /// under the stable [`id`](Self::id)), returning the old
    /// `(slot, image, view)` for the caller to retire behind the frames
    /// still sampling it. Content state resets — the texture is blank until
    /// re-rendered; the per-frame geometry buffers are kept (they belong to
    /// the content stream, and their frame slots stay fence-protected).
    pub(crate) fn replace_target(
        &mut self,
        device: &ash::Device,
        allocator: &mut MemoryAllocator,
        extent: vk::Extent2D,
        color_format: vk::Format,
        slot: u32,
    ) -> Result<(u32, Image, vk::ImageView)> {
        let (color, color_view) =
            create_sampled_color_target(device, allocator, extent, color_format)?;
        let old_color = std::mem::replace(&mut self.color, color);
        let old_view = std::mem::replace(&mut self.color_view, color_view);
        let old_slot = std::mem::replace(&mut self.slot, slot);
        self.extent = extent;
        self.color_state = ResourceState::undefined();
        self.dirty = true;
        self.rendered = false;
        Ok((old_slot, old_color, old_view))
    }

    /// Stores `list` as the layer's next content. The GPU upload is deferred to
    /// [`flush_pending`](Self::flush_pending); repeated calls between frames
    /// replace the pending content (last one wins).
    pub(crate) fn set_pending(&mut self, list: DrawList) {
        self.pending = Some(list);
    }

    /// Uploads any pending content into the buffers for `frame_index` and marks
    /// the layer dirty. Must be called after the frame fence for `frame_index`
    /// has been waited on, so the previous submission no longer reads them.
    pub(crate) fn flush_pending(
        &mut self,
        allocator: &mut MemoryAllocator,
        frame_index: usize,
    ) -> Result<()> {
        if let Some(list) = self.pending.take() {
            self.frames[frame_index].upload(allocator, &list)?;
            self.dirty = true;
        }
        Ok(())
    }

    pub(crate) fn frame(&self, frame_index: usize) -> &UiFrame {
        &self.frames[frame_index]
    }

    pub(crate) unsafe fn destroy(self, device: &ash::Device, allocator: &mut MemoryAllocator) {
        unsafe { device.destroy_image_view(self.color_view, None) };
        allocator.destroy_image(self.color);
        for frame in self.frames {
            frame.destroy(allocator);
        }
    }
}
