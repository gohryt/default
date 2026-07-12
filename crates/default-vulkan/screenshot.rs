//! Swapchain screenshot capture for [`WindowRenderer`]: a request makes the next
//! frame copy itself into a host-visible staging buffer (recorded in
//! `record_frame`), read back as tightly packed RGBA8. A child module of
//! `renderer`, so it reaches the renderer's private fields.

use crate::{Context, MemoryAllocator, MemoryUsage, RenderContext, Result, WindowRenderer, vk};

impl WindowRenderer {
    /// Requests that the next rendered frame be captured; retrieve it after
    /// the following [`render`](Self::render) with
    /// [`take_screenshot`](Self::take_screenshot).
    pub(crate) fn request_screenshot(&mut self) {
        self.screenshot_requested = true;
    }

    /// Returns and clears the most recent captured frame as tightly packed RGBA8
    /// with its dimensions, if one is ready.
    pub(crate) fn take_screenshot(&mut self) -> Option<(Vec<u8>, u32, u32)> {
        self.screenshot_out.take()
    }

    /// If a screenshot is pending, (re)allocates a host-visible staging buffer
    /// big enough for the current swapchain extent (4 bytes/pixel, tightly
    /// packed). A swapchain format the readback cannot decode cancels the
    /// request with a warning instead of capturing garbage (or overflowing the
    /// buffer on a wider-than-4-byte format).
    pub(crate) fn prepare_screenshot(&mut self, alloc: &mut MemoryAllocator) -> Result<()> {
        if !self.screenshot_requested {
            return Ok(());
        }
        if screenshot_swizzle(self.swapchain.format).is_none() {
            tracing::warn!(
                format = self.swapchain.format.as_raw(),
                "swapchain format unsupported for screenshots; skipping capture"
            );
            self.screenshot_requested = false;
            return Ok(());
        }
        let extent = self.swapchain.extent;
        let bytes = (extent.width as vk::DeviceSize) * (extent.height as vk::DeviceSize) * 4;
        let fits = self
            .screenshot_buffer
            .as_ref()
            .is_some_and(|b| b.allocation.size >= bytes);
        if !fits {
            if let Some(old) = self.screenshot_buffer.take() {
                alloc.destroy_buffer(old);
            }
            self.screenshot_buffer = Some(alloc.create_buffer(
                bytes,
                vk::BufferUsageFlags::TRANSFER_DST,
                MemoryUsage::Upload,
            )?);
        }
        Ok(())
    }

    /// After a screenshot frame, waits for the copy, reads the staging buffer, and
    /// converts the captured pixels (channel order per the swapchain format) to
    /// tightly packed RGBA8 in `screenshot_out`.
    pub(crate) fn finish_screenshot(&mut self, ctx: &RenderContext) -> Result<()> {
        if !self.screenshot_requested {
            return Ok(());
        }
        self.screenshot_requested = false;
        // Format checked when the capture was prepared this same frame.
        let Some(bgra) = screenshot_swizzle(self.swapchain.format) else {
            return Ok(());
        };
        // The copy was recorded into this frame's command buffer, so its
        // submission fence — not a whole-device drain — proves the staging
        // buffer is written (`finish_screenshot` runs before `frame_index`
        // advances, so the slot is still this frame's).
        unsafe {
            ctx.device
                .wait_for_fences(
                    &[self.frames[self.frame_index].in_flight_fence],
                    true,
                    u64::MAX,
                )
                .context("failed to wait for the screenshot copy")?;
        }
        let extent = self.swapchain.extent;
        let (width, height) = (extent.width, extent.height);
        let count = (width as usize) * (height as usize) * 4;
        let Some(buffer) = self.screenshot_buffer.as_mut() else {
            return Ok(());
        };
        let mapped = buffer
            .allocation
            .mapped_slice_mut()
            .context("screenshot buffer was not host-visible")?;
        // SAFETY: the GPU copy wrote `count` initialized bytes and we waited idle,
        // so the mapped region is initialized; read it as plain bytes.
        let src = unsafe { std::slice::from_raw_parts(mapped.as_ptr().cast::<u8>(), count) };
        let mut rgba = vec![0u8; count];
        for (dst, px) in rgba
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(src.as_chunks::<4>().0)
        {
            let (r, b) = if bgra { (px[2], px[0]) } else { (px[0], px[2]) };
            dst[0] = r;
            dst[1] = px[1];
            dst[2] = b;
            dst[3] = 255;
        }
        self.screenshot_out = Some((rgba, width, height));
        Ok(())
    }
}

/// Whether `format` can be read back as a screenshot, and whether its channel
/// order is BGRA (`true`) or RGBA (`false`). Both are 4 bytes per pixel, which
/// the staging-buffer math assumes; we prefer `B8G8R8A8_SRGB`, but the
/// swapchain takes whatever `choose_surface_format` found, so the order is
/// mapped explicitly rather than assumed.
fn screenshot_swizzle(format: vk::Format) -> Option<bool> {
    match format {
        vk::Format::B8G8R8A8_SRGB | vk::Format::B8G8R8A8_UNORM => Some(true),
        vk::Format::R8G8B8A8_SRGB | vk::Format::R8G8B8A8_UNORM => Some(false),
        _ => None,
    }
}
