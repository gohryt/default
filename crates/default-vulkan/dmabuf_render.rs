//! The Wayland present renderer. Draws the 2D UI into a [`DmabufPresenter`]
//! pool slot (no swapchain — `VK_KHR_wayland_surface` needs libwayland), reusing [`Pass2d`] and the
//! target-agnostic record path. Additive and separate from the swapchain [`WindowRenderer`]
//! (`self.swapchain` is referenced at ~65 sites; a dual-mode rewrite would be high-risk). The
//! backend (`default-wayland`) calls [`render`](DmabufRenderer::render), then wraps the returned
//! slot's [`DmabufFrame`] in a `wl_buffer`. Layers / viewports / 3-D are a later addition.
#![cfg(target_os = "linux")]

use std::os::fd::{AsFd, BorrowedFd};

use default_draw::DrawList;

use crate::{
    Buffer, Context, DEPTH_FORMAT, FRAMES_IN_FLIGHT, ImageId, LAYER_ID_BASE, Layer,
    MemoryAllocator, MemoryUsage, Pass2d, RenderContext, RenderTarget, Renderer, ResourceState,
    Result, Texture, color_subresource_range, create_image_view,
    dmabuf::{DmabufPlane, DmabufPresenter},
    renderer::{
        CLEAR_COLOR, ColorTarget, DepthTarget, Direct, Retired, SceneViewport, begin_color_pass,
        begin_color_pass_load, direct_rect,
    },
    subresource_range, transition, transition_image, vk,
};

/// The bindless slot the UI coverage atlas (font glyphs) occupies. The minimal renderer uses no
/// other image slots, so a fixed slot suffices.
const ATLAS_SLOT: u32 = 0;

/// The fixed present format — `VK_FORMAT_B8G8R8A8_UNORM` ↔ DRM `XRGB8888` ('XR24'), the format the
/// dmabuf images + the 2D pass use. Fixed so callers (the GPU glue) need no `ash` types.
const PRESENT_FORMAT: vk::Format = vk::Format::B8G8R8A8_UNORM;

/// The exported dmabuf of a rendered slot — everything the backend needs to wrap it in a
/// `wl_buffer` (`zwp_linux_buffer_params_v1`: one `add` per plane, then `create_immed`).
pub struct DmabufFrame<'a> {
    pub pool_id: u32,
    /// The dmabuf fd (a borrow; the backend dups it for each plane's `add`).
    pub fd: BorrowedFd<'a>,
    pub modifier: u64,
    pub planes: &'a [DmabufPlane],
    pub width: u32,
    pub height: u32,
}

/// Per-frame command resources, FRAMES_IN_FLIGHT deep — these cycle on the frame index,
/// independent of the dmabuf pool's slot cycle.
struct FrameSync {
    command_pool: vk::CommandPool,
    command_buffer: vk::CommandBuffer,
    fence: vk::Fence,
}
struct RetiredPresenter {
    pool_id: u32,
    presenter: crate::dmabuf::DmabufPresenter,
    safe_at: u64,
}

/// Renders the 2D UI into a dmabuf pool for Wayland dmabuf present.
pub struct DmabufRenderer {
    pass2d: Pass2d,
    frames: Vec<FrameSync>,
    frame_index: usize,
    presenter: Option<DmabufPresenter>,
    pool_id: u32,
    retiring_presenters: Vec<RetiredPresenter>,
    /// Atlas textures replaced by a later `set_ui_atlas`, freed at `destroy` (atlas swaps are rare).
    retired_atlases: Vec<Texture>,
    /// Set by [`request_screenshot`](Self::request_screenshot): the next [`render`](Self::render)
    /// copies its frame into `screenshot_buffer` and decodes it into `screenshot_out`.
    screenshot_requested: bool,
    /// Host-visible staging buffer the frame is copied into (reused; grown on resize).
    screenshot_buffer: Option<Buffer>,
    /// The most recent captured frame as tightly packed RGBA8 + dimensions.
    screenshot_out: Option<(Vec<u8>, u32, u32)>,
    viewports: Vec<SceneViewport>,
    window_depth: Option<DepthTarget>,
    direct: Direct,
    layers: Vec<crate::Layer>,
    retiring: Vec<(u32, Retired, u64)>,
    free_slots: Vec<u32>,
    next_slot: u32,
    frame_counter: u64,
    next_layer_id: u32,
    modifiers: Vec<u64>,
}

impl DmabufRenderer {
    /// Builds the UI renderer + a `pool_size`-slot dmabuf presenter at `width`×`height`, choosing a
    /// drm modifier the device can render and the compositor can import (`compositor_modifiers`;
    /// empty = accept any renderable modifier). The present format is fixed ([`PRESENT_FORMAT`] =
    /// DRM XRGB8888) so callers need no `ash` types.
    pub fn new(
        ctx: &RenderContext,
        alloc: &mut MemoryAllocator,
        width: u32,
        height: u32,
        compositor_modifiers: &[u64],
        pool_size: usize,
    ) -> Result<Self> {
        let extent = vk::Extent2D { width, height };
        let pass2d = Pass2d::new(
            &ctx.device,
            alloc,
            ctx.queue(),
            ctx.queue_family_index(),
            PRESENT_FORMAT,
            ctx.pipeline_cache(),
        )?;
        let mut frames = Vec::with_capacity(FRAMES_IN_FLIGHT);
        for _ in 0..FRAMES_IN_FLIGHT {
            let command_pool = unsafe {
                ctx.device.create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(ctx.queue_family_index()),
                    None,
                )
            }
            .context("create the dmabuf frame command pool")?;
            let command_buffer = unsafe {
                ctx.device.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(command_pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
            }
            .context("allocate the dmabuf frame command buffer")?[0];
            let fence = unsafe {
                ctx.device.create_fence(
                    &vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED),
                    None,
                )
            }
            .context("create the dmabuf frame fence")?;
            frames.push(FrameSync {
                command_pool,
                command_buffer,
                fence,
            });
        }
        let presenter = DmabufPresenter::new(
            ctx.instance(),
            ctx.physical_handle(),
            &ctx.device,
            extent,
            PRESENT_FORMAT,
            compositor_modifiers,
            pool_size,
        )?;
        Ok(Self {
            pass2d,
            frames,
            frame_index: 0,
            presenter: Some(presenter),
            pool_id: 0,
            retiring_presenters: Vec::new(),
            retired_atlases: Vec::new(),
            screenshot_requested: false,
            screenshot_buffer: None,
            screenshot_out: None,
            viewports: Vec::new(),
            window_depth: None,
            direct: Direct::Off,
            layers: Vec::new(),
            retiring: Vec::new(),
            free_slots: Vec::new(),
            next_slot: 1,
            frame_counter: 0,
            next_layer_id: 0,
            modifiers: compositor_modifiers.to_vec(),
        })
    }

    /// Requests that the next [`render`](Self::render) capture its frame; retrieve it after
    /// that `render` with [`take_screenshot`](Self::take_screenshot).
    pub fn request_screenshot(&mut self) {
        self.screenshot_requested = true;
    }

    /// Returns and clears the most recent captured frame as tightly packed RGBA8 with its
    /// dimensions, if one is ready.
    pub fn take_screenshot(&mut self) -> Option<(Vec<u8>, u32, u32)> {
        self.screenshot_out.take()
    }

    /// Decodes the staging buffer (filled by the screenshot copy this frame, the device already
    /// waited idle) from the present format (`B8G8R8A8`) into tightly packed RGBA8.
    fn read_screenshot(&mut self, extent: vk::Extent2D) {
        let (width, height) = (extent.width, extent.height);
        let count = (width as usize) * (height as usize) * 4;
        let Some(buffer) = self.screenshot_buffer.as_mut() else {
            return;
        };
        let Some(mapped) = buffer.allocation.mapped_slice_mut() else {
            tracing::warn!("dmabuf screenshot buffer was not host-visible");
            return;
        };
        // SAFETY: the GPU copy wrote `count` initialized bytes and we waited on the frame
        // fence, so the mapped region is initialized; read it as plain bytes.
        let src = unsafe { std::slice::from_raw_parts(mapped.as_ptr().cast::<u8>(), count) };
        let mut rgba = vec![0u8; count];
        for (dst, px) in rgba
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(src.as_chunks::<4>().0)
        {
            dst[0] = px[2];
            dst[1] = px[1];
            dst[2] = px[0];
            dst[3] = 255;
        }
        self.screenshot_out = Some((rgba, width, height));
    }

    /// Uploads the UI coverage atlas (the font glyph atlas) and binds it for the next frame. An
    /// `R8_UNORM` single-channel texture installed at [`ATLAS_SLOT`]; a previously-installed atlas
    /// is retired and freed at [`destroy`](Self::destroy).
    pub fn set_ui_atlas(
        &mut self,
        ctx: &RenderContext,
        alloc: &mut MemoryAllocator,
        bytes: &[u8],
        width: u32,
        height: u32,
    ) -> Result<()> {
        let texture = Texture::upload(
            &ctx.device,
            alloc,
            ctx.queue(),
            ctx.queue_family_index(),
            bytes,
            width,
            height,
            vk::Format::R8_UNORM,
        )?;
        if let Some((_, previous)) = self.pass2d.install_atlas(&ctx.device, ATLAS_SLOT, texture) {
            self.retired_atlases.push(previous);
        }
        Ok(())
    }

    /// Renders `ui` into a free dmabuf slot, returning its index — or `None` when every slot is
    /// still held by the compositor (skip the frame; retry after a `wl_buffer.release`).
    pub fn render(
        &mut self,
        ctx: &RenderContext,
        alloc: &mut MemoryAllocator,
        ui: &DrawList,
        ui_scale: f32,
        scenes: &mut [&mut dyn crate::Pass3d],
    ) -> Result<Option<usize>> {
        let presenter = self.presenter.as_mut().unwrap();
        let Some(slot) = presenter.acquire() else {
            return Ok(None);
        };

        // Ensure a host-visible staging buffer sized for this frame when a capture is pending.
        if self.screenshot_requested {
            let extent = presenter.extent();
            let bytes = (extent.width as vk::DeviceSize) * (extent.height as vk::DeviceSize) * 4;
            let fits = self
                .screenshot_buffer
                .as_ref()
                .is_some_and(|buffer| buffer.allocation.size >= bytes);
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
        }
        // The slot's image to copy from when capturing (a Copy handle, so no borrow is held).
        let capture_handle = self
            .screenshot_requested
            .then(|| self.screenshot_buffer.as_ref().map(|buffer| buffer.handle))
            .flatten();

        let frame = &self.frames[self.frame_index];
        let (pool, cmd, fence) = (frame.command_pool, frame.command_buffer, frame.fence);
        unsafe {
            ctx.device
                .wait_for_fences(&[fence], true, u64::MAX)
                .context("wait for the dmabuf frame fence")?;
            ctx.device
                .reset_fences(&[fence])
                .context("reset the dmabuf frame fence")?;
            ctx.device
                .reset_command_pool(pool, vk::CommandPoolResetFlags::empty())
                .context("reset the dmabuf frame command pool")?;
        }

        self.pass2d.prepare(alloc, self.frame_index, ui)?;
        for layer in &mut self.layers {
            layer.flush_pending(alloc, self.frame_index)?;
        }
        if !matches!(self.direct, Direct::Off) {
            self.ensure_window_depth(ctx, alloc)?;
        }

        let presenter = self.presenter.as_ref().unwrap();
        let image = presenter.image(slot);
        let view = presenter.view(slot);
        let extent = presenter.extent();
        unsafe {
            ctx.device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .context("begin the dmabuf frame command buffer")?;

            let mut target_state = ResourceState::undefined();
            let mut target = ColorTarget {
                image,
                view,
                extent,
                state: &mut target_state,
            };
            self.record_frame(ctx, cmd, &mut target, ui_scale, scenes)?;

            // Copy the rendered frame into the host-visible staging buffer before the foreign
            // hand-off (the image is still COLOR_ATTACHMENT_OPTIMAL here); restore that layout
            // afterwards so the release barrier below is unchanged.
            if let Some(buffer_handle) = capture_handle {
                let mut state = ResourceState::color_attachment();
                transition(
                    &ctx.device,
                    cmd,
                    image,
                    vk::ImageAspectFlags::COLOR,
                    &mut state,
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
                ctx.device.cmd_copy_image_to_buffer(
                    cmd,
                    image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    buffer_handle,
                    &region,
                );
                transition(
                    &ctx.device,
                    cmd,
                    image,
                    vk::ImageAspectFlags::COLOR,
                    &mut state,
                    ResourceState::color_attachment(),
                );
            }
            // Release ownership to the foreign queue family (+ GENERAL) so the compositor can sample
            // the dmabuf — a queue-family-ownership transfer, not expressible via `transition`.
            let to_foreign = vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                .src_queue_family_index(ctx.queue_family_index())
                .dst_queue_family_index(vk::QUEUE_FAMILY_FOREIGN_EXT)
                .image(image)
                .subresource_range(color_subresource_range());
            ctx.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_foreign],
            );
            ctx.device
                .end_command_buffer(cmd)
                .context("end the dmabuf frame command buffer")?;

            // Implicit dmabuf sync covers the compositor read — no wait/signal semaphores, no CPU
            // wait before handing the slot off; the fence only guards this frame's reuse.
            let cmd_infos = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            let submits = [vk::SubmitInfo2::default().command_buffer_infos(&cmd_infos)];
            ctx.queue()
                .submit2(&ctx.device, &submits, fence)
                .context("submit the dmabuf frame")?;

            // A capture must read host-visible memory, so wait for this frame's copy (only on
            // screenshot frames — the normal path relies on implicit dmabuf sync, no CPU wait).
            if capture_handle.is_some() {
                ctx.device
                    .wait_for_fences(&[fence], true, u64::MAX)
                    .context("wait for the dmabuf screenshot copy")?;
            }
        }
        self.frame_index = (self.frame_index + 1) % FRAMES_IN_FLIGHT;
        self.frame_counter += 1;
        for (scene_index, s) in scenes.iter_mut().enumerate() {
            if s.poll(
                &ctx.device,
                alloc,
                ctx.queue(),
                ctx.physical().queue_family_index,
                self.frame_counter,
            ) {
                for vp in &mut self.viewports {
                    if vp.scene_index == scene_index {
                        vp.needs_render = true;
                    }
                }
            }
        }
        self.reclaim_retired_slots(&ctx.device, alloc)?;
        if capture_handle.is_some() {
            self.read_screenshot(extent);
            self.screenshot_requested = false;
        }
        Ok(Some(slot))
    }

    /// Rebuilds the dmabuf pool at a new size (same slot count + format), keeping `pass2d` and its
    /// uploaded atlas. Waits for the device to go idle first (the old pool may be in flight).
    pub fn resize(
        &mut self,
        ctx: &RenderContext,
        width: u32,
        height: u32,
        compositor_modifiers: &[u64],
    ) -> Result<()> {
        self.modifiers = compositor_modifiers.to_vec();
        let slot_count = self.presenter.as_ref().unwrap().slot_count();
        let presenter = crate::dmabuf::DmabufPresenter::new(
            ctx.instance(),
            ctx.physical_handle(),
            &ctx.device,
            vk::Extent2D { width, height },
            PRESENT_FORMAT,
            compositor_modifiers,
            slot_count,
        )?;
        let old = self.presenter.replace(presenter);
        if let Some(old) = old {
            self.retiring_presenters.push(RetiredPresenter {
                pool_id: self.pool_id,
                presenter: old,
                safe_at: self.frame_counter + FRAMES_IN_FLIGHT as u64,
            });
        }
        self.pool_id += 1;
        Ok(())
    }

    pub(crate) fn resize_width_height(
        &mut self,
        ctx: &RenderContext,
        width: u32,
        height: u32,
    ) -> Result<()> {
        let mods = self.modifiers.clone();
        self.resize(ctx, width, height, &mods)
    }

    /// The exported dmabuf for slot `slot` — the backend wraps it in a `wl_buffer`.
    pub fn frame(&self, slot: usize) -> DmabufFrame<'_> {
        let dmabuf = self.presenter.as_ref().unwrap().dmabuf(slot);
        DmabufFrame {
            pool_id: self.pool_id,
            fd: dmabuf.fd.as_fd(),
            modifier: dmabuf.modifier,
            planes: &dmabuf.planes,
            width: dmabuf.width,
            height: dmabuf.height,
        }
    }

    pub fn release(&mut self, pool_id: u32, slot: usize) -> bool {
        if pool_id == self.pool_id {
            self.presenter.as_mut().unwrap().release(slot);
            false
        } else {
            if let Some(retired) = self
                .retiring_presenters
                .iter_mut()
                .find(|p| p.pool_id == pool_id)
            {
                retired.presenter.release(slot);
            }
            true
        }
    }

    pub fn pool_size(&self) -> usize {
        self.presenter.as_ref().unwrap().slot_count()
    }

    /// Tears down the renderer's GPU resources. Waits for the device to go idle first, since the
    /// last frame's submission may still be in flight (no swapchain present fence brackets it).
    pub fn destroy(&mut self, ctx: &RenderContext, alloc: &mut MemoryAllocator) {
        unsafe {
            let _ = ctx.device.device_wait_idle();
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
            for (_, resource, _) in self.retiring.drain(..) {
                resource.destroy(&ctx.device, alloc);
            }
            for retired in self.retiring_presenters.drain(..) {
                retired.presenter.destroy(&ctx.device);
            }
            if let Some(buffer) = self.screenshot_buffer.take() {
                alloc.destroy_buffer(buffer);
            }
            for texture in self.retired_atlases.drain(..) {
                texture.destroy(&ctx.device, alloc);
            }
            for frame in &self.frames {
                ctx.device.destroy_fence(frame.fence, None);
                ctx.device.destroy_command_pool(frame.command_pool, None);
            }
            if let Some(presenter) = self.presenter.take() {
                presenter.destroy(&ctx.device);
            }
            self.pass2d.destroy(&ctx.device, alloc);
        }
    }

    pub fn ready(&mut self) -> bool {
        true
    }

    pub fn bind<'a>(
        &'a mut self,
        ctx: &'a RenderContext,
        alloc: &'a mut MemoryAllocator,
    ) -> Renderer<'a> {
        Renderer::from_dmabuf(ctx, alloc, self)
    }

    pub fn frame_counter(&self) -> u64 {
        self.frame_counter
    }

    pub fn window_extent(&self) -> (u32, u32) {
        let extent = self.presenter.as_ref().unwrap().extent();
        (extent.width, extent.height)
    }

    pub fn swapchain_format(&self) -> vk::Format {
        PRESENT_FORMAT
    }

    pub fn scene_viewport_extent(&self, id: ImageId) -> Option<vk::Extent2D> {
        self.viewports
            .iter()
            .find(|v| v.id == id.0)
            .map(|v| v.target.extent)
    }

    pub fn start_present_pacing(&mut self, _notify: Box<dyn Fn() + Send + Sync>) -> bool {
        false
    }

    pub fn set_direct(&mut self, direct: Direct) {
        self.direct = direct;
    }

    fn reclaim_retired_slots(
        &mut self,
        device: &ash::Device,
        alloc: &mut MemoryAllocator,
    ) -> Result<()> {
        let frame_counter = self.frame_counter;
        for (slot, payload, _) in self
            .retiring
            .extract_if(.., |(_, _, safe_at)| frame_counter >= *safe_at)
        {
            self.pass2d.clear_image_at(device, slot);
            unsafe { payload.destroy(device, alloc) };
            self.free_slots.push(slot);
        }
        for retired in self.retiring_presenters.extract_if(.., |retired| {
            frame_counter >= retired.safe_at && retired.presenter.is_all_free()
        }) {
            unsafe { retired.presenter.destroy(device) };
        }
        Ok(())
    }

    fn alloc_ui_slot(&mut self, ctx: &RenderContext, alloc: &mut MemoryAllocator) -> Result<u32> {
        if self.free_slots.is_empty() && self.next_slot >= self.pass2d.capacity() {
            unsafe {
                let _ = ctx.device.device_wait_idle();
            }
            for (slot, payload, _) in self.retiring.drain(..) {
                self.pass2d.clear_image_at(&ctx.device, slot);
                unsafe { payload.destroy(&ctx.device, alloc) };
                self.free_slots.push(slot);
            }
            for retired in self
                .retiring_presenters
                .extract_if(.., |retired| retired.presenter.is_all_free())
            {
                unsafe { retired.presenter.destroy(&ctx.device) };
            }
            if self.free_slots.is_empty() && self.next_slot >= self.pass2d.capacity() {
                let needed = self.next_slot + 1;
                let limit = ctx.physical().max_update_after_bind_sampled_images;
                if needed > limit {
                    crate::bail!(
                        "the UI needs {needed} bindless texture slots, but the device supports at most \
                         {limit} update-after-bind sampled images"
                    );
                }
                let capacity = needed.next_power_of_two().min(limit);
                self.pass2d.grow(&ctx.device, capacity)?;
                for viewport in &self.viewports {
                    self.pass2d.set_image_at(
                        &ctx.device,
                        viewport.slot,
                        viewport.target.color_view,
                    );
                }
                for layer in &self.layers {
                    self.pass2d
                        .set_image_at(&ctx.device, layer.slot, layer.color_view);
                }
            }
        }
        Ok(self.take_slot())
    }

    fn take_slot(&mut self) -> u32 {
        self.free_slots.pop().unwrap_or_else(|| {
            let slot = self.next_slot;
            self.next_slot += 1;
            slot
        })
    }

    fn retire_at(&self) -> u64 {
        self.frame_counter + FRAMES_IN_FLIGHT as u64
    }

    fn reclaim_on_err<T>(&mut self, slot: u32, result: Result<T>) -> Result<T> {
        match result {
            Ok(val) => Ok(val),
            Err(error) => {
                self.free_slots.push(slot);
                Err(error)
            }
        }
    }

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
        let built = RenderTarget::new(&ctx.device, alloc, extent, PRESENT_FORMAT);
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
        let built = RenderTarget::new(&ctx.device, alloc, extent, PRESENT_FORMAT);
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

    pub(crate) fn remove_scene_viewport(&mut self, id: ImageId) {
        if let Some(pos) = self.viewports.iter().position(|v| v.id == id.0) {
            let vp = self.viewports.remove(pos);
            self.pass2d.remove_name(id.0);
            self.retiring
                .push((vp.slot, Retired::Viewport(vp.target), self.retire_at()));
        }
    }

    pub(crate) fn set_scene_viewport_camera(&mut self, id: ImageId, camera_index: usize) {
        if let Some(vp) = self.viewports.iter_mut().find(|v| v.id == id.0)
            && vp.camera_index != camera_index
        {
            vp.camera_index = camera_index;
            vp.needs_render = true;
        }
    }

    pub(crate) fn set_scene_viewport_scene(&mut self, id: ImageId, scene_index: usize) {
        if let Some(vp) = self.viewports.iter_mut().find(|v| v.id == id.0)
            && vp.scene_index != scene_index
        {
            vp.scene_index = scene_index;
            vp.needs_render = true;
        }
    }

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
        let built = Layer::new(&ctx.device, alloc, extent, PRESENT_FORMAT, id, slot);
        let target = self.reclaim_on_err(slot, built)?;
        self.next_layer_id += 1;
        self.pass2d
            .set_image_at(&ctx.device, slot, target.color_view);
        self.pass2d.set_name(id, slot);
        self.layers.push(target);
        Ok(ImageId(id))
    }

    pub(crate) fn resize_layer(
        &mut self,
        ctx: &RenderContext,
        alloc: &mut MemoryAllocator,
        id: ImageId,
        width: u32,
        height: u32,
    ) -> Result<()> {
        let Some(pos) = self.layers.iter().position(|l| l.id == id.0) else {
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
        let replaced =
            self.layers[pos].replace_target(&ctx.device, alloc, extent, PRESENT_FORMAT, slot);
        let (old_slot, old_image, old_view) = self.reclaim_on_err(slot, replaced)?;
        let layer = &mut self.layers[pos];
        layer.slot = slot;
        self.pass2d
            .set_image_at(&ctx.device, slot, layer.color_view);
        self.pass2d.set_name(id.0, slot);
        self.retiring.push((
            old_slot,
            Retired::LayerTarget(old_image, old_view),
            self.retire_at(),
        ));
        Ok(())
    }

    pub(crate) fn set_layer_content(&mut self, id: ImageId, list: DrawList) {
        if let Some(layer) = self.layers.iter_mut().find(|l| l.id == id.0) {
            layer.set_pending(list);
        }
    }

    pub(crate) fn remove_layer(&mut self, id: ImageId) {
        if let Some(pos) = self.layers.iter().position(|l| l.id == id.0) {
            let layer = self.layers.remove(pos);
            self.pass2d.remove_name(id.0);
            self.retiring
                .push((layer.slot, Retired::Layer(layer), self.retire_at()));
        }
    }

    fn ensure_window_depth(
        &mut self,
        ctx: &RenderContext,
        alloc: &mut MemoryAllocator,
    ) -> Result<()> {
        let extent = self.presenter.as_ref().unwrap().extent();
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
                alloc.destroy_image(old.image);
            }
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

        if !matches!(self.direct, Direct::Off) {
            transition(
                &ctx.device,
                command_buffer,
                image,
                vk::ImageAspectFlags::COLOR,
                target.state,
                ResourceState::color_attachment(),
            );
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
            if sub_region {
                begin_color_pass(&ctx.device, command_buffer, view, extent, CLEAR_COLOR, None);
                unsafe { ctx.device.cmd_end_rendering(command_buffer) };
                self.color_self_barrier(ctx, command_buffer, image);
            }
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
                begin_color_pass(&ctx.device, command_buffer, view, extent, CLEAR_COLOR, None);
                unsafe { ctx.device.cmd_end_rendering(command_buffer) };
            }
            self.color_self_barrier(ctx, command_buffer, image);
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

            self.record_layers(ctx, command_buffer);

            self.record_ui(ctx, command_buffer, target, ui_scale);
        }

        Ok(())
    }

    fn color_self_barrier(
        &self,
        ctx: &RenderContext,
        command_buffer: vk::CommandBuffer,
        image: vk::Image,
    ) {
        transition_image(
            &ctx.device,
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

    fn record_layers(&mut self, ctx: &RenderContext, command_buffer: vk::CommandBuffer) {
        let frame_index = self.frame_index;
        for layer in &mut self.layers {
            if !layer.dirty && layer.rendered {
                continue;
            }
            let mut state = ResourceState::undefined();
            transition(
                &ctx.device,
                command_buffer,
                layer.color.handle,
                vk::ImageAspectFlags::COLOR,
                &mut state,
                ResourceState::color_attachment(),
            );
            begin_color_pass(
                &ctx.device,
                command_buffer,
                layer.color_view,
                layer.extent,
                [0.0, 0.0, 0.0, 0.0],
                None,
            );
            self.pass2d.record_frame(
                &ctx.device,
                command_buffer,
                layer.frame(frame_index),
                layer.extent,
                1.0,
            );
            unsafe {
                ctx.device.cmd_end_rendering(command_buffer);
            }
            let mut state = ResourceState::color_attachment();
            transition(
                &ctx.device,
                command_buffer,
                layer.color.handle,
                vk::ImageAspectFlags::COLOR,
                &mut state,
                ResourceState::sampled(),
            );
            layer.dirty = false;
            layer.rendered = true;
        }
    }

    fn record_ui(
        &self,
        ctx: &RenderContext,
        command_buffer: vk::CommandBuffer,
        target: &mut ColorTarget<'_>,
        ui_scale: f32,
    ) {
        let state = ResourceState::color_attachment();
        transition(
            &ctx.device,
            command_buffer,
            target.image,
            vk::ImageAspectFlags::COLOR,
            target.state,
            state,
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
}
