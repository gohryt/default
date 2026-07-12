use crate::{Buffer, Context, Device, Image, MemoryAllocator, MemoryUsage, Result, vk};

/// A single-layer subresource range over `level_count` mips from `base_mip` —
/// the shape of every 2D image the renderer creates, views, and transitions.
pub(crate) fn subresource_range(
    aspect: vk::ImageAspectFlags,
    base_mip: u32,
    level_count: u32,
) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default()
        .aspect_mask(aspect)
        .base_mip_level(base_mip)
        .level_count(level_count)
        .layer_count(1)
}

/// The full-color subresource range (single mip, single layer) shared by every
/// 2D color image the renderer creates, views, and transitions.
pub(crate) fn color_subresource_range() -> vk::ImageSubresourceRange {
    subresource_range(vk::ImageAspectFlags::COLOR, 0, 1)
}

/// Creates a 2D image view over `range` — the one view constructor every
/// owner of a 2D image (textures, render targets, layers, the swapchain)
/// shares.
pub(crate) fn create_image_view(
    device: &ash::Device,
    image: vk::Image,
    format: vk::Format,
    range: vk::ImageSubresourceRange,
) -> Result<vk::ImageView> {
    let info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(format)
        .subresource_range(range);
    unsafe {
        device
            .create_image_view(&info, None)
            .context("failed to create an image view")
    }
}

/// Creates a cube image view (6 array layers, one mip) over `image`.
pub(crate) fn create_cube_image_view(
    device: &ash::Device,
    image: vk::Image,
    format: vk::Format,
) -> Result<vk::ImageView> {
    let range = vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .base_mip_level(0)
        .level_count(1)
        .base_array_layer(0)
        .layer_count(6);
    let info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::CUBE)
        .format(format)
        .subresource_range(range);
    unsafe {
        device
            .create_image_view(&info, None)
            .context("failed to create a cube image view")
    }
}

/// Allocates a sampled color-attachment image at `extent` with its matching
/// view — the offscreen color target shared by 2D [`Layer`]s and the 3D
/// viewport's [`RenderTarget`]. Unwinds the image if the view fails
/// (`destroy_image` consumes the `Image`, so clean up by value).
pub(crate) fn create_sampled_color_target(
    device: &ash::Device,
    allocator: &mut MemoryAllocator,
    extent: vk::Extent2D,
    color_format: vk::Format,
) -> Result<(Image, vk::ImageView)> {
    let color = allocator.create_image(
        extent.width,
        extent.height,
        1,
        color_format,
        vk::ImageUsageFlags::COLOR_ATTACHMENT
            | vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::TRANSFER_SRC,
        MemoryUsage::GpuOnly,
        // A render target / layer is large, hot every frame, and recreated on
        // resize — a dedicated allocation avoids fragmenting the pooled blocks.
        true,
    )?;
    match create_image_view(
        device,
        color.handle,
        color_format,
        color_subresource_range(),
    ) {
        Ok(view) => Ok((color, view)),
        Err(error) => {
            allocator.destroy_image(color);
            Err(error)
        }
    }
}

/// Records a synchronization2 image layout transition over `range`.
#[expect(
    clippy::too_many_arguments,
    reason = "thin synchronization2 image-barrier wrapper mirrors VkImageMemoryBarrier2 fields"
)]
pub(crate) fn transition_image(
    device: &Device,
    command_buffer: vk::CommandBuffer,
    image: vk::Image,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    src_stage: vk::PipelineStageFlags2,
    src_access: vk::AccessFlags2,
    dst_stage: vk::PipelineStageFlags2,
    dst_access: vk::AccessFlags2,
    range: vk::ImageSubresourceRange,
) {
    let barriers = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(src_stage)
        .src_access_mask(src_access)
        .dst_stage_mask(dst_stage)
        .dst_access_mask(dst_access)
        .old_layout(old_layout)
        .new_layout(new_layout)
        .image(image)
        .subresource_range(range)];
    let dependency = vk::DependencyInfo::default().image_memory_barriers(&barriers);
    unsafe {
        device.cmd_pipeline_barrier2(command_buffer, &dependency);
    }
}

/// A batched resource upload: any number of staging copies recorded into one
/// transient command buffer and submitted in a single queue round-trip, instead of
/// a submit + fence wait per resource (a scene with hundreds of textures was
/// dominated by per-resource round-trips). [`stage`](Self::stage) buffers stay
/// alive until the copies execute.
///
/// Lifecycle: [`begin`](Self::begin) → record (`stage` + commands on
/// [`cmd`](Self::cmd), optionally [`flush`](Self::flush)ing to bound peak staging
/// memory) → `finish`. On a recording error [`abort`](Self::abort) instead, so the
/// pool and buffers are reclaimed without submitting half-recorded work.
pub struct UploadBatch {
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    /// Staging buffers referenced by recorded copies; freed only after the
    /// submission they feed has been fence-waited.
    staging: Vec<Buffer>,
    staged_bytes: vk::DeviceSize,
}

impl UploadBatch {
    /// Creates the transient pool/command buffer/fence and begins recording.
    pub fn begin(device: &ash::Device, queue_family_index: u32) -> Result<Self> {
        let pool_info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::TRANSIENT)
            .queue_family_index(queue_family_index);
        let pool = unsafe {
            device
                .create_command_pool(&pool_info, None)
                .context("failed to create the upload command pool")?
        };

        // Unwind the pool (which also frees the buffer) if a later step fails.
        let built = (|| {
            let alloc_info = vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            let cmd = unsafe {
                device
                    .allocate_command_buffers(&alloc_info)
                    .context("failed to allocate the upload command buffer")?[0]
            };
            let fence = unsafe {
                device
                    .create_fence(&vk::FenceCreateInfo::default(), None)
                    .context("failed to create the upload fence")?
            };
            let begin_info = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            if let Err(error) = unsafe { device.begin_command_buffer(cmd, &begin_info) } {
                unsafe { device.destroy_fence(fence, None) };
                return Err(
                    anyhow::Error::from(error).context("failed to begin the upload command buffer")
                );
            }
            Ok((cmd, fence))
        })();
        let (cmd, fence) = match built {
            Ok(pair) => pair,
            Err(error) => {
                unsafe { device.destroy_command_pool(pool, None) };
                return Err(error);
            }
        };

        Ok(Self {
            pool,
            cmd,
            fence,
            staging: Vec::new(),
            staged_bytes: 0,
        })
    }

    /// The command buffer upload commands are recorded into.
    pub fn cmd(&self) -> vk::CommandBuffer {
        self.cmd
    }

    /// Creates a host-visible staging buffer filled with `bytes` and returns
    /// its handle for copy commands. The buffer is owned by the batch and
    /// freed after the submission that reads it completes.
    pub fn stage(&mut self, allocator: &mut MemoryAllocator, bytes: &[u8]) -> Result<vk::Buffer> {
        let mut staging = allocator.create_buffer(
            bytes.len().max(1) as vk::DeviceSize,
            vk::BufferUsageFlags::TRANSFER_SRC,
            MemoryUsage::Upload,
        )?;
        staging
            .allocation
            .mapped_slice_mut()
            .context("staging buffer was not host-visible")?[..bytes.len()]
            .write_copy_of_slice(bytes);
        let handle = staging.handle;
        self.staged_bytes += staging.allocation.size;
        self.staging.push(staging);
        Ok(handle)
    }

    /// Total bytes currently held in staging — the caller's signal to
    /// [`flush`](Self::flush) and bound peak memory on a large upload.
    pub fn staged_bytes(&self) -> vk::DeviceSize {
        self.staged_bytes
    }

    /// Submits everything recorded so far, waits for it, frees the staging
    /// buffers, and re-begins recording — bounding peak staging memory while
    /// the batch keeps accepting work.
    pub fn flush(
        &mut self,
        device: &Device,
        queue: &crate::SharedQueue,
        allocator: &mut MemoryAllocator,
    ) -> Result<()> {
        self.submit_and_wait(device, queue)?;
        self.release_staging(allocator);
        unsafe {
            device
                .reset_fences(&[self.fence])
                .context("failed to reset the upload fence")?;
            device
                .reset_command_pool(self.pool, vk::CommandPoolResetFlags::empty())
                .context("failed to reset the upload command pool")?;
            let begin_info = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            device
                .begin_command_buffer(self.cmd, &begin_info)
                .context("failed to re-begin the upload command buffer")?;
        }
        Ok(())
    }

    /// Submits the remaining work, waits for it, and releases every resource.
    pub(crate) fn finish(
        mut self,
        device: &Device,
        queue: &crate::SharedQueue,
        allocator: &mut MemoryAllocator,
    ) -> Result<()> {
        let result = self.submit_and_wait(device, queue);
        self.release_staging(allocator);
        self.destroy(device);
        result
    }

    /// Discards the batch without submitting — for a recording error, where
    /// half-recorded copies must not reach the GPU. Frees the staging buffers
    /// and the pool; resources the caller created for the batch to fill are
    /// the caller's to clean up.
    pub fn abort(mut self, device: &ash::Device, allocator: &mut MemoryAllocator) {
        self.release_staging(allocator);
        self.destroy(device);
    }

    /// Ends recording and submits the batch, signaling `fence`
    /// when it completes — **without waiting**. The caller keeps the batch alive
    /// (its fence guards the staging buffers) and polls
    /// `is_signalled`; once signalled it
    /// `reclaim`s. The non-blocking counterpart of
    /// `finish`, for streaming uploads that must not stall the
    /// render thread on a fence.
    pub fn submit(&mut self, device: &Device, queue: &crate::SharedQueue) -> Result<()> {
        unsafe {
            device
                .end_command_buffer(self.cmd)
                .context("failed to end the upload command buffer")?;
            let command_buffer_infos =
                [vk::CommandBufferSubmitInfo::default().command_buffer(self.cmd)];
            let submits = [vk::SubmitInfo2::default().command_buffer_infos(&command_buffer_infos)];
            queue.submit2(device, &submits, self.fence)?;
        }
        Ok(())
    }

    /// Whether the submitted batch has completed on the GPU — polled each frame
    /// by a streaming upload before it promotes the uploaded resources and
    /// [`reclaim`](Self::reclaim)s. A treat-as-done on a query error keeps a
    /// lost fence from pinning the staging forever (the device is already lost).
    pub fn is_signalled(&self, device: &ash::Device) -> bool {
        unsafe { device.get_fence_status(self.fence) }.unwrap_or(true)
    }

    /// Blocks until the submitted batch completes — the bounded fallback for a
    /// caller that must reclaim a still-in-flight streaming upload now (a scene
    /// swap mid-stream), rather than poll [`is_signalled`](Self::is_signalled).
    pub fn wait(&self, device: &ash::Device) -> Result<()> {
        unsafe {
            device
                .wait_for_fences(&[self.fence], true, u64::MAX)
                .context("failed to wait for the streaming upload batch")?;
        }
        Ok(())
    }

    /// Frees the staging buffers and the pool of a batch that has finished (its
    /// fence signalled). The post-[`submit`](Self::submit) cleanup, paired with
    /// [`is_signalled`](Self::is_signalled) — must not be called while the GPU
    /// may still read the staging.
    pub fn reclaim(mut self, device: &ash::Device, allocator: &mut MemoryAllocator) {
        self.release_staging(allocator);
        self.destroy(device);
    }

    fn submit_and_wait(&mut self, device: &Device, queue: &crate::SharedQueue) -> Result<()> {
        self.submit(device, queue)?;
        unsafe {
            device
                .wait_for_fences(&[self.fence], true, u64::MAX)
                .context("failed to wait for the upload batch")?;
        }
        Ok(())
    }

    fn release_staging(&mut self, allocator: &mut MemoryAllocator) {
        self.staged_bytes = 0;
        for buffer in self.staging.drain(..) {
            allocator.destroy_buffer(buffer);
        }
    }

    fn destroy(&mut self, device: &ash::Device) {
        unsafe {
            device.destroy_fence(self.fence, None);
            // Destroying the pool frees its command buffer.
            device.destroy_command_pool(self.pool, None);
        }
    }
}
