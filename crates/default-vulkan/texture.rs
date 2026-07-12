use crate::{
    Device, Image, MemoryAllocator, MemoryUsage, Result, UploadBatch, bail, create_cube_image_view,
    create_image_view, subresource_range, transition_image, vk,
};

/// A sampled 2D texture: a device-local image and its view. UI uses a
/// single-channel R8 coverage atlas; the scene uses RGBA8 sRGB diffuse maps.
pub struct Texture {
    image: Image,
    pub view: vk::ImageView,
}

impl Texture {
    /// Uploads `bytes` (tightly packed) into a new device-local sampled image of
    /// `format` via a staging buffer and a one-off fence-waited submit. For one-shot
    /// resources (the UI atlas `R8_UNORM`, the bindless placeholder `R8G8B8A8_UNORM`
    /// — RGBA so an R8 texel sampled as RGBA doesn't decode to red); bulk uploads
    /// record into a shared [`UploadBatch`] via
    /// [`record_rgba8_srgb`](Self::record_rgba8_srgb) instead.
    #[expect(
        clippy::too_many_arguments,
        reason = "thin one-shot wrapper threads the upload context, dimensions, and format"
    )]
    pub fn upload(
        device: &Device,
        allocator: &mut MemoryAllocator,
        queue: &crate::SharedQueue,
        queue_family_index: u32,
        bytes: &[u8],
        width: u32,
        height: u32,
        format: vk::Format,
    ) -> Result<Self> {
        let mut batch = UploadBatch::begin(device, queue_family_index)?;
        match Self::record_upload(
            device, allocator, &mut batch, bytes, width, height, format, false,
        ) {
            Ok(texture) => match batch.finish(device, queue, allocator) {
                Ok(()) => Ok(texture),
                Err(error) => {
                    // The copy never executed; the image holds garbage.
                    unsafe { texture.destroy(device, allocator) };
                    Err(error)
                }
            },
            Err(error) => {
                batch.abort(device, allocator);
                Err(error)
            }
        }
    }

    /// Records the upload of `bytes` (tightly packed RGBA8, `width * height *
    /// 4`, sRGB) into `batch`: a new device-local sampled image, valid once
    /// the batch is submitted. `mip` generates a full blit-built mip chain —
    /// pass the device's `rgba8_srgb_blit_mips` capability, since the blits
    /// need optional format features.
    pub fn record_rgba8_srgb(
        device: &Device,
        allocator: &mut MemoryAllocator,
        batch: &mut UploadBatch,
        bytes: &[u8],
        width: u32,
        height: u32,
        mip: bool,
    ) -> Result<Self> {
        Self::record_upload(
            device,
            allocator,
            batch,
            bytes,
            width,
            height,
            vk::Format::R8G8B8A8_SRGB,
            mip,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "thin staging-upload helper threads the upload context, dimensions, format, and mip flag"
    )]
    fn record_upload(
        device: &Device,
        allocator: &mut MemoryAllocator,
        batch: &mut UploadBatch,
        bytes: &[u8],
        width: u32,
        height: u32,
        format: vk::Format,
        mip: bool,
    ) -> Result<Self> {
        // The copy below reads `width * height * texel` bytes from the staging
        // buffer (tightly packed). Reject mis-sized data here — a truncated or
        // garbled source would otherwise make the GPU read past the buffer.
        if width == 0 || height == 0 {
            bail!("texture dimensions must be non-zero, got {width}x{height}");
        }
        let texel: u64 = match format {
            vk::Format::R8_UNORM => 1,
            vk::Format::R8G8B8A8_SRGB | vk::Format::R8G8B8A8_UNORM => 4,
            other => bail!("unsupported texture upload format {}", other.as_raw()),
        };
        let expected = u64::from(width) * u64::from(height) * texel;
        if bytes.len() as u64 != expected {
            bail!(
                "texture data is {} bytes, but a {width}x{height} image of format {} needs {expected}",
                bytes.len(),
                format.as_raw()
            );
        }
        let mip_levels = if mip { mip_levels(width, height) } else { 1 };
        // A mip chain is generated on the GPU by blitting each level down, so the
        // image is also a transfer source.
        let mut usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST;
        if mip_levels > 1 {
            usage |= vk::ImageUsageFlags::TRANSFER_SRC;
        }
        let image = allocator.create_image(
            width,
            height,
            mip_levels,
            format,
            usage,
            MemoryUsage::GpuOnly,
            // A texture sub-allocates from a shared image block.
            false,
        )?;

        let upload = Self::record_staged_copy(
            device, allocator, batch, &image, bytes, width, height, mip_levels,
        );
        if let Err(error) = upload {
            allocator.destroy_image(image);
            return Err(error);
        }

        let view = match create_image_view(
            device,
            image.handle,
            format,
            subresource_range(vk::ImageAspectFlags::COLOR, 0, mip_levels),
        ) {
            Ok(view) => view,
            Err(error) => {
                allocator.destroy_image(image);
                return Err(error);
            }
        };
        Ok(Self { image, view })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "thin staging-upload helper threads the upload context, image dimensions, and mip count"
    )]
    fn record_staged_copy(
        device: &Device,
        allocator: &mut MemoryAllocator,
        batch: &mut UploadBatch,
        image: &Image,
        bytes: &[u8],
        width: u32,
        height: u32,
        mip_levels: u32,
    ) -> Result<()> {
        let staging = batch.stage(allocator, bytes)?;
        let cmd = batch.cmd();

        let copy = vk::BufferImageCopy::default()
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .layer_count(1),
            )
            .image_extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            });

        // Every level starts undefined → transfer-dst; level 0 receives the
        // uploaded pixels, the rest are filled by blitting down the chain.
        transition_image(
            device,
            cmd,
            image.handle,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::PipelineStageFlags2::NONE,
            vk::AccessFlags2::NONE,
            vk::PipelineStageFlags2::ALL_TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
            subresource_range(vk::ImageAspectFlags::COLOR, 0, mip_levels),
        );
        unsafe {
            device.cmd_copy_buffer_to_image(
                cmd,
                staging,
                image.handle,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[copy],
            );
        }

        // Generate the mip chain: blit level i-1 → level i at half size, then
        // retire level i-1 to shader-read.
        let (mut mip_w, mut mip_h) = (width, height);
        for level in 1..mip_levels {
            transition_image(
                device,
                cmd,
                image.handle,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::PipelineStageFlags2::ALL_TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::BLIT,
                vk::AccessFlags2::TRANSFER_READ,
                subresource_range(vk::ImageAspectFlags::COLOR, level - 1, 1),
            );
            let (src_w, src_h) = (mip_w, mip_h);
            mip_w = (mip_w / 2).max(1);
            mip_h = (mip_h / 2).max(1);
            let blit = vk::ImageBlit::default()
                .src_subresource(mip_layers(level - 1))
                .src_offsets(offsets(src_w, src_h))
                .dst_subresource(mip_layers(level))
                .dst_offsets(offsets(mip_w, mip_h));
            unsafe {
                device.cmd_blit_image(
                    cmd,
                    image.handle,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    image.handle,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[blit],
                    vk::Filter::LINEAR,
                );
            }
            transition_image(
                device,
                cmd,
                image.handle,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::BLIT,
                vk::AccessFlags2::TRANSFER_READ,
                vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_READ,
                subresource_range(vk::ImageAspectFlags::COLOR, level - 1, 1),
            );
        }
        // The last level is still transfer-dst (it was only ever written).
        transition_image(
            device,
            cmd,
            image.handle,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::PipelineStageFlags2::ALL_TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
            vk::PipelineStageFlags2::FRAGMENT_SHADER,
            vk::AccessFlags2::SHADER_READ,
            subresource_range(vk::ImageAspectFlags::COLOR, mip_levels - 1, 1),
        );
        Ok(())
    }

    /// Uploads a solid-colour 1×1 cube map (all six faces `face`) as an
    /// `R8G8B8A8_SRGB` cube image with a cube view. The material pass binds this
    /// as the fallback for samplers a shader declares as cube (e.g. a water
    /// effect's environment slot) but the draw doesn't supply.
    pub fn upload_cube(
        device: &Device,
        allocator: &mut MemoryAllocator,
        queue: &crate::SharedQueue,
        queue_family_index: u32,
        face: [u8; 4],
    ) -> Result<Self> {
        let format = vk::Format::R8G8B8A8_SRGB;
        let image = allocator.create_cube_image(
            1,
            1,
            format,
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
            MemoryUsage::GpuOnly,
        )?;
        // Six contiguous 1×1 texels, one per cube face.
        let bytes: Vec<u8> = face.iter().copied().cycle().take(6 * 4).collect();
        let cube_range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .base_mip_level(0)
            .level_count(1)
            .base_array_layer(0)
            .layer_count(6);

        let mut batch = match UploadBatch::begin(device, queue_family_index) {
            Ok(batch) => batch,
            Err(error) => {
                allocator.destroy_image(image);
                return Err(error);
            }
        };
        let record = (|| -> Result<()> {
            let staging = batch.stage(allocator, &bytes)?;
            let cmd = batch.cmd();
            transition_image(
                device,
                cmd,
                image.handle,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::PipelineStageFlags2::NONE,
                vk::AccessFlags2::NONE,
                vk::PipelineStageFlags2::ALL_TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                cube_range,
            );
            let copy = vk::BufferImageCopy::default()
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .base_array_layer(0)
                        .layer_count(6),
                )
                .image_extent(vk::Extent3D {
                    width: 1,
                    height: 1,
                    depth: 1,
                });
            unsafe {
                device.cmd_copy_buffer_to_image(
                    cmd,
                    staging,
                    image.handle,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[copy],
                );
            }
            transition_image(
                device,
                cmd,
                image.handle,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::ALL_TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_READ,
                cube_range,
            );
            Ok(())
        })();
        if let Err(error) = record {
            batch.abort(device, allocator);
            allocator.destroy_image(image);
            return Err(error);
        }
        if let Err(error) = batch.finish(device, queue, allocator) {
            allocator.destroy_image(image);
            return Err(error);
        }

        match create_cube_image_view(device, image.handle, format) {
            Ok(view) => Ok(Self { image, view }),
            Err(error) => {
                allocator.destroy_image(image);
                Err(error)
            }
        }
    }

    /// Destroys the image view and frees the image's memory.
    ///
    /// # Safety
    /// The caller must ensure the texture is no longer referenced by any
    /// in-flight GPU work, and that `device`/`allocator` are the ones it was
    /// created with.
    pub unsafe fn destroy(self, device: &ash::Device, allocator: &mut MemoryAllocator) {
        unsafe { device.destroy_image_view(self.view, None) };
        allocator.destroy_image(self.image);
    }
}

/// Number of mip levels for a `width × height` image: a full chain down to 1×1.
fn mip_levels(width: u32, height: u32) -> u32 {
    32 - width.max(height).max(1).leading_zeros()
}

/// The color subresource for a single mip `level`.
fn mip_layers(level: u32) -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .mip_level(level)
        .layer_count(1)
}

/// Blit `[(0,0)..(w,h)]` offset pair for a mip level.
fn offsets(w: u32, h: u32) -> [vk::Offset3D; 2] {
    [
        vk::Offset3D { x: 0, y: 0, z: 0 },
        vk::Offset3D {
            x: w as i32,
            y: h as i32,
            z: 1,
        },
    ]
}
