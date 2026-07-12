use crate::{Context, Result, color_subresource_range, create_image_view, vk};

/// The swapchain and everything that has to be rebuilt alongside it (images and
/// their color views). Kept separate from the rest of the renderer so it can be
/// torn down and recreated independently on resize.
pub(crate) struct Swapchain {
    loader: ash::khr::swapchain::Device,
    pub handle: vk::SwapchainKHR,
    pub format: vk::Format,
    pub extent: vk::Extent2D,
    pub images: Vec<vk::Image>,
    pub views: Vec<vk::ImageView>,
    /// Create flags every generation carries (the present-wait2 opt-in bits
    /// when the surface supports it) — rebuilds must keep them, or a wait on
    /// a rebuilt chain would be invalid.
    flags: vk::SwapchainCreateFlagsKHR,
}

impl Swapchain {
    pub(crate) fn new(
        instance: &ash::Instance,
        device: &ash::Device,
        physical: vk::PhysicalDevice,
        surface_loader: &ash::khr::surface::Instance,
        surface: vk::SurfaceKHR,
        extent_hint: vk::Extent2D,
        flags: vk::SwapchainCreateFlagsKHR,
    ) -> Result<Self> {
        let loader = ash::khr::swapchain::Device::load(instance, device);
        let raw = create_swapchain(
            &loader,
            physical,
            surface_loader,
            surface,
            extent_hint,
            vk::SwapchainKHR::null(),
            flags,
        )?;
        let views = create_image_views(device, raw.format, &raw.images)?;
        Ok(Self {
            loader,
            handle: raw.handle,
            format: raw.format,
            extent: raw.extent,
            images: raw.images,
            views,
            flags,
        })
    }

    /// Rebuilds the swapchain in place, reusing the old one to let the driver
    /// transfer resources. Returns the *retired* handle and its image views:
    /// frames in flight may still be rendering into (and the presentation
    /// engine reading from) the old images, so the caller parks them and
    /// frees them once the retire window passes — instead of draining the
    /// whole pipeline with a device-idle wait here, which is what made every
    /// interactive-resize step a visible stall.
    pub(crate) fn recreate(
        &mut self,
        device: &ash::Device,
        physical: vk::PhysicalDevice,
        surface_loader: &ash::khr::surface::Instance,
        surface: vk::SurfaceKHR,
        extent_hint: vk::Extent2D,
    ) -> Result<(vk::SwapchainKHR, Vec<vk::ImageView>)> {
        let raw = create_swapchain(
            &self.loader,
            physical,
            surface_loader,
            surface,
            extent_hint,
            self.handle,
            self.flags,
        )?;
        let views = create_image_views(device, raw.format, &raw.images)?;

        let retired_handle = self.handle;
        let retired_views = std::mem::replace(&mut self.views, views);
        self.handle = raw.handle;
        self.format = raw.format;
        self.extent = raw.extent;
        self.images = raw.images;
        Ok((retired_handle, retired_views))
    }

    pub(crate) fn loader(&self) -> &ash::khr::swapchain::Device {
        &self.loader
    }

    pub(crate) unsafe fn destroy(&mut self, device: &ash::Device) {
        unsafe {
            for view in self.views.drain(..) {
                device.destroy_image_view(view, None);
            }
            self.loader.destroy_swapchain(self.handle, None);
        }
    }
}

struct RawSwapchain {
    handle: vk::SwapchainKHR,
    format: vk::Format,
    extent: vk::Extent2D,
    images: Vec<vk::Image>,
}

fn create_swapchain(
    loader: &ash::khr::swapchain::Device,
    physical: vk::PhysicalDevice,
    surface_loader: &ash::khr::surface::Instance,
    surface: vk::SurfaceKHR,
    extent_hint: vk::Extent2D,
    old_swapchain: vk::SwapchainKHR,
    flags: vk::SwapchainCreateFlagsKHR,
) -> Result<RawSwapchain> {
    let capabilities = unsafe {
        surface_loader
            .get_physical_device_surface_capabilities(physical, surface)
            .context("failed to query Vulkan surface capabilities")?
    };
    let formats = unsafe {
        surface_loader
            .get_physical_device_surface_formats(physical, surface)
            .context("failed to query Vulkan surface formats")?
    };

    let surface_format = choose_surface_format(&formats)?;
    let extent = choose_extent(&capabilities, extent_hint);
    // A swapchain-creation failure is almost always a mismatch between what we request
    // and what the surface advertises; log both at debug so it's diagnosable.
    tracing::debug!(
        usage = format!("{:#x}", capabilities.supported_usage_flags.as_raw()),
        composite_alpha = format!("{:#x}", capabilities.supported_composite_alpha.as_raw()),
        min = capabilities.min_image_count,
        max = capabilities.max_image_count,
        format = surface_format.format.as_raw(),
        color_space = surface_format.color_space.as_raw(),
        flags = format!("{:#x}", flags.as_raw()),
        extent_w = extent.width,
        extent_h = extent.height,
        "swapchain surface capabilities + chosen config"
    );

    // Triple buffering, or whatever floor the driver demands — *not*
    // `min + 1`: with FRAMES_IN_FLIGHT = 2, three images keep FIFO from
    // starving the CPU, and every image past that is a whole frame of input
    // latency plus another window-sized buffer to drain on each resize
    // rebuild. Mesa's Wayland WSI already reports a minimum of 4 (its
    // MAILBOX implementation needs them), so `min + 1` was quietly running
    // five deep there.
    let mut image_count = capabilities.min_image_count.max(3);
    if capabilities.max_image_count != 0 {
        image_count = image_count.min(capabilities.max_image_count);
    }

    // COLOR_ATTACHMENT is spec-guaranteed; TRANSFER_SRC (a rendered frame copied out
    // for screenshots) only if the surface advertises it — some WSIs (notably wine's)
    // report a swapchain usage set without it, and requesting an unsupported usage fails
    // creation with VK_ERROR_INITIALIZATION_FAILED.
    let mut image_usage = vk::ImageUsageFlags::COLOR_ATTACHMENT;
    if capabilities
        .supported_usage_flags
        .contains(vk::ImageUsageFlags::TRANSFER_SRC)
    {
        image_usage |= vk::ImageUsageFlags::TRANSFER_SRC;
    } else {
        tracing::warn!("surface lacks TRANSFER_SRC swapchain usage; screenshots unavailable");
    }

    let mut composite_alpha = vk::CompositeAlphaFlagsKHR::OPAQUE;
    if !capabilities
        .supported_composite_alpha
        .contains(vk::CompositeAlphaFlagsKHR::OPAQUE)
    {
        if capabilities
            .supported_composite_alpha
            .contains(vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED)
        {
            composite_alpha = vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED;
        } else if capabilities
            .supported_composite_alpha
            .contains(vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED)
        {
            composite_alpha = vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED;
        } else {
            composite_alpha = vk::CompositeAlphaFlagsKHR::INHERIT;
        }
    }

    let info = vk::SwapchainCreateInfoKHR::default()
        .flags(flags)
        .surface(surface)
        .min_image_count(image_count)
        .image_format(surface_format.format)
        .image_color_space(surface_format.color_space)
        .image_extent(extent)
        .image_array_layers(1)
        .image_usage(image_usage)
        .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
        .pre_transform(capabilities.current_transform)
        .composite_alpha(composite_alpha)
        // FIFO — vsync. The only mode Vulkan guarantees, and the right one for
        // an on-demand UI: presentation blocks at the display rate, so a
        // continuous animation paces itself to the refresh rate instead of
        // spinning the render loop unthrottled (MAILBOX re-renders at full
        // speed, burning CPU/GPU on frames that are mostly dropped). If a
        // latency-critical mode is ever needed (a shipped game), make it a
        // per-window renderer option rather than a global preference.
        .present_mode(vk::PresentModeKHR::FIFO)
        .clipped(true)
        .old_swapchain(old_swapchain);

    let handle = unsafe {
        loader
            .create_swapchain(&info, None)
            .context("failed to create the Vulkan swapchain")?
    };
    let images = unsafe {
        loader
            .get_swapchain_images(handle)
            .context("failed to retrieve Vulkan swapchain images")?
    };

    Ok(RawSwapchain {
        handle,
        format: surface_format.format,
        extent,
        images,
    })
}

fn create_image_views(
    device: &ash::Device,
    format: vk::Format,
    images: &[vk::Image],
) -> Result<Vec<vk::ImageView>> {
    images
        .iter()
        .map(|&image| create_image_view(device, image, format, color_subresource_range()))
        .collect()
}

fn choose_surface_format(formats: &[vk::SurfaceFormatKHR]) -> Result<vk::SurfaceFormatKHR> {
    let preferred = formats.iter().copied().find(|format| {
        format.format == vk::Format::B8G8R8A8_SRGB
            && format.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
    });
    if let Some(format) = preferred {
        return Ok(format);
    }
    let fallback = formats
        .first()
        .copied()
        .context("Vulkan surface reported no supported formats")?;
    tracing::info!(
        format = fallback.format.as_raw(),
        color_space = fallback.color_space.as_raw(),
        "surface does not offer B8G8R8A8_SRGB; using its first reported format \
         (gamma may differ; screenshots are skipped on undecodable formats)"
    );
    Ok(fallback)
}

fn choose_extent(capabilities: &vk::SurfaceCapabilitiesKHR, hint: vk::Extent2D) -> vk::Extent2D {
    if capabilities.current_extent.width != u32::MAX {
        return capabilities.current_extent;
    }
    vk::Extent2D {
        width: hint.width.clamp(
            capabilities.min_image_extent.width,
            capabilities.max_image_extent.width,
        ),
        height: hint.height.clamp(
            capabilities.min_image_extent.height,
            capabilities.max_image_extent.height,
        ),
    }
}
