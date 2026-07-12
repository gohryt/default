use std::ffi::CStr;

use crate::{
    Context, InstanceCaps, REQUIRED_API_VERSION, Result,
    vk::{self, TaggedStructure},
};

#[derive(Clone)]
pub struct Device {
    pub handle: ash::Device,
    #[cfg(feature = "vulkan-1-1")]
    pub dynamic_rendering: ash::khr::dynamic_rendering::Device,
    #[cfg(feature = "vulkan-1-1")]
    pub synchronization2: ash::khr::synchronization2::Device,
}

impl std::ops::Deref for Device {
    type Target = ash::Device;
    fn deref(&self) -> &Self::Target {
        &self.handle
    }
}

impl Device {
    /// # Safety
    ///
    /// `command_buffer` must be valid and recording; every pointer reachable from
    /// `rendering_info` must remain valid for the duration of the call.
    #[cfg(feature = "vulkan-1-1")]
    #[inline(always)]
    pub unsafe fn cmd_begin_rendering(
        &self,
        command_buffer: vk::CommandBuffer,
        rendering_info: &vk::RenderingInfo,
    ) {
        unsafe {
            self.dynamic_rendering
                .cmd_begin_rendering(command_buffer, rendering_info);
        }
    }

    /// # Safety
    ///
    /// `command_buffer` must be valid and recording; every pointer reachable from
    /// `rendering_info` must remain valid for the duration of the call.
    #[cfg(not(feature = "vulkan-1-1"))]
    #[inline(always)]
    pub unsafe fn cmd_begin_rendering(
        &self,
        command_buffer: vk::CommandBuffer,
        rendering_info: &vk::RenderingInfo,
    ) {
        unsafe {
            self.handle
                .cmd_begin_rendering(command_buffer, rendering_info);
        }
    }

    /// # Safety
    ///
    /// `command_buffer` must be valid, recording, and inside a dynamic rendering instance.
    #[cfg(feature = "vulkan-1-1")]
    #[inline(always)]
    pub unsafe fn cmd_end_rendering(&self, command_buffer: vk::CommandBuffer) {
        unsafe {
            self.dynamic_rendering.cmd_end_rendering(command_buffer);
        }
    }

    /// # Safety
    ///
    /// `command_buffer` must be valid, recording, and inside a dynamic rendering instance.
    #[cfg(not(feature = "vulkan-1-1"))]
    #[inline(always)]
    pub unsafe fn cmd_end_rendering(&self, command_buffer: vk::CommandBuffer) {
        unsafe {
            self.handle.cmd_end_rendering(command_buffer);
        }
    }

    /// # Safety
    ///
    /// `command_buffer` must be valid and recording; resources referenced by
    /// `dependency_info` must be alive and externally synchronized as Vulkan requires.
    #[cfg(feature = "vulkan-1-1")]
    #[inline(always)]
    pub unsafe fn cmd_pipeline_barrier2(
        &self,
        command_buffer: vk::CommandBuffer,
        dependency_info: &vk::DependencyInfo,
    ) {
        unsafe {
            self.synchronization2
                .cmd_pipeline_barrier2(command_buffer, dependency_info);
        }
    }

    /// # Safety
    ///
    /// `command_buffer` must be valid and recording; resources referenced by
    /// `dependency_info` must be alive and externally synchronized as Vulkan requires.
    #[cfg(not(feature = "vulkan-1-1"))]
    #[inline(always)]
    pub unsafe fn cmd_pipeline_barrier2(
        &self,
        command_buffer: vk::CommandBuffer,
        dependency_info: &vk::DependencyInfo,
    ) {
        unsafe {
            self.handle
                .cmd_pipeline_barrier2(command_buffer, dependency_info);
        }
    }

    /// # Safety
    ///
    /// `queue`, command buffers in `submits`, and `fence` must be valid and obey Vulkan's
    /// lifetime and external-synchronization rules.
    #[cfg(feature = "vulkan-1-1")]
    #[inline(always)]
    pub unsafe fn queue_submit2(
        &self,
        queue: vk::Queue,
        submits: &[vk::SubmitInfo2],
        fence: vk::Fence,
    ) -> Result<(), vk::Result> {
        unsafe { self.synchronization2.queue_submit2(queue, submits, fence) }
    }

    /// # Safety
    ///
    /// `queue`, command buffers in `submits`, and `fence` must be valid and obey Vulkan's
    /// lifetime and external-synchronization rules.
    #[cfg(not(feature = "vulkan-1-1"))]
    #[inline(always)]
    pub unsafe fn queue_submit2(
        &self,
        queue: vk::Queue,
        submits: &[vk::SubmitInfo2],
        fence: vk::Fence,
    ) -> Result<(), vk::Result> {
        unsafe { self.handle.queue_submit2(queue, submits, fence) }
    }
}

/// A chosen physical device together with the queue family that supports both
/// graphics and presentation to our surface.
pub(crate) struct PhysicalDevice {
    pub handle: vk::PhysicalDevice,
    pub queue_family_index: u32,
    /// The device's `maxSamplerAnisotropy` limit when the `samplerAnisotropy`
    /// feature is supported, else `1.0` (no anisotropic filtering). The scene
    /// sampler clamps its requested ratio to this so grazing surfaces stay sharp
    /// without exceeding what the hardware allows.
    pub max_sampler_anisotropy: f32,
    /// How many plain sampled-image descriptors one set/stage may hold (the min
    /// of the per-stage and per-set limits). The scene's bindless texture array
    /// grows to the scene's actual texture count, bounded only by this — a
    /// hardware ceiling, not a policy one.
    pub max_sampled_images: u32,
    /// Same, for update-after-bind descriptors — the UI's bindless array (its
    /// slots are rebound at runtime, so the update-after-bind limits apply).
    pub max_update_after_bind_sampled_images: u32,
    /// `maxImageDimension2D` — the hard ceiling on any 2D texture dimension.
    /// Exported so hosts can raise their own dynamic caps (the UI font atlas
    /// defaults to the guaranteed minimum) to the device's real limit.
    pub max_image_dimension_2d: u32,
    /// Whether `R8G8B8A8_SRGB` optimal-tiling images support linear-filtered
    /// blits — the mip-generation path. Universally true in practice, but a
    /// format feature the spec does not guarantee; without it scene textures
    /// upload with a single mip level instead of tripping validation.
    pub rgba8_srgb_blit_mips: bool,
    /// The swapchain-maintenance1 extension to enable (KHR, or its EXT
    /// predecessor), when the instance and device support it. Its present
    /// fences are the only correct way to learn the presentation engine is
    /// done with a retired swapchain — the renderer then rebuilds a swapchain
    /// without a device-idle wait (the stall that froze interactive resizes).
    /// `None` falls back to the classic idle-wait rebuild.
    pub swapchain_maintenance1: Option<&'static CStr>,
    /// Whether `VK_KHR_present_id2` + `VK_KHR_present_wait2` are supported
    /// (extensions listed, both feature bits reported, and the instance has
    /// `get_surface_capabilities2` for the mandatory per-surface query).
    /// Powers display-event frame pacing on platforms without a native
    /// signal (Win32; Wayland prefers its frame callbacks): presents are
    /// tagged with ids and a pacer thread waits for them to *show* — see
    /// `WindowRenderer::start_present_pacing`.
    pub present_wait2: bool,
    /// Whether `VK_EXT_memory_priority` is supported (extension listed + feature
    /// bit). Lets the allocator hint which allocations the driver should keep
    /// resident under memory pressure (render targets, the atlas) versus evict
    /// first (staging) — see [`MemoryAllocator`](crate::MemoryAllocator).
    pub memory_priority: bool,
    /// Whether `VK_EXT_memory_budget` is supported (a device extension read back
    /// through `vkGetPhysicalDeviceMemoryProperties2`). Lets the allocator size
    /// blocks against the driver's live per-heap budget rather than
    /// overcommitting — important on shared-memory and low-VRAM devices.
    pub memory_budget: bool,
    /// Whether all the dmabuf-export extensions (`VK_KHR_external_memory_fd`,
    /// `VK_EXT_external_memory_dma_buf`, `VK_EXT_image_drm_format_modifier`,
    /// `VK_EXT_queue_family_foreign`) are present — the prerequisite for presenting to a Wayland
    /// surface as a dmabuf instead of a swapchain (see [`dmabuf`](crate::dmabuf)).
    #[cfg(target_os = "linux")]
    pub dmabuf_export: bool,
}

/// Picks the best Vulkan 1.4 capable device that can present to `surface`,
/// preferring discrete GPUs. `caps` reports which optional instance
/// extensions were enabled — the prerequisites for the device-side
/// swapchain-maintenance1 present fences and the present-wait2 pacer.
pub(crate) fn select_physical_device(
    instance: &ash::Instance,
    surface_loader: &ash::khr::surface::Instance,
    surface: vk::SurfaceKHR,
    caps: &InstanceCaps,
) -> Result<PhysicalDevice> {
    let devices = unsafe {
        instance
            .enumerate_physical_devices()
            .context("failed to enumerate Vulkan physical devices")?
    };

    let mut best: Option<(u32, PhysicalDevice)> = None;
    let mut reports = Vec::new();
    for handle in devices {
        let properties = unsafe { instance.get_physical_device_properties(handle) };
        if properties.api_version < REQUIRED_API_VERSION {
            let device_name = unsafe {
                CStr::from_ptr(properties.device_name.as_ptr())
                    .to_string_lossy()
                    .into_owned()
            };
            reports.push(RequirementsReport {
                device_name,
                api_version: properties.api_version,
                missing_extensions: vec![format!(
                    "Vulkan API version {}.{}.{} < 1.3.0",
                    vk::api_version_major(properties.api_version),
                    vk::api_version_minor(properties.api_version),
                    vk::api_version_patch(properties.api_version)
                )],
                missing_features: Vec::new(),
            });
            continue;
        }
        let extensions = unsafe {
            instance
                .enumerate_device_extension_properties(handle)
                .context("failed to enumerate Vulkan device extensions")?
        };
        let queue_family_index =
            find_graphics_present_queue(instance, surface_loader, surface, handle)?;
        let validation = validate_device(instance, handle, &properties, &extensions, false);

        match (queue_family_index, validation) {
            (Some(qfi), Ok(())) => {
                let physical =
                    inspect_device(instance, handle, &properties, &extensions, caps, qfi);
                let score = device_score(&properties);
                if best
                    .as_ref()
                    .is_none_or(|(best_score, _)| score > *best_score)
                {
                    best = Some((score, physical));
                }
            }
            (qfi, val) => {
                let device_name = unsafe {
                    CStr::from_ptr(properties.device_name.as_ptr())
                        .to_string_lossy()
                        .into_owned()
                };
                let (mut missing_extensions, mut missing_features) = match val {
                    Err(report) => (report.missing_extensions, report.missing_features),
                    _ => (Vec::new(), Vec::new()),
                };
                if !extensions.iter().any(|e| {
                    let name = unsafe { CStr::from_ptr(e.extension_name.as_ptr()) };
                    name == ash::khr::swapchain::NAME
                }) {
                    missing_extensions.push("VK_KHR_swapchain".to_string());
                }
                if qfi.is_none() {
                    missing_features.push("graphics+present queue support".to_string());
                }
                reports.push(RequirementsReport {
                    device_name,
                    api_version: properties.api_version,
                    missing_extensions,
                    missing_features,
                });
            }
        }
    }

    if let Some((_, device)) = best {
        Ok(device)
    } else {
        let err_msg = format_report(&reports);
        eprintln!("{err_msg}");
        anyhow::bail!(
            "no Vulkan 1.3 device with a graphics+present queue and swapchain support was found"
        )
    }
}

#[cfg(target_os = "linux")]
pub(crate) fn select_dmabuf_device(instance: &ash::Instance) -> Result<PhysicalDevice> {
    let caps = InstanceCaps {
        surface_maintenance1: false,
        surface_capabilities2: false,
    };
    let devices = unsafe {
        instance
            .enumerate_physical_devices()
            .context("failed to enumerate Vulkan physical devices")?
    };

    let mut best: Option<(u32, PhysicalDevice)> = None;
    let mut reports = Vec::new();
    for handle in devices {
        let properties = unsafe { instance.get_physical_device_properties(handle) };
        if properties.api_version < REQUIRED_API_VERSION {
            let device_name = unsafe {
                CStr::from_ptr(properties.device_name.as_ptr())
                    .to_string_lossy()
                    .into_owned()
            };
            reports.push(RequirementsReport {
                device_name,
                api_version: properties.api_version,
                missing_extensions: vec![format!(
                    "Vulkan API version {}.{}.{} < 1.3.0",
                    vk::api_version_major(properties.api_version),
                    vk::api_version_minor(properties.api_version),
                    vk::api_version_patch(properties.api_version)
                )],
                missing_features: Vec::new(),
            });
            continue;
        }
        let extensions = unsafe {
            instance
                .enumerate_device_extension_properties(handle)
                .context("failed to enumerate Vulkan device extensions")?
        };
        let queue_family_index = find_graphics_queue(instance, handle);
        let validation = validate_device(instance, handle, &properties, &extensions, true);

        match (queue_family_index, validation) {
            (Some(qfi), Ok(())) => {
                let physical =
                    inspect_device(instance, handle, &properties, &extensions, &caps, qfi);
                let score = device_score(&properties);
                if best
                    .as_ref()
                    .is_none_or(|(best_score, _)| score > *best_score)
                {
                    best = Some((score, physical));
                }
            }
            (qfi, val) => {
                let device_name = unsafe {
                    CStr::from_ptr(properties.device_name.as_ptr())
                        .to_string_lossy()
                        .into_owned()
                };
                let (missing_extensions, mut missing_features) = match val {
                    Err(report) => (report.missing_extensions, report.missing_features),
                    _ => (Vec::new(), Vec::new()),
                };
                if qfi.is_none() {
                    missing_features.push("graphics queue support".to_string());
                }
                reports.push(RequirementsReport {
                    device_name,
                    api_version: properties.api_version,
                    missing_extensions,
                    missing_features,
                });
            }
        }
    }

    if let Some((_, device)) = best {
        Ok(device)
    } else {
        let err_msg = format_report(&reports);
        eprintln!("{err_msg}");
        anyhow::bail!("no Vulkan 1.3 device with dmabuf-export support was found")
    }
}
/// Builds the [`PhysicalDevice`] for `handle` (its limits, optional-extension flags, and the
/// already-chosen `queue_family_index`) — shared by the windowed and headless selectors so the
/// two cannot drift in what they detect.
fn inspect_device(
    instance: &ash::Instance,
    handle: vk::PhysicalDevice,
    properties: &vk::PhysicalDeviceProperties,
    extensions: &[vk::ExtensionProperties],
    caps: &InstanceCaps,
    queue_family_index: u32,
) -> PhysicalDevice {
    let swapchain_maintenance1 = if caps.surface_maintenance1 {
        swapchain_maintenance1_support(instance, handle, extensions)
    } else {
        None
    };
    let present_wait2 =
        caps.surface_capabilities2 && present_wait2_support(instance, handle, extensions);
    let memory_priority = memory_priority_support(instance, handle, extensions);
    let memory_budget = extension_listed(extensions, ash::ext::memory_budget::NAME);

    let features = unsafe { instance.get_physical_device_features(handle) };
    let max_sampler_anisotropy = if features.sampler_anisotropy == vk::TRUE {
        properties.limits.max_sampler_anisotropy
    } else {
        1.0
    };

    // Descriptor-count ceilings for the bindless texture arrays. The
    // update-after-bind variants live in the Vulkan 1.2 property block.
    let mut properties12 = vk::PhysicalDeviceVulkan12Properties::default();
    let mut properties2 = vk::PhysicalDeviceProperties2::default().push(&mut properties12);
    unsafe { instance.get_physical_device_properties2(handle, &mut properties2) };
    let limits = &properties.limits;
    let max_sampled_images = limits
        .max_per_stage_descriptor_sampled_images
        .min(limits.max_descriptor_set_sampled_images);
    let max_update_after_bind_sampled_images = properties12
        .max_per_stage_descriptor_update_after_bind_sampled_images
        .min(properties12.max_descriptor_set_update_after_bind_sampled_images);

    // Mip generation blits sRGB diffuse maps level-to-level with linear
    // filtering; both are format features the spec leaves optional.
    let format_properties = unsafe {
        instance.get_physical_device_format_properties(handle, vk::Format::R8G8B8A8_SRGB)
    };
    let mip_features = vk::FormatFeatureFlags::BLIT_SRC
        | vk::FormatFeatureFlags::BLIT_DST
        | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR;
    let rgba8_srgb_blit_mips = format_properties
        .optimal_tiling_features
        .contains(mip_features);

    PhysicalDevice {
        handle,
        queue_family_index,
        max_sampler_anisotropy,
        max_sampled_images,
        max_update_after_bind_sampled_images,
        max_image_dimension_2d: limits.max_image_dimension2_d,
        rgba8_srgb_blit_mips,
        swapchain_maintenance1,
        present_wait2,
        memory_priority,
        memory_budget,
        // The dmabuf-export extension quartet — present together on Mesa/RADV/ANV.
        #[cfg(target_os = "linux")]
        dmabuf_export: dmabuf_export_supported(extensions),
    }
}

/// Whether all four dmabuf-export extensions are present (the prerequisite for the Wayland
/// dmabuf present path; see [`PhysicalDevice::dmabuf_export`]).
#[cfg(target_os = "linux")]
fn dmabuf_export_supported(extensions: &[vk::ExtensionProperties]) -> bool {
    extension_listed(extensions, vk::KHR_EXTERNAL_MEMORY_FD_NAME)
        && extension_listed(extensions, vk::EXT_EXTERNAL_MEMORY_DMA_BUF_NAME)
        && extension_listed(extensions, vk::EXT_IMAGE_DRM_FORMAT_MODIFIER_NAME)
        && extension_listed(extensions, vk::EXT_QUEUE_FAMILY_FOREIGN_NAME)
}

/// The first queue family with graphics support — the headless dmabuf path needs no presentation.
#[cfg(target_os = "linux")]
fn find_graphics_queue(instance: &ash::Instance, handle: vk::PhysicalDevice) -> Option<u32> {
    let families = unsafe { instance.get_physical_device_queue_family_properties(handle) };
    families
        .iter()
        .position(|family| family.queue_flags.contains(vk::QueueFlags::GRAPHICS))
        .map(|index| index as u32)
}

/// Creates the logical device with the swapchain extension and enables the
/// core dynamic-rendering and synchronization2 features the frame loop needs.
pub(crate) fn create_logical_device(
    instance: &ash::Instance,
    physical: &PhysicalDevice,
    headless: bool,
) -> Result<(Device, vk::Queue)> {
    let priorities = [1.0f32];
    let queue_infos = [vk::DeviceQueueCreateInfo::default()
        .queue_family_index(physical.queue_family_index)
        .queue_priorities(&priorities)];

    // The swapchain + present extensions all depend on `VK_KHR_surface`, which the headless
    // (dmabuf) instance does not enable — so skip them entirely for `headless` (the dmabuf present
    // path never presents through a swapchain). Otherwise enabling them is a spec violation.
    let mut device_extensions = Vec::new();
    #[cfg(feature = "vulkan-1-1")]
    {
        device_extensions.push(ash::khr::dynamic_rendering::NAME.as_ptr());
        device_extensions.push(ash::khr::synchronization2::NAME.as_ptr());
        device_extensions.push(ash::ext::descriptor_indexing::NAME.as_ptr());
    }
    if !headless {
        device_extensions.push(ash::khr::swapchain::NAME.as_ptr());
        if let Some(name) = physical.swapchain_maintenance1 {
            device_extensions.push(name.as_ptr());
        }
        if physical.present_wait2 {
            device_extensions.push(ash::khr::present_id2::NAME.as_ptr());
            device_extensions.push(ash::khr::present_wait2::NAME.as_ptr());
        }
    }
    if physical.memory_priority {
        device_extensions.push(ash::ext::memory_priority::NAME.as_ptr());
    }
    // Budget is a no-feature extension: enabling it makes the per-heap budget
    // readable through `vkGetPhysicalDeviceMemoryProperties2`.
    if physical.memory_budget {
        device_extensions.push(ash::ext::memory_budget::NAME.as_ptr());
    }
    // Wayland dmabuf present: export a rendered image as a dmabuf — see `dmabuf.rs`.
    // No-feature extensions; enabling them lets `vkGetMemoryFdKHR` + drm-modifier images work.
    #[cfg(target_os = "linux")]
    if physical.dmabuf_export {
        for name in [
            vk::KHR_EXTERNAL_MEMORY_FD_NAME,
            vk::EXT_EXTERNAL_MEMORY_DMA_BUF_NAME,
            vk::EXT_IMAGE_DRM_FORMAT_MODIFIER_NAME,
            vk::EXT_QUEUE_FAMILY_FOREIGN_NAME,
        ] {
            device_extensions.push(name.as_ptr());
        }
    }

    #[cfg(not(feature = "vulkan-1-1"))]
    let mut features13 = vk::PhysicalDeviceVulkan13Features::default()
        .dynamic_rendering(true)
        .synchronization2(true);
    #[cfg(feature = "vulkan-1-1")]
    let mut dynamic_rendering_features =
        vk::PhysicalDeviceDynamicRenderingFeaturesKHR::default().dynamic_rendering(true);
    #[cfg(feature = "vulkan-1-1")]
    let mut synchronization2_features =
        vk::PhysicalDeviceSynchronization2FeaturesKHR::default().synchronization2(true);

    #[cfg(not(feature = "vulkan-1-1"))]
    let mut features12 = vk::PhysicalDeviceVulkan12Features::default()
        .descriptor_indexing(true)
        .shader_sampled_image_array_non_uniform_indexing(true)
        .runtime_descriptor_array(true)
        .descriptor_binding_partially_bound(true)
        .descriptor_binding_sampled_image_update_after_bind(true)
        .descriptor_binding_update_unused_while_pending(true);
    #[cfg(feature = "vulkan-1-1")]
    let mut features12 = vk::PhysicalDeviceDescriptorIndexingFeaturesEXT::default()
        .shader_sampled_image_array_non_uniform_indexing(true)
        .runtime_descriptor_array(true)
        .descriptor_binding_partially_bound(true)
        .descriptor_binding_sampled_image_update_after_bind(true)
        .descriptor_binding_update_unused_while_pending(true);
    // `shader_draw_parameters`: the scene vertex shader reads the draw's base
    // instance (`SV_StartInstanceLocation` in Slang → SPIR-V `BaseInstance`, the
    // `DrawParameters` capability) to reconstruct the firstInstance-inclusive
    // instance index for its per-instance data lookup. The precompiled scene
    // shader declares that capability, so without this feature
    // `vkCreateShaderModule` is invalid (the validation layers reject it). Core since
    // Vulkan 1.1.
    let mut features11 = vk::PhysicalDeviceVulkan11Features::default().shader_draw_parameters(true);
    // Descriptor indexing for the bindless scene texture array: a single array of
    // every diffuse texture, indexed per-instance (non-uniform) and only
    // partially filled (the array is sized to the scene's texture capacity at
    // layout creation, grown per scene up to the device's descriptor limits).
    //
    // Update-after-bind (+ unused-while-pending) is for the UI's bindless
    // array, whose slots are rebound at runtime as 2D layers come and go —
    // the full rationale (VUID-vkUpdateDescriptorSets-None-03047 and what
    // relaxes it) lives on the UI descriptor-set layout's binding flags.
    // Support is implied by `descriptorIndexing` (core since 1.3), but every
    // feature bit is opt-in at device creation.
    // `multi_draw_indirect`: the scene draws all meshes with one
    // `vkCmdDrawIndexedIndirect` whose commands the cull compute fills in.
    // `draw_indirect_first_instance`: the cull compute compacts visible
    // instances into per-draw-group slices of the output buffer, so those
    // commands carry non-zero `firstInstance` values — using them without this
    // feature is invalid (and silently misrenders on strict drivers; ordinary
    // validation cannot catch it because the GPU writes the commands). Both
    // are core-required in Vulkan 1.4, but features are opt-in at device
    // creation regardless.
    // `sampler_anisotropy`: anisotropic filtering keeps surfaces viewed at
    // grazing angles (a deck, a road) sharp instead of blurring to a coarse mip.
    let base_features = vk::PhysicalDeviceFeatures::default()
        .multi_draw_indirect(true)
        .draw_indirect_first_instance(true)
        .shader_sampled_image_array_dynamic_indexing(true)
        .sampler_anisotropy(physical.max_sampler_anisotropy > 1.0);

    // Present fences (`SwapchainPresentFenceInfoEXT`) — see
    // `PhysicalDevice::swapchain_maintenance1`.
    let mut maintenance1_features =
        vk::PhysicalDeviceSwapchainMaintenance1FeaturesEXT::default().swapchain_maintenance1(true);
    // Present ids + present-wait2 — the display-event frame pacer; see
    // `PhysicalDevice::present_wait2`.
    let mut present_id2_features =
        vk::PhysicalDevicePresentId2FeaturesKHR::default().present_id2(true);
    let mut present_wait2_features =
        vk::PhysicalDevicePresentWait2FeaturesKHR::default().present_wait2(true);
    // The memory-priority allocate hint — see `PhysicalDevice::memory_priority`.
    let mut memory_priority_features =
        vk::PhysicalDeviceMemoryPriorityFeaturesEXT::default().memory_priority(true);

    let mut device_info = vk::DeviceCreateInfo::default()
        .queue_create_infos(&queue_infos)
        .enabled_extension_names(&device_extensions)
        .enabled_features(&base_features)
        .push(&mut features12)
        .push(&mut features11);
    #[cfg(not(feature = "vulkan-1-1"))]
    {
        device_info = device_info.push(&mut features13);
    }
    #[cfg(feature = "vulkan-1-1")]
    {
        device_info = device_info
            .push(&mut dynamic_rendering_features)
            .push(&mut synchronization2_features);
    }

    if !headless && physical.swapchain_maintenance1.is_some() {
        device_info = device_info.push(&mut maintenance1_features);
    }
    if !headless && physical.present_wait2 {
        device_info = device_info
            .push(&mut present_id2_features)
            .push(&mut present_wait2_features);
    }
    if physical.memory_priority {
        device_info = device_info.push(&mut memory_priority_features);
    }

    let raw_device = unsafe {
        instance
            .create_device(physical.handle, &device_info, None)
            .context("failed to create the Vulkan logical device")?
    };
    let queue = unsafe { raw_device.get_device_queue(physical.queue_family_index, 0) };

    #[cfg(feature = "vulkan-1-1")]
    let device = Device {
        dynamic_rendering: ash::khr::dynamic_rendering::Device::load(instance, &raw_device),
        synchronization2: ash::khr::synchronization2::Device::load(instance, &raw_device),
        handle: raw_device,
    };

    #[cfg(not(feature = "vulkan-1-1"))]
    let device = Device { handle: raw_device };

    Ok((device, queue))
}

/// Whether `wanted` is among the enumerated `extensions` — the one name
/// comparison every optional-extension check shares, instance- and
/// device-level alike (the caller enumerates once and passes the list around).
pub(crate) fn extension_listed(extensions: &[vk::ExtensionProperties], wanted: &CStr) -> bool {
    extensions.iter().any(|extension| {
        let name = unsafe { CStr::from_ptr(extension.extension_name.as_ptr()) };
        name == wanted
    })
}

/// The swapchain-maintenance1 extension name to enable for `device` (KHR
/// preferred over its EXT predecessor), when the device both lists the
/// extension and reports the feature bit. `None` when unsupported.
fn swapchain_maintenance1_support(
    instance: &ash::Instance,
    device: vk::PhysicalDevice,
    extensions: &[vk::ExtensionProperties],
) -> Option<&'static CStr> {
    let name = [
        ash::khr::swapchain_maintenance1::NAME,
        ash::ext::swapchain_maintenance1::NAME,
    ]
    .into_iter()
    .find(|name| extension_listed(extensions, name));
    let Some(name) = name else {
        tracing::info!(
            "device lists neither VK_KHR_swapchain_maintenance1 nor \
             VK_EXT_swapchain_maintenance1"
        );
        return None;
    };
    // The extension being listed does not imply the feature bit; query it.
    let mut maintenance1 = vk::PhysicalDeviceSwapchainMaintenance1FeaturesEXT::default();
    let mut features2 = vk::PhysicalDeviceFeatures2::default().push(&mut maintenance1);
    unsafe { instance.get_physical_device_features2(device, &mut features2) };
    if maintenance1.swapchain_maintenance1 != vk::TRUE {
        tracing::info!(
            extension = %name.to_string_lossy(),
            "device lists the extension but reports the swapchainMaintenance1 feature unsupported"
        );
        return None;
    }
    Some(name)
}

/// Whether `device` supports the present-wait2 pacer: both extensions listed
/// (`present_id2` is `present_wait2`'s prerequisite) and both feature bits
/// reported. The mandatory per-surface capability is checked per window
/// ([`surface_present_wait2_supported`]) — a device-level yes only means the
/// extensions may be enabled.
fn present_wait2_support(
    instance: &ash::Instance,
    device: vk::PhysicalDevice,
    extensions: &[vk::ExtensionProperties],
) -> bool {
    if !extension_listed(extensions, ash::khr::present_id2::NAME)
        || !extension_listed(extensions, ash::khr::present_wait2::NAME)
    {
        tracing::info!(
            "device lists no VK_KHR_present_id2/present_wait2; the present-wait2 \
             frame pacer is unavailable (clock pacing remains)"
        );
        return false;
    }
    // Listed extensions do not imply the feature bits; query them.
    let mut id2 = vk::PhysicalDevicePresentId2FeaturesKHR::default();
    let mut wait2 = vk::PhysicalDevicePresentWait2FeaturesKHR::default();
    let mut features2 = vk::PhysicalDeviceFeatures2::default()
        .push(&mut id2)
        .push(&mut wait2);
    unsafe { instance.get_physical_device_features2(device, &mut features2) };
    if id2.present_id2 != vk::TRUE || wait2.present_wait2 != vk::TRUE {
        tracing::info!(
            "device lists present_id2/present_wait2 but reports the features unsupported"
        );
        return false;
    }
    true
}

/// Whether `device` supports `VK_EXT_memory_priority`: extension listed and the
/// `memoryPriority` feature reported.
fn memory_priority_support(
    instance: &ash::Instance,
    device: vk::PhysicalDevice,
    extensions: &[vk::ExtensionProperties],
) -> bool {
    if !extension_listed(extensions, ash::ext::memory_priority::NAME) {
        return false;
    }
    let mut priority = vk::PhysicalDeviceMemoryPriorityFeaturesEXT::default();
    let mut features2 = vk::PhysicalDeviceFeatures2::default().push(&mut priority);
    unsafe { instance.get_physical_device_features2(device, &mut features2) };
    priority.memory_priority == vk::TRUE
}

/// Whether `surface` supports present-wait2 (the per-surface capability the
/// extension made mandatory — exactly what v1 lacked). `surface_caps2` is the
/// instance's `get_surface_capabilities2` fn table; absent ⇒ unsupported.
pub(crate) fn surface_present_wait2_supported(
    surface_caps2: Option<&ash::khr::get_surface_capabilities2::Instance>,
    physical: &PhysicalDevice,
    surface: vk::SurfaceKHR,
) -> Result<bool> {
    if !physical.present_wait2 {
        return Ok(false);
    }
    let Some(fns) = surface_caps2 else {
        return Ok(false);
    };
    let info = vk::PhysicalDeviceSurfaceInfo2KHR::default().surface(surface);
    let mut id2 = vk::SurfaceCapabilitiesPresentId2KHR::default();
    let mut wait2 = vk::SurfaceCapabilitiesPresentWait2KHR::default();
    let mut capabilities = vk::SurfaceCapabilities2KHR::default()
        .push(&mut id2)
        .push(&mut wait2);
    unsafe {
        fns.get_physical_device_surface_capabilities2(physical.handle, &info, &mut capabilities)
            .context("failed to query present-wait2 surface capabilities")?;
    }
    Ok(id2.present_id2_supported == vk::TRUE && wait2.present_wait2_supported == vk::TRUE)
}

fn find_graphics_present_queue(
    instance: &ash::Instance,
    surface_loader: &ash::khr::surface::Instance,
    surface: vk::SurfaceKHR,
    device: vk::PhysicalDevice,
) -> Result<Option<u32>> {
    let families = unsafe { instance.get_physical_device_queue_family_properties(device) };
    for (index, family) in families.iter().enumerate() {
        let index = index as u32;
        if !family.queue_flags.contains(vk::QueueFlags::GRAPHICS) {
            continue;
        }
        let present_supported = unsafe {
            surface_loader
                .get_physical_device_surface_support(device, index, surface)
                .context("failed to query Vulkan surface present support")?
        };
        if present_supported {
            return Ok(Some(index));
        }
    }
    Ok(None)
}

/// Whether the device's chosen queue family can present to `surface`. The device
/// was picked against the first window; each additional window verifies its own
/// surface before building a swapchain on it.
pub(crate) fn surface_present_supported(
    surface_loader: &ash::khr::surface::Instance,
    physical: &PhysicalDevice,
    surface: vk::SurfaceKHR,
) -> Result<bool> {
    unsafe {
        surface_loader
            .get_physical_device_surface_support(
                physical.handle,
                physical.queue_family_index,
                surface,
            )
            .context("failed to query Vulkan surface present support")
    }
}

fn device_score(properties: &vk::PhysicalDeviceProperties) -> u32 {
    match properties.device_type {
        vk::PhysicalDeviceType::DISCRETE_GPU => 1000,
        vk::PhysicalDeviceType::INTEGRATED_GPU => 100,
        vk::PhysicalDeviceType::VIRTUAL_GPU => 50,
        _ => 10,
    }
}
struct RequirementsReport {
    device_name: String,
    api_version: u32,
    missing_extensions: Vec<String>,
    missing_features: Vec<String>,
}

fn validate_device(
    instance: &ash::Instance,
    handle: vk::PhysicalDevice,
    properties: &vk::PhysicalDeviceProperties,
    extensions: &[vk::ExtensionProperties],
    headless: bool,
) -> Result<(), RequirementsReport> {
    let mut missing_extensions = Vec::new();
    let mut missing_features = Vec::new();

    // Check extensions
    if !headless {
        if !extension_listed(extensions, ash::khr::swapchain::NAME) {
            missing_extensions.push("VK_KHR_swapchain".to_string());
        }
    } else {
        #[cfg(target_os = "linux")]
        {
            if !extension_listed(extensions, vk::KHR_EXTERNAL_MEMORY_FD_NAME) {
                missing_extensions.push("VK_KHR_external_memory_fd".to_string());
            }
            if !extension_listed(extensions, vk::EXT_EXTERNAL_MEMORY_DMA_BUF_NAME) {
                missing_extensions.push("VK_EXT_external_memory_dma_buf".to_string());
            }
            if !extension_listed(extensions, vk::EXT_IMAGE_DRM_FORMAT_MODIFIER_NAME) {
                missing_extensions.push("VK_EXT_image_drm_format_modifier".to_string());
            }
            if !extension_listed(extensions, vk::EXT_QUEUE_FAMILY_FOREIGN_NAME) {
                missing_extensions.push("VK_EXT_queue_family_foreign".to_string());
            }
        }
    }

    #[cfg(feature = "vulkan-1-1")]
    {
        if !extension_listed(extensions, ash::khr::dynamic_rendering::NAME) {
            missing_extensions.push("VK_KHR_dynamic_rendering".to_string());
        }
        if !extension_listed(extensions, ash::khr::synchronization2::NAME) {
            missing_extensions.push("VK_KHR_synchronization2".to_string());
        }
    }

    #[cfg(feature = "vulkan-1-1")]
    {
        if !extension_listed(extensions, ash::ext::descriptor_indexing::NAME) {
            missing_extensions.push("VK_EXT_descriptor_indexing".to_string());
        }
    }

    // Check features
    let mut features11 = vk::PhysicalDeviceVulkan11Features::default();
    #[cfg(not(feature = "vulkan-1-1"))]
    let mut features12 = vk::PhysicalDeviceVulkan12Features::default();
    #[cfg(feature = "vulkan-1-1")]
    let mut features12 = vk::PhysicalDeviceDescriptorIndexingFeaturesEXT::default();
    #[cfg(not(feature = "vulkan-1-1"))]
    let mut features13 = vk::PhysicalDeviceVulkan13Features::default();
    #[cfg(feature = "vulkan-1-1")]
    let mut dynamic_rendering_features = vk::PhysicalDeviceDynamicRenderingFeaturesKHR::default();
    #[cfg(feature = "vulkan-1-1")]
    let mut synchronization2_features = vk::PhysicalDeviceSynchronization2FeaturesKHR::default();
    let mut features2 = vk::PhysicalDeviceFeatures2::default()
        .push(&mut features11)
        .push(&mut features12);
    #[cfg(not(feature = "vulkan-1-1"))]
    {
        features2 = features2.push(&mut features13);
    }
    #[cfg(feature = "vulkan-1-1")]
    {
        features2 = features2
            .push(&mut dynamic_rendering_features)
            .push(&mut synchronization2_features);
    }

    unsafe { instance.get_physical_device_features2(handle, &mut features2) };

    if features2.features.multi_draw_indirect != vk::TRUE {
        missing_features.push("multi_draw_indirect".to_string());
    }
    if features2.features.draw_indirect_first_instance != vk::TRUE {
        missing_features.push("draw_indirect_first_instance".to_string());
    }
    if features2
        .features
        .shader_sampled_image_array_dynamic_indexing
        != vk::TRUE
    {
        missing_features.push("shader_sampled_image_array_dynamic_indexing".to_string());
    }

    // Vulkan 1.1 features
    if features11.shader_draw_parameters != vk::TRUE {
        missing_features.push("shader_draw_parameters".to_string());
    }

    // Vulkan 1.2 features
    #[cfg(not(feature = "vulkan-1-1"))]
    if features12.descriptor_indexing != vk::TRUE {
        missing_features.push("descriptor_indexing".to_string());
    }
    if features12.shader_sampled_image_array_non_uniform_indexing != vk::TRUE {
        missing_features.push("shader_sampled_image_array_non_uniform_indexing".to_string());
    }
    if features12.runtime_descriptor_array != vk::TRUE {
        missing_features.push("runtime_descriptor_array".to_string());
    }
    if features12.descriptor_binding_partially_bound != vk::TRUE {
        missing_features.push("descriptor_binding_partially_bound".to_string());
    }
    if features12.descriptor_binding_sampled_image_update_after_bind != vk::TRUE {
        missing_features.push("descriptor_binding_sampled_image_update_after_bind".to_string());
    }
    if features12.descriptor_binding_update_unused_while_pending != vk::TRUE {
        missing_features.push("descriptor_binding_update_unused_while_pending".to_string());
    }

    // Vulkan 1.3 features
    #[cfg(not(feature = "vulkan-1-1"))]
    let dynamic_rendering = features13.dynamic_rendering;
    #[cfg(feature = "vulkan-1-1")]
    let dynamic_rendering = dynamic_rendering_features.dynamic_rendering;
    if dynamic_rendering != vk::TRUE {
        missing_features.push("dynamic_rendering".to_string());
    }
    #[cfg(not(feature = "vulkan-1-1"))]
    let synchronization2 = features13.synchronization2;
    #[cfg(feature = "vulkan-1-1")]
    let synchronization2 = synchronization2_features.synchronization2;
    if synchronization2 != vk::TRUE {
        missing_features.push("synchronization2".to_string());
    }

    if !missing_extensions.is_empty() || !missing_features.is_empty() {
        let device_name = unsafe {
            CStr::from_ptr(properties.device_name.as_ptr())
                .to_string_lossy()
                .into_owned()
        };
        Err(RequirementsReport {
            device_name,
            api_version: properties.api_version,
            missing_extensions,
            missing_features,
        })
    } else {
        Ok(())
    }
}

fn format_report(reports: &[RequirementsReport]) -> String {
    let mut msg = "No compatible Vulkan physical device was found.\n\n".to_string();
    for r in reports {
        msg.push_str(&format!(
            "Device: \"{}\" (Vulkan API {}.{}.{})\n",
            r.device_name,
            vk::api_version_major(r.api_version),
            vk::api_version_minor(r.api_version),
            vk::api_version_patch(r.api_version)
        ));
        if !r.missing_extensions.is_empty() {
            msg.push_str("  Missing extensions:\n");
            for ext in &r.missing_extensions {
                msg.push_str(&format!("    - {}\n", ext));
            }
        }
        if !r.missing_features.is_empty() {
            msg.push_str("  Missing features:\n");
            for feat in &r.missing_features {
                msg.push_str(&format!("    - {}\n", feat));
            }
        }
        msg.push('\n');
    }
    msg
}
