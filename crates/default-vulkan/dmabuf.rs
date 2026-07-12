//! dmabuf export for the Wayland present path. Owning the Wayland protocol rules out
//! `VK_KHR_wayland_surface`/swapchain (those need libwayland's `wl_display*`/`wl_surface*`), so the
//! renderer instead draws the UI into an exportable, drm-modifier `VkImage` and the Wayland
//! backend wraps the exported dmabuf in a `wl_buffer` (attach/commit). The export mirrors the
//! validated `wayland-native-demo`. Linux-only; consumed by [`DmabufRenderer`](crate::DmabufRenderer).

use std::os::fd::{FromRawFd, OwnedFd};

use ash::vk::TaggedStructure; // the `.push(&mut ext)` pNext-chaining method

use crate::{Context, Result, vk};

/// One memory plane of an exported dmabuf — a tiled modifier (e.g. AMD with DCC) can have several.
pub struct DmabufPlane {
    pub offset: u32,
    pub stride: u32,
}

/// An exportable, drm-modifier colour image plus its exported dmabuf handle. The renderer draws
/// into `image` each frame; `fd`/`modifier`/`planes` describe the buffer the compositor imports.
/// The exported dmabuf references the underlying buffer, so it stays valid for the image's life.
pub(crate) struct DmabufImage {
    pub image: vk::Image,
    pub memory: vk::DeviceMemory,
    pub fd: OwnedFd,
    pub modifier: u64,
    pub planes: Vec<DmabufPlane>,
    pub width: u32,
    pub height: u32,
}

impl DmabufImage {
    /// Destroys the image + frees its memory (the `fd` closes on drop).
    pub(crate) unsafe fn destroy(self, device: &ash::Device) {
        unsafe {
            device.destroy_image(self.image, None);
            device.free_memory(self.memory, None);
        }
    }
}

/// The drm modifiers the device can use `format` as a **colour attachment** with, paired with each
/// modifier's memory-plane count — the candidate set to intersect with the compositor's offered
/// modifiers before exporting.
pub(crate) fn renderable_modifiers(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    format: vk::Format,
) -> Result<Vec<(u64, u32)>> {
    unsafe {
        let count = {
            let mut list = vk::DrmFormatModifierPropertiesListEXT::default();
            let mut props = vk::FormatProperties2::default().push(&mut list);
            instance.get_physical_device_format_properties2(physical, format, &mut props);
            list.drm_format_modifier_count
        };
        if count == 0 {
            return Ok(Vec::new());
        }
        let mut modifiers = vec![vk::DrmFormatModifierPropertiesEXT::default(); count as usize];
        {
            let mut list = vk::DrmFormatModifierPropertiesListEXT::default()
                .drm_format_modifier_properties(&mut modifiers);
            let mut props = vk::FormatProperties2::default().push(&mut list);
            instance.get_physical_device_format_properties2(physical, format, &mut props);
        }
        Ok(modifiers
            .iter()
            .filter(|m| {
                m.drm_format_modifier_tiling_features
                    .contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT)
            })
            .map(|m| (m.drm_format_modifier, m.drm_format_modifier_plane_count))
            .collect())
    }
}

/// Creates an exportable drm-modifier colour image (the driver picks a modifier from `candidates`)
/// and exports its dmabuf fd + per-plane layout. `candidates` must be non-empty and renderable
/// (the intersection of [`renderable_modifiers`] with the compositor's set); `plane_counts` is the
/// `(modifier, plane_count)` map from [`renderable_modifiers`] used to resolve the chosen
/// modifier's plane count.
pub(crate) fn export(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    device: &ash::Device,
    plane_counts: &[(u64, u32)],
    candidates: &[u64],
    extent: vk::Extent2D,
    format: vk::Format,
) -> Result<DmabufImage> {
    unsafe {
        let mut modifier_list =
            vk::ImageDrmFormatModifierListCreateInfoEXT::default().drm_format_modifiers(candidates);
        let mut external = vk::ExternalMemoryImageCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
        let image = device
            .create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D {
                        width: extent.width,
                        height: extent.height,
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
                    .usage(
                        vk::ImageUsageFlags::COLOR_ATTACHMENT
                            | vk::ImageUsageFlags::TRANSFER_DST
                            | vk::ImageUsageFlags::TRANSFER_SRC,
                    )
                    .sharing_mode(vk::SharingMode::EXCLUSIVE)
                    .initial_layout(vk::ImageLayout::UNDEFINED)
                    .push(&mut modifier_list)
                    .push(&mut external),
                None,
            )
            .context("create exportable dmabuf image")?;

        let reqs = device.get_image_memory_requirements(image);
        let mem_props = instance.get_physical_device_memory_properties(physical);
        let mem_type = (0..mem_props.memory_type_count)
            .find(|&i| {
                reqs.memory_type_bits & (1 << i) != 0
                    && mem_props.memory_types[i as usize]
                        .property_flags
                        .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            })
            .context("no device-local memory type for the dmabuf image")?;
        let mut export = vk::ExportMemoryAllocateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
        let memory = device
            .allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(reqs.size)
                    .memory_type_index(mem_type)
                    .push(&mut export)
                    .push(&mut dedicated),
                None,
            )
            .context("allocate exportable dmabuf memory")?;
        device
            .bind_image_memory(image, memory, 0)
            .context("bind dmabuf image memory")?;

        let fd_device = ash::khr::external_memory_fd::Device::load(instance, device);
        let fd = fd_device
            .get_memory_fd(
                &vk::MemoryGetFdInfoKHR::default()
                    .memory(memory)
                    .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT),
            )
            .context("vkGetMemoryFdKHR")?;

        let drm_device = ash::ext::image_drm_format_modifier::Device::load(instance, device);
        let mut drm_props = vk::ImageDrmFormatModifierPropertiesEXT::default();
        drm_device
            .get_image_drm_format_modifier_properties(image, &mut drm_props)
            .context("query the chosen drm modifier")?;
        let modifier = drm_props.drm_format_modifier;
        let plane_count = plane_counts
            .iter()
            .find(|(m, _)| *m == modifier)
            .map(|(_, planes)| *planes as usize)
            .unwrap_or(1);
        let planes = (0..plane_count)
            .map(|plane| {
                let layout = device.get_image_subresource_layout(
                    image,
                    vk::ImageSubresource::default().aspect_mask(plane_aspect(plane)),
                );
                DmabufPlane {
                    offset: layout.offset as u32,
                    stride: layout.row_pitch as u32,
                }
            })
            .collect();

        Ok(DmabufImage {
            image,
            memory,
            fd: OwnedFd::from_raw_fd(fd),
            modifier,
            planes,
            width: extent.width,
            height: extent.height,
        })
    }
}

/// A pool of dmabuf-backed render targets for the Wayland present path — the swapchain's
/// replacement. Each slot is a [`DmabufImage`] the 2D pass draws into (via its colour `view`) plus
/// a `free` flag the backend sets when the compositor releases the slot's `wl_buffer`. A slot
/// being `free` already implies our render into it finished (the compositor reads after our render
/// via implicit dmabuf sync), so the `free` flag alone guards reuse — no per-slot fence is needed
/// (the renderer's own per-frame fence guards the command buffer). [`acquire`](Self::acquire)
/// picks a free slot; the renderer draws into it and hands the dmabuf to the backend.
pub(crate) struct DmabufPresenter {
    images: Vec<DmabufImage>,
    views: Vec<vk::ImageView>,
    free: Vec<bool>,
    extent: vk::Extent2D,
}

impl DmabufPresenter {
    /// Allocates `count` dmabuf render targets at `extent`/`format`, choosing a drm modifier the
    /// device can render *and* the compositor can import (`compositor_modifiers`; empty = accept any
    /// renderable modifier, e.g. tests). Each slot gets a colour view.
    pub(crate) fn new(
        instance: &ash::Instance,
        physical: vk::PhysicalDevice,
        device: &ash::Device,
        extent: vk::Extent2D,
        format: vk::Format,
        compositor_modifiers: &[u64],
        count: usize,
    ) -> Result<Self> {
        let plane_counts = renderable_modifiers(instance, physical, format)?;
        let mut candidates: Vec<u64> = plane_counts
            .iter()
            .map(|(modifier, _)| *modifier)
            .filter(|m| compositor_modifiers.is_empty() || compositor_modifiers.contains(m))
            .collect();
        anyhow::ensure!(
            !candidates.is_empty(),
            "no dmabuf modifier is renderable by the device and importable by the compositor"
        );

        let mut images = Vec::with_capacity(count);
        let mut views = Vec::with_capacity(count);
        for i in 0..count {
            let image = export(
                instance,
                physical,
                device,
                &plane_counts,
                &candidates,
                extent,
                format,
            )?;
            if i == 0 {
                candidates = vec![image.modifier];
            }
            let view = crate::create_image_view(
                device,
                image.image,
                format,
                crate::color_subresource_range(),
            )?;
            images.push(image);
            views.push(view);
        }
        Ok(Self {
            free: vec![true; count],
            images,
            views,
            extent,
        })
    }

    /// The number of pool slots.
    pub(crate) fn slot_count(&self) -> usize {
        self.images.len()
    }

    /// The target extent.
    pub(crate) fn extent(&self) -> vk::Extent2D {
        self.extent
    }

    /// Picks a released slot and marks it in-flight, returning its index — or `None` when every
    /// slot is still held by the compositor (the caller waits for a `wl_buffer.release`). A `free`
    /// slot's previous render is already finished (the compositor released it only after reading,
    /// which the implicit dmabuf fence orders after our render), so no fence wait is needed here.
    pub(crate) fn acquire(&mut self) -> Option<usize> {
        let index = (0..self.images.len()).find(|&i| self.free[i])?;
        self.free[index] = false;
        Some(index)
    }

    /// Marks slot `index` reusable — called when the compositor releases its `wl_buffer`.
    pub(crate) fn release(&mut self, index: usize) {
        if let Some(free) = self.free.get_mut(index) {
            *free = true;
        }
    }

    /// True if every slot in the pool has been released by the compositor.
    pub(crate) fn is_all_free(&self) -> bool {
        self.free.iter().all(|&f| f)
    }

    /// Slot `index`'s render-target image handle.
    pub(crate) fn image(&self, index: usize) -> vk::Image {
        self.images[index].image
    }

    /// Slot `index`'s colour image view (the 2D pass's attachment).
    pub(crate) fn view(&self, index: usize) -> vk::ImageView {
        self.views[index]
    }

    /// Slot `index`'s exported dmabuf (fd / modifier / plane layout) — the backend wraps each in a
    /// `wl_buffer` once at setup.
    pub(crate) fn dmabuf(&self, index: usize) -> &DmabufImage {
        &self.images[index]
    }

    /// Destroys the views and images.
    pub(crate) unsafe fn destroy(self, device: &ash::Device) {
        unsafe {
            for view in self.views {
                device.destroy_image_view(view, None);
            }
            for image in self.images {
                image.destroy(device);
            }
        }
    }
}

/// The `MEMORY_PLANE_i` aspect for querying plane `i`'s layout.
fn plane_aspect(plane: usize) -> vk::ImageAspectFlags {
    match plane {
        0 => vk::ImageAspectFlags::MEMORY_PLANE_0_EXT,
        1 => vk::ImageAspectFlags::MEMORY_PLANE_1_EXT,
        2 => vk::ImageAspectFlags::MEMORY_PLANE_2_EXT,
        _ => vk::ImageAspectFlags::MEMORY_PLANE_3_EXT,
    }
}
