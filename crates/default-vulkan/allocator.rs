use std::{mem::MaybeUninit, ptr::NonNull};

use crate::{
    Context, Result, bail,
    vk::{self, TaggedStructure},
};

/// Cap on a pooled device-memory block: a single allocation larger than this
/// gets a dedicated block sized exactly to the request.
pub(crate) const MAX_BLOCK_SIZE: vk::DeviceSize = 64 * 1024 * 1024;

/// Size of the *first* pooled block of each (memory type, linearity) class; each
/// subsequent block doubles up to [`MAX_BLOCK_SIZE`]. So a tiny app reserves
/// megabytes, not the cap, while a scene-heavy one amortizes into cap-sized blocks
/// — reserving the cap up front held tens of MiB untouched per class.
pub(crate) const MIN_BLOCK_SIZE: vk::DeviceSize = 4 * 1024 * 1024;

/// A pooled block is capped at `heap_size / HEAP_BLOCK_DIVISOR`, so a small heap
/// (a ~256 MB BAR window, a low-VRAM GPU) splits into several blocks rather than
/// being swallowed by one [`MAX_BLOCK_SIZE`] block.
pub(crate) const HEAP_BLOCK_DIVISOR: vk::DeviceSize = 8;

/// A `DEVICE_LOCAL | HOST_VISIBLE` heap at least this large is a UMA/ReBAR window
/// worth writing through directly — large enough to exclude a discrete card's
/// ~256 MB BAR staging heap. See [`MemoryUsage::DeviceUpload`].
pub(crate) const MIN_DIRECT_UPLOAD_HEAP: vk::DeviceSize = 512 * 1024 * 1024;

/// Where an allocation should live and how it will be accessed.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum MemoryUsage {
    /// Device-local memory (`DEVICE_LOCAL`), not host visible. Fill it through a
    /// staging copy.
    GpuOnly,
    /// Host-visible, host-coherent memory, persistently mapped. For staging and
    /// frequently updated CPU-written data.
    Upload,
    /// Device-local, written once from the CPU at creation. On UMA/ReBAR it lands
    /// in a mappable type (write straight in, no staging; comes back mapped — see
    /// `Allocation::is_mapped`); otherwise plain device-local and the caller stages.
    DeviceUpload,
    /// Host-visible memory the CPU rewrites every frame (the UI vertex/index
    /// stream). Always mapped (like [`Upload`](Self::Upload)), but on UMA/ReBAR it
    /// lands in the device-local mappable type so the GPU reads from its preferred
    /// memory. Fallback is plain `Upload` (always mapped), unlike
    /// [`DeviceUpload`](Self::DeviceUpload).
    DynamicUpload,
}

impl MemoryUsage {
    fn required_flags(self) -> vk::MemoryPropertyFlags {
        match self {
            Self::GpuOnly | Self::DeviceUpload => vk::MemoryPropertyFlags::DEVICE_LOCAL,
            Self::Upload | Self::DynamicUpload => {
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT
            }
        }
    }
}

/// A sub-region of a [`Block`] handed out to a caller.
pub struct Allocation {
    pub memory: vk::DeviceMemory,
    pub offset: vk::DeviceSize,
    pub size: vk::DeviceSize,
    block_index: usize,
    /// Pointer to the start of this allocation, for `Upload` memory only.
    mapped_ptr: Option<NonNull<u8>>,
}

impl Allocation {
    /// Returns the persistently mapped bytes of this allocation, if it lives in
    /// host-visible memory. The bytes are GPU-mapped and uninitialized from
    /// Rust's view, so they are exposed as `MaybeUninit` — write through
    /// [`write_copy_of_slice`](MaybeUninit::write_copy_of_slice) rather than
    /// reading them.
    pub fn mapped_slice_mut(&mut self) -> Option<&mut [MaybeUninit<u8>]> {
        self.mapped_ptr.map(|ptr| unsafe {
            std::slice::from_raw_parts_mut(
                ptr.as_ptr().cast::<MaybeUninit<u8>>(),
                self.size as usize,
            )
        })
    }

    /// Whether this allocation lives in host-visible memory (so
    /// [`mapped_slice_mut`](Self::mapped_slice_mut) yields a writable slice). A
    /// `DeviceUpload` allocation is mapped only on UMA/ReBAR hardware; an
    /// `Upload` or `DynamicUpload` one is always mapped.
    pub fn is_mapped(&self) -> bool {
        self.mapped_ptr.is_some()
    }
}

/// A buffer paired with the allocation backing it.
pub struct Buffer {
    pub handle: vk::Buffer,
    pub allocation: Allocation,
}

/// An image paired with the allocation backing it.
pub struct Image {
    pub handle: vk::Image,
    pub allocation: Allocation,
}

#[derive(Clone, Copy)]
pub(crate) struct FreeRegion {
    pub(crate) offset: vk::DeviceSize,
    pub(crate) size: vk::DeviceSize,
}

/// A coalescing first-fit free list over a `[0, size)` byte range. Pure logic
/// with no Vulkan handle, so it is unit-tested directly (also under Miri).
pub(crate) struct FreeList {
    /// Free regions kept sorted by offset and never adjacent (always coalesced).
    pub(crate) regions: Vec<FreeRegion>,
}

impl FreeList {
    pub(crate) fn new(size: vk::DeviceSize) -> Self {
        Self {
            regions: vec![FreeRegion { offset: 0, size }],
        }
    }

    /// First-fit search for `size` bytes at `alignment`, carving the region out
    /// of the free list. Returns the aligned offset on success.
    pub(crate) fn alloc(
        &mut self,
        size: vk::DeviceSize,
        alignment: vk::DeviceSize,
    ) -> Option<vk::DeviceSize> {
        for index in 0..self.regions.len() {
            let region = self.regions[index];
            let aligned = align_up(region.offset, alignment);
            let padding = aligned - region.offset;
            if padding + size > region.size {
                continue;
            }

            self.regions.remove(index);
            let mut insert_at = index;
            if padding > 0 {
                self.regions.insert(
                    insert_at,
                    FreeRegion {
                        offset: region.offset,
                        size: padding,
                    },
                );
                insert_at += 1;
            }
            let tail_offset = aligned + size;
            let tail_size = (region.offset + region.size) - tail_offset;
            if tail_size > 0 {
                self.regions.insert(
                    insert_at,
                    FreeRegion {
                        offset: tail_offset,
                        size: tail_size,
                    },
                );
            }
            return Some(aligned);
        }
        None
    }

    /// Returns `offset..offset+size` to the free list, coalescing with adjacent
    /// free regions.
    pub(crate) fn free(&mut self, offset: vk::DeviceSize, size: vk::DeviceSize) {
        let pos = self
            .regions
            .partition_point(|region| region.offset < offset);
        self.regions.insert(pos, FreeRegion { offset, size });

        if pos + 1 < self.regions.len()
            && self.regions[pos].offset + self.regions[pos].size == self.regions[pos + 1].offset
        {
            self.regions[pos].size += self.regions[pos + 1].size;
            self.regions.remove(pos + 1);
        }
        if pos > 0
            && self.regions[pos - 1].offset + self.regions[pos - 1].size == self.regions[pos].offset
        {
            self.regions[pos - 1].size += self.regions[pos].size;
            self.regions.remove(pos);
        }
    }
}

/// One `VkDeviceMemory` allocation, sub-divided via a coalescing free list.
struct Block {
    memory: vk::DeviceMemory,
    memory_type_index: u32,
    size: vk::DeviceSize,
    mapped_base: Option<NonNull<u8>>,
    dedicated: bool,
    /// Whether this block holds *linear* resources (buffers) vs optimal-tiling
    /// images. The two never share a block, so `bufferImageGranularity` can't be
    /// violated — the always-correct alternative to VMA's per-page conflict checks.
    linear: bool,
    free: FreeList,
}

impl Block {
    /// Whether nothing is sub-allocated from this block (its free list is one
    /// region covering the whole `[0, size)` range).
    fn is_empty(&self) -> bool {
        self.free.regions.len() == 1
            && self.free.regions[0].offset == 0
            && self.free.regions[0].size == self.size
    }
}

/// A minimal block-based Vulkan allocator: one set of `VkDeviceMemory` blocks per
/// (memory type, linearity) pair (buffers and optimal-tiling images never share a
/// block — `bufferImageGranularity` by construction), sub-allocated with a
/// first-fit coalescing free list. Keeps the allocation count low without an
/// external crate (none build against the bleeding-edge ash bindings yet).
pub struct MemoryAllocator {
    /// Kept for the live per-heap budget query (`VK_EXT_memory_budget` reads back
    /// through this instance-level entry point); only used when `memory_budget`.
    instance: ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: ash::Device,
    memory_properties: vk::PhysicalDeviceMemoryProperties,
    /// The device's per-allocation ceiling (`maxMemoryAllocationSize`). A pooled
    /// block never exceeds it; some drivers set it below [`MAX_BLOCK_SIZE`].
    max_allocation_size: vk::DeviceSize,
    /// The memory type [`MemoryUsage::DeviceUpload`] writes through directly, if
    /// the device has a large `DEVICE_LOCAL|HOST_VISIBLE` heap (UMA/ReBAR);
    /// `None` on discrete cards without it, where such uploads fall back to
    /// staging.
    device_upload_type: Option<u32>,
    /// Whether `VK_EXT_memory_priority` is enabled — blocks then carry a priority
    /// hint (see [`allocation_priority`]).
    memory_priority: bool,
    /// Whether `VK_EXT_memory_budget` is enabled — new blocks are sized against
    /// the driver's live per-heap budget (see [`budget_limited`](Self::budget_limited)).
    memory_budget: bool,
    /// Block slots. A freed dedicated block releases its `VkDeviceMemory` and
    /// leaves a `None` behind (slot indices must stay stable — live
    /// [`Allocation`]s hold them), reused by the next block created.
    blocks: Vec<Option<Block>>,
}

impl MemoryAllocator {
    pub fn new(
        instance: &ash::Instance,
        device: &ash::Device,
        physical_device: vk::PhysicalDevice,
        memory_priority: bool,
        memory_budget: bool,
    ) -> Self {
        let memory_properties =
            unsafe { instance.get_physical_device_memory_properties(physical_device) };
        // `maxMemoryAllocationSize` is core since Vulkan 1.1 (maintenance3), so
        // it is always present at our 1.4 floor — no extension to gate on.
        let mut maintenance3 = vk::PhysicalDeviceMaintenance3Properties::default();
        let mut properties = vk::PhysicalDeviceProperties2::default().push(&mut maintenance3);
        unsafe { instance.get_physical_device_properties2(physical_device, &mut properties) };
        let device_upload_type =
            pick_device_upload_type(&memory_properties, MIN_DIRECT_UPLOAD_HEAP);
        match device_upload_type {
            Some(index) => {
                let heap = memory_properties.memory_types[index as usize].heap_index;
                tracing::info!(
                    memory_type = index,
                    heap_gib = memory_properties.memory_heaps[heap as usize].size as f64
                        / (1024.0 * 1024.0 * 1024.0),
                    "direct device upload available (UMA/ReBAR): host-written buffers land in \
                     device-local memory, no staging copy"
                );
            }
            None => tracing::info!(
                "no large DEVICE_LOCAL|HOST_VISIBLE heap; device uploads go through staging"
            ),
        }
        Self {
            instance: instance.clone(),
            physical_device,
            device: device.clone(),
            device_upload_type,
            memory_properties,
            max_allocation_size: maintenance3.max_memory_allocation_size,
            memory_priority,
            memory_budget,
            blocks: Vec::new(),
        }
    }

    /// Creates a buffer and binds freshly allocated memory of the requested
    /// usage to it.
    pub fn create_buffer(
        &mut self,
        size: vk::DeviceSize,
        usage: vk::BufferUsageFlags,
        memory: MemoryUsage,
    ) -> Result<Buffer> {
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let handle = unsafe {
            self.device
                .create_buffer(&info, None)
                .context("failed to create a buffer")?
        };

        let requirements = unsafe { self.device.get_buffer_memory_requirements(handle) };
        // Buffers are linear resources; they get linear-only blocks.
        let allocation = match self.allocate(requirements, memory, true, false) {
            Ok(allocation) => allocation,
            Err(error) => {
                unsafe { self.device.destroy_buffer(handle, None) };
                return Err(error);
            }
        };
        unsafe {
            self.device
                .bind_buffer_memory(handle, allocation.memory, allocation.offset)
                .context("failed to bind buffer memory")?;
        }
        Ok(Buffer { handle, allocation })
    }

    pub fn destroy_buffer(&mut self, buffer: Buffer) {
        unsafe { self.device.destroy_buffer(buffer.handle, None) };
        self.free(buffer.allocation);
    }

    /// Creates a 2D image and binds freshly allocated memory of the requested
    /// usage to it. `dedicated` forces the image its own `VkDeviceMemory` (for
    /// large, resize-recreated render targets), else it sub-allocates.
    #[expect(
        clippy::too_many_arguments,
        reason = "image parameters mirror the VkImageCreateInfo fields the caller controls"
    )]
    pub fn create_image(
        &mut self,
        width: u32,
        height: u32,
        mip_levels: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        memory: MemoryUsage,
        dedicated: bool,
    ) -> Result<Image> {
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })
            .mip_levels(mip_levels)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let handle = unsafe {
            self.device
                .create_image(&info, None)
                .context("failed to create an image")?
        };

        let requirements = unsafe { self.device.get_image_memory_requirements(handle) };
        // Optimal-tiling images are non-linear; they get image-only blocks.
        let allocation = match self.allocate(requirements, memory, false, dedicated) {
            Ok(allocation) => allocation,
            Err(error) => {
                unsafe { self.device.destroy_image(handle, None) };
                return Err(error);
            }
        };
        unsafe {
            self.device
                .bind_image_memory(handle, allocation.memory, allocation.offset)
                .context("failed to bind image memory")?;
        }
        Ok(Image { handle, allocation })
    }

    /// Creates a cube-map image (6 array layers, `CUBE_COMPATIBLE`) with a single
    /// mip level. Used for the material pass's fallback environment cube.
    pub fn create_cube_image(
        &mut self,
        width: u32,
        height: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        memory: MemoryUsage,
    ) -> Result<Image> {
        let info = vk::ImageCreateInfo::default()
            .flags(vk::ImageCreateFlags::CUBE_COMPATIBLE)
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(6)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let handle = unsafe {
            self.device
                .create_image(&info, None)
                .context("failed to create a cube image")?
        };
        let requirements = unsafe { self.device.get_image_memory_requirements(handle) };
        let allocation = match self.allocate(requirements, memory, false, false) {
            Ok(allocation) => allocation,
            Err(error) => {
                unsafe { self.device.destroy_image(handle, None) };
                return Err(error);
            }
        };
        unsafe {
            self.device
                .bind_image_memory(handle, allocation.memory, allocation.offset)
                .context("failed to bind cube image memory")?;
        }
        Ok(Image { handle, allocation })
    }

    pub fn destroy_image(&mut self, image: Image) {
        unsafe { self.device.destroy_image(image.handle, None) };
        self.free(image.allocation);
    }

    fn allocate(
        &mut self,
        requirements: vk::MemoryRequirements,
        usage: MemoryUsage,
        linear: bool,
        force_dedicated: bool,
    ) -> Result<Allocation> {
        let memory_type_index = self.select_memory_type(requirements.memory_type_bits, usage)?;
        let alignment = requirements.alignment.max(1);
        let size = requirements.size;

        for (block_index, slot) in self.blocks.iter_mut().enumerate() {
            let Some(block) = slot else { continue };
            // Linear (buffer) and non-linear (optimal image) resources never
            // share a block — see `Block::linear`.
            if block.memory_type_index != memory_type_index
                || block.dedicated
                || block.linear != linear
            {
                continue;
            }
            if let Some(offset) = block.free.alloc(size, alignment) {
                return Ok(make_allocation(block, block_index, offset, size));
            }
        }

        // Cap pooled blocks by the device, not a constant: the per-allocation
        // limit and the backing heap's size both bound how big a block is worth
        // creating (see `block_cap`).
        let cap = self.block_cap(memory_type_index);
        let dedicated = force_dedicated || size > cap;
        let block_size = if dedicated {
            size
        } else {
            let class_blocks = self
                .blocks
                .iter()
                .flatten()
                .filter(|block| {
                    !block.dedicated
                        && block.memory_type_index == memory_type_index
                        && block.linear == linear
                })
                .count();
            // Hold the new block under the heap's live budget (no-op unless
            // `VK_EXT_memory_budget` is enabled) so we don't overcommit a
            // shared or low-VRAM heap.
            self.budget_limited(
                memory_type_index,
                pooled_block_size(class_blocks, size, cap),
                size,
            )
        };
        // Map the block iff the chosen type is host-visible — which, for a
        // `DeviceUpload` landing on a UMA/ReBAR type, is how the caller writes
        // through without staging.
        let host_visible = self.memory_properties.memory_types[memory_type_index as usize]
            .property_flags
            .contains(vk::MemoryPropertyFlags::HOST_VISIBLE);
        let priority = allocation_priority(usage, force_dedicated);
        let block_index = self.add_block_pressured(
            memory_type_index,
            size,
            host_visible,
            dedicated,
            linear,
            block_size,
            priority,
        )?;

        let block = self.blocks[block_index]
            .as_mut()
            .expect("freshly created block slot is occupied");
        let offset = block
            .free
            .alloc(size, alignment)
            .context("freshly created memory block could not satisfy the allocation")?;
        Ok(make_allocation(block, block_index, offset, size))
    }

    fn free(&mut self, allocation: Allocation) {
        let block_index = allocation.block_index;
        let Some(slot) = self.blocks.get_mut(block_index) else {
            return;
        };
        let Some(block) = slot else { return };
        // A dedicated block holds exactly this one allocation (`allocate`
        // never sub-allocates from dedicated blocks), so release its device
        // memory outright instead of keeping it around unusable.
        if block.dedicated {
            unsafe { self.device.free_memory(block.memory, None) };
            *slot = None;
            return;
        }
        block.free.free(allocation.offset, allocation.size);
        if !block.is_empty() {
            return;
        }
        // The block fully drained. Keep *one* empty block per (memory type,
        // linearity) class as a warm reserve — the next allocation of the
        // class sub-allocates from it instead of paying a fresh
        // `vkAllocateMemory` (a scene reload would otherwise churn blocks) —
        // and release the rest, so a heavy unload returns its memory to the
        // driver instead of holding the high-water mark for the whole run.
        let class = (block.memory_type_index, block.linear);
        let another_empty = self.blocks.iter().enumerate().any(|(index, other)| {
            index != block_index
                && other.as_ref().is_some_and(|other| {
                    !other.dedicated
                        && (other.memory_type_index, other.linear) == class
                        && other.is_empty()
                })
        });
        if !another_empty {
            return;
        }
        let slot = &mut self.blocks[block_index];
        if let Some(block) = slot.take() {
            unsafe { self.device.free_memory(block.memory, None) };
        }
    }

    /// Creates a `VkDeviceMemory` block and stores it in the first free slot
    /// (or a new one), returning its slot index.
    fn add_block(
        &mut self,
        memory_type_index: u32,
        size: vk::DeviceSize,
        host_visible: bool,
        dedicated: bool,
        linear: bool,
        priority: f32,
    ) -> Result<usize> {
        let mut info = vk::MemoryAllocateInfo::default()
            .allocation_size(size)
            .memory_type_index(memory_type_index);
        let mut priority_info = vk::MemoryPriorityAllocateInfoEXT::default().priority(priority);
        if self.memory_priority {
            info = info.push(&mut priority_info);
        }
        let memory = unsafe {
            self.device
                .allocate_memory(&info, None)
                .context("failed to allocate a device memory block")?
        };

        let mapped_base = if host_visible {
            let ptr = unsafe {
                self.device
                    .map_memory(memory, 0, size, vk::MemoryMapFlags::empty())
                    .context("failed to map a host-visible memory block")?
            };
            match NonNull::new(ptr.cast::<u8>()) {
                Some(ptr) => Some(ptr),
                None => {
                    unsafe { self.device.free_memory(memory, None) };
                    bail!("driver returned a null pointer when mapping memory");
                }
            }
        } else {
            None
        };

        let block = Block {
            memory,
            memory_type_index,
            size,
            mapped_base,
            dedicated,
            linear,
            free: FreeList::new(size),
        };
        let index = match self.blocks.iter().position(Option::is_none) {
            Some(empty) => {
                self.blocks[empty] = Some(block);
                empty
            }
            None => {
                self.blocks.push(Some(block));
                self.blocks.len() - 1
            }
        };
        Ok(index)
    }

    /// The largest pooled block worth creating for `memory_type_index`: the
    /// global cap, but never above the device's per-allocation limit nor a
    /// fraction of the backing heap.
    fn block_cap(&self, memory_type_index: u32) -> vk::DeviceSize {
        let heap_index = self.memory_properties.memory_types[memory_type_index as usize].heap_index;
        let heap_size = self.memory_properties.memory_heaps[heap_index as usize].size;
        cap_for(heap_size, self.max_allocation_size)
    }

    /// Shrinks `block_size` so the new block keeps the backing heap under ~80% of
    /// the driver's live budget — never below `request` (a genuine shortfall is
    /// the OOM cascade's job). A no-op unless `VK_EXT_memory_budget` is enabled;
    /// the budget reflects *all* consumers (our blocks plus opaque pipeline,
    /// descriptor and swapchain memory), which is why we trust it over our own
    /// block sum.
    fn budget_limited(
        &self,
        memory_type_index: u32,
        block_size: vk::DeviceSize,
        request: vk::DeviceSize,
    ) -> vk::DeviceSize {
        if !self.memory_budget {
            return block_size;
        }
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut properties = vk::PhysicalDeviceMemoryProperties2::default().push(&mut budget);
        unsafe {
            self.instance
                .get_physical_device_memory_properties2(self.physical_device, &mut properties);
        }
        let heap =
            self.memory_properties.memory_types[memory_type_index as usize].heap_index as usize;
        // A driver that reports no budget tells us nothing — don't let that
        // collapse every block to the request size (killing pooling).
        if budget.heap_budget[heap] == 0 {
            return block_size;
        }
        let headroom = budget.heap_budget[heap].saturating_mul(8) / 10;
        let available = headroom.saturating_sub(budget.heap_usage[heap]);
        block_size.min(available.max(request))
    }

    /// [`add_block`](Self::add_block), but degrading under memory pressure: a
    /// `VK_ERROR_OUT_OF_DEVICE_MEMORY` halves the block toward the requested
    /// `size` (an over-sized pool is the first thing to give up), and the final
    /// exact-fit attempt is dedicated so its memory returns promptly on free.
    /// Any other error, or OOM even at `size`, propagates.
    #[expect(
        clippy::too_many_arguments,
        reason = "threads the block parameters plus the OOM-retry floor and priority hint"
    )]
    fn add_block_pressured(
        &mut self,
        memory_type_index: u32,
        size: vk::DeviceSize,
        host_visible: bool,
        mut dedicated: bool,
        linear: bool,
        mut block_size: vk::DeviceSize,
        priority: f32,
    ) -> Result<usize> {
        loop {
            match self.add_block(
                memory_type_index,
                block_size,
                host_visible,
                dedicated,
                linear,
                priority,
            ) {
                Ok(index) => return Ok(index),
                Err(error) if is_out_of_device_memory(&error) && block_size > size => {
                    let smaller = (block_size / 2).max(size);
                    tracing::warn!(
                        block_mib = block_size / (1024 * 1024),
                        retry_mib = smaller / (1024 * 1024),
                        "device memory block allocation failed; retrying smaller"
                    );
                    block_size = smaller;
                    // The exact-fit fallback holds one resource; dedicate it.
                    dedicated = block_size == size;
                }
                Err(error) => return Err(error),
            }
        }
    }

    /// Picks the memory type for `usage`. A [`MemoryUsage::DeviceUpload`] or
    /// [`MemoryUsage::DynamicUpload`] prefers the cached directly-writable
    /// device-local type (when the request allows it); everything else — and
    /// either upload's fallback — selects by the usage's required flags.
    fn select_memory_type(&self, type_bits: u32, usage: MemoryUsage) -> Result<u32> {
        if matches!(
            usage,
            MemoryUsage::DeviceUpload | MemoryUsage::DynamicUpload
        ) && let Some(index) = self.device_upload_type
            && type_bits & (1 << index) != 0
        {
            return Ok(index);
        }
        self.find_memory_type(type_bits, usage.required_flags())
    }

    fn find_memory_type(&self, type_bits: u32, required: vk::MemoryPropertyFlags) -> Result<u32> {
        for index in 0..self.memory_properties.memory_type_count {
            let supported = (type_bits & (1 << index)) != 0;
            let has_flags = self.memory_properties.memory_types[index as usize]
                .property_flags
                .contains(required);
            if supported && has_flags {
                return Ok(index);
            }
        }
        bail!(
            "no Vulkan memory type satisfies flags {:#x} for type bits {type_bits:#x}",
            required.as_raw()
        )
    }

    /// Frees every block of device memory. Idempotent (the blocks are drained,
    /// so a second call frees nothing).
    ///
    /// # Safety
    /// Must be called while the device is still alive (before its
    /// `destroy_device`), and after every buffer/image allocated from this
    /// allocator has been destroyed and no in-flight GPU work still references
    /// any of them — freeing memory still bound to live resources or queued
    /// work is undefined behavior.
    pub unsafe fn destroy(&mut self) {
        unsafe {
            for block in self.blocks.drain(..).flatten() {
                self.device.free_memory(block.memory, None);
            }
        }
    }
}

fn make_allocation(
    block: &Block,
    block_index: usize,
    offset: vk::DeviceSize,
    size: vk::DeviceSize,
) -> Allocation {
    let mapped_ptr = block.mapped_base.map(|base| {
        // SAFETY: `offset` is within the mapped block by construction.
        unsafe { NonNull::new_unchecked(base.as_ptr().add(offset as usize)) }
    });
    Allocation {
        memory: block.memory,
        offset,
        size,
        block_index,
        mapped_ptr,
    }
}

fn align_up(value: vk::DeviceSize, alignment: vk::DeviceSize) -> vk::DeviceSize {
    (value + alignment - 1) & !(alignment - 1)
}

/// The pooled-block cap for a heap of `heap_size` on a device whose
/// per-allocation limit is `max_allocation_size`: the global [`MAX_BLOCK_SIZE`]
/// bounded by both the device limit and a fraction of the heap, but never below
/// [`MIN_BLOCK_SIZE`] (a tiny heap still allows min-size blocks; an oversized
/// request falls to a dedicated allocation instead). Pure, so it is unit-tested.
pub(crate) fn cap_for(
    heap_size: vk::DeviceSize,
    max_allocation_size: vk::DeviceSize,
) -> vk::DeviceSize {
    MAX_BLOCK_SIZE
        .min(max_allocation_size)
        .min((heap_size / HEAP_BLOCK_DIVISOR).max(MIN_BLOCK_SIZE))
}

/// Size of the `class_blocks`-th pooled block of a (memory type, linearity)
/// class: geometric growth from [`MIN_BLOCK_SIZE`] doubling toward `cap`, never
/// below the `request`. The shift is bounded so it cannot overflow before the
/// `.min` cap applies. Pure, so it is unit-tested.
pub(crate) fn pooled_block_size(
    class_blocks: usize,
    request: vk::DeviceSize,
    cap: vk::DeviceSize,
) -> vk::DeviceSize {
    (MIN_BLOCK_SIZE << class_blocks.min(8) as u32)
        .min(cap)
        .max(request)
}

/// The memory type to write `DeviceUpload`/`DynamicUpload` allocations through
/// directly: one that is `DEVICE_LOCAL`, `HOST_VISIBLE` and `HOST_COHERENT` and
/// is backed by a heap of at least `min_heap_size` (excludes a discrete card's
/// small BAR window). When several qualify, the one on the largest heap wins.
/// `None` means stage instead. Pure, so it is unit-tested with synthetic memory
/// layouts.
pub(crate) fn pick_device_upload_type(
    props: &vk::PhysicalDeviceMemoryProperties,
    min_heap_size: vk::DeviceSize,
) -> Option<u32> {
    // Require HOST_COHERENT: the direct-write upload paths memcpy through the
    // persistent map and never flush, so a non-coherent type could leave writes
    // unseen by the GPU. Every real UMA/ReBAR type is coherent; this only
    // excludes exotic ones.
    let wanted = vk::MemoryPropertyFlags::DEVICE_LOCAL
        | vk::MemoryPropertyFlags::HOST_VISIBLE
        | vk::MemoryPropertyFlags::HOST_COHERENT;
    // The AMD device-coherent/uncached types also advertise DEVICE_LOCAL +
    // HOST_VISIBLE, but allocating from them needs the `deviceCoherentMemory`
    // feature we don't enable — skip them.
    let forbidden =
        vk::MemoryPropertyFlags::DEVICE_COHERENT_AMD | vk::MemoryPropertyFlags::DEVICE_UNCACHED_AMD;
    let heap_size = |index: u32| {
        let heap = props.memory_types[index as usize].heap_index as usize;
        props.memory_heaps[heap].size
    };
    (0..props.memory_type_count)
        .filter(|&index| {
            let flags = props.memory_types[index as usize].property_flags;
            flags.contains(wanted) && !flags.intersects(forbidden)
        })
        .filter(|&index| heap_size(index) >= min_heap_size)
        .max_by_key(|&index| heap_size(index))
}

/// The `VK_EXT_memory_priority` hint for an allocation (0.0 = first to evict,
/// 1.0 = keep resident). Render targets and layers (forced dedicated) are hot
/// every frame and costly to reconstruct, so they rank highest; transient
/// staging ranks lowest; everything device-local sits in the middle. A pure
/// hint — the driver is free to ignore it.
fn allocation_priority(usage: MemoryUsage, force_dedicated: bool) -> f32 {
    if force_dedicated {
        1.0
    } else {
        match usage {
            MemoryUsage::Upload => 0.25,
            MemoryUsage::DynamicUpload | MemoryUsage::GpuOnly | MemoryUsage::DeviceUpload => 0.5,
        }
    }
}

/// Whether `error` is (or wraps) `VK_ERROR_OUT_OF_DEVICE_MEMORY` — the signal to
/// degrade rather than give up. `anyhow`'s `downcast_ref` walks the `.context`
/// chain, so the `vk::Result` source is found beneath the message.
fn is_out_of_device_memory(error: &anyhow::Error) -> bool {
    error.downcast_ref::<vk::Result>() == Some(&vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)
}
