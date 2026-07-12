use crate::{
    allocator::{
        FreeList, MAX_BLOCK_SIZE, MIN_BLOCK_SIZE, MIN_DIRECT_UPLOAD_HEAP, cap_for,
        pick_device_upload_type, pooled_block_size,
    },
    vk,
};

const MB: vk::DeviceSize = 1024 * 1024;
const GB: vk::DeviceSize = 1024 * MB;

/// Builds a synthetic memory layout: `types` is `(flags, heap_index)` per type,
/// `heaps` is the size of each heap.
fn mem_props(
    types: &[(vk::MemoryPropertyFlags, u32)],
    heaps: &[vk::DeviceSize],
) -> vk::PhysicalDeviceMemoryProperties {
    let mut props = vk::PhysicalDeviceMemoryProperties {
        memory_type_count: types.len() as u32,
        ..Default::default()
    };
    for (slot, &(property_flags, heap_index)) in props.memory_types.iter_mut().zip(types) {
        *slot = vk::MemoryType {
            property_flags,
            heap_index,
        };
    }
    props.memory_heap_count = heaps.len() as u32;
    for (slot, &size) in props.memory_heaps.iter_mut().zip(heaps) {
        *slot = vk::MemoryHeap {
            size,
            flags: vk::MemoryHeapFlags::empty(),
        };
    }
    props
}

const DEVICE_LOCAL: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::DEVICE_LOCAL;
const HOST_VISIBLE: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::HOST_VISIBLE;
const HOST_COHERENT: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::HOST_COHERENT;
/// The flag combination a directly-writable device-local upload type must carry.
const MAPPABLE_DEVICE_LOCAL: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::from_raw(
    DEVICE_LOCAL.as_raw() | HOST_VISIBLE.as_raw() | HOST_COHERENT.as_raw(),
);

#[test]
fn device_upload_type_found_on_uma() {
    // A single large heap that is both device-local and host-visible (APU).
    let props = mem_props(&[(MAPPABLE_DEVICE_LOCAL, 0)], &[13 * GB]);
    assert_eq!(
        pick_device_upload_type(&props, MIN_DIRECT_UPLOAD_HEAP),
        Some(0)
    );
}

#[test]
fn device_upload_type_found_on_rebar_prefers_largest_heap() {
    // Two mappable device-local types; the one on the bigger heap wins.
    let props = mem_props(
        &[(MAPPABLE_DEVICE_LOCAL, 0), (MAPPABLE_DEVICE_LOCAL, 1)],
        &[2 * GB, 8 * GB],
    );
    assert_eq!(
        pick_device_upload_type(&props, MIN_DIRECT_UPLOAD_HEAP),
        Some(1)
    );
}

#[test]
fn device_upload_type_absent_on_discrete_without_bar() {
    // Device-local and host-visible live on separate heaps — no mappable
    // device-local type at all.
    let props = mem_props(&[(DEVICE_LOCAL, 0), (HOST_VISIBLE, 1)], &[8 * GB, 16 * GB]);
    assert_eq!(
        pick_device_upload_type(&props, MIN_DIRECT_UPLOAD_HEAP),
        None
    );
}

#[test]
fn device_upload_type_skips_non_coherent() {
    // A mappable device-local type that is not HOST_COHERENT is skipped: the
    // direct-write paths never flush, so a non-coherent type risks unseen writes.
    let props = mem_props(&[(DEVICE_LOCAL | HOST_VISIBLE, 0)], &[13 * GB]);
    assert_eq!(
        pick_device_upload_type(&props, MIN_DIRECT_UPLOAD_HEAP),
        None
    );
}

#[test]
fn device_upload_type_skips_amd_device_coherent() {
    // AMD device-coherent/uncached types advertise the mappable flags too, but
    // need a feature we don't enable — the plain mappable type must win.
    let props = mem_props(
        &[
            (MAPPABLE_DEVICE_LOCAL, 0),
            (
                MAPPABLE_DEVICE_LOCAL | vk::MemoryPropertyFlags::DEVICE_COHERENT_AMD,
                0,
            ),
        ],
        &[13 * GB],
    );
    assert_eq!(
        pick_device_upload_type(&props, MIN_DIRECT_UPLOAD_HEAP),
        Some(0)
    );
}

#[test]
fn device_upload_type_skips_small_bar_window() {
    // A 256 MB BAR window is mappable device-local but too small to write bulk
    // data through — it must be left for staging, so no direct type is offered.
    let props = mem_props(
        &[(DEVICE_LOCAL, 0), (MAPPABLE_DEVICE_LOCAL, 1)],
        &[8 * GB, 256 * MB],
    );
    assert_eq!(
        pick_device_upload_type(&props, MIN_DIRECT_UPLOAD_HEAP),
        None
    );
}

#[test]
fn cap_uses_the_global_cap_on_a_large_heap() {
    // 16 GiB heap, no per-allocation pressure: the global cap wins.
    assert_eq!(cap_for(16 * 1024 * MB, vk::DeviceSize::MAX), MAX_BLOCK_SIZE);
}

#[test]
fn cap_divides_a_small_bar_heap() {
    // A discrete card's ~256 MB BAR window: a block is a fraction of it, not
    // the 64 MiB global cap — so the heap holds several blocks.
    assert_eq!(cap_for(256 * MB, vk::DeviceSize::MAX), 256 * MB / 8);
}

#[test]
fn cap_respects_the_per_allocation_limit() {
    // A driver whose maxMemoryAllocationSize is below the global cap bounds it.
    assert_eq!(cap_for(16 * 1024 * MB, 16 * MB), 16 * MB);
}

#[test]
fn cap_never_falls_below_the_min_block() {
    // A tiny heap still permits min-size blocks (oversized requests go dedicated).
    assert_eq!(cap_for(8 * MB, vk::DeviceSize::MAX), MIN_BLOCK_SIZE);
}

#[test]
fn pooled_block_grows_geometrically_to_the_cap() {
    let cap = MAX_BLOCK_SIZE;
    assert_eq!(pooled_block_size(0, MB, cap), MIN_BLOCK_SIZE); // 4 MiB
    assert_eq!(pooled_block_size(1, MB, cap), 2 * MIN_BLOCK_SIZE); // 8 MiB
    assert_eq!(pooled_block_size(2, MB, cap), 4 * MIN_BLOCK_SIZE); // 16 MiB
    // Capped: deep into the class the size saturates at `cap`, never beyond.
    assert_eq!(pooled_block_size(20, MB, cap), cap);
}

#[test]
fn pooled_block_is_never_smaller_than_the_request() {
    // A first block for a request larger than the min is sized to fit it.
    let cap = MAX_BLOCK_SIZE;
    assert_eq!(pooled_block_size(0, 10 * MB, cap), 10 * MB);
}

/// Total free bytes across all regions.
fn total_free(list: &FreeList) -> vk::DeviceSize {
    list.regions.iter().map(|region| region.size).sum()
}

#[test]
fn alloc_carves_from_the_front() {
    let mut list = FreeList::new(100);
    assert_eq!(list.alloc(40, 1), Some(0));
    assert_eq!(list.alloc(40, 1), Some(40));
    assert_eq!(total_free(&list), 20);
}

#[test]
fn alloc_respects_alignment() {
    let mut list = FreeList::new(100);
    // Reserve one byte so the next 16-aligned offset needs padding.
    assert_eq!(list.alloc(1, 1), Some(0));
    let offset = list.alloc(8, 16).expect("aligned alloc fits");
    assert_eq!(offset, 16);
    assert_eq!(offset % 16, 0);
    // 9 bytes used (1 + 8); the 1..16 padding remains free.
    assert_eq!(total_free(&list), 91);
}

#[test]
fn alloc_too_large_fails() {
    let mut list = FreeList::new(16);
    assert_eq!(list.alloc(32, 1), None);
    assert_eq!(total_free(&list), 16);
}

#[test]
fn freed_region_is_reused() {
    let mut list = FreeList::new(100);
    let front = list.alloc(50, 1).unwrap();
    let _back = list.alloc(50, 1).unwrap();
    list.free(front, 50);
    // The freed front region is handed straight back out.
    assert_eq!(list.alloc(50, 1), Some(front));
}

#[test]
fn free_coalesces_neighbors_back_to_one_region() {
    let mut list = FreeList::new(100);
    let a = list.alloc(30, 1).unwrap();
    let b = list.alloc(30, 1).unwrap();
    let c = list.alloc(30, 1).unwrap();
    // Free the middle first, then each neighbor: all three must coalesce.
    list.free(b, 30);
    list.free(a, 30);
    list.free(c, 30);
    assert_eq!(
        list.regions.len(),
        1,
        "fully freed list must hold one region"
    );
    assert_eq!(total_free(&list), 100);
    // The whole block is allocatable again as one span.
    assert_eq!(list.alloc(100, 1), Some(0));
}
