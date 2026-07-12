//! Tests for `memory`.

use std::{
    alloc::{Allocator, Global, Layout},
    cell::Cell,
    ptr::NonNull,
    rc::Rc,
};

use crate::*;

#[test]
fn fixed_buffer_allocator_tracks_alignment_usage_and_reset() {
    #[repr(align(64))]
    struct AlignedBuffer([u8; 1024]);

    let mut buf = AlignedBuffer([0; 1024]);
    let mut alloc = FixedBufferAllocator::new(&mut buf.0);

    assert_eq!(alloc.allocated_bytes(), 0);
    assert_eq!(alloc.remaining_bytes(), 1024);

    let layout = Layout::from_size_align(128, 8).unwrap();
    let p1 = alloc.allocate(layout).unwrap();
    assert_eq!(p1.len(), 128);
    assert_eq!(alloc.allocated_bytes(), 128);
    assert_eq!(alloc.remaining_bytes(), 896);

    let layout_align = Layout::from_size_align(64, 64).unwrap();
    let p2 = alloc.allocate(layout_align).unwrap();
    assert_eq!(p2.len(), 64);
    assert_eq!(p2.cast::<u8>().as_ptr() as usize % 64, 0);

    alloc.reset();
    assert_eq!(alloc.allocated_bytes(), 0);
}

#[test]
fn tracking_allocator_records_live_and_peak_bytes() {
    let tracker = TrackingAllocator::new(Gpa::process());
    let layout = Layout::from_size_align(256, 8).unwrap();

    let p = tracker.allocate(layout).unwrap();
    let (total, current, peak) = tracker.stats();
    assert_eq!(total, 256);
    assert_eq!(current, 256);
    assert_eq!(peak, 256);

    let active = tracker.active_allocations_in(Gpa::process()).unwrap();
    assert_eq!(active.len(), 1);
    assert_eq!(active[0].1.size, 256);

    unsafe {
        tracker.deallocate(p.cast::<u8>(), layout);
    }
    let (_, current2, _) = tracker.stats();
    assert_eq!(current2, 0);
    assert_eq!(
        tracker.active_allocations_in(Gpa::process()).unwrap().len(),
        0
    );
}

#[test]
fn arena_tracks_allocations_and_reuses_blocks_after_reset() {
    let mut arena = Arena::new_in(Gpa::process());
    let layout = Layout::from_size_align(128, 8).unwrap();
    let p1 = arena.allocate(layout).unwrap();
    assert_eq!(p1.len(), 128);

    let p2 = arena.allocate(layout).unwrap();
    assert_eq!(p2.len(), 128);
    assert!(arena.allocated_bytes() >= 256);

    arena.reset();
    assert_eq!(arena.allocated_bytes(), 0);
    let p3 = arena.allocate(layout).unwrap();
    assert_eq!(p3.len(), 128);
}

#[test]
fn arena_collections_then_reset() {
    let mut arena = Arena::new_in(Gpa::process());

    {
        let mut v: Vec<u32, &Arena<_>> = Vec::new_in(&arena);
        for i in 0..1000 {
            v.push(i);
        }
        assert_eq!(v.iter().copied().sum::<u32>(), (0..1000u32).sum::<u32>());

        let boxed = Box::new_in([7u8; 64], &arena);
        assert_eq!(boxed.iter().copied().map(u32::from).sum::<u32>(), 7 * 64);
        assert!(arena.allocated_bytes() >= 1000 * 4);
    }

    arena.reset();
    let mut again: Vec<u8, &Arena<_>> = Vec::new_in(&arena);
    again.extend_from_slice(b"reused");
    assert_eq!(&*again, b"reused");
}

#[test]
fn arena_with_capacity_presizes() {
    let arena = Arena::with_capacity_in(4096, Gpa::process());
    let reserved = arena.reserved_bytes();
    assert!(reserved >= 4096);

    let v: Vec<u64, &Arena<_>> = Vec::with_capacity_in(256, &arena);
    assert!(v.capacity() >= 256);
    assert!(arena.allocated_bytes() >= 256 * size_of::<u64>());
    assert_eq!(
        arena.reserved_bytes(),
        reserved,
        "an allocation fitting the pre-mapped block must not grow the arena"
    );
}

#[test]
fn arena_config_is_allocation_free_and_selects_the_lazy_first_block() {
    let tracker = TrackingAllocator::new(Global);
    assert_eq!(ArenaConfig::default().initial_block_size(), 64 * 1024);
    assert_eq!(
        ArenaConfig::default()
            .with_initial_block_size(0)
            .initial_block_size(),
        1
    );
    let config = ArenaConfig::default().with_initial_block_size(8 * 1024);
    assert_eq!(config.initial_block_size(), 8 * 1024);

    let mut arena = Arena::with_config_in(config, &tracker);
    assert_eq!(arena.reserved_bytes(), 0);
    assert_eq!(tracker.stats(), (0, 0, 0));

    // A request/reset that never allocates must not replace the explicit first-block policy.
    arena.reset_retain(8 * 1024);
    assert_eq!(tracker.stats(), (0, 0, 0));

    let layout = Layout::from_size_align(1, 1).unwrap();
    arena.allocate(layout).unwrap();
    assert_eq!(arena.reserved_bytes(), 8 * 1024);
    assert!(tracker.stats().1 >= 8 * 1024);

    drop(arena);
    assert_eq!(tracker.stats().1, 0);
}

#[test]
fn lazy_arena_restores_its_initial_block_after_retain_frees_everything() {
    let config = ArenaConfig::default().with_initial_block_size(4096);
    let mut arena = Arena::with_config_in(config, Gpa::process());
    let layout = Layout::from_size_align(16, 8).unwrap();

    arena.allocate(layout).unwrap();
    assert_eq!(arena.reserved_bytes(), 4096);
    arena.reset_retain(0);
    assert_eq!(arena.reserved_bytes(), 0);

    arena.allocate(layout).unwrap();
    assert_eq!(arena.reserved_bytes(), 4096);
}

#[test]
fn lazy_arena_defers_backing_oom_until_its_first_allocation() {
    let config = ArenaConfig::default().with_initial_block_size(4096);
    let arena = Arena::with_config_in(config, FailingAllocator);
    assert_eq!(arena.reserved_bytes(), 0);
    assert!(
        arena
            .allocate(Layout::from_size_align(1, 1).unwrap())
            .is_err()
    );
}

#[test]
fn arena_grow_in_place_at_tip() {
    let arena = Arena::new_in(Gpa::process());
    let mut v: Vec<u8, &Arena<_>> = Vec::with_capacity_in(8, &arena);
    let original = v.as_ptr();
    for i in 0..64 {
        v.push(i);
    }
    assert_eq!(v.as_ptr(), original, "the tip allocation grows in place");
    assert_eq!(v.as_slice(), &(0..64).collect::<Vec<_>>());
}

/// Test double for [`Pages`]: page-rounded alloc/dealloc via the process heap.
struct FakePages {
    page_size: usize,
}

unsafe impl Pages for FakePages {
    fn page_size(&self) -> usize {
        self.page_size
    }

    fn map(&self, pages: usize) -> Result<*mut u8, AllocError> {
        let pages = pages.max(1);
        let size = pages.checked_mul(self.page_size).ok_or(AllocError)?;
        let layout = Layout::from_size_align(size, self.page_size).map_err(|_| AllocError)?;
        let ptr = unsafe { std::alloc::alloc(layout) };
        if ptr.is_null() {
            Err(AllocError)
        } else {
            Ok(ptr)
        }
    }

    unsafe fn unmap(&self, ptr: *mut u8, pages: usize) {
        let pages = pages.max(1);
        let size = pages
            .checked_mul(self.page_size)
            .expect("mapped test page count cannot overflow");
        let layout = Layout::from_size_align(size, self.page_size).expect("valid layout");
        unsafe { std::alloc::dealloc(ptr, layout) }
    }
}

#[derive(Clone, Copy)]
struct FailingAllocator;

unsafe impl Allocator for FailingAllocator {
    fn allocate(&self, _layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        Err(AllocError)
    }

    unsafe fn deallocate(&self, _ptr: NonNull<u8>, _layout: Layout) {
        unreachable!("the failing allocator never returns memory")
    }
}

#[derive(Clone)]
struct FailOnCallAllocator {
    calls: Rc<Cell<usize>>,
    fail_on: usize,
}

unsafe impl Allocator for FailOnCallAllocator {
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        let call = self.calls.get() + 1;
        self.calls.set(call);
        if call == self.fail_on {
            Err(AllocError)
        } else {
            Global.allocate(layout)
        }
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        unsafe { Global.deallocate(ptr, layout) }
    }
}

struct FailFirstMapPages {
    calls: Cell<usize>,
}

unsafe impl Pages for FailFirstMapPages {
    fn page_size(&self) -> usize {
        4096
    }

    fn map(&self, _pages: usize) -> Result<*mut u8, AllocError> {
        self.calls.set(self.calls.get() + 1);
        Err(AllocError)
    }

    unsafe fn unmap(&self, _ptr: *mut u8, _pages: usize) {
        unreachable!("the failing page source never maps memory")
    }
}

#[test]
fn page_mapping_and_arena_capacity_report_allocation_failure() {
    assert!(ProcessPages.map(usize::MAX).is_err());
    assert!(Arena::try_with_capacity_in(4096, FailingAllocator).is_err());
}

#[test]
fn arena_reserves_explicit_metadata_before_allocating_a_block() {
    let calls = Rc::new(Cell::new(0));
    let allocator = FailOnCallAllocator {
        calls: calls.clone(),
        fail_on: 1,
    };

    assert!(Arena::try_with_capacity_in(4096, allocator).is_err());
    assert_eq!(
        calls.get(),
        1,
        "a failed metadata reservation must not attempt the backing block"
    );
}

#[test]
fn gpa_reports_metadata_page_failure_without_mapping_a_slab() {
    let pages = FailFirstMapPages {
        calls: Cell::new(0),
    };
    let gpa = Gpa::new(&pages);
    let layout = Layout::from_size_align(64, 8).unwrap();

    assert!(gpa.allocate(layout).is_err());
    assert_eq!(pages.calls.get(), 1);
    assert_eq!(gpa.stats(), GpaStats::default());
}

#[test]
fn tracking_allocator_reports_metadata_failure_before_backing_allocation() {
    let calls = Rc::new(Cell::new(0));
    let backing = FailOnCallAllocator {
        calls: calls.clone(),
        fail_on: 1,
    };
    let tracker = TrackingAllocator::new(backing);
    let layout = Layout::from_size_align(64, 8).unwrap();

    assert!(tracker.allocate(layout).is_err());
    assert_eq!(calls.get(), 1);
    assert_eq!(tracker.stats(), (0, 0, 0));
}

#[test]
fn tracking_snapshots_report_output_allocator_failure() {
    let tracker = TrackingAllocator::new(Gpa::process());
    let layout = Layout::from_size_align(32, 8).unwrap();
    let allocation = tracker.allocate(layout).unwrap();

    assert!(tracker.active_allocations_in(FailingAllocator).is_err());
    assert!(tracker.bad_frees_in(FailingAllocator).is_ok());

    unsafe { tracker.deallocate(allocation.cast(), layout) };
}

#[test]
fn tracking_snapshots_can_use_the_tracker_as_output_allocator() {
    let backing = Gpa::process();
    let tracker = TrackingAllocator::new(backing.clone());
    let layout = Layout::from_size_align(32, 8).unwrap();
    let allocation = tracker.allocate(layout).unwrap();

    let active = tracker.active_allocations_in(&tracker).unwrap();
    assert_eq!(active.len(), 1);
    assert_eq!(active[0].0, allocation.cast::<u8>().as_ptr() as usize);
    assert_eq!(active[0].1.size, 32);
    drop(active);

    // Record one genuine bad free while still deallocating through the allocator that
    // owns the block, then snapshot it through the tracker as well.
    let foreign = backing.allocate(layout).unwrap();
    let foreign_address = foreign.cast::<u8>().as_ptr() as usize;
    unsafe { tracker.deallocate(foreign.cast(), layout) };
    let bad_frees = tracker.bad_frees_in(&tracker).unwrap();
    assert_eq!(bad_frees.as_slice(), [foreign_address]);
    drop(bad_frees);

    assert_eq!(
        tracker.active_allocations_in(Gpa::process()).unwrap().len(),
        1
    );
    unsafe { tracker.deallocate(allocation.cast(), layout) };
}

#[test]
fn heap_alloc_dealloc_roundtrip() {
    let pages = FakePages { page_size: 4096 };
    let heap = Heap::from_pages(&pages);
    let layout = Layout::from_size_align(64, 8).unwrap();
    let p = heap.allocate(layout).unwrap();
    assert!(p.len() >= 64);
    assert_eq!(p.len() % 4096, 0);
    unsafe {
        p.cast::<u8>().as_ptr().write(0xAB);
        assert_eq!(*p.cast::<u8>().as_ptr(), 0xAB);
        heap.deallocate(p.cast(), layout);
    }
}

#[test]
fn heap_shrink_moves_across_page_counts_and_preserves_bytes() {
    let pages = FakePages { page_size: 4096 };
    let heap = Heap::from_pages(&pages);
    let old = Layout::from_size_align(8192, 8).unwrap();
    let new = Layout::from_size_align(64, 64).unwrap();
    let ptr = heap.allocate(old).unwrap();
    unsafe {
        for i in 0..new.size() {
            ptr.cast::<u8>().as_ptr().add(i).write(i as u8);
        }
        let shrunk = heap.shrink(ptr.cast(), old, new).unwrap();
        assert_eq!(shrunk.len(), 4096);
        assert_eq!(shrunk.cast::<u8>().as_ptr() as usize % new.align(), 0);
        for i in 0..new.size() {
            assert_eq!(*shrunk.cast::<u8>().as_ptr().add(i), i as u8);
        }
        heap.deallocate(shrunk.cast(), new);
    }
}

#[test]
fn gpa_shrink_moves_between_classes_when_layout_identity_changes() {
    let pages = FakePages { page_size: 4096 };
    let gpa = Gpa::new(&pages);
    let old = Layout::from_size_align(64, 8).unwrap();
    let new = Layout::from_size_align(32, 128).unwrap();
    let ptr = gpa.allocate(old).unwrap();
    unsafe {
        for i in 0..new.size() {
            ptr.cast::<u8>().as_ptr().add(i).write((255 - i) as u8);
        }
        let shrunk = gpa.shrink(ptr.cast(), old, new).unwrap();
        assert_eq!(shrunk.len(), 128);
        assert_eq!(shrunk.cast::<u8>().as_ptr() as usize % new.align(), 0);
        for i in 0..new.size() {
            assert_eq!(*shrunk.cast::<u8>().as_ptr().add(i), (255 - i) as u8);
        }
        gpa.deallocate(shrunk.cast(), new);
    }
}

#[test]
fn arena_shrink_realigns_when_the_old_pointer_is_insufficient() {
    let mut storage = [0u8; 128 * 1024];
    let base = storage.as_mut_ptr() as usize;
    let offset = (8 + 64 - base % 64) % 64;
    let backing = FixedBufferAllocator::new(&mut storage[offset..]);
    let arena = Arena::new_in(&backing);
    let old = Layout::from_size_align(32, 8).unwrap();
    let new = Layout::from_size_align(16, 64).unwrap();
    let ptr = arena.allocate(old).unwrap();
    assert_ne!(ptr.cast::<u8>().as_ptr() as usize % new.align(), 0);
    unsafe {
        for i in 0..new.size() {
            ptr.cast::<u8>().as_ptr().add(i).write((i + 1) as u8);
        }
        let shrunk = arena.shrink(ptr.cast(), old, new).unwrap();
        assert_eq!(shrunk.cast::<u8>().as_ptr() as usize % new.align(), 0);
        for i in 0..new.size() {
            assert_eq!(*shrunk.cast::<u8>().as_ptr().add(i), (i + 1) as u8);
        }
    }
}

#[test]
fn page_allocators_reject_unsupported_over_alignment() {
    let pages = FakePages { page_size: 4096 };
    let heap = Heap::from_pages(&pages);
    let layout = Layout::from_size_align(64, pages.page_size() * 2).unwrap();
    assert!(heap.allocate(layout).is_err());

    let gpa = Gpa::new(&pages);
    assert!(gpa.allocate(layout).is_err());
}

#[test]
fn heap_vec_and_arena() {
    let pages = FakePages { page_size: 4096 };
    let heap = Heap::from_pages(&pages);
    {
        let mut v: Vec<u8, Heap> = Vec::new_in(heap);
        v.extend_from_slice(b"hello");
        assert_eq!(&*v, b"hello");
    }
    let mut arena = Arena::new_in(heap);
    let mut v: Vec<u32, &Arena<Heap>> = Vec::new_in(&arena);
    v.push(1);
    v.push(2);
    assert_eq!(v.as_slice(), &[1, 2]);
    drop(v);
    arena.reset();
}

#[test]
fn reset_retain_caps_reserved_after_spike() {
    let mut arena = Arena::new_in(Gpa::process());
    // Force several growth blocks by allocating past the default 64 KiB first block.
    {
        let mut big: Vec<u8, &Arena<_>> = Vec::new_in(&arena);
        big.resize(200 * 1024, 0xCD);
        assert!(arena.reserved_bytes() >= 200 * 1024);
    }
    let spiked = arena.reserved_bytes();
    assert!(spiked > 64 * 1024);

    arena.reset_retain(64 * 1024);
    assert!(
        arena.reserved_bytes() <= 64 * 1024,
        "reserved {} after retain",
        arena.reserved_bytes()
    );
    assert_eq!(arena.allocated_bytes(), 0);

    // Still usable after retain.
    {
        let mut v: Vec<u8, &Arena<_>> = Vec::new_in(&arena);
        v.extend_from_slice(b"ok");
        assert_eq!(&*v, b"ok");
    }
}

#[test]
fn reset_retain_zero_frees_all_blocks() {
    let mut arena = Arena::with_capacity_in(4096, Gpa::process());
    assert!(arena.reserved_bytes() >= 4096);
    {
        let mut v: Vec<u8, &Arena<_>> = Vec::new_in(&arena);
        v.push(1);
    }
    arena.reset_retain(0);
    assert_eq!(arena.reserved_bytes(), 0);
    assert_eq!(arena.allocated_bytes(), 0);
    // Can grow again from empty.
    {
        let mut v: Vec<u8, &Arena<_>> = Vec::new_in(&arena);
        v.extend_from_slice(b"again");
        assert_eq!(&*v, b"again");
    }
    assert!(arena.reserved_bytes() > 0);
}

#[test]
fn presized_arena_survives_the_matching_retain_limit() {
    let capacity = 8 * 1024;
    let mut arena = Arena::with_capacity_in(capacity, Gpa::process());
    assert_eq!(arena.reserved_bytes(), capacity);

    {
        let mut dynamic = Vec::new_in(&arena);
        dynamic.extend_from_slice(b"request-scoped response");
    }
    arena.reset_retain(capacity);

    assert_eq!(arena.reserved_bytes(), capacity);
    assert_eq!(arena.allocated_bytes(), 0);
}

#[test]
fn arena_mark_and_temp_rewind() {
    let mut arena = Arena::new_in(Gpa::process());
    let allocated_before_temp = arena.allocated_bytes();

    {
        let temp = ArenaTemp::new(&mut arena);
        let mut inner: Vec<u8, &Arena<_>> = Vec::new_in(temp.arena());
        inner.extend_from_slice(b"temp-data-xxxxx");
        assert!(temp.arena().allocated_bytes() > allocated_before_temp);
        drop(inner);
    } // ArenaTemp drops → reset_to_mark

    assert_eq!(arena.allocated_bytes(), allocated_before_temp);

    // Manual mark/pop
    let mark = arena.mark();
    {
        let mut t: Vec<u32, &Arena<_>> = Vec::new_in(&arena);
        t.push(42);
    }
    arena.reset_to_mark(mark);
    assert_eq!(arena.allocated_bytes(), allocated_before_temp);
}

#[test]
fn gpa_small_alloc_reuses_freelist() {
    let pages = FakePages { page_size: 4096 };
    let gpa = Gpa::new(&pages);
    let layout = Layout::from_size_align(64, 8).unwrap();

    let p1 = gpa.allocate(layout).unwrap();
    assert!(p1.len() >= 64);
    let mapped_after_first = gpa.stats().mapped_slab_bytes;
    // First refill maps a ~64 KiB slab (page-rounded).
    assert!(mapped_after_first >= 64 * 1024);

    unsafe {
        gpa.deallocate(p1.cast(), layout);
    }
    assert!(gpa.stats().freelist_bytes >= 64);

    // Second alloc should reuse freelist without mapping another slab page.
    let p2 = gpa.allocate(layout).unwrap();
    assert_eq!(gpa.stats().mapped_slab_bytes, mapped_after_first);
    unsafe {
        gpa.deallocate(p2.cast(), layout);
    }
}

#[test]
fn gpa_vec_churn_and_large_fallback() {
    let pages = FakePages { page_size: 4096 };
    let gpa = Gpa::new(&pages);
    {
        let mut v: Vec<u32, &Gpa> = Vec::new_in(&gpa);
        for i in 0..100 {
            v.push(i);
        }
        assert_eq!(v.len(), 100);
        assert_eq!(v[99], 99);
    }
    // Large allocation goes through page path.
    let big = Layout::from_size_align(16 * 1024, 8).unwrap();
    let p = gpa.allocate(big).unwrap();
    assert!(p.len() >= 16 * 1024);
    unsafe {
        gpa.deallocate(p.cast(), big);
    }
}

#[test]
fn gpa_page_sharded_free_returns_to_owning_slab() {
    let pages = FakePages { page_size: 4096 };
    let gpa = Gpa::new(&pages);
    let layout = Layout::from_size_align(64, 8).unwrap();
    // Exhaust one slab of 64-byte chunks → forces a second slab.
    // Usable = 64K - header; ≈ 1024 chunks minus header/class.
    let mut ptrs = Vec::new();
    for _ in 0..1100 {
        ptrs.push(gpa.allocate(layout).unwrap());
    }
    assert!(gpa.stats().slab_count >= 2);
    let mapped = gpa.stats().mapped_slab_bytes;

    // Free a chunk from the first slab; next alloc must reuse (no new map).
    unsafe {
        gpa.deallocate(ptrs[0].cast(), layout);
    }
    assert!(gpa.stats().freelist_bytes >= 64);
    let p = gpa.allocate(layout).unwrap();
    assert_eq!(gpa.stats().mapped_slab_bytes, mapped);
    unsafe {
        gpa.deallocate(p.cast(), layout);
        for p in ptrs.into_iter().skip(1) {
            gpa.deallocate(p.cast(), layout);
        }
    }
}

#[test]
fn gpa_alloc_prefers_same_slab_until_empty() {
    let pages = FakePages { page_size: 4096 };
    let gpa = Gpa::new(&pages);
    let layout = Layout::from_size_align(128, 8).unwrap();
    let a = gpa.allocate(layout).unwrap().cast::<u8>();
    let b = gpa.allocate(layout).unwrap().cast::<u8>();
    // Same 64 KiB aligned region (O(1) header base).
    assert_eq!(
        (a.as_ptr() as usize) & !(64 * 1024 - 1),
        (b.as_ptr() as usize) & !(64 * 1024 - 1)
    );
    assert_eq!(gpa.stats().slab_count, 1);
    unsafe {
        gpa.deallocate(a, layout);
        gpa.deallocate(b, layout);
    }
}

#[test]
fn gpa_o1_header_matches_mask() {
    let pages = FakePages { page_size: 4096 };
    let gpa = Gpa::new(&pages);
    let layout = Layout::from_size_align(64, 8).unwrap();
    let p = gpa.allocate(layout).unwrap();
    let ptr = p.as_ptr() as *mut u8;
    let hdr_addr = (ptr as usize) & !(64 * 1024 - 1);
    // Chunks live after the header inside the same aligned page.
    assert!(ptr as usize > hdr_addr);
    assert!(ptr as usize - hdr_addr < 64 * 1024);
    unsafe {
        gpa.deallocate(p.cast(), layout);
    }
}

#[test]
fn gpa_unmaps_extra_fully_free_slabs() {
    let pages = FakePages { page_size: 4096 };
    let gpa = Gpa::new(&pages);
    let layout = Layout::from_size_align(64, 8).unwrap();
    // Two slabs + a few into a third.
    let n = 2200;
    let mut ptrs = Vec::with_capacity(n);
    for _ in 0..n {
        ptrs.push(gpa.allocate(layout).unwrap());
    }
    assert!(gpa.stats().slab_count >= 2);
    let mapped_high = gpa.stats().mapped_slab_bytes;

    unsafe {
        for p in ptrs {
            gpa.deallocate(p.cast(), layout);
        }
    }
    assert!(
        gpa.stats().slab_count <= 1,
        "expected at most one cached free slab, got {}",
        gpa.stats().slab_count
    );
    assert!(
        gpa.stats().mapped_slab_bytes < mapped_high,
        "mapped {} should drop below peak {}",
        gpa.stats().mapped_slab_bytes,
        mapped_high
    );
    let p = gpa.allocate(layout).unwrap();
    unsafe {
        gpa.deallocate(p.cast(), layout);
    }
}

#[test]
fn gpa_keeps_single_fully_free_slab_as_cache() {
    let pages = FakePages { page_size: 4096 };
    let gpa = Gpa::new(&pages);
    let layout = Layout::from_size_align(64, 8).unwrap();
    let p = gpa.allocate(layout).unwrap();
    let mapped = gpa.stats().mapped_slab_bytes;
    unsafe {
        gpa.deallocate(p.cast(), layout);
    }
    assert_eq!(gpa.stats().slab_count, 1);
    assert_eq!(gpa.stats().mapped_slab_bytes, mapped);
    let p2 = gpa.allocate(layout).unwrap();
    assert_eq!(gpa.stats().mapped_slab_bytes, mapped);
    unsafe {
        gpa.deallocate(p2.cast(), layout);
    }
}

#[test]
fn gpa_local_free_promotes_when_alloc_list_empty() {
    let pages = FakePages { page_size: 4096 };
    let gpa = Gpa::new(&pages);
    let layout = Layout::from_size_align(64, 8).unwrap();
    // Open the first slab.
    let first = gpa.allocate(layout).unwrap();
    assert_eq!(gpa.stats().slab_count, 1);
    let mut ptrs = vec![first];
    // Drain the first slab completely (until a second slab appears).
    while gpa.stats().slab_count == 1 {
        ptrs.push(gpa.allocate(layout).unwrap());
        assert!(ptrs.len() < 2000, "first slab never exhausted");
    }
    // Last pointer is on slab 2 — drop it so we only free slab-1 chunks next.
    unsafe {
        gpa.deallocate(ptrs.pop().unwrap().cast(), layout);
    }
    assert!(!ptrs.is_empty());
    let mapped = gpa.stats().mapped_slab_bytes;
    // Frees go to local_free; next alloc promotes and reuses without mapping more.
    unsafe {
        for p in ptrs {
            gpa.deallocate(p.cast(), layout);
        }
    }
    let p = gpa.allocate(layout).unwrap();
    assert_eq!(gpa.stats().mapped_slab_bytes, mapped);
    unsafe {
        gpa.deallocate(p.cast(), layout);
    }
}
