#![feature(allocator_api)]
//! Explicit allocators: page-backed [`Heap`], size-class [`Gpa`], bump [`Arena`],
//! [`ProcessHeap`], [`FixedBufferAllocator`], [`TrackingAllocator`]. Pass them into `*_in` APIs;
//! there is no ambient global allocator policy.
//!
//! - [`Pages`] on [`System`](default_contract::System): OS map/unmap.
//! - [`Heap`]: page-granular slabs.
//! - [`Gpa`]: freelist over pages (worker-local, `!Send`).
//! - [`ProcessHeap`]: process-wide [`Send`] + [`Sync`] page root.
//! - [`Arena`]: scoped bump on any allocator; [`Arena::reset_retain`] for request reuse.

use std::{
    alloc::{AllocError, Allocator, Layout},
    cell::RefCell,
    mem::size_of,
    ptr::NonNull,
    rc::Rc,
};

use default_contract::Pages;

/// Process-wide [`Pages`] via the process heap with page-sized, page-aligned maps.
///
/// Used when a long-lived allocator must not borrow a runtime [`default_contract::System`]
/// (worker `'static` context, UI `FrameArena`). Prefer `system` as [`Pages`]
/// inside a frame when available.
#[derive(Clone, Copy, Debug, Default)]
pub struct ProcessPages;

impl ProcessPages {
    /// Shared static handle for `'static` [`Heap`] / [`Gpa`].
    pub fn get() -> &'static ProcessPages {
        static PAGES: ProcessPages = ProcessPages;
        &PAGES
    }
}

// SAFETY: `map` allocates complete page-sized/page-aligned regions and `unmap`
// releases the exact layout described by the caller's mapping token.
unsafe impl Pages for ProcessPages {
    fn page_size(&self) -> usize {
        4096
    }

    fn map(&self, pages: usize) -> Result<*mut u8, AllocError> {
        let pages = pages.max(1);
        let page_size = self.page_size();
        let size = pages.checked_mul(page_size).ok_or(AllocError)?;
        let layout = Layout::from_size_align(size, page_size).map_err(|_| AllocError)?;
        let ptr = unsafe { std::alloc::alloc(layout) };
        if ptr.is_null() {
            Err(AllocError)
        } else {
            Ok(ptr)
        }
    }

    unsafe fn unmap(&self, ptr: *mut u8, pages: usize) {
        let pages = pages.max(1);
        let page_size = self.page_size();
        let size = pages
            .checked_mul(page_size)
            .expect("a mapped page count cannot overflow on unmap");
        let layout = Layout::from_size_align(size, page_size).expect("valid layout");
        unsafe { std::alloc::dealloc(ptr, layout) }
    }
}

/// Process-wide page heap: [`Send`] + [`Sync`] + [`Copy`] + [`Clone`].
///
/// Use for roots that must cross OS threads (shared clients/pools). Prefer [`Gpa::process`] for
/// worker-local freelists. Not an ambient `std::alloc::Global` default — pass it explicitly.
#[derive(Clone, Copy, Debug, Default)]
pub struct ProcessHeap;

impl ProcessHeap {
    pub const fn new() -> Self {
        Self
    }

    fn heap(self) -> Heap<'static> {
        Heap::from_pages(ProcessPages::get())
    }
}

// SAFETY: delegates to [`Heap`] over [`ProcessPages`]; mappings are owned by this root.
unsafe impl Allocator for ProcessHeap {
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        self.heap().allocate(layout)
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        unsafe { self.heap().deallocate(ptr, layout) }
    }

    unsafe fn grow(
        &self,
        ptr: NonNull<u8>,
        old_layout: Layout,
        new_layout: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        unsafe { self.heap().grow(ptr, old_layout, new_layout) }
    }

    unsafe fn shrink(
        &self,
        ptr: NonNull<u8>,
        old_layout: Layout,
        new_layout: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        unsafe { self.heap().shrink(ptr, old_layout, new_layout) }
    }
}

/// Runtime general-purpose allocator backed by [`Pages`] (Zig `page_allocator` style).
///
/// Allocations are rounded up to whole pages and mapped via `pages.map`; frees call
/// `pages.unmap`. Prefer an [`Arena`] on top of this for high-churn request/frame work.
///
/// `Heap` is `Copy` — cheap to pass as the explicit `alloc` argument.
#[derive(Clone, Copy)]
pub struct Heap<'a> {
    pages: &'a dyn Pages,
}

impl<'a> Heap<'a> {
    /// Byte allocator that maps/unmaps through `pages`.
    pub fn from_pages(pages: &'a dyn Pages) -> Self {
        Self { pages }
    }

    fn pages_for(layout: Layout, page_size: usize) -> usize {
        let page_size = page_size.max(1);
        let need = layout.size().max(1).max(layout.align());
        need.div_ceil(page_size)
    }
}

unsafe impl Allocator for Heap<'_> {
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        let page_size = self.pages.page_size().max(1);
        if layout.align() > page_size {
            return Err(AllocError);
        }
        let n_pages = Self::pages_for(layout, page_size);
        let ptr = self.pages.map(n_pages)?;
        let addr = NonNull::new(ptr).ok_or(AllocError)?;
        Ok(NonNull::slice_from_raw_parts(addr, n_pages * page_size))
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        let page_size = self.pages.page_size().max(1);
        let n_pages = Self::pages_for(layout, page_size);
        unsafe { self.pages.unmap(ptr.as_ptr(), n_pages) };
    }

    unsafe fn grow(
        &self,
        ptr: NonNull<u8>,
        old_layout: Layout,
        new_layout: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        debug_assert!(new_layout.size() >= old_layout.size());
        let page_size = self.pages.page_size().max(1);
        let old_pages = Self::pages_for(old_layout, page_size);
        let new_pages = Self::pages_for(new_layout, page_size);
        if new_layout.align() > page_size {
            return Err(AllocError);
        }
        if new_pages == old_pages {
            return Ok(NonNull::slice_from_raw_parts(ptr, new_pages * page_size));
        }
        let new_ptr = self.allocate(new_layout)?;
        unsafe {
            core::ptr::copy_nonoverlapping(
                ptr.as_ptr(),
                new_ptr.cast::<u8>().as_ptr(),
                old_layout.size(),
            );
            self.deallocate(ptr, old_layout);
        }
        Ok(new_ptr)
    }

    unsafe fn shrink(
        &self,
        ptr: NonNull<u8>,
        old_layout: Layout,
        new_layout: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        debug_assert!(new_layout.size() <= old_layout.size());
        let page_size = self.pages.page_size().max(1);
        let old_pages = Self::pages_for(old_layout, page_size);
        let new_pages = Self::pages_for(new_layout, page_size);
        if new_layout.align() > page_size {
            return Err(AllocError);
        }
        if new_pages == old_pages {
            return Ok(NonNull::slice_from_raw_parts(ptr, new_pages * page_size));
        }
        let new_ptr = self.allocate(new_layout)?;
        unsafe {
            core::ptr::copy_nonoverlapping(
                ptr.as_ptr(),
                new_ptr.cast::<u8>().as_ptr(),
                new_layout.size(),
            );
            self.deallocate(ptr, old_layout);
        }
        Ok(new_ptr)
    }
}

/// Size classes for [`Gpa`] freelists (bytes). All are multiples of 16 so common
/// alignments (1–16) carve cleanly from a page-aligned slab.
const GPA_SIZE_CLASSES: [usize; 14] = [
    16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 2048, 4096,
];
const GPA_N_CLASSES: usize = GPA_SIZE_CLASSES.len();
/// Allocations larger than this (or stricter align) fall through to page-round map.
const GPA_MAX_SMALL: usize = 4096;
/// Slab / "mimalloc page" size (power of two). Header lives at the aligned base so
/// `free` is O(1): `header = ptr & !(GPA_SLAB_BYTES - 1)`.
const GPA_SLAB_BYTES: usize = 64 * 1024;
/// Magic in [`SlabHeader`] for debug checks on free.
const GPA_SLAB_MAGIC: u32 = 0x4750_4131; // "GPA1"

/// In-page header at the start of each 64 KiB-aligned slab (mimalloc-style).
///
/// Chunks of one size class follow the header. Free finds the owner with a mask —
/// no linear scan of a side table.
///
/// **Multi-list (per slab):**
/// - [`SlabHeader::free_head`] — alloc hot path (pop)
/// - [`SlabHeader::local_free_head`] — deferred frees; promoted into `free_head` when
///   the alloc list is empty (mimalloc local_free). Keeps alloc walking a stable list
///   while frees batch on the side. (No `thread_free`: [`Gpa`] is not `Sync`.)
#[repr(C)]
struct SlabHeader {
    magic: u32,
    class: u32,
    /// Free chunks on the alloc list.
    free_count: u32,
    /// Free chunks on the deferred local list.
    local_free_count: u32,
    capacity: u32,
    /// OS pages originally mapped (from `map_base`).
    n_pages: u32,
    /// Alloc freelist (first word of each free chunk = next).
    free_head: *mut u8,
    /// Deferred freelist; swapped into `free_head` when that is empty.
    local_free_head: *mut u8,
    /// Raw `Pages::map` base (may be below this header if we aligned up).
    map_base: *mut u8,
    /// Next partial slab of the same class, or null.
    next_partial: *mut SlabHeader,
}

/// Worker-local general-purpose allocator over [`Pages`] (Zig GPA / Seastar shard heap).
///
/// Small sizes use **page-sharded freelists** (mimalloc-style): each ~64 KiB aligned slab
/// owns multi-list free state; `free` is **O(1)** via address mask to the in-page header.
/// Large sizes map whole pages like [`Heap`]. **Not `Sync`** — free only on the owning worker.
///
/// **Clone** shares freelist state (`Rc`) so `Client` / `Connection` can store `Gpa` as
/// their `A: Allocator + Clone`. Prefer [`Gpa::process`] for long-lived worker objects
/// that cannot borrow a frame `System`; use [`Gpa::new`]`(system)` inside a frame when
/// you want slabs on the runtime's pages.
///
/// **Free policy (gpa-like):** free pushes onto the slab's `local_free` list; alloc pops
/// from `free`, promoting `local_free` when needed. Prefer [`Arena`] for high-churn
/// request scratch.
///
/// Fully free slabs unmap when a sibling of the same class exists (one free slab kept as
/// cache). On drop of the last clone, every remaining slab is unmapped.
#[derive(Clone)]
pub struct Gpa<'a> {
    inner: Rc<GpaInner<'a>>,
}

impl std::fmt::Debug for Gpa<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = self.stats();
        f.debug_struct("Gpa")
            .field("freelist_bytes", &s.freelist_bytes)
            .field("mapped_slab_bytes", &s.mapped_slab_bytes)
            .field("slabs", &s.slab_count)
            .finish()
    }
}

struct GpaInner<'a> {
    pages: &'a dyn Pages,
    state: RefCell<GpaState<'a>>,
}

struct GpaState<'a> {
    /// All live slab headers (for drop / sibling checks). Not used on the free hot path.
    slabs: Vec<*mut SlabHeader, Heap<'a>>,
    /// Preferred slab to allocate from for each size class.
    active: [*mut SlabHeader; GPA_N_CLASSES],
    /// Head of the partial-slab list for each class (any free chunks left).
    partial_head: [*mut SlabHeader; GPA_N_CLASSES],
    freelist_bytes: usize,
    mapped_slab_bytes: usize,
}

/// Snapshot of [`Gpa`] freelist / slab accounting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpaStats {
    pub freelist_bytes: usize,
    pub mapped_slab_bytes: usize,
    /// Number of size-class slabs currently mapped.
    pub slab_count: usize,
}

impl<'a> Gpa<'a> {
    /// Empty GPA over `pages` (no slabs until the first small alloc).
    pub fn new(pages: &'a dyn Pages) -> Self {
        Self {
            inner: Rc::new(GpaInner {
                pages,
                state: RefCell::new(GpaState {
                    slabs: Vec::new_in(Heap::from_pages(pages)),
                    active: [core::ptr::null_mut(); GPA_N_CLASSES],
                    partial_head: [core::ptr::null_mut(); GPA_N_CLASSES],
                    freelist_bytes: 0,
                    mapped_slab_bytes: 0,
                }),
            }),
        }
    }

    /// Long-lived GPA over [`ProcessPages`] — safe to store in `'static` worker context
    /// and pass as `Client` / `Connection` allocator.
    pub fn process() -> Gpa<'static> {
        Gpa::new(ProcessPages::get())
    }

    /// Freelist / slab diagnostics.
    pub fn stats(&self) -> GpaStats {
        let state = self.inner.state.borrow();
        GpaStats {
            freelist_bytes: state.freelist_bytes,
            mapped_slab_bytes: state.mapped_slab_bytes,
            slab_count: state.slabs.len(),
        }
    }

    fn class_for(layout: Layout) -> Option<usize> {
        let size = layout.size().max(1);
        let align = layout.align().max(1);
        if size > GPA_MAX_SMALL {
            return None;
        }
        for (i, &class) in GPA_SIZE_CLASSES.iter().enumerate() {
            if class >= size && class >= align && class % align == 0 {
                return Some(i);
            }
        }
        None
    }

    fn pages_for(layout: Layout, page_size: usize) -> usize {
        let page_size = page_size.max(1);
        let need = layout.size().max(1).max(layout.align());
        need.div_ceil(page_size)
    }

    /// O(1): slab header at the 64 KiB-aligned base of `ptr`.
    #[inline]
    fn header_from_ptr(ptr: *mut u8) -> *mut SlabHeader {
        ptr.map_addr(|addr| addr & !(GPA_SLAB_BYTES - 1))
            .cast::<SlabHeader>()
    }

    /// Bytes reserved for the header at the start of each aligned slab (class-aligned).
    #[inline]
    fn header_bytes(class_size: usize) -> usize {
        size_of::<SlabHeader>().div_ceil(class_size) * class_size
    }

    /// Total free chunks on this slab (`free` + `local_free`).
    #[inline]
    fn slab_available(h: &SlabHeader) -> u32 {
        h.free_count.saturating_add(h.local_free_count)
    }

    /// Promote deferred frees into the alloc list (mimalloc local_free → free).
    #[inline]
    fn promote_local_free(h: &mut SlabHeader) {
        if h.free_head.is_null() && !h.local_free_head.is_null() {
            h.free_head = h.local_free_head;
            h.free_count = h.local_free_count;
            h.local_free_head = core::ptr::null_mut();
            h.local_free_count = 0;
        }
    }

    /// Pop one free chunk from `hdr`. Returns null if both lists are empty.
    fn pop_from_header(state: &mut GpaState<'_>, hdr: *mut SlabHeader) -> *mut u8 {
        // SAFETY: `hdr` is a live slab we own.
        let h = unsafe { &mut *hdr };
        debug_assert_eq!(h.magic, GPA_SLAB_MAGIC);
        let class_size = GPA_SIZE_CLASSES[h.class as usize];
        Self::promote_local_free(h);
        let head = h.free_head;
        if head.is_null() {
            return core::ptr::null_mut();
        }
        let next = unsafe { *(head as *mut *mut u8) };
        h.free_head = next;
        h.free_count = h.free_count.saturating_sub(1);
        state.freelist_bytes = state.freelist_bytes.saturating_sub(class_size);
        if Self::slab_available(h) == 0 {
            let class = h.class as usize;
            Self::unlink_partial(state, class, hdr);
            if state.active[class] == hdr {
                state.active[class] = core::ptr::null_mut();
            }
        }
        head
    }

    fn unlink_partial(state: &mut GpaState<'_>, class: usize, hdr: *mut SlabHeader) {
        let mut cur = state.partial_head[class];
        let mut prev: *mut SlabHeader = core::ptr::null_mut();
        while !cur.is_null() {
            if cur == hdr {
                let next = unsafe { (*cur).next_partial };
                unsafe {
                    (*cur).next_partial = core::ptr::null_mut();
                }
                if prev.is_null() {
                    state.partial_head[class] = next;
                } else {
                    unsafe {
                        (*prev).next_partial = next;
                    }
                }
                return;
            }
            prev = cur;
            cur = unsafe { (*cur).next_partial };
        }
    }

    fn link_partial(state: &mut GpaState<'_>, class: usize, hdr: *mut SlabHeader) {
        let mut cur = state.partial_head[class];
        while !cur.is_null() {
            if cur == hdr {
                return;
            }
            cur = unsafe { (*cur).next_partial };
        }
        unsafe {
            (*hdr).next_partial = state.partial_head[class];
        }
        state.partial_head[class] = hdr;
    }

    fn pop_or_refill(&self, class: usize) -> Result<*mut u8, AllocError> {
        {
            let mut state = self.inner.state.borrow_mut();
            let active = state.active[class];
            if !active.is_null() {
                let p = Self::pop_from_header(&mut state, active);
                if !p.is_null() {
                    return Ok(p);
                }
            }
            let mut cur = state.partial_head[class];
            while !cur.is_null() {
                let next = unsafe { (*cur).next_partial };
                let p = Self::pop_from_header(&mut state, cur);
                if !p.is_null() {
                    state.active[class] = cur;
                    return Ok(p);
                }
                cur = next;
            }
        }
        self.refill_class(class)?;
        let mut state = self.inner.state.borrow_mut();
        let active = state.active[class];
        if active.is_null() {
            return Err(AllocError);
        }
        let p = Self::pop_from_header(&mut state, active);
        if p.is_null() {
            return Err(AllocError);
        }
        Ok(p)
    }

    fn refill_class(&self, class: usize) -> Result<(), AllocError> {
        // Reserve bookkeeping before mapping the slab. Once the map succeeds, publishing
        // its header below cannot allocate or abort.
        self.inner
            .state
            .borrow_mut()
            .slabs
            .try_reserve(1)
            .map_err(|_| AllocError)?;
        let class_size = GPA_SIZE_CLASSES[class];
        let page_size = self.inner.pages.page_size().max(1);
        // Map enough raw space to always place a GPA_SLAB_BYTES window on a 64K boundary.
        let map_bytes = GPA_SLAB_BYTES.checked_mul(2).ok_or(AllocError)?;
        let n_pages = map_bytes.div_ceil(page_size).max(1);
        let mapped_bytes = n_pages.checked_mul(page_size).ok_or(AllocError)?;
        let raw = self.inner.pages.map(n_pages)?;
        let raw_addr = raw as usize;
        let Some(aligned) = raw_addr
            .checked_add(GPA_SLAB_BYTES - 1)
            .map(|value| value & !(GPA_SLAB_BYTES - 1))
        else {
            unsafe { self.inner.pages.unmap(raw, n_pages) };
            return Err(AllocError);
        };
        let fits = aligned
            .checked_add(GPA_SLAB_BYTES)
            .zip(raw_addr.checked_add(mapped_bytes))
            .is_some_and(|(end, mapped_end)| end <= mapped_end);
        if !fits {
            unsafe { self.inner.pages.unmap(raw, n_pages) };
            return Err(AllocError);
        }
        let hdr = raw.map_addr(|_| aligned).cast::<SlabHeader>();
        let header_bytes = Self::header_bytes(class_size);
        if header_bytes + class_size > GPA_SLAB_BYTES {
            unsafe { self.inner.pages.unmap(raw, n_pages) };
            return Err(AllocError);
        }
        let chunks = (GPA_SLAB_BYTES - header_bytes) / class_size;
        if chunks == 0 {
            unsafe { self.inner.pages.unmap(raw, n_pages) };
            return Err(AllocError);
        }
        let chunk0 = unsafe { (hdr as *mut u8).add(header_bytes) };

        let mut free_head: *mut u8 = core::ptr::null_mut();
        for i in (0..chunks).rev() {
            let chunk = unsafe { chunk0.add(i * class_size) };
            unsafe {
                *(chunk as *mut *mut u8) = free_head;
            }
            free_head = chunk;
        }

        unsafe {
            hdr.write(SlabHeader {
                magic: GPA_SLAB_MAGIC,
                class: class as u32,
                free_count: chunks as u32,
                local_free_count: 0,
                capacity: chunks as u32,
                n_pages: n_pages as u32,
                free_head,
                local_free_head: core::ptr::null_mut(),
                map_base: raw,
                next_partial: core::ptr::null_mut(),
            });
        }

        let mut state = self.inner.state.borrow_mut();
        state.slabs.push(hdr);
        state.mapped_slab_bytes = state.mapped_slab_bytes.saturating_add(mapped_bytes);
        state.freelist_bytes = state.freelist_bytes.saturating_add(chunks * class_size);
        Self::link_partial(&mut state, class, hdr);
        state.active[class] = hdr;
        Ok(())
    }

    fn push_free(&self, class: usize, ptr: *mut u8) {
        let class_size = GPA_SIZE_CLASSES[class];
        let hdr = Self::header_from_ptr(ptr);
        let mut state = self.inner.state.borrow_mut();
        // SAFETY: small allocs always come from our aligned slabs. Keep this unique
        // reference scoped away from `link_partial`, which updates the same header through
        // its raw list pointer.
        let was_empty = unsafe {
            let h = &mut *hdr;
            debug_assert_eq!(h.magic, GPA_SLAB_MAGIC);
            debug_assert_eq!(h.class as usize, class);

            // Deferred free: do not interleave with the alloc list until promote.
            let was_empty = Self::slab_available(h) == 0;
            *(ptr as *mut *mut u8) = h.local_free_head;
            h.local_free_head = ptr;
            h.local_free_count = h.local_free_count.saturating_add(1);
            was_empty
        };
        state.freelist_bytes = state.freelist_bytes.saturating_add(class_size);
        if was_empty {
            Self::link_partial(&mut state, class, hdr);
            state.active[class] = hdr;
        }

        let fully_free = unsafe {
            let h = &*hdr;
            Self::slab_available(h) == h.capacity
        };
        if fully_free {
            let has_sibling = state
                .slabs
                .iter()
                .any(|&s| s != hdr && unsafe { (*s).class as usize == class });
            if has_sibling {
                Self::release_slab(&mut state, self.inner.pages, hdr);
            }
        }
    }

    fn release_slab(state: &mut GpaState<'_>, pages: &dyn Pages, hdr: *mut SlabHeader) {
        let page_size = pages.page_size().max(1);
        let h = unsafe { &*hdr };
        debug_assert_eq!(h.magic, GPA_SLAB_MAGIC);
        let class = h.class as usize;
        let class_size = GPA_SIZE_CLASSES[class];
        let free_total = Self::slab_available(h) as usize;
        let n_pages = h.n_pages as usize;
        let map_base = h.map_base;

        Self::unlink_partial(state, class, hdr);
        if state.active[class] == hdr {
            state.active[class] = core::ptr::null_mut();
        }

        unsafe { pages.unmap(map_base, n_pages) };
        state.freelist_bytes = state.freelist_bytes.saturating_sub(free_total * class_size);
        state.mapped_slab_bytes = state.mapped_slab_bytes.saturating_sub(n_pages * page_size);

        if let Some(pos) = state.slabs.iter().position(|&s| s == hdr) {
            state.slabs.swap_remove(pos);
        }
    }
}

impl Drop for GpaInner<'_> {
    fn drop(&mut self) {
        let state = self.state.get_mut();
        for &hdr in state.slabs.iter() {
            let h = unsafe { &*hdr };
            unsafe { self.pages.unmap(h.map_base, h.n_pages as usize) };
        }
        state.slabs.clear();
        state.active = [core::ptr::null_mut(); GPA_N_CLASSES];
        state.partial_head = [core::ptr::null_mut(); GPA_N_CLASSES];
        state.freelist_bytes = 0;
        state.mapped_slab_bytes = 0;
    }
}

unsafe impl Allocator for Gpa<'_> {
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        if let Some(class) = Self::class_for(layout) {
            let ptr = self.pop_or_refill(class)?;
            let addr = NonNull::new(ptr).ok_or(AllocError)?;
            let class_size = GPA_SIZE_CLASSES[class];
            return Ok(NonNull::slice_from_raw_parts(addr, class_size));
        }
        // Large / strict-align path: whole pages.
        let page_size = self.inner.pages.page_size().max(1);
        if layout.align() > page_size {
            return Err(AllocError);
        }
        let n_pages = Self::pages_for(layout, page_size);
        let ptr = self.inner.pages.map(n_pages)?;
        let addr = NonNull::new(ptr).ok_or(AllocError)?;
        Ok(NonNull::slice_from_raw_parts(addr, n_pages * page_size))
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        if let Some(class) = Self::class_for(layout) {
            self.push_free(class, ptr.as_ptr());
            return;
        }
        let page_size = self.inner.pages.page_size().max(1);
        let n_pages = Self::pages_for(layout, page_size);
        unsafe { self.inner.pages.unmap(ptr.as_ptr(), n_pages) };
    }

    unsafe fn grow(
        &self,
        ptr: NonNull<u8>,
        old_layout: Layout,
        new_layout: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        debug_assert!(new_layout.size() >= old_layout.size());
        // In-class grow when both map to the same freelist class.
        if let (Some(oc), Some(nc)) = (Self::class_for(old_layout), Self::class_for(new_layout))
            && oc == nc
        {
            let class_size = GPA_SIZE_CLASSES[oc];
            return Ok(NonNull::slice_from_raw_parts(ptr, class_size));
        }
        let new_ptr = self.allocate(new_layout)?;
        unsafe {
            core::ptr::copy_nonoverlapping(
                ptr.as_ptr(),
                new_ptr.cast::<u8>().as_ptr(),
                old_layout.size(),
            );
            self.deallocate(ptr, old_layout);
        }
        Ok(new_ptr)
    }

    unsafe fn shrink(
        &self,
        ptr: NonNull<u8>,
        old_layout: Layout,
        new_layout: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        debug_assert!(new_layout.size() <= old_layout.size());
        let old_class = Self::class_for(old_layout);
        let new_class = Self::class_for(new_layout);
        if let (Some(oc), Some(nc)) = (old_class, new_class)
            && oc == nc
        {
            let class_size = GPA_SIZE_CLASSES[oc];
            return Ok(NonNull::slice_from_raw_parts(ptr, class_size));
        }
        let page_size = self.inner.pages.page_size().max(1);
        if old_class.is_none() && new_class.is_none() {
            if new_layout.align() > page_size {
                return Err(AllocError);
            }
            let old_pages = Self::pages_for(old_layout, page_size);
            let new_pages = Self::pages_for(new_layout, page_size);
            if old_pages == new_pages {
                return Ok(NonNull::slice_from_raw_parts(ptr, old_pages * page_size));
            }
        }
        // A different size class (or small/large boundary) must move: deallocation
        // after a successful shrink uses `new_layout`, so retaining the old block
        // would return it to the wrong freelist or unmap the wrong page count.
        let new_ptr = self.allocate(new_layout)?;
        unsafe {
            core::ptr::copy_nonoverlapping(
                ptr.as_ptr(),
                new_ptr.cast::<u8>().as_ptr(),
                new_layout.size(),
            );
            self.deallocate(ptr, old_layout);
        }
        Ok(new_ptr)
    }
}

const DEFAULT_ARENA_BLOCK_SIZE: usize = 64 * 1024;
const MAX_ARENA_BLOCK_SIZE: usize = 1024 * 1024;

/// Allocation policy for an [`Arena`].
///
/// The configured initial block is lazy: [`Arena::with_config_in`] stores this value without
/// reserving backing memory. The first non-zero allocation maps at least this many bytes.
/// [`Arena::reset_retain`] restores this policy whenever no block remains, so a deliberately
/// small arena does not silently fall back to the 64 KiB default after an empty request/reset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ArenaConfig {
    initial_block_size: usize,
}

impl Default for ArenaConfig {
    fn default() -> Self {
        Self {
            initial_block_size: DEFAULT_ARENA_BLOCK_SIZE,
        }
    }
}

impl ArenaConfig {
    /// Size selected for the first backing block, before alignment or a larger allocation raises
    /// the required minimum. Always at least one byte.
    pub const fn initial_block_size(&self) -> usize {
        self.initial_block_size
    }

    /// Replaces the lazy first-block size. Zero is normalized to one byte.
    pub const fn with_initial_block_size(mut self, size: usize) -> Self {
        self.initial_block_size = if size == 0 { 1 } else { size };
        self
    }
}

/// A bump allocator backed by any other [`Allocator`] (typically [`Heap`] or [`Gpa`]).
///
/// Allocate through the standard API (`Vec::new_in(&arena)` / `Box::new_in(x, &arena)`), then
/// [`reset`](Self::reset) / [`reset_retain`](Self::reset_retain) to reclaim everything at once.
/// `deallocate` is a no-op; the last allocation can [`grow`](Allocator::grow) in place when it
/// sits at the bump tip (the `Vec` push path).
///
/// Free policy: arena-like (bulk reclaim only). Backing allocator is always explicit
/// (`new_in` / `with_config_in` / `with_capacity_in`).
pub struct Arena<A: Allocator + Clone> {
    backing: A,
    state: RefCell<ArenaState<A>>,
}

struct ArenaState<A: Allocator> {
    /// Bookkeeping follows the same explicit allocator as the blocks themselves.
    blocks: Vec<Block, A>,
    /// Block currently receiving bumps (`0` after reset even if later blocks still exist).
    current_block_idx: usize,
    /// Size of the next freshly-mapped block (doubles up to 1 MiB).
    next_block_size: usize,
    /// Policy restored when reset/retention leaves the arena with no blocks.
    initial_block_size: usize,
    /// Bytes handed out since the last reset (for diagnostics / frame budgets).
    allocated_bytes: usize,
}

struct Block {
    ptr: NonNull<u8>,
    size: usize,
    /// Alignment used when the block was obtained from `backing` — must match on free.
    align: usize,
    offset: usize,
}

/// Opaque bump watermark into an [`Arena`]. Restore with [`Arena::reset_to_mark`].
///
/// Does **not** free backing blocks — only rewinds bump offsets (and `allocated_bytes`).
#[derive(Clone, Copy, Debug)]
pub struct ArenaMark {
    block_idx: usize,
    offset: usize,
    allocated_bytes: usize,
}

/// RAII scratch scope: exclusively borrows an arena, records a mark on create, and
/// [`Arena::reset_to_mark`]s on drop. Allocations obtained through [`arena`](Self::arena)
/// borrow the scope, so safe Rust cannot let them outlive its rewind.
///
/// The exclusive borrow deliberately prevents using this scope while allocator-aware
/// collections borrowing the outer arena remain live. A future region API may support
/// that pattern; this type prioritizes sound invalidation today.
///
/// ```compile_fail
/// #![feature(allocator_api)]
/// use default_memory::{Arena, ArenaTemp, Gpa};
/// let mut arena = Arena::new_in(Gpa::process());
/// let escaped = {
///     let temp = ArenaTemp::new(&mut arena);
///     let mut values = Vec::new_in(temp.arena());
///     values.push(1u8);
///     values
/// }; // `temp` would rewind storage still borrowed by `escaped`
/// drop(escaped);
/// ```
pub struct ArenaTemp<'a, A: Allocator + Clone> {
    arena: &'a mut Arena<A>,
    mark: ArenaMark,
}

impl<A: Allocator + Clone> Arena<A> {
    /// Create a new arena backed by `backing` with the lazy 64 KiB default first block.
    pub fn new_in(backing: A) -> Self {
        Self::with_config_in(ArenaConfig::default(), backing)
    }

    /// Create an allocation-free arena with explicit first-block policy.
    ///
    /// Construction stores `backing` and creates an empty allocator-aware metadata vector; it
    /// does not reserve metadata or a backing block. The first non-zero allocation is fallible
    /// through the standard [`Allocator`] API and maps at least
    /// [`ArenaConfig::initial_block_size`] bytes.
    pub fn with_config_in(config: ArenaConfig, backing: A) -> Self {
        let initial_block_size = config.initial_block_size.max(1);
        Self {
            backing: backing.clone(),
            state: RefCell::new(ArenaState {
                blocks: Vec::new_in(backing),
                current_block_idx: 0,
                next_block_size: initial_block_size,
                initial_block_size,
                allocated_bytes: 0,
            }),
        }
    }

    /// Like [`new_in`](Self::new_in), but pre-maps a first block of at least `capacity` bytes.
    ///
    /// # Panics
    ///
    /// Panics when the backing allocator cannot reserve the first block. Use
    /// [`try_with_capacity_in`](Self::try_with_capacity_in) to handle that failure.
    pub fn with_capacity_in(capacity: usize, backing: A) -> Self {
        Self::try_with_capacity_in(capacity, backing)
            .expect("allocate the Arena's requested first block")
    }

    /// Fallible form of [`with_capacity_in`](Self::with_capacity_in).
    ///
    /// # Errors
    ///
    /// Returns [`AllocError`] when the requested capacity is not representable or the
    /// backing allocator cannot reserve the first block.
    pub fn try_with_capacity_in(capacity: usize, backing: A) -> Result<Self, AllocError> {
        let capacity = capacity.max(1);
        let config = ArenaConfig::default().with_initial_block_size(capacity);
        let arena = Self::with_config_in(config, backing);
        // Map the first block now so a later allocate that fits never hits the backing path.
        arena.ensure_block(capacity, 1)?;
        Ok(arena)
    }

    /// Reset bump offsets. Blocks stay mapped for reuse. The exclusive borrow makes safe
    /// allocator-aware collections drop before their storage can be invalidated.
    ///
    /// ```compile_fail
    /// #![feature(allocator_api)]
    /// use default_memory::{Arena, Gpa};
    /// let mut arena = Arena::new_in(Gpa::process());
    /// let mut values = Vec::new_in(&arena);
    /// values.push(1u8);
    /// arena.reset(); // `values` still borrows the allocator
    /// drop(values);
    /// ```
    pub fn reset(&mut self) {
        let state = self.state.get_mut();
        for block in state.blocks.iter_mut() {
            block.offset = 0;
        }
        state.current_block_idx = 0;
        state.allocated_bytes = 0;
    }

    /// Reset bump offsets and free trailing blocks so mapped capacity is at most `limit` bytes.
    ///
    /// Zig-style `retain_with_limit`: keeps a prefix of blocks whose sizes sum to ≤ `limit`
    /// (always keeping nothing when `limit == 0`). Invalidates every bump allocation since
    /// the previous reset; the exclusive borrow enforces the same rule as [`reset`](Self::reset).
    pub fn reset_retain(&mut self, limit: usize) {
        let state = self.state.get_mut();
        // Zero every offset first so dropped blocks are unused.
        for block in state.blocks.iter_mut() {
            block.offset = 0;
        }
        state.current_block_idx = 0;
        state.allocated_bytes = 0;

        if limit == 0 {
            while let Some(block) = state.blocks.pop() {
                let layout = Layout::from_size_align(block.size, block.align)
                    .expect("block size/align formed a valid Layout on allocate");
                unsafe {
                    self.backing.deallocate(block.ptr, layout);
                }
            }
            state.next_block_size = state.initial_block_size;
            return;
        }

        let mut kept = 0usize;
        let mut retain_count = 0usize;
        for block in state.blocks.iter() {
            if keep_next(kept, block.size, limit) {
                kept = kept.saturating_add(block.size);
                retain_count += 1;
            } else {
                break;
            }
        }
        while state.blocks.len() > retain_count {
            let block = state.blocks.pop().expect("non-empty");
            let layout = Layout::from_size_align(block.size, block.align)
                .expect("block size/align formed a valid Layout on allocate");
            unsafe {
                self.backing.deallocate(block.ptr, layout);
            }
        }
        // Preserve the historical 64 KiB growth floor after a retained block. If no block
        // remains, restore the caller-selected lazy first-block policy instead of silently
        // replacing it with the default.
        let initial_block_size = state.initial_block_size;
        state.next_block_size = state
            .blocks
            .first()
            .map(|b| b.size.max(DEFAULT_ARENA_BLOCK_SIZE))
            .unwrap_or(initial_block_size);
    }

    /// Bytes currently handed out since the last [`reset`](Self::reset) /
    /// [`reset_retain`](Self::reset_retain) / [`reset_to_mark`](Self::reset_to_mark).
    pub fn allocated_bytes(&self) -> usize {
        self.state.borrow().allocated_bytes
    }

    /// Sum of mapped backing block sizes (reserved RSS capacity, not bump-used bytes).
    pub fn reserved_bytes(&self) -> usize {
        self.state
            .borrow()
            .blocks
            .iter()
            .fold(0usize, |total, block| total.saturating_add(block.size))
    }

    /// Snapshot bump state for a later [`reset_to_mark`](Self::reset_to_mark).
    pub fn mark(&self) -> ArenaMark {
        let state = self.state.borrow();
        let (block_idx, offset) = if state.blocks.is_empty() {
            (0, 0)
        } else {
            let idx = state.current_block_idx.min(state.blocks.len() - 1);
            (idx, state.blocks[idx].offset)
        };
        ArenaMark {
            block_idx,
            offset,
            allocated_bytes: state.allocated_bytes,
        }
    }

    /// Restore bump offsets to `mark`. The exclusive borrow ensures allocator-aware values
    /// made after the mark are dead. Does not free backing blocks (use
    /// [`reset_retain`](Self::reset_retain) for that).
    pub fn reset_to_mark(&mut self, mark: ArenaMark) {
        let state = self.state.get_mut();
        if state.blocks.is_empty() {
            state.current_block_idx = 0;
            state.allocated_bytes = 0;
            return;
        }
        let block_idx = mark.block_idx.min(state.blocks.len() - 1);
        for (i, block) in state.blocks.iter_mut().enumerate() {
            if i < block_idx {
                // Earlier blocks untouched (their live bumps predate the mark).
            } else if i == block_idx {
                block.offset = mark.offset.min(block.size);
            } else {
                block.offset = 0;
            }
        }
        state.current_block_idx = block_idx;
        state.allocated_bytes = mark.allocated_bytes;
    }

    /// Ensures a block that can hold `need` bytes at `align` exists and is current.
    /// Returns `Ok` when `state.blocks[current]` has room for a fresh bump of that size.
    fn ensure_block(&self, need: usize, align: usize) -> Result<(), AllocError> {
        let mut state = self.state.borrow_mut();

        // Prefer the current block if it still has room (including alignment slack).
        if let Some(block) = state.blocks.get(state.current_block_idx) {
            let start = block.ptr.as_ptr() as usize;
            let aligned = start
                .checked_add(block.offset)
                .and_then(|value| value.checked_add(align - 1))
                .ok_or(AllocError)?
                & !(align - 1);
            let required = aligned
                .checked_sub(start)
                .and_then(|offset| offset.checked_add(need))
                .ok_or(AllocError)?;
            if required <= block.size {
                return Ok(());
            }
        }

        // Try later already-mapped blocks (after a partial walk / failed grow).
        for idx in state.current_block_idx + 1..state.blocks.len() {
            let block = &state.blocks[idx];
            let start = block.ptr.as_ptr() as usize;
            // Fresh block always has offset 0 after reset; mid-frame a later block is empty.
            let aligned = start
                .checked_add(block.offset)
                .and_then(|value| value.checked_add(align - 1))
                .ok_or(AllocError)?
                & !(align - 1);
            let required = aligned
                .checked_sub(start)
                .and_then(|offset| offset.checked_add(need))
                .ok_or(AllocError)?;
            if required <= block.size {
                state.current_block_idx = idx;
                return Ok(());
            }
        }

        // Map a new block from the backing allocator.
        // An aligned address can be at most `align - 1` bytes past the block start. Adding the
        // full alignment made an exact `with_capacity_in(8192)` block 8193 bytes, so
        // `reset_retain(8192)` discarded the supposedly pre-sized request block every turn.
        let need_with_slack = need.checked_add(align - 1).ok_or(AllocError)?;
        let block_size = usize::max(state.next_block_size, need_with_slack);
        let block_layout = Layout::from_size_align(block_size, align).map_err(|_| AllocError)?;
        // Reserve metadata first: after the backing allocation succeeds, publishing the
        // block is infallible and cannot strand it on an OOM path.
        state.blocks.try_reserve(1).map_err(|_| AllocError)?;
        let backing_slice = self.backing.allocate(block_layout)?;
        let backing_ptr = backing_slice.cast::<u8>();

        state.blocks.push(Block {
            ptr: backing_ptr,
            size: block_size,
            align,
            offset: 0,
        });
        state.current_block_idx = state.blocks.len() - 1;
        state.next_block_size = usize::min(
            state.next_block_size.saturating_mul(2),
            MAX_ARENA_BLOCK_SIZE,
        );
        Ok(())
    }
}

/// Whether the next block still fits under `limit` when `kept` bytes are already retained.
fn keep_next(kept: usize, block_size: usize, limit: usize) -> bool {
    kept.saturating_add(block_size) <= limit
}

impl<'a, A: Allocator + Clone> ArenaTemp<'a, A> {
    /// Mark the arena; on drop, rewind to that mark.
    pub fn new(arena: &'a mut Arena<A>) -> Self {
        let mark = arena.mark();
        Self { arena, mark }
    }

    /// The underlying arena, borrowed for no longer than this scratch scope.
    pub fn arena(&self) -> &Arena<A> {
        &*self.arena
    }
}

impl<A: Allocator + Clone> Drop for ArenaTemp<'_, A> {
    fn drop(&mut self) {
        self.arena.reset_to_mark(self.mark);
    }
}

impl<A: Allocator + Clone> Drop for Arena<A> {
    fn drop(&mut self) {
        let state = self.state.get_mut();
        for block in state.blocks.drain(..) {
            let layout = Layout::from_size_align(block.size, block.align)
                .expect("block size/align formed a valid Layout on allocate");
            unsafe {
                self.backing.deallocate(block.ptr, layout);
            }
        }
    }
}

unsafe impl<A: Allocator + Clone> Allocator for Arena<A> {
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        let size = layout.size();
        let align = layout.align();
        if size == 0 {
            return Ok(NonNull::slice_from_raw_parts(NonNull::dangling(), 0));
        }

        self.ensure_block(size, align)?;

        let mut state = self.state.borrow_mut();
        let idx = state.current_block_idx;
        let allocated_bytes = state.allocated_bytes.checked_add(size).ok_or(AllocError)?;
        let block = &mut state.blocks[idx];
        let start = block.ptr.as_ptr() as usize;
        let aligned_ptr = start
            .checked_add(block.offset)
            .and_then(|value| value.checked_add(align - 1))
            .ok_or(AllocError)?
            & !(align - 1);
        let needed = aligned_ptr
            .checked_sub(start)
            .and_then(|offset| offset.checked_add(size))
            .ok_or(AllocError)?;
        debug_assert!(needed <= block.size);
        let block_ptr = block.ptr.as_ptr();
        block.offset = needed;
        state.allocated_bytes = allocated_bytes;

        let allocated_ptr = block_ptr.map_addr(|_| aligned_ptr);
        let allocated = unsafe { NonNull::new_unchecked(allocated_ptr) };
        Ok(NonNull::slice_from_raw_parts(allocated, size))
    }

    fn allocate_zeroed(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        let ptr = self.allocate(layout)?;
        // SAFETY: freshly bumped memory the arena owns until reset.
        unsafe {
            ptr.cast::<u8>().as_ptr().write_bytes(0, ptr.len());
        }
        Ok(ptr)
    }

    unsafe fn deallocate(&self, _ptr: NonNull<u8>, _layout: Layout) {
        // Bump arena: free is deferred to [`Arena::reset`] / drop.
    }

    unsafe fn grow(
        &self,
        ptr: NonNull<u8>,
        old_layout: Layout,
        new_layout: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        debug_assert!(
            new_layout.size() >= old_layout.size(),
            "`Allocator::grow` requires new_layout.size() >= old_layout.size()"
        );
        // In-place grow when this is the most recent bump in the current block and the
        // extra bytes still fit — the common `Vec` reallocation path.
        {
            let mut state = self.state.borrow_mut();
            let idx = state.current_block_idx;
            let extra = new_layout.size() - old_layout.size();
            let allocated_bytes = state.allocated_bytes.checked_add(extra).ok_or(AllocError)?;
            if let Some(block) = state.blocks.get_mut(idx) {
                let start = block.ptr.as_ptr() as usize;
                let old_ptr = ptr.as_ptr() as usize;
                let old_end = old_ptr.checked_add(old_layout.size());
                let tip = start.checked_add(block.offset);
                if matches!((old_end, tip), (Some(old_end), Some(tip)) if old_end == tip)
                    && old_ptr.is_multiple_of(new_layout.align())
                    && let Some(new_offset) = block.offset.checked_add(extra)
                    && new_offset <= block.size
                {
                    block.offset = new_offset;
                    state.allocated_bytes = allocated_bytes;
                    return Ok(NonNull::slice_from_raw_parts(ptr, new_layout.size()));
                }
            }
        }

        // Fall back: allocate fresh, copy, leave the old bump hole until reset.
        let new_ptr = self.allocate(new_layout)?;
        // SAFETY: `ptr` was allocated from this arena with `old_layout`; both regions
        // are non-overlapping live bumps until reset.
        unsafe {
            core::ptr::copy_nonoverlapping(
                ptr.as_ptr(),
                new_ptr.cast::<u8>().as_ptr(),
                old_layout.size(),
            );
        }
        Ok(new_ptr)
    }

    unsafe fn grow_zeroed(
        &self,
        ptr: NonNull<u8>,
        old_layout: Layout,
        new_layout: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        let new_ptr = unsafe { self.grow(ptr, old_layout, new_layout)? };
        let old_size = old_layout.size();
        let new_size = new_layout.size();
        if new_size > old_size {
            // SAFETY: the grown tail is uninitialized arena memory we own.
            unsafe {
                new_ptr
                    .cast::<u8>()
                    .as_ptr()
                    .add(old_size)
                    .write_bytes(0, new_size - old_size);
            }
        }
        Ok(new_ptr)
    }

    unsafe fn shrink(
        &self,
        ptr: NonNull<u8>,
        old_layout: Layout,
        new_layout: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        debug_assert!(
            new_layout.size() <= old_layout.size(),
            "`Allocator::shrink` requires new_layout.size() <= old_layout.size()"
        );
        // In-place shrink when this is the tip: pull the bump back so the next
        // allocate reuses the tail.
        {
            let mut state = self.state.borrow_mut();
            let idx = state.current_block_idx;
            if let Some(block) = state.blocks.get_mut(idx) {
                let start = block.ptr.as_ptr() as usize;
                let old_ptr = ptr.as_ptr() as usize;
                let old_end = old_ptr.checked_add(old_layout.size());
                let tip = start.checked_add(block.offset);
                if matches!((old_end, tip), (Some(old_end), Some(tip)) if old_end == tip)
                    && old_ptr.is_multiple_of(new_layout.align())
                {
                    let released = old_layout.size() - new_layout.size();
                    block.offset -= released;
                    state.allocated_bytes = state.allocated_bytes.saturating_sub(released);
                    return Ok(NonNull::slice_from_raw_parts(ptr, new_layout.size()));
                }
            }
        }
        // Otherwise keep the larger reservation until reset (no-op shrink).
        if (ptr.as_ptr() as usize).is_multiple_of(new_layout.align()) {
            return Ok(NonNull::slice_from_raw_parts(ptr, new_layout.size()));
        }
        let new_ptr = self.allocate(new_layout)?;
        unsafe {
            core::ptr::copy_nonoverlapping(
                ptr.as_ptr(),
                new_ptr.cast::<u8>().as_ptr(),
                new_layout.size(),
            );
        }
        Ok(new_ptr)
    }
}

/// A bump allocator over a fixed caller-owned byte slice — no heap, fails when full.
pub struct FixedBufferAllocator<'a> {
    ptr: *mut u8,
    size: usize,
    offset: std::cell::Cell<usize>,
    _marker: std::marker::PhantomData<&'a mut [u8]>,
}

impl<'a> FixedBufferAllocator<'a> {
    /// Create a new fixed-buffer allocator over `slice`.
    pub fn new(slice: &'a mut [u8]) -> Self {
        Self {
            ptr: slice.as_mut_ptr(),
            size: slice.len(),
            offset: std::cell::Cell::new(0),
            _marker: std::marker::PhantomData,
        }
    }

    /// Reset the bump offset back to zero. Exclusive access prevents safe allocator-aware
    /// values from retaining references into storage that is about to be reused.
    pub fn reset(&mut self) {
        self.offset.set(0);
    }

    /// Bytes allocated so far.
    pub fn allocated_bytes(&self) -> usize {
        self.offset.get()
    }

    /// Remaining capacity.
    pub fn remaining_bytes(&self) -> usize {
        self.size - self.offset.get()
    }
}

unsafe impl<'a> Allocator for FixedBufferAllocator<'a> {
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        let size = layout.size();
        let align = layout.align();
        if size == 0 {
            return Ok(NonNull::slice_from_raw_parts(NonNull::dangling(), 0));
        }

        let current_offset = self.offset.get();
        let start = self.ptr as usize;
        let current_ptr = start.checked_add(current_offset).ok_or(AllocError)?;
        let aligned_ptr = current_ptr.checked_add(align - 1).ok_or(AllocError)? & !(align - 1);
        let needed_offset = aligned_ptr
            .checked_sub(start)
            .and_then(|offset| offset.checked_add(size))
            .ok_or(AllocError)?;

        if needed_offset <= self.size {
            self.offset.set(needed_offset);
            let allocated_ptr = self.ptr.map_addr(|_| aligned_ptr);
            let allocated = unsafe { NonNull::new_unchecked(allocated_ptr) };
            Ok(NonNull::slice_from_raw_parts(allocated, size))
        } else {
            Err(AllocError)
        }
    }

    unsafe fn deallocate(&self, _ptr: NonNull<u8>, _layout: Layout) {
        // No-op for bump allocator.
    }
}

/// A proxy that wraps a backing allocator and tracks allocations, peak usage, and bad frees.
pub struct TrackingAllocator<A: Allocator + Clone> {
    backing: A,
    state: RefCell<TrackingState<A>>,
}

struct TrackingState<A: Allocator> {
    active_allocations: std::collections::HashMap<
        usize,
        AllocationInfo,
        std::collections::hash_map::RandomState,
        A,
    >,
    total_allocated: usize,
    current_allocated: usize,
    peak_allocated: usize,
    bad_frees: Vec<usize, A>,
}

#[derive(Clone)]
pub struct AllocationInfo {
    pub size: usize,
    pub location: &'static std::panic::Location<'static>,
}

impl<A: Allocator + Clone> TrackingAllocator<A> {
    /// Create a tracking wrapper around `backing`.
    pub fn new(backing: A) -> Self {
        Self {
            backing: backing.clone(),
            state: RefCell::new(TrackingState {
                active_allocations: std::collections::HashMap::with_hasher_in(
                    std::collections::hash_map::RandomState::new(),
                    backing.clone(),
                ),
                total_allocated: 0,
                current_allocated: 0,
                peak_allocated: 0,
                bad_frees: Vec::new_in(backing),
            }),
        }
    }

    /// `(total_allocated, current_allocated, peak_allocated)` in bytes.
    pub fn stats(&self) -> (usize, usize, usize) {
        let state = self.state.borrow();
        (
            state.total_allocated,
            state.current_allocated,
            state.peak_allocated,
        )
    }

    /// Fallibly snapshots live allocations with their sizes and allocation sites into
    /// the caller-selected allocator.
    pub fn active_allocations_in<A2: Allocator>(
        &self,
        allocator: A2,
    ) -> Result<Vec<(usize, AllocationInfo), A2>, std::collections::TryReserveError> {
        // Do not hold the RefCell borrow while reserving: `allocator` may route back
        // through this tracker (for example, callers may pass `&tracker`).
        let active_len = self.state.borrow().active_allocations.len();
        let mut allocations = Vec::new_in(allocator);
        allocations.try_reserve_exact(active_len)?;
        let output_address = if allocations.capacity() == 0 {
            None
        } else {
            Some(allocations.as_ptr() as usize)
        };

        let state = self.state.borrow();
        allocations.extend(
            state
                .active_allocations
                .iter()
                // When the output Vec uses this tracker, its own allocation was added
                // after `active_len` was captured. Exclude it from the snapshot both to
                // preserve point-in-time semantics and to stay within reserved capacity.
                .filter(|(address, _)| Some(**address) != output_address)
                .map(|(&address, info)| (address, info.clone())),
        );
        Ok(allocations)
    }

    /// Fallibly snapshots pointers that were freed but not allocated through this tracker
    /// into the caller-selected allocator.
    pub fn bad_frees_in<A2: Allocator>(
        &self,
        allocator: A2,
    ) -> Result<Vec<usize, A2>, std::collections::TryReserveError> {
        // As above, reserve before borrowing so the tracker itself is a valid output
        // allocator. Reserving only changes active allocations, never `bad_frees`.
        let bad_free_len = self.state.borrow().bad_frees.len();
        let mut bad_frees = Vec::new_in(allocator);
        bad_frees.try_reserve_exact(bad_free_len)?;
        let state = self.state.borrow();
        bad_frees.extend_from_slice(&state.bad_frees);
        Ok(bad_frees)
    }
}

unsafe impl<A: Allocator + Clone> Allocator for TrackingAllocator<A> {
    #[track_caller]
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        let size = layout.size();
        let mut state = self.state.borrow_mut();
        state
            .active_allocations
            .try_reserve(1)
            .map_err(|_| AllocError)?;
        let total_allocated = state.total_allocated.checked_add(size).ok_or(AllocError)?;
        let current_allocated = state
            .current_allocated
            .checked_add(size)
            .ok_or(AllocError)?;
        drop(state);

        let res = self.backing.allocate(layout)?;
        let ptr_addr = res.cast::<u8>().as_ptr() as usize;

        let mut state = self.state.borrow_mut();
        state.total_allocated = total_allocated;
        state.current_allocated = current_allocated;
        if state.current_allocated > state.peak_allocated {
            state.peak_allocated = state.current_allocated;
        }

        state.active_allocations.insert(
            ptr_addr,
            AllocationInfo {
                size,
                location: std::panic::Location::caller(),
            },
        );

        Ok(res)
    }

    #[track_caller]
    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        let ptr_addr = ptr.as_ptr() as usize;
        let mut state = self.state.borrow_mut();

        if let Some(info) = state.active_allocations.remove(&ptr_addr) {
            state.current_allocated -= info.size;
        } else if state.bad_frees.try_reserve(1).is_ok() {
            state.bad_frees.push(ptr_addr);
        }

        unsafe { self.backing.deallocate(ptr, layout) }
    }
}

#[cfg(test)]
#[path = "memory_test.rs"]
mod memory_test;
