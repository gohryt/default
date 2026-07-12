//! Per-frame scratch allocator for the UI layer.
//!
//! [`FrameArena`] is a bump [`Arena`](default_memory::Arena) over page-backed
//! [`Heap`](default_memory::Heap) / [`ProcessPages`](default_memory::ProcessPages) —
//! the same layering as HTTP request paths, without borrowing a runtime `System`.
//! The reactive [`Host`](crate::reactive) owns one per window, **resets it at the
//! start of every frame**, and hands it to widgets through
//! [`UpdateCx::arena`](crate::reactive::UpdateCx::arena):
//!
//! ```
//! #![feature(allocator_api)]
//! use default_2d::FrameArena;
//!
//! let mut tmp = Vec::new_in(FrameArena::new());
//! tmp.extend_from_slice(b"frame-local");
//! assert_eq!(&tmp, b"frame-local");
//! ```
//!
//! Long-lived draw buffers (`DrawList`) take a PMR-style [`default_draw::Alloc`]
//! instead — they must survive across frames and reuse capacity via `clear`. Do not
//! put the frame arena under `Alloc::Custom` for the draw list.

use std::{
    alloc::{AllocError, Allocator, Layout},
    ptr::NonNull,
};

use default_memory::{Arena, Heap, ProcessPages};

/// Frame-scoped bump arena over page-backed [`Heap`] (not process `Global`).
///
/// Implements [`Allocator`] so widgets can `Vec::new_in(cx.arena())`.
pub struct FrameArena {
    inner: Arena<Heap<'static>>,
}

impl FrameArena {
    /// Empty arena; first allocation maps a block from process pages.
    pub fn new() -> Self {
        Self {
            inner: Arena::new_in(Heap::from_pages(ProcessPages::get())),
        }
    }

    /// Pre-map at least `capacity` usable bytes (typical: 64 KiB per window).
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            inner: Arena::with_capacity_in(capacity, Heap::from_pages(ProcessPages::get())),
        }
    }

    /// Reset bump offsets (blocks retained for reuse). Requires exclusive access so
    /// frame-local allocator borrows cannot survive into the next frame.
    pub fn reset(&mut self) {
        self.inner.reset();
    }

    /// Reset and free trailing blocks so reserved capacity ≤ `limit`.
    pub fn reset_retain(&mut self, limit: usize) {
        self.inner.reset_retain(limit);
    }

    /// Bytes handed out since the last reset.
    pub fn allocated_bytes(&self) -> usize {
        self.inner.allocated_bytes()
    }

    /// Mapped backing capacity.
    pub fn reserved_bytes(&self) -> usize {
        self.inner.reserved_bytes()
    }
}

impl Default for FrameArena {
    fn default() -> Self {
        Self::new()
    }
}

unsafe impl Allocator for FrameArena {
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        self.inner.allocate(layout)
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        unsafe { self.inner.deallocate(ptr, layout) }
    }

    unsafe fn grow(
        &self,
        ptr: NonNull<u8>,
        old_layout: Layout,
        new_layout: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        unsafe { self.inner.grow(ptr, old_layout, new_layout) }
    }

    unsafe fn shrink(
        &self,
        ptr: NonNull<u8>,
        old_layout: Layout,
        new_layout: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        unsafe { self.inner.shrink(ptr, old_layout, new_layout) }
    }
}

#[cfg(test)]
#[path = "arena_test.rs"]
mod arena_test;
