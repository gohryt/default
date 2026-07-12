use std::{
    alloc::{AllocError, Allocator, Global, Layout},
    cell::Cell,
    ptr::NonNull,
    rc::Rc,
};

use crate::{Alloc, Color, DrawList, ImageId, Rect, Vec2};

/// A solid quad and an image quad land in separate batches, tagged with the
/// right texture, and the texture resets to the atlas afterwards.
#[test]
fn image_splits_batch_and_resets_texture() {
    let mut list = DrawList::new_in(Alloc::Global);
    list.quad(Rect::new(0.0, 0.0, 10.0, 10.0), Color::WHITE);
    list.image(Rect::new(0.0, 0.0, 20.0, 20.0), ImageId(3), Color::WHITE);
    list.quad(Rect::new(0.0, 0.0, 10.0, 10.0), Color::WHITE);
    list.finish();

    let textures: Vec<u32> = list.batches.iter().map(|b| b.texture).collect();
    assert_eq!(textures, [0, 3, 0], "atlas / image / atlas");
    // The trailing atlas quad merges with nothing before it (the image flushed),
    // so there are exactly three batches.
    assert_eq!(list.batches.len(), 3);
}

/// `set_texture` keeps several quads in one batch until the texture changes.
#[test]
fn set_texture_groups_quads() {
    let mut list = DrawList::new_in(Alloc::Global);
    list.set_texture(ImageId(5));
    list.quad_uv(
        Rect::new(0.0, 0.0, 4.0, 4.0),
        [0.0, 0.0],
        [1.0, 1.0],
        Color::WHITE,
    );
    list.quad_uv(
        Rect::new(4.0, 0.0, 4.0, 4.0),
        [0.0, 0.0],
        [1.0, 1.0],
        Color::WHITE,
    );
    list.finish();

    assert_eq!(list.batches.len(), 1);
    assert_eq!(list.batches[0].texture, 5);
    assert_eq!(list.batches[0].index_count, 12);
}

/// Plain solid quads stay on the atlas (texture 0) — no regression for the
/// existing UI path.
#[test]
fn solid_quads_use_atlas() {
    let mut list = DrawList::new_in(Alloc::Global);
    list.quad(Rect::new(0.0, 0.0, 1.0, 1.0), Color::WHITE);
    list.finish();
    assert_eq!(list.batches.len(), 1);
    assert_eq!(list.batches[0].texture, 0);
}

/// `Alloc::Custom` forwards `grow` to the inner allocator (so one that resizes a
/// block in place is used as such), rather than the trait's realloc-style default
/// of allocate-new + copy + free (which would only ever call `allocate`/`deallocate`).
#[test]
fn custom_alloc_forwards_grow_to_the_inner_allocator() {
    #[derive(Default)]
    struct Recording {
        grows: Cell<usize>,
    }
    // SAFETY: every method delegates to `Global` (which owns the block), so the
    // soundness contract is Global's; `grows` only counts the resize calls.
    unsafe impl Allocator for Recording {
        fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
            Global.allocate(layout)
        }
        unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
            unsafe { Global.deallocate(ptr, layout) }
        }
        unsafe fn grow(
            &self,
            ptr: NonNull<u8>,
            old: Layout,
            new: Layout,
        ) -> Result<NonNull<[u8]>, AllocError> {
            self.grows.set(self.grows.get() + 1);
            unsafe { Global.grow(ptr, old, new) }
        }
    }

    let rec = Rc::new(Recording::default());
    let mut v: Vec<u8, Alloc> = Vec::new_in(Alloc::Custom(rec.clone()));
    for i in 0..64u8 {
        v.push(i); // each capacity reallocation routes through `Alloc::grow`
    }
    assert_eq!(v.as_slice(), &(0..64).collect::<Vec<_>>());
    assert!(
        rec.grows.get() > 0,
        "Vec growth reached the inner allocator's `grow`, not the realloc default"
    );
}

/// A circle tessellates to a centre-fan plus an AA fringe; an outline to a 4-radius
/// ring (inner/outer edges feathered).
#[test]
fn circle_tessellates_with_aa_fringe() {
    let mut list = DrawList::new_in(Alloc::Global);
    list.circle(Vec2::new(50.0, 50.0), 20.0, Color::WHITE);
    // 1 centre vertex + a (rim, fringe) pair per segment.
    let v = list.vertices.len();
    assert_eq!((v - 1) % 2, 0, "rim + fringe pairs around the centre");
    let segments = (v - 1) / 2;
    assert!(
        (24..=360).contains(&segments),
        "segment count scales + clamps ({segments})"
    );
    // Per segment: a fan triangle (3 indices) + a fringe quad (6) = 9.
    assert_eq!(list.indices.len(), 9 * segments);

    let (v0, i0) = (list.vertices.len(), list.indices.len());
    list.circle_outline(Vec2::new(50.0, 50.0), 20.0, 2.0, Color::WHITE);
    let (dv, di) = (list.vertices.len() - v0, list.indices.len() - i0);
    assert_eq!(
        dv % 4,
        0,
        "four ring vertices (inner-AA, inner, outer, outer-AA) per angle"
    );
    assert_eq!(
        di,
        18 * (dv / 4),
        "three AA bands (6 indices each) per segment"
    );
}
