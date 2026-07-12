use default_draw::{Alloc, Color, DrawList};

// `Allocator`/`Atlas`/`Glyph` are private to `text`; this child module sees them
// for white-box tests of the packer and the LRU.
use crate::text::{Allocator, Atlas, Font, FontId, Glyph};

// These rasterization checks require a real system font. A font-less host is an
// invalid test environment and must fail visibly.

#[test]
fn atlas_has_white_reserved_texel() {
    let font = Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    font.with_atlas(|bytes, w, h| {
        assert_eq!(bytes[0], 255);
        assert_eq!(bytes.len(), (w * h) as usize);
    });
}

#[test]
fn measure_and_draw_produce_geometry() {
    let font = Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    assert!(font.measure("Hi") > 0.0);

    let mut list = DrawList::new_in(Alloc::Global);
    font.draw_text(&mut list, "Hi", 0.0, font.ascent(), Color::WHITE);
    // Two visible glyphs → two quads → 8 vertices, 12 indices.
    assert_eq!(list.vertices.len(), 8);
    assert_eq!(list.indices.len(), 12);
}

/// Non-ASCII glyphs bake lazily; metrics are correct on first sight and do not
/// shift when a pending glyph is packed by the between-frames flush.
#[test]
fn lazy_metrics_are_stable_across_flush() {
    let font = Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let before = font.measure("Привет, müde Welt");
    assert!(before > 0.0, "the text has a measurable advance");
    font.flush_pending();
    let after = font.measure("Привет, müde Welt");
    assert_eq!(before, after, "packing must not change glyph metrics");
}

/// Baking enough distinct glyphs to overflow the initial headroom exercises the
/// pending + growth path; the atlas must stay internally consistent throughout.
#[test]
fn lazy_bake_keeps_atlas_consistent() {
    let font = Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let version_before = font.atlas_version();

    let mut list = DrawList::new_in(Alloc::Global);
    // Cyrillic + Latin-1 Supplement; fonts lacking them rasterize their notdef.
    for code in (0x0400..0x0460).chain(0x00C0..0x0100) {
        if let Some(ch) = char::from_u32(code) {
            let text = ch.encode_utf8(&mut [0u8; 4]).to_string();
            font.draw_text(&mut list, &text, 0.0, font.ascent(), Color::WHITE);
        }
    }
    // Normally the shell flushes between frames; do it by hand here.
    font.flush_pending();
    assert!(
        !font.has_pending(),
        "flush must drain every pending glyph (packed or dropped)"
    );

    font.with_atlas(|bytes, width, height| {
        assert_eq!(
            bytes.len(),
            (width * height) as usize,
            "atlas snapshot must match its reported dimensions"
        );
        assert_eq!(
            bytes[0], 255,
            "growth must preserve the reserved white texel"
        );
    });
    assert!(
        font.atlas_version() > version_before,
        "packing new glyphs advances the atlas version"
    );
}

/// Several faces share one atlas: each keeps its own metrics, the default-face
/// API targets face 0, a stale id falls back to it, and every face draws into
/// the same coverage atlas.
#[test]
fn multiple_faces_share_one_atlas() {
    let data = Font::system_data(&crate::text::TEST_DB)
        .expect("the test environment provides a system font");
    // The same family at two sizes — two faces, one shared atlas.
    let font = Font::from_data_faces(&[(&data, 16.0), (&data, 24.0)], 1.0).unwrap();
    assert_eq!(font.face_count(), 2);

    let small = font.measure("Hi");
    let big = font.measure_face(FontId(1), "Hi");
    assert!(small > 0.0, "the primary face measures non-zero");
    assert!(
        big > small,
        "the 24px face advances wider than the 16px face"
    );
    // The default-face call targets face 0.
    assert_eq!(font.measure_face(FontId::DEFAULT, "Hi"), small);
    // A stale id past the registered faces falls back to the primary face.
    assert_eq!(font.measure_face(FontId(99), "Hi"), small);
    assert!(font.line_height_face(FontId(1)) > font.line_height());

    // Pack the lazily baked second-face glyphs (the shell flushes between
    // frames; do it by hand), then both faces draw their two glyphs.
    font.flush_pending();
    let mut list = DrawList::new_in(Alloc::Global);
    font.draw_text(&mut list, "Hi", 0.0, font.ascent(), Color::WHITE);
    font.draw_text_face(
        &mut list,
        FontId(1),
        "Hi",
        0.0,
        font.ascent_face(FontId(1)),
        Color::WHITE,
    );
    // Two visible glyphs per face → 4 quads → 16 vertices, all in one atlas.
    assert_eq!(list.vertices.len(), 16);
}

/// The packer reuses a freed slot (first-fit) before advancing the shelf — what
/// lets LRU eviction reclaim space without growing the atlas.
#[test]
fn allocator_reuses_freed_slots() {
    let mut alloc = Allocator::new();
    let a = alloc.alloc(20, 20).unwrap();
    let b = alloc.alloc(20, 20).unwrap();
    assert_ne!(a, b, "two fresh allocations get distinct slots");
    alloc.free(a.0, a.1, 20, 20);
    // A glyph that fits the freed slot lands back in it rather than past `b`.
    assert_eq!(alloc.alloc(18, 18), Some(a));
    // With the free list exhausted, allocation advances past `b` again.
    let c = alloc.alloc(20, 20).unwrap();
    assert_ne!(c, a);
    assert_ne!(c, b);
}

/// Eviction drops the least-recently-used *placed* glyph that was not touched
/// this frame, and never a glyph pinned at the current epoch.
#[test]
fn atlas_evicts_lru_and_pins_current_epoch() {
    let glyph = |last_used| Glyph {
        pos: Some((0, 0)),
        pw: 4,
        ph: 4,
        width: 4.0,
        height: 4.0,
        xmin: 0.0,
        ymin: 0.0,
        advance: 4.0,
        last_used,
    };
    let mut atlas = Atlas::new();
    atlas.epoch = 5;
    // `old` (epoch 2) and `recent` (epoch 4) are stale; `pinned` is this frame.
    atlas.insert(1, 'o', glyph(2));
    atlas.insert(1, 'r', glyph(4));
    atlas.insert(1, 'p', glyph(5));

    // The least-recently-used stale glyph goes first, then the next.
    assert!(atlas.evict_one());
    assert!(atlas.get(1, 'o').is_none());
    assert!(atlas.evict_one());
    assert!(atlas.get(1, 'r').is_none());
    // Only the pinned (current-epoch) glyph remains — nothing left to evict.
    assert!(atlas.get(1, 'p').is_some());
    assert!(!atlas.evict_one());
}

/// `purge_face` drops every glyph of a face and returns its slot for reuse.
#[test]
fn purge_face_frees_slots_and_drops_glyphs() {
    let mut atlas = Atlas::new();
    atlas.insert(
        1,
        'z',
        Glyph {
            pos: Some((10, 10)),
            pw: 5,
            ph: 5,
            width: 5.0,
            height: 5.0,
            xmin: 0.0,
            ymin: 0.0,
            advance: 5.0,
            last_used: 1,
        },
    );
    assert!(atlas.get(1, 'z').is_some());
    atlas.purge_face(1);
    assert!(atlas.get(1, 'z').is_none(), "the glyph is dropped");
    // Its freed slot is reused (first-fit) ahead of fresh space.
    assert_eq!(atlas.pack(5, 5), Some((10, 10)));
}

/// Incremental sync adds/removes faces in place: the shared atlas survives (a
/// glyph baked before the sync stays), the live face set tracks the registry,
/// and an unchanged set is a no-op.
#[test]
fn sync_faces_updates_in_place() {
    let data = Font::system_data(&crate::text::TEST_DB)
        .expect("the test environment provides a system font");
    let mut font = Font::from_data_faces(&[(&data, 16.0)], 1.0).unwrap();
    assert_eq!(font.face_count(), 1);
    // Bake a primary-face glyph; it must outlive the sync (atlas not rebuilt).
    assert!(font.measure("X") > 0.0);

    // Add a second face at id 1.
    assert!(
        font.sync_faces(&[(FontId(0), &data, 16.0), (FontId(1), &data, 24.0)], 1.0)
            .unwrap()
    );
    assert_eq!(font.face_count(), 2);
    assert!(font.measure_face(FontId(1), "X") > 0.0);

    // The same set again → no change.
    assert!(
        !font
            .sync_faces(&[(FontId(0), &data, 16.0), (FontId(1), &data, 24.0)], 1.0)
            .unwrap()
    );

    // Drop face 1 (a tombstone): the live count falls, its id falls back to primary.
    assert!(font.sync_faces(&[(FontId(0), &data, 16.0)], 1.0).unwrap());
    assert_eq!(font.face_count(), 1);
    assert_eq!(font.measure_face(FontId(1), "X"), font.measure("X"));
}

/// `touch` bumps a glyph to the current epoch, protecting it from eviction.
#[test]
fn touch_pins_against_eviction() {
    let stale = Glyph {
        pos: Some((0, 0)),
        pw: 4,
        ph: 4,
        width: 4.0,
        height: 4.0,
        xmin: 0.0,
        ymin: 0.0,
        advance: 4.0,
        last_used: 1,
    };
    let mut atlas = Atlas::new();
    atlas.epoch = 9;
    atlas.insert(1, 'x', stale);
    atlas.touch(1, 'x');
    // Now pinned at epoch 9 → not evictable.
    assert!(!atlas.evict_one());
}
