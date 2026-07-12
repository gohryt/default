//! Tests for `arena`.

use std::vec::Vec;

use crate::arena::FrameArena;

#[test]
fn frame_arena_reuses_and_releases_page_backed_storage() {
    let mut arena = FrameArena::new();
    {
        let mut v: Vec<u32, &FrameArena> = Vec::new_in(&arena);
        for i in 0..1000 {
            v.push(i);
        }
        assert_eq!(v.iter().copied().sum::<u32>(), (0..1000u32).sum::<u32>());
        assert!(arena.allocated_bytes() >= 1000 * 4);
    }

    let reserved = arena.reserved_bytes();
    arena.reset();
    assert_eq!(arena.allocated_bytes(), 0);
    assert_eq!(
        arena.reserved_bytes(),
        reserved,
        "reset retains mapped pages"
    );
    {
        let mut again: Vec<u8, &FrameArena> = Vec::new_in(&arena);
        again.extend_from_slice(b"reused");
        assert_eq!(&*again, b"reused");
    }
    arena.reset_retain(0);
    assert_eq!(arena.reserved_bytes(), 0, "retain zero releases the pages");
}
