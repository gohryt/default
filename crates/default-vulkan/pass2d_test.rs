use default_draw::Rect;

use crate::{pass2d::clip_to_scissor, vk};

/// Two panels sharing a boundary must produce scissors that *tile* — panel A's
/// right edge exactly meets panel B's left, with no 1px gap (the splitter-seam
/// bug) and no overlap — for any fractional boundary or HiDPI scale. The seam
/// appeared because the scissor floored its offset and width separately; edge
/// rounding fixes it.
#[test]
fn adjacent_clips_tile_without_a_seam() {
    let extent = vk::Extent2D {
        width: 2000,
        height: 1000,
    };
    for scale in [1.0_f32, 1.25, 1.5, 2.0] {
        // Both the left panel's *start* and the shared boundary are swept across
        // a pixel — a fractional start is what exposes the old `floor(offset) +
        // floor(width)` seam (with the left panel pinned to x=0 it never showed).
        for start_step in 0..7 {
            for boundary_step in 0..10 {
                let start = 10.0 + start_step as f32 * 0.13;
                let boundary = 100.0 + boundary_step as f32 * 0.1;
                let left =
                    clip_to_scissor(Rect::new(start, 0.0, boundary - start, 50.0), extent, scale)
                        .expect("left panel is non-empty");
                let right = clip_to_scissor(
                    Rect::new(boundary, 0.0, 250.0 - boundary, 50.0),
                    extent,
                    scale,
                )
                .expect("right panel is non-empty");
                let left_edge = left.offset.x + left.extent.width as i32;
                assert_eq!(
                    left_edge, right.offset.x,
                    "scale {scale}, start {start}, boundary {boundary}: scissors must abut \
                     (left ends at {left_edge}, right starts at {})",
                    right.offset.x
                );
            }
        }
    }
}
