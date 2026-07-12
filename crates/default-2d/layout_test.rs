use default_draw::{Rect, Vec2};

use crate::layout::{Axis, Dock, Edges, Layout, col, panel, row, split};

fn rect(x: f32, y: f32, w: f32, h: f32) -> Rect {
    Rect::new(x, y, w, h)
}

#[track_caller]
fn assert_rect(actual: Rect, expected: Rect) {
    let close = |a: f32, b: f32| (a - b).abs() < 0.01;
    assert!(
        close(actual.x, expected.x)
            && close(actual.y, expected.y)
            && close(actual.size.x, expected.size.x)
            && close(actual.size.y, expected.size.y),
        "expected {expected:?}, got {actual:?}",
    );
}

/// The exact example from the design discussion.
fn example() -> Layout {
    Layout::builder()
        .row(["header", "header"])
        .row(["sidebar", "main"])
        .width("header", 100.0)
        .height("header", 100.0)
        .height("main", 300.0)
        .retain_width("header")
        .build()
        .unwrap()
}

#[test]
fn initial_size_is_derived_from_layout() {
    assert_eq!(example().initial_size(), Vec2::new(100.0, 400.0));
}

#[test]
fn initial_rects_split_unconstrained_tracks_equally() {
    let solved = example().solve(Vec2::new(100.0, 400.0));
    assert_rect(solved["header"], rect(0.0, 0.0, 100.0, 100.0));
    assert_rect(solved["sidebar"], rect(0.0, 100.0, 50.0, 300.0));
    assert_rect(solved["main"], rect(50.0, 100.0, 50.0, 300.0));
}

#[test]
fn retained_header_keeps_width_while_row_below_grows() {
    let solved = example().solve(Vec2::new(200.0, 400.0));
    // header retains its 100px width and does not fill the new space.
    assert_rect(solved["header"], rect(0.0, 0.0, 100.0, 100.0));
    // the sidebar+main row is flexible, so it grows to fill 200px.
    assert_rect(solved["sidebar"], rect(0.0, 100.0, 100.0, 300.0));
    assert_rect(solved["main"], rect(100.0, 100.0, 100.0, 300.0));
}

#[test]
fn min_size_comes_from_retained_panels_only() {
    // Only header.width is retained, so the window cannot shrink below 100
    // wide, but has no retained height floor.
    assert_eq!(example().min_size(), Vec2::new(100.0, 0.0));
}

#[test]
fn non_retained_sizes_scale_proportionally() {
    let solved = example().solve(Vec2::new(100.0, 800.0));
    // header (100) and the row below (300) scale 2x: 200 and 600.
    assert_rect(solved["header"], rect(0.0, 0.0, 100.0, 200.0));
    assert_rect(solved["main"], rect(50.0, 200.0, 50.0, 600.0));
}

#[test]
fn vertical_span_compiles_to_horizontal_stack() {
    // sidebar spans both rows on the left.
    let layout = Layout::builder()
        .row(["sidebar", "title"])
        .row(["sidebar", "main"])
        .width("sidebar", 200.0)
        .retain_width("sidebar")
        .build()
        .unwrap();
    let solved = layout.solve(Vec2::new(600.0, 400.0));
    assert_rect(solved["sidebar"], rect(0.0, 0.0, 200.0, 400.0));
    assert_rect(solved["title"], rect(200.0, 0.0, 400.0, 200.0));
    assert_rect(solved["main"], rect(200.0, 200.0, 400.0, 200.0));
}

#[test]
fn single_panel_fills_the_window() {
    let layout = Layout::builder().row(["main"]).build().unwrap();
    let solved = layout.solve(Vec2::new(800.0, 600.0));
    assert_rect(solved["main"], rect(0.0, 0.0, 800.0, 600.0));
}

#[test]
fn floating_panel_is_edge_anchored() {
    let layout = Layout::builder()
        .row(["main"])
        .floating(
            "hud",
            Edges::new()
                .right(10.0)
                .bottom(10.0)
                .size(Vec2::new(200.0, 60.0)),
        )
        .build()
        .unwrap();
    let solved = layout.solve(Vec2::new(1000.0, 500.0));
    assert_rect(solved["hud"], rect(790.0, 430.0, 200.0, 60.0));
}

#[test]
fn floating_name_colliding_with_a_grid_panel_is_rejected() {
    // `main` is a grid leaf; a floating panel may not reuse the name, or its
    // rect would silently overwrite the grid one and the name would render and
    // hit-test twice.
    let result = Layout::builder()
        .row(["main"])
        .floating("main", Edges::new().size(Vec2::new(100.0, 100.0)))
        .build();
    assert!(result.is_err());
}

#[test]
fn duplicate_floating_names_are_rejected() {
    let result = Layout::builder()
        .row(["main"])
        .floating("hud", Edges::new().size(Vec2::new(100.0, 100.0)))
        .floating("hud", Edges::new().size(Vec2::new(50.0, 50.0)))
        .build();
    assert!(result.is_err());
}

#[cfg(feature = "json")]
#[test]
fn json_floating_declaration_order_is_the_z_order() {
    // Two overlapping overlays declared back-to-front: `panel_order` must end
    // with exactly those names in declaration order (later renders on top), and
    // solve must place both.
    let layout = Layout::from_json(
        r#"{
                "template": [["main"]],
                "floating": [
                    { "name": "lower", "left": 0, "top": 0, "width": 200, "height": 200 },
                    { "name": "upper", "left": 50, "top": 50, "width": 200, "height": 200 }
                ]
            }"#,
    )
    .unwrap();
    let order = layout.panel_order();
    assert_eq!(&order[order.len() - 2..], &["lower", "upper"]);
    let solved = layout.solve(Vec2::new(1000.0, 500.0));
    assert_rect(solved["lower"], rect(0.0, 0.0, 200.0, 200.0));
    assert_rect(solved["upper"], rect(50.0, 50.0, 200.0, 200.0));
}

#[cfg(feature = "json")]
#[test]
fn json_floating_collision_with_a_grid_name_is_rejected() {
    let result = Layout::from_json(
        r#"{
                "template": [["main"]],
                "floating": [ { "name": "main", "width": 100, "height": 100 } ]
            }"#,
    );
    assert!(result.is_err());
}

#[cfg(feature = "json")]
#[test]
fn json_matches_the_builder() {
    let layout = Layout::from_json(
        r#"{
                "template": [["header", "header"], ["sidebar", "main"]],
                "resize": { "header": {"x": 100, "y": 100}, "main": {"y": 300} },
                "on": { "window": { "resize": { "header": {"x": "retain"} } } }
            }"#,
    )
    .unwrap();
    assert_eq!(layout.initial_size(), Vec2::new(100.0, 400.0));
    let solved = layout.solve(Vec2::new(200.0, 400.0));
    assert_rect(solved["header"], rect(0.0, 0.0, 100.0, 100.0));
    assert_rect(solved["sidebar"], rect(0.0, 100.0, 100.0, 300.0));
    assert_rect(solved["main"], rect(100.0, 100.0, 100.0, 300.0));
}

#[test]
fn solve_into_matches_solve() {
    // The per-frame index-keyed path must agree with the public map-based
    // solve for every panel, grid and floating alike.
    let layout = Layout::builder()
        .row(["header", "header"])
        .row(["sidebar", "main"])
        .width("sidebar", 100.0)
        .retain_width("sidebar")
        .floating(
            "hud",
            Edges::new()
                .right(10.0)
                .bottom(10.0)
                .size(Vec2::new(200.0, 60.0)),
        )
        .build()
        .unwrap();
    let window = Vec2::new(900.0, 500.0);
    let solved = layout.solve(window);
    let mut rects = Vec::new();
    let mut strips = Vec::new();
    layout.solve_into(window, &mut rects, &mut strips);
    assert_eq!(rects.len(), layout.panel_order().len());
    for (index, name) in layout.panel_order().iter().enumerate() {
        assert_eq!(
            rects[index],
            solved.get(name).copied(),
            "rect mismatch for `{name}`"
        );
    }
}

/// Two flexible columns separated by a splitter. At an 800px window each is
/// 400px wide, so the boundary sits at x=400.
fn split_columns() -> Layout {
    Layout::builder()
        .row(["left", "right"])
        .splitter("left", "right")
        .build()
        .unwrap()
}

#[test]
fn splitters_expose_read_only_boundary_geometry() {
    let layout = split_columns();
    let window = Vec2::new(800.0, 600.0);
    let splitters = layout.splitters(window);
    assert_eq!(splitters.len(), 1, "one boundary between the two columns");
    let s = splitters[0];
    // A row (horizontal stack) → a vertical strip dragged left/right.
    assert_eq!(s.axis, Axis::Horizontal);
    // The grab strip straddles the boundary at x=400.
    assert!(
        s.rect.x <= 400.0 && 400.0 <= s.rect.x + s.rect.size.x,
        "strip spans x=400 ({:?})",
        s.rect
    );
    // Its id is what `drag_splitter` is keyed by — a UI can correlate handle ↔ drag.
    assert_eq!(s.id, 0);
}

#[test]
fn dragging_a_splitter_moves_the_boundary() {
    let mut layout = split_columns();
    let window = Vec2::new(800.0, 600.0);
    let applied = layout.drag_splitter(0, 100.0, window);
    assert!((applied - 100.0).abs() < 0.01, "applied {applied}");
    let solved = layout.solve(window);
    assert_rect(solved["left"], rect(0.0, 0.0, 500.0, 600.0));
    assert_rect(solved["right"], rect(500.0, 0.0, 300.0, 600.0));
}

#[test]
fn a_drag_clamps_at_the_minimum_panel_size() {
    let mut layout = split_columns();
    let window = Vec2::new(800.0, 600.0);
    // `right` may shrink from 400 only down to the 48px floor.
    let applied = layout.drag_splitter(0, 1000.0, window);
    assert!((applied - 352.0).abs() < 0.01, "applied {applied}");
    let solved = layout.solve(window);
    assert_rect(solved["right"], rect(752.0, 0.0, 48.0, 600.0));
}

#[test]
fn proportions_after_a_drag_survive_a_window_resize() {
    let mut layout = split_columns();
    layout.drag_splitter(0, 100.0, Vec2::new(800.0, 600.0)); // 500 / 300
    // Doubling the window doubles both columns: the user's arrangement is the
    // new proportion, not a reset to the authored one.
    let solved = layout.solve(Vec2::new(1600.0, 600.0));
    assert_rect(solved["left"], rect(0.0, 0.0, 1000.0, 600.0));
    assert_rect(solved["right"], rect(1000.0, 0.0, 600.0, 600.0));
}

#[test]
fn a_dragged_retained_panel_keeps_its_new_pixels() {
    let mut layout = Layout::builder()
        .row(["sidebar", "main"])
        .width("sidebar", 200.0)
        .retain_width("sidebar")
        .splitter("sidebar", "main")
        .build()
        .unwrap();
    // Dragging a retained sidebar re-tunes its fixed width: 200 → 250…
    layout.drag_splitter(0, 50.0, Vec2::new(1000.0, 600.0));
    // …and the new width holds at any window size, like the authored one did.
    let solved = layout.solve(Vec2::new(1400.0, 600.0));
    assert_rect(solved["sidebar"], rect(0.0, 0.0, 250.0, 600.0));
    assert_rect(solved["main"], rect(250.0, 0.0, 1150.0, 600.0));
}

#[test]
fn resize_panel_matches_a_splitter_drag() {
    // The app-driven counterpart of a drag: a composer growing with its
    // content sets its own height; the flexible neighbor absorbs the change.
    let mut layout = Layout::builder()
        .tree(col([
            panel("main").fixed_height(510.0),
            panel("composer").fixed_height(90.0),
        ]))
        .build()
        .unwrap();
    let window = Vec2::new(800.0, 600.0);
    assert!(layout.resize_panel("composer", 200.0, window));
    assert!(!layout.resize_panel("missing", 200.0, window));
    let solved = layout.solve(window);
    assert_rect(solved["main"], rect(0.0, 0.0, 800.0, 400.0));
    assert_rect(solved["composer"], rect(0.0, 400.0, 800.0, 200.0));
}

#[test]
fn a_drag_moves_only_the_grabbed_boundary() {
    // Three columns: dragging a|b must not move the b|c boundary.
    let mut layout = Layout::builder()
        .row(["a", "b", "c"])
        .splitter("a", "b")
        .build()
        .unwrap();
    let window = Vec2::new(900.0, 600.0);
    layout.drag_splitter(0, 60.0, window);
    let solved = layout.solve(window);
    assert_rect(solved["a"], rect(0.0, 0.0, 360.0, 600.0));
    assert_rect(solved["b"], rect(360.0, 0.0, 240.0, 600.0));
    assert_rect(solved["c"], rect(600.0, 0.0, 300.0, 600.0));
}

#[test]
fn a_splitter_across_a_nested_boundary_resolves_to_it() {
    // header sits above the sidebar|main row; the boundary between them is
    // the vertical stack's cut, nameable through any panel of the lower row.
    let mut layout = Layout::builder()
        .row(["header", "header"])
        .row(["sidebar", "main"])
        .splitter("header", "main")
        .build()
        .unwrap();
    let window = Vec2::new(800.0, 600.0);
    layout.drag_splitter(0, 100.0, window);
    let solved = layout.solve(window);
    // header grew 100 taller, the whole lower row starts lower.
    assert_rect(solved["header"], rect(0.0, 0.0, 800.0, 400.0));
    assert_rect(solved["sidebar"], rect(0.0, 400.0, 400.0, 200.0));
}

#[test]
fn solve_emits_the_splitter_strip_at_the_boundary() {
    let layout = split_columns();
    let mut rects = Vec::new();
    let mut strips = Vec::new();
    layout.solve_into(Vec2::new(800.0, 600.0), &mut rects, &mut strips);
    assert_eq!(strips.len(), 1);
    assert_eq!(strips[0].id, 0);
    // The grab strip is centered on the 400px boundary, spanning the cross
    // extent.
    assert_rect(strips[0].rect, rect(397.0, 0.0, 6.0, 600.0));
}

#[test]
fn invalid_splitter_declarations_are_rejected() {
    // Not adjacent: `b` sits between `a` and `c`.
    let non_adjacent = Layout::builder()
        .row(["a", "b", "c"])
        .splitter("a", "c")
        .build();
    assert!(non_adjacent.is_err());

    let unknown = Layout::builder()
        .row(["a", "b"])
        .splitter("a", "missing")
        .build();
    assert!(unknown.is_err());

    // Two declarations resolving to one boundary.
    let duplicate = Layout::builder()
        .row(["header", "header"])
        .row(["sidebar", "main"])
        .splitter("header", "main")
        .splitter("header", "sidebar")
        .build();
    assert!(duplicate.is_err());
}

#[cfg(feature = "json")]
#[test]
fn json_splitters_match_the_builder() {
    let mut layout = Layout::from_json(
        r#"{
                "template": [["left", "right"]],
                "splitters": [["left", "right"]]
            }"#,
    )
    .unwrap();
    let applied = layout.drag_splitter(0, 100.0, Vec2::new(800.0, 600.0));
    assert!((applied - 100.0).abs() < 0.01);
}

#[test]
fn a_tree_matches_the_equivalent_template() {
    // The combinator form builds the same tree the template compiler derives.
    let template = example();
    let tree = Layout::builder()
        .tree(col([
            panel("header").fixed_width(100.0).height(100.0),
            row([panel("sidebar"), panel("main").height(300.0)]),
        ]))
        .build()
        .unwrap();
    assert_eq!(template.initial_size(), tree.initial_size());
    assert_eq!(template.min_size(), tree.min_size());
    for window in [Vec2::new(100.0, 400.0), Vec2::new(250.0, 700.0)] {
        let expected = template.solve(window);
        let actual = tree.solve(window);
        for (name, rect) in &expected {
            assert_rect(actual[name], *rect);
        }
    }
}

#[test]
fn a_group_constraint_sizes_the_whole_stack() {
    // The toolbar *row* is pinned to 40px high — a constraint on the stack
    // itself, which the cell template cannot express.
    let layout = Layout::builder()
        .tree(col([
            row([panel("tools"), panel("actions")]).fixed_height(40.0),
            panel("canvas"),
        ]))
        .build()
        .unwrap();
    let solved = layout.solve(Vec2::new(800.0, 600.0));
    assert_rect(solved["tools"], rect(0.0, 0.0, 400.0, 40.0));
    assert_rect(solved["canvas"], rect(0.0, 40.0, 800.0, 560.0));
    // Retained: the row keeps its 40px at any window height.
    let solved = layout.solve(Vec2::new(800.0, 900.0));
    assert_rect(solved["canvas"], rect(0.0, 40.0, 800.0, 860.0));
}

#[test]
fn split_marks_a_draggable_boundary() {
    let mut layout = Layout::builder()
        .tree(row([panel("left"), split(), panel("right")]))
        .build()
        .unwrap();
    let window = Vec2::new(800.0, 600.0);
    let applied = layout.drag_splitter(0, 100.0, window);
    assert!((applied - 100.0).abs() < 0.01, "applied {applied}");
    let solved = layout.solve(window);
    assert_rect(solved["left"], rect(0.0, 0.0, 500.0, 600.0));
}

#[test]
fn invalid_trees_are_rejected() {
    // split() at an edge, doubled, a duplicate name, an empty stack, and
    // mixing the two authoring forms.

    // 1. Check cases that must panic on construction:
    assert!(
        std::panic::catch_unwind(|| {
            row([split(), panel("a")]);
        })
        .is_err(),
        "split at left edge must panic"
    );

    assert!(
        std::panic::catch_unwind(|| {
            row([panel("a"), split()]);
        })
        .is_err(),
        "split at right edge must panic"
    );

    assert!(
        std::panic::catch_unwind(|| {
            row([panel("a"), split(), split(), panel("b")]);
        })
        .is_err(),
        "double split must panic"
    );

    assert!(
        std::panic::catch_unwind(|| {
            col([]);
        })
        .is_err(),
        "empty stack must panic"
    );

    // 2. Check cases that fail to build (return Err):
    let duplicate_name = Layout::builder()
        .tree(row([panel("a"), panel("a")]))
        .build();
    assert!(
        duplicate_name.is_err(),
        "duplicate panel name should fail to build"
    );

    let mixed_forms = Layout::builder().row(["a"]).tree(panel("b")).build();
    assert!(
        mixed_forms.is_err(),
        "mixing authoring forms should fail to build"
    );
}

#[test]
fn insert_joins_a_stack_running_along_the_dock_axis() {
    let mut layout = Layout::builder().row(["a", "b"]).build().unwrap();
    let window = Vec2::new(800.0, 600.0);
    layout
        .insert("c", Dock::right("a").px(100.0), window)
        .unwrap();
    let solved = layout.solve(window);
    // c joined the row as a sibling, carved out of `a` alone: b is untouched.
    assert_rect(solved["a"], rect(0.0, 0.0, 300.0, 600.0));
    assert_rect(solved["c"], rect(300.0, 0.0, 100.0, 600.0));
    assert_rect(solved["b"], rect(400.0, 0.0, 400.0, 600.0));
}

#[test]
fn insert_across_the_axis_wraps_the_anchor() {
    let mut layout = Layout::builder().row(["a", "b"]).build().unwrap();
    let window = Vec2::new(800.0, 600.0);
    layout
        .insert("c", Dock::below("a").px(200.0), window)
        .unwrap();
    let solved = layout.solve(window);
    assert_rect(solved["a"], rect(0.0, 0.0, 400.0, 400.0));
    assert_rect(solved["c"], rect(0.0, 400.0, 400.0, 200.0));
    assert_rect(solved["b"], rect(400.0, 0.0, 400.0, 600.0));
}

#[test]
fn a_retained_dock_keeps_its_pixels() {
    let mut layout = Layout::builder().row(["main"]).build().unwrap();
    layout
        .insert(
            "inspector",
            Dock::right("main").px(300.0).retain(),
            Vec2::new(1000.0, 600.0),
        )
        .unwrap();
    // A tool window holds its 300px at any window size.
    let solved = layout.solve(Vec2::new(1400.0, 600.0));
    assert_rect(solved["inspector"], rect(1100.0, 0.0, 300.0, 600.0));
    assert_rect(solved["main"], rect(0.0, 0.0, 1100.0, 600.0));
}

#[test]
fn invalid_docks_are_rejected() {
    let window = Vec2::new(800.0, 600.0);
    let mut layout = Layout::builder()
        .row(["main"])
        .floating("hud", Edges::new().size(Vec2::new(100.0, 100.0)))
        .build()
        .unwrap();
    assert!(layout.insert("x", Dock::right("missing"), window).is_err());
    assert!(layout.insert("main", Dock::right("main"), window).is_err());
    // The flat namespace includes floating panels.
    assert!(layout.insert("hud", Dock::right("main"), window).is_err());
    // Docking against a floating panel makes no sense — it is not in the grid.
    assert!(layout.insert("y", Dock::right("hud"), window).is_err());
}

#[test]
fn remove_heals_the_space_proportionally() {
    let mut layout = Layout::builder().row(["a", "b", "c"]).build().unwrap();
    layout.remove("b").unwrap();
    let solved = layout.solve(Vec2::new(900.0, 600.0));
    // a and c (equal bases) share the freed space equally.
    assert_rect(solved["a"], rect(0.0, 0.0, 450.0, 600.0));
    assert_rect(solved["c"], rect(450.0, 0.0, 450.0, 600.0));
    assert_eq!(layout.panel_order(), ["a", "c"]);
}

#[test]
fn remove_collapses_a_single_child_stack() {
    // Dock c below a (wrapping a in a column), then remove it: the wrapper
    // collapses and `a` is back to owning the row slot.
    let mut layout = Layout::builder().row(["a", "b"]).build().unwrap();
    let window = Vec2::new(800.0, 600.0);
    layout.insert("c", Dock::below("a"), window).unwrap();
    layout.remove("c").unwrap();
    let solved = layout.solve(window);
    assert_rect(solved["a"], rect(0.0, 0.0, 400.0, 600.0));
    assert_rect(solved["b"], rect(400.0, 0.0, 400.0, 600.0));
}

#[test]
fn the_last_panel_cannot_be_removed() {
    let mut layout = Layout::builder().row(["main"]).build().unwrap();
    assert!(layout.remove("main").is_err());
    assert!(layout.remove("missing").is_err());
}

#[test]
fn splitter_ids_survive_structural_edits() {
    let mut layout = Layout::builder()
        .row(["a", "b"])
        .splitter("a", "b")
        .build()
        .unwrap();
    let window = Vec2::new(800.0, 600.0);
    // A dock elsewhere restructures the tree (b gets wrapped in a column)…
    layout.insert("c", Dock::below("b"), window).unwrap();
    // …but splitter 0 still drags the same a|b boundary: the mark travels
    // with the subtree and the index is re-derived, ids never reshuffled.
    let applied = layout.drag_splitter(0, 100.0, window);
    assert!((applied - 100.0).abs() < 0.01, "applied {applied}");
    let solved = layout.solve(window);
    assert!((solved["a"].size.x - 500.0).abs() < 0.01);
}

#[test]
fn a_dangling_splitter_mark_is_dropped_with_its_boundary() {
    let mut layout = Layout::builder()
        .row(["a", "b", "c"])
        .splitter("b", "c")
        .build()
        .unwrap();
    layout.remove("c").unwrap();
    // The b|c boundary is gone: no strip is emitted and the drag is a no-op.
    let mut rects = Vec::new();
    let mut strips = Vec::new();
    let window = Vec2::new(900.0, 600.0);
    layout.solve_into(window, &mut rects, &mut strips);
    assert!(strips.is_empty());
    assert_eq!(layout.drag_splitter(0, 50.0, window), 0.0);
}

#[test]
fn non_sliceable_template_is_rejected() {
    // A pinwheel cannot be expressed as nested stacks.
    let result = Layout::builder()
        .row(["a", "a", "b"])
        .row(["c", "d", "b"])
        .row(["c", "e", "e"])
        .build();
    assert!(result.is_err());
}

/// `min_size` ignores a flexible panel, but `min_size_with` reserves its content's
/// minimum — so a demanding widget floors the window width.
#[test]
fn min_size_with_reserves_panel_content_min() {
    let layout = Layout::builder()
        .tree(row([
            panel("sidebar").fixed_width(200.0),
            split(),
            panel("content"),
        ]))
        .build()
        .unwrap();
    // Retained-only min counts the fixed sidebar, not the flexible content.
    assert!(
        layout.min_size().x < 224.0,
        "flexible content excluded ({})",
        layout.min_size().x
    );
    // Content-aware min adds the content widget's 224 on top of the sidebar.
    let min = layout.min_size_with(|name| {
        if name == "content" {
            Vec2::new(224.0, 0.0)
        } else {
            Vec2::ZERO
        }
    });
    assert!(
        (min.x - 424.0).abs() < 0.01,
        "sidebar 200 + content 224 ({})",
        min.x
    );
}
