//! Tests for the reactive core: the model is order-independent and routes events
//! to the widget's own state through the typed view tree. These need a real
//! system font to measure/lay out text; on a font-less host they skip (like the
//! rest of the crate's render tests).

use std::{cell::Cell, rc::Rc};

use default_draw::{Color, Rect, Vec2};

use crate::{
    CursorIcon, Input, KeyCode, KeyEvent, Keys, Phase,
    layout::{Edges, Layout, col, panel},
    reactive::{
        Adapt, AnyView, Background, Button, Canvas, CanvasPress, Clickable, Column, Host, Keyed,
        Label, LayoutView, Padding, PointerInput, RichText, Scroll, Spacer, UpdateCx, ViewExt,
        VirtualTable, Widget, adapt, background, button, button_rects, canvas, canvas_press,
        child_ids, clickable, column, dynamic_layout_view, embed, first_button_rect,
        first_label_text, keyed, label, layout_solves, layout_view, memoize, padding, panels,
        rich_text, rich_text_wraps, row, scroll, spacer, span, splitter_rects, virtual_table,
        virtual_table_indices,
    },
    text::{Font, FontId},
};

/// A `Keys` whose held-set is `held` and whose events are presses of `events`
/// (logical == physical) — for driving text-field / keyboard tests.
fn keys(held: &[KeyCode], events: &[KeyCode]) -> Keys {
    let events = events
        .iter()
        .map(|&code| KeyEvent {
            code,
            logical: Some(code),
            phase: Phase::Down,
        })
        .collect();
    Keys::synthesize(held, events)
}

/// A `Keys` of plain presses (nothing held).
fn presses(events: &[KeyCode]) -> Keys {
    keys(&[], events)
}

const INK: Color = Color::rgb(0.85, 0.86, 0.90);
const AVAIL: Vec2 = Vec2::new(400.0, 600.0);

/// A counter whose label is declared **before** the button — the exact
/// draw-order trap. `view(&self)` reads the final state, so the label must
/// still show the post-click value.
struct LabelFirst {
    count: i32,
}

impl Widget for LabelFirst {
    type View = Column<(Label, Button<LabelFirst>)>;
    fn view(&self) -> Self::View {
        column((
            label(format!("count: {}", self.count), INK),
            button("increment", |w: &mut LabelFirst| w.count += 1),
        ))
    }
}

/// The same counter with the button declared **before** the label — must paint
/// an identical result.
struct ButtonFirst {
    count: i32,
}

impl Widget for ButtonFirst {
    type View = Column<(Button<ButtonFirst>, Label)>;
    fn view(&self) -> Self::View {
        column((
            button("increment", |w: &mut ButtonFirst| w.count += 1),
            label(format!("count: {}", self.count), INK),
        ))
    }
}

fn center(rect: Rect) -> Vec2 {
    Vec2::new(rect.x + rect.size.x / 2.0, rect.y + rect.size.y / 2.0)
}

/// A reusable counter component that owns its own `count` — embedded in a parent
/// via [`embed`], so clicks route to `&mut EmbedChild`, not the parent.
struct EmbedChild {
    count: i32,
}

impl Widget for EmbedChild {
    type View = Box<dyn AnyView<EmbedChild>>;
    fn view(&self) -> Self::View {
        column((
            label(format!("count: {}", self.count), INK),
            button("increment", |c: &mut EmbedChild| c.count += 1),
        ))
        .boxed()
    }
}

/// A parent that holds the child component as a field and embeds it; the parent
/// never holds or sees `count`.
struct EmbedParent {
    child: EmbedChild,
}

impl Widget for EmbedParent {
    type View = Box<dyn AnyView<EmbedParent>>;
    fn view(&self) -> Self::View {
        embed(|p: &mut EmbedParent| &mut p.child, &self.child).boxed()
    }
}

#[test]
fn click_routes_to_widget_state_and_the_label_reflects_it() {
    let font = Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let mut host = Host::new(LabelFirst { count: 0 }, &font, AVAIL);
    assert_eq!(first_label_text(host.root_element()), Some("count: 0"));

    let button = first_button_rect(host.root_element()).expect("button is laid out");
    host.click(center(button), &font);

    assert_eq!(
        first_label_text(host.root_element()),
        Some("count: 1"),
        "a label declared before the button must still show the post-click value"
    );
}

/// A runtime-length, **homogeneous** list of buttons: the children are a
/// `Vec<Button<_>>` (not `Vec<Box<dyn AnyView>>`), so no row is boxed as a trait
/// object — the view type names it concretely. Business logic decides the count.
struct ButtonList {
    clicks: Vec<i32>,
}

impl Widget for ButtonList {
    // Concrete `Vec<Button<_>>` — proof there is no per-row `AnyView` boxing.
    type View = Column<Vec<Button<ButtonList>>>;
    fn view(&self) -> Self::View {
        column(
            (0..self.clicks.len())
                .map(|i| button(format!("b{i}"), move |w: &mut ButtonList| w.clicks[i] += 1))
                .collect::<Vec<_>>(),
        )
    }
}

#[test]
fn homogeneous_vec_children_route_without_boxing() {
    let font = Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let mut host = Host::new(ButtonList { clicks: vec![0; 3] }, &font, AVAIL);
    let rects = button_rects(host.root_element());
    assert_eq!(rects.len(), 3, "every dynamic row is laid out");

    // The click routes to the right row's callback by index.
    host.click(center(rects[1]), &font);
    assert_eq!(host.widget().clicks, vec![0, 1, 0]);
}

/// A `canvas_press` reports the press position in canvas-local coordinates to the
/// app — no shared interior mutability needed for an interactive paint surface.
struct Board {
    last: Option<Vec2>,
    size: Option<Vec2>,
    presses: u32,
}

impl Widget for Board {
    type View = CanvasPress<Board>;
    fn view(&self) -> Self::View {
        canvas_press(
            |_list, _area, _font| {},
            |b: &mut Board, local, size| {
                b.last = Some(local);
                b.size = Some(size);
                b.presses += 1;
            },
        )
    }
}

#[test]
fn canvas_press_routes_local_position_and_size_to_app() {
    let font = Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let mut host = Host::new(
        Board {
            last: None,
            size: None,
            presses: 0,
        },
        &font,
        AVAIL,
    );
    // The canvas fills AVAIL from the origin, so the press's local coordinates
    // equal the window position. `pointer` drives the on_pointer pass (unlike
    // `click`, which only does hit-based click dispatch).
    host.pointer(
        PointerInput {
            pos: Vec2::new(30.0, 40.0),
            left_down: true,
            pressed: true,
            wheel: Vec2::ZERO,
            ..Default::default()
        },
        &font,
    );
    assert_eq!(host.widget().presses, 1, "the press reached the app once");
    let local = host.widget().last.expect("press position recorded");
    assert!(
        (local.x - 30.0).abs() < 0.5 && (local.y - 40.0).abs() < 0.5,
        "reported canvas-local position ({local:?})"
    );
    let size = host.widget().size.expect("canvas size recorded");
    assert!(
        (size.x - AVAIL.x).abs() < 0.5 && (size.y - AVAIL.y).abs() < 0.5,
        "reported the canvas size ({size:?})"
    );
}

/// A `spacer` in a row absorbs the leftover width, pushing the trailing button to
/// the far edge (so such buttons line up across rows regardless of leading width).
struct SpacedRow;

impl Widget for SpacedRow {
    type View = Column<(Label, Spacer, Button<SpacedRow>)>;
    fn view(&self) -> Self::View {
        row((
            label("a", INK),
            spacer(),
            button("x", |_w: &mut SpacedRow| {}),
        ))
    }
}

#[test]
fn spacer_pushes_trailing_child_to_the_far_edge() {
    let font = Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let host = Host::new(SpacedRow, &font, AVAIL);
    let button = first_button_rect(host.root_element()).expect("button is laid out");
    // Without the spacer the button would sit just after the one-glyph label (near
    // the left); the spacer drives it to the right edge.
    assert!(
        button.x > AVAIL.x * 0.5,
        "spacer pushed the button into the right half (x = {})",
        button.x
    );
    assert!(
        button.x + button.size.x <= AVAIL.x + 0.5,
        "button stays within the row width",
    );
}

#[test]
fn embed_routes_clicks_to_child_component_state() {
    let font = Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let mut host = Host::new(
        EmbedParent {
            child: EmbedChild { count: 0 },
        },
        &font,
        AVAIL,
    );
    assert_eq!(first_label_text(host.root_element()), Some("count: 0"));

    let button = first_button_rect(host.root_element()).expect("the child's button is laid out");
    host.click(center(button), &font);

    // The click routed through `embed`'s lens to the child's own state.
    assert_eq!(first_label_text(host.root_element()), Some("count: 1"));
    assert_eq!(
        host.widget().child.count,
        1,
        "the child component owns the mutated state"
    );
}

#[test]
fn display_is_independent_of_declaration_order() {
    let font = Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let mut label_first = Host::new(LabelFirst { count: 0 }, &font, AVAIL);
    let mut button_first = Host::new(ButtonFirst { count: 0 }, &font, AVAIL);

    let a = first_button_rect(label_first.root_element()).unwrap();
    let b = first_button_rect(button_first.root_element()).unwrap();
    label_first.click(center(a), &font);
    button_first.click(center(b), &font);

    assert_eq!(
        first_label_text(label_first.root_element()),
        Some("count: 1")
    );
    assert_eq!(
        first_label_text(button_first.root_element()),
        first_label_text(label_first.root_element()),
        "the painted value must not depend on view declaration order"
    );
}

/// Reconcile keeps the same element tree across rebuilds: clicking many times
/// must keep updating in place (no recreation, ids stable) and accumulate.
#[test]
fn rebuild_updates_in_place_across_many_clicks() {
    let font = Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let mut host = Host::new(LabelFirst { count: 0 }, &font, AVAIL);
    for expected in 1..=5 {
        let button = first_button_rect(host.root_element()).unwrap();
        host.click(center(button), &font);
        assert_eq!(
            first_label_text(host.root_element()),
            Some(format!("count: {expected}").as_str())
        );
    }
}

/// A click that lands on no button leaves the state untouched.
#[test]
fn a_click_that_misses_changes_nothing() {
    let font = Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let mut host = Host::new(LabelFirst { count: 0 }, &font, AVAIL);
    host.click(Vec2::new(10_000.0, 10_000.0), &font);
    assert_eq!(first_label_text(host.root_element()), Some("count: 0"));
}

/// A three-child column exercises the `ViewSequence` macro beyond the 2-tuple:
/// it builds/lays out three children and routes a click to the *middle* one.
struct Triple {
    count: i32,
}

impl Widget for Triple {
    type View = Column<(Label, Button<Triple>, Label)>;
    fn view(&self) -> Self::View {
        column((
            label(format!("count: {}", self.count), INK),
            button("increment", |t: &mut Triple| t.count += 1),
            label("footer", INK),
        ))
    }
}

#[test]
fn arity_three_column_builds_and_routes() {
    let font = Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let mut host = Host::new(Triple { count: 0 }, &font, AVAIL);
    assert_eq!(first_label_text(host.root_element()), Some("count: 0"));
    let button = first_button_rect(host.root_element()).expect("the middle button is laid out");
    host.click(center(button), &font);
    assert_eq!(first_label_text(host.root_element()), Some("count: 1"));
}

/// Composes two child counter *widgets* via [`Adapt`]: a click must route to the
/// clicked child's own `&mut` state and leave the sibling untouched.
struct Pair {
    a: LabelFirst,
    b: LabelFirst,
}

impl Widget for Pair {
    type View = Column<(
        Adapt<Pair, LabelFirst, <LabelFirst as Widget>::View>,
        Adapt<Pair, LabelFirst, <LabelFirst as Widget>::View>,
    )>;
    fn view(&self) -> Self::View {
        column((
            adapt(|p: &mut Pair| &mut p.a, self.a.view()),
            adapt(|p: &mut Pair| &mut p.b, self.b.view()),
        ))
    }
}

#[test]
fn adapt_routes_events_to_the_right_child_widget() {
    let font = Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let mut host = Host::new(
        Pair {
            a: LabelFirst { count: 0 },
            b: LabelFirst { count: 0 },
        },
        &font,
        AVAIL,
    );
    let buttons = button_rects(host.root_element());
    assert_eq!(buttons.len(), 2, "two child counters → two buttons");

    host.click(center(buttons[0]), &font);
    assert_eq!(host.widget().a.count, 1);
    assert_eq!(host.widget().b.count, 0, "the click routed only to child a");

    host.click(center(buttons[1]), &font);
    assert_eq!(host.widget().a.count, 1);
    assert_eq!(host.widget().b.count, 1);
}

/// A widget whose `view()` returns a type-erased `Box<dyn AnyView>` root — the
/// ergonomic escape from naming the concrete view type, still fully routed.
struct BoxedRoot {
    count: i32,
}

impl Widget for BoxedRoot {
    type View = Box<dyn AnyView<BoxedRoot>>;
    fn view(&self) -> Self::View {
        column((
            label(format!("count: {}", self.count), INK),
            button("increment", |w: &mut BoxedRoot| w.count += 1),
        ))
        .boxed()
    }
}

#[test]
fn a_boxed_anyview_root_builds_and_routes() {
    let font = Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let mut host = Host::new(BoxedRoot { count: 0 }, &font, AVAIL);
    assert_eq!(first_label_text(host.root_element()), Some("count: 0"));
    let button = first_button_rect(host.root_element()).expect("button laid out through the box");
    host.click(center(button), &font);
    assert_eq!(first_label_text(host.root_element()), Some("count: 1"));
}

/// A runtime-length list of type-erased rows (the terminal-rows / chat-log
/// shape): the list builds one button per row, and each row's click routes
/// through the dynamic `Vec` sequence.
struct Rows {
    total: i32,
    rows: usize,
}

fn bump_total(w: &mut Rows) {
    w.total += 1;
}

impl Widget for Rows {
    type View = Column<Vec<Box<dyn AnyView<Rows>>>>;
    fn view(&self) -> Self::View {
        let mut children: Vec<Box<dyn AnyView<Rows>>> = Vec::new();
        children.push(label(format!("total: {}", self.total), INK).boxed());
        for index in 0..self.rows {
            children.push(button(format!("row {index}"), bump_total).boxed());
        }
        column(children)
    }
}

#[test]
fn keyed_reorder_moves_elements_by_key() {
    let font = Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    use std::{cell::RefCell, rc::Rc};
    struct List {
        order: Rc<RefCell<Vec<u32>>>,
    }
    impl Widget for List {
        type View = Column<Keyed<u32, Box<dyn AnyView<List>>>>;
        fn view(&self) -> Self::View {
            column(keyed(
                self.order
                    .borrow()
                    .iter()
                    .map(|&k| (k, label(format!("row {k}"), INK).boxed())),
            ))
        }
    }
    let order = Rc::new(RefCell::new(vec![1u32, 2, 3]));
    let mut host = Host::new(
        List {
            order: order.clone(),
        },
        &font,
        AVAIL,
    );
    let before = child_ids(host.root_element());
    assert_eq!(before.len(), 3, "three keyed rows");

    // Reorder [1, 2, 3] → [3, 1, 2]; the rebuild reconciles by key.
    *order.borrow_mut() = vec![3, 1, 2];
    host.frame(&font, AVAIL, &Input::default());

    // Each element moved to its key's new slot — the ids permute the same way.
    // (A positional reconcile would leave the ids [a, b, c] and rebuild each slot.)
    assert_eq!(
        child_ids(host.root_element()),
        vec![before[2], before[0], before[1]],
        "keyed reconcile moves elements with their keys, not per slot"
    );
}

#[test]
fn keyed_insert_and_remove_keep_surviving_ids() {
    let font = Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    use std::{cell::RefCell, rc::Rc};
    struct List {
        order: Rc<RefCell<Vec<u32>>>,
    }
    impl Widget for List {
        type View = Column<Keyed<u32, Box<dyn AnyView<List>>>>;
        fn view(&self) -> Self::View {
            column(keyed(
                self.order
                    .borrow()
                    .iter()
                    .map(|&k| (k, label(format!("row {k}"), INK).boxed())),
            ))
        }
    }
    let order = Rc::new(RefCell::new(vec![1u32, 2]));
    let mut host = Host::new(
        List {
            order: order.clone(),
        },
        &font,
        AVAIL,
    );
    let before = child_ids(host.root_element()); // [id(1), id(2)]

    // Insert key 0 at the front, drop key 2: [1, 2] → [0, 1].
    *order.borrow_mut() = vec![0, 1];
    host.frame(&font, AVAIL, &Input::default());
    let after = child_ids(host.root_element());

    assert_eq!(after.len(), 2);
    assert_eq!(after[1], before[0], "the surviving key 1 kept its element");
    assert!(
        !before.contains(&after[0]),
        "the inserted key 0 is a freshly built element"
    );
}

#[test]
fn a_dynamic_list_builds_and_each_row_routes() {
    let font = Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let mut host = Host::new(Rows { total: 0, rows: 4 }, &font, AVAIL);
    let buttons = button_rects(host.root_element());
    assert_eq!(buttons.len(), 4, "one button per row");
    for rect in &buttons {
        host.click(center(*rect), &font);
    }
    assert_eq!(
        host.widget().total,
        4,
        "every row's click routed to its handler"
    );
    assert_eq!(first_label_text(host.root_element()), Some("total: 4"));
}

/// A scroll viewport over a tall column of rows — more rows than fit, so the
/// content overflows and the wheel scrolls it.
struct ScrollList {
    rows: usize,
}

fn noop_row(_: &mut ScrollList) {}

impl Widget for ScrollList {
    type View = Scroll<Column<Vec<Box<dyn AnyView<ScrollList>>>>>;
    fn view(&self) -> Self::View {
        let children: Vec<Box<dyn AnyView<ScrollList>>> = (0..self.rows)
            .map(|i| button(format!("row {i}"), noop_row).boxed())
            .collect();
        scroll(column(children))
    }
}

#[test]
fn a_scroll_viewport_clips_and_the_wheel_moves_content() {
    let font = Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    // 40 rows in a 120px-tall viewport: the content far overflows.
    let viewport = Vec2::new(300.0, 120.0);
    let mut host = Host::new(ScrollList { rows: 40 }, &font, viewport);

    let before = button_rects(host.root_element());
    assert_eq!(
        before.len(),
        40,
        "every row is in the tree (not yet virtualized)"
    );
    let top_y0 = before[0].y;

    // Wheel down inside the viewport: the content rides up, so the first row's
    // top drops by the wheel delta.
    let inside = Vec2::new(150.0, 60.0);
    let down = PointerInput {
        pos: inside,
        left_down: false,
        pressed: false,
        wheel: Vec2::new(0.0, -50.0),
        ..Default::default()
    };
    host.pointer(down, &font);
    let scrolled = button_rects(host.root_element());
    assert!(
        scrolled[0].y <= top_y0 - 49.0,
        "wheel-down scrolled the content up by ~50px (was {top_y0}, now {})",
        scrolled[0].y
    );

    // Wheel up past the top clamps back to the content's start.
    let up = PointerInput {
        pos: inside,
        left_down: false,
        pressed: false,
        wheel: Vec2::new(0.0, 1000.0),
        ..Default::default()
    };
    host.pointer(up, &font);
    assert_eq!(
        button_rects(host.root_element())[0].y,
        top_y0,
        "scrolling up past the top clamps to the start"
    );

    // The wheel outside the viewport is ignored (the pointer is below it).
    let outside = PointerInput {
        pos: Vec2::new(150.0, 400.0),
        left_down: false,
        pressed: false,
        wheel: Vec2::new(0.0, -50.0),
        ..Default::default()
    };
    host.pointer(outside, &font);
    assert_eq!(
        button_rects(host.root_element())[0].y,
        top_y0,
        "a wheel event outside the viewport does not scroll"
    );
}

const VROW_H: f32 = 24.0;

/// A 1000-row virtual list whose rows are buttons recording their absolute
/// index on click — proves only the on-screen window is built and that a click
/// routes to the right index no matter how far the list has scrolled.
struct VirtualRows {
    picked: Cell<Option<usize>>,
}

impl Widget for VirtualRows {
    type View = VirtualTable<VirtualRows>;
    fn view(&self) -> Self::View {
        virtual_table(1000, VROW_H, |i| {
            button(format!("row {i}"), move |w: &mut VirtualRows| {
                w.picked.set(Some(i))
            })
            .boxed()
        })
    }
}

#[test]
fn a_virtual_table_builds_only_visible_rows_and_routes_clicks() {
    let font = Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    // A 120px viewport over 24px rows shows ~5 of the 1000 rows. Driven through
    // the full `frame` path (which always rebuilds, like the live host) — the
    // virtual list re-windows in `rebuild`, so the idle-skip `pointer` shortcut
    // would not refresh it.
    let viewport = Vec2::new(300.0, 120.0);
    let mut host = Host::new(
        VirtualRows {
            picked: Cell::new(None),
        },
        &font,
        viewport,
    );
    let probe = Vec2::new(150.0, 60.0);
    let frame = |scroll: Vec2, click: bool, at: Vec2| Input {
        pointer: at,
        scroll,
        click,
        left_down: click,
        ..Default::default()
    };

    // First frame: `new` built before the size was known, so this materializes
    // the window now that the viewport is laid out (the one-frame settle).
    host.frame(&font, viewport, &frame(Vec2::ZERO, false, probe));
    let visible = button_rects(host.root_element());
    assert!(
        (4..=8).contains(&visible.len()),
        "only the viewport's window is built, not all 1000 rows (built {})",
        visible.len()
    );

    // Scroll deep (2400px = past row 100): a different, still-small window is
    // built — the cost is the screenful, not the row count.
    host.frame(
        &font,
        viewport,
        &frame(Vec2::new(0.0, -2400.0), false, probe),
    );
    let deep = button_rects(host.root_element());
    assert!(
        (4..=8).contains(&deep.len()),
        "the window stays a screenful after scrolling 100 rows down (built {})",
        deep.len()
    );

    // The top visible row at offset 2400 is row 100 (2400 / 24); clicking it
    // routes to that absolute index — index-keyed reconciliation, not the
    // row's position within the window.
    let top = deep
        .iter()
        .min_by(|a, b| a.y.total_cmp(&b.y))
        .copied()
        .unwrap();
    host.frame(&font, viewport, &frame(Vec2::ZERO, true, center(top)));
    assert_eq!(
        host.widget().picked.get(),
        Some(100),
        "the click routed to the row's absolute index, not its window position"
    );
}

/// A `content_width` wider than the viewport makes a virtual list scroll
/// horizontally with the wheel's x.
struct WideRows;

impl Widget for WideRows {
    type View = VirtualTable<WideRows>;
    fn view(&self) -> Self::View {
        virtual_table(50, VROW_H, |i| {
            button(format!("row {i}"), |_w: &mut WideRows| {}).boxed()
        })
        .content_width(2000.0)
    }
}

#[test]
fn virtual_table_scrolls_horizontally_with_content_width() {
    let font = Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let viewport = Vec2::new(300.0, 200.0);
    let probe = Vec2::new(150.0, 100.0);
    let frame = |scroll: Vec2| Input {
        pointer: probe,
        scroll,
        ..Default::default()
    };
    let mut host = Host::new(WideRows, &font, viewport);
    // First frame materializes the window now the viewport is known.
    host.frame(&font, viewport, &frame(Vec2::ZERO));
    let before = button_rects(host.root_element())[0].x;
    // A positive horizontal scroll advances into the content (rows shift left).
    host.frame(&font, viewport, &frame(Vec2::new(80.0, 0.0)));
    let after = button_rects(host.root_element())[0].x;
    assert!(
        after < before - 1.0,
        "horizontal scroll shifted the row left ({before} -> {after})"
    );
}

/// A single button wrapped in padding — to check the inset.
struct Padded;

impl Widget for Padded {
    type View = Padding<Button<Padded>>;
    fn view(&self) -> Self::View {
        padding(16.0, button("x", |_: &mut Padded| {}))
    }
}

#[test]
fn padding_insets_its_child_from_the_region_edge() {
    let font = Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let host = Host::new(Padded, &font, Vec2::new(200.0, 100.0));
    let rects = button_rects(host.root_element());
    assert_eq!(rects.len(), 1, "the padded button is present");
    assert!(
        (rects[0].x - 16.0).abs() < 0.5 && (rects[0].y - 16.0).abs() < 0.5,
        "the child is inset by the pad on the top-left, not flush (at {:?})",
        (rects[0].x, rects[0].y)
    );
}

/// A log that appends rows every frame, rendered as a `follow_bottom` virtual
/// list — the chat/tail pattern.
struct GrowingLog {
    count: usize,
}

impl Widget for GrowingLog {
    type View = VirtualTable<GrowingLog>;
    fn view(&self) -> Self::View {
        virtual_table(self.count, VROW_H, |i| {
            label(format!("line {i}"), INK).boxed()
        })
        .follow_bottom()
    }
    fn tick(&mut self, _input: &Input, cx: &mut UpdateCx) {
        // Simulate a log tailing new rows each frame.
        self.count += 10;
        cx.request_redraw();
    }
}

#[test]
fn a_follow_bottom_list_tails_appended_rows_until_scrolled_up() {
    let font = Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let viewport = Vec2::new(300.0, 120.0); // 5 rows
    let mut host = Host::new(GrowingLog { count: 100 }, &font, viewport);
    let probe = Vec2::new(150.0, 60.0);
    let frame = |scroll: Vec2| Input {
        pointer: probe,
        scroll,
        ..Default::default()
    };

    // First frame ticks 100 -> 110; pinned to the bottom, so the window is the
    // newest rows, not the first.
    host.frame(&font, viewport, &frame(Vec2::ZERO));
    let shown = virtual_table_indices(host.root_element());
    assert!(
        shown.contains(&109),
        "the newest row is shown (pinned to bottom)"
    );
    assert!(!shown.contains(&0), "the top is not shown");

    // Another frame ticks 110 -> 120; still pinned, so it follows to the new end.
    host.frame(&font, viewport, &frame(Vec2::ZERO));
    assert!(
        virtual_table_indices(host.root_element()).contains(&119),
        "appended rows are followed while pinned"
    );

    // Scroll up: the pin releases. Then a growth frame (130) must NOT snap back
    // to the bottom — history stays put.
    host.frame(&font, viewport, &frame(Vec2::new(0.0, 1000.0)));
    host.frame(&font, viewport, &frame(Vec2::ZERO));
    let after = virtual_table_indices(host.root_element());
    assert!(
        !after.contains(&(host.widget().count - 1)),
        "after scrolling up the list no longer tails the newest row (showing {after:?})"
    );
}

struct StaticLog {
    count: usize,
}

impl Widget for StaticLog {
    type View = VirtualTable<StaticLog>;
    fn view(&self) -> Self::View {
        virtual_table(self.count, VROW_H, |i| {
            label(format!("line {i}"), INK).boxed()
        })
        .follow_bottom()
    }
}

#[test]
fn follow_bottom_anchors_to_bottom_on_resize() {
    let font = Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let initial_viewport = Vec2::new(300.0, 120.0); // 5 rows shown
    let mut host = Host::new(StaticLog { count: 100 }, &font, initial_viewport);
    let probe = Vec2::new(150.0, 60.0);
    let frame = |scroll: Vec2, needs_redraw: bool| Input {
        pointer: probe,
        scroll,
        needs_redraw,
        ..Default::default()
    };

    // First frame to layout everything. Starts pinned at the bottom.
    host.frame(&font, initial_viewport, &frame(Vec2::ZERO, false));

    // Scroll up by 480 logical pixels to release the pin
    host.frame(
        &font,
        initial_viewport,
        &frame(Vec2::new(0.0, 480.0), false),
    );
    host.frame(&font, initial_viewport, &frame(Vec2::ZERO, true));

    let indices_before = virtual_table_indices(host.root_element());
    assert!(!indices_before.is_empty(), "must show some rows");

    // Maximize viewport height to 240
    let maximized_viewport = Vec2::new(300.0, 240.0);
    host.frame(&font, maximized_viewport, &frame(Vec2::ZERO, false));
    host.frame(&font, maximized_viewport, &frame(Vec2::ZERO, true));
    let indices_maximized = virtual_table_indices(host.root_element());
    assert_ne!(
        indices_before, indices_maximized,
        "maximized viewport shows different rows"
    );

    // Restore viewport height to 120
    host.frame(&font, initial_viewport, &frame(Vec2::ZERO, false));
    host.frame(&font, initial_viewport, &frame(Vec2::ZERO, true));
    let indices_restored = virtual_table_indices(host.root_element());

    assert_eq!(
        indices_before, indices_restored,
        "resizing back to original size must restore the exact same visible rows (bottom anchored)"
    );
}

struct VariableHeightLog {
    count: usize,
}

impl Widget for VariableHeightLog {
    type View = VirtualTable<VariableHeightLog>;
    fn view(&self) -> Self::View {
        virtual_table(self.count, VROW_H, |i| {
            label(format!("line {i}"), INK).boxed()
        })
        .row_size_fn(|i, w, _| {
            if i % 2 == 0 {
                Vec2::new(w, 24.0)
            } else {
                Vec2::new(w, 48.0)
            }
        })
    }
}

#[test]
fn virtual_table_supports_variable_row_heights() {
    let font = Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let viewport = Vec2::new(300.0, 75.0);
    let mut host = Host::new(VariableHeightLog { count: 10 }, &font, viewport);
    let probe = Vec2::new(150.0, 30.0);
    let frame = |scroll: Vec2| Input {
        pointer: probe,
        scroll,
        ..Default::default()
    };

    host.frame(&font, viewport, &frame(Vec2::ZERO));
    let shown = virtual_table_indices(host.root_element());
    assert!(shown.contains(&0));
    assert!(shown.contains(&1));
    assert!(shown.contains(&2));
    assert!(!shown.contains(&3));
}

/// The three-entity model: a `Layout` places two named `Panel`s side by side,
/// each holding its own counter widget. The layout decides *where* each panel
/// lands (left/right cell), and a click inside a cell routes to that panel's
/// own `&mut` state — the sibling panel is untouched.
struct TwoPanels {
    a: i32,
    b: i32,
}

fn inc_a(w: &mut TwoPanels) {
    w.a += 1;
}

fn inc_b(w: &mut TwoPanels) {
    w.b += 1;
}

/// A two-column grid: the panel named `left` fills the left cell, `right` the
/// right. `Panel` is only a name here — the widget placed in it owns its state.
fn two_panel_layout() -> anyhow::Result<Layout> {
    Layout::builder().row(["left", "right"]).build()
}

impl Widget for TwoPanels {
    type View = LayoutView<TwoPanels>;
    fn view(&self) -> Self::View {
        layout_view(
            two_panel_layout,
            panels()
                .panel(
                    "left",
                    column((label(format!("a: {}", self.a), INK), button("inc", inc_a))),
                )
                .panel(
                    "right",
                    column((label(format!("b: {}", self.b), INK), button("inc", inc_b))),
                ),
        )
    }
}

#[test]
fn layout_places_named_panels_and_routes_per_panel() {
    let font = Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let mut host = Host::new(TwoPanels { a: 0, b: 0 }, &font, Vec2::new(800.0, 600.0));

    // Both panels are placed (one button each) and the grid put `left` in the
    // left half, `right` in the right half — the layout decided placement.
    let buttons = button_rects(host.root_element());
    assert_eq!(buttons.len(), 2, "two panels → two buttons");
    assert!(
        buttons[0].x < 400.0,
        "the `left` panel sits in the left cell"
    );
    assert!(
        buttons[1].x >= 400.0,
        "the `right` panel sits in the right cell"
    );

    // A click inside the left cell routes to that panel's own state only.
    host.click(center(buttons[0]), &font);
    assert_eq!(host.widget().a, 1);
    assert_eq!(
        host.widget().b,
        0,
        "the click routed only to the left panel"
    );

    // A click inside the right cell routes to the other panel.
    host.click(center(buttons[1]), &font);
    assert_eq!(host.widget().a, 1);
    assert_eq!(host.widget().b, 1);
}

/// Two counters in panels split by a draggable boundary. Dragging the splitter
/// is *layout chrome* — it mutates the retained `Layout` (the boundary moves),
/// not the widgets' state — and the panels follow the boundary.
struct SplitPair {
    left: i32,
    right: i32,
}

fn bump_left(w: &mut SplitPair) {
    w.left += 1;
}

fn bump_right(w: &mut SplitPair) {
    w.right += 1;
}

/// Two flexible columns with a draggable boundary — at 800px each is 400 wide,
/// so the splitter sits at x=400 (mirrors `layout_test::split_columns`).
fn split_layout() -> anyhow::Result<Layout> {
    Layout::builder()
        .row(["left", "right"])
        .splitter("left", "right")
        .build()
}

impl Widget for SplitPair {
    type View = LayoutView<SplitPair>;
    fn view(&self) -> Self::View {
        layout_view(
            split_layout,
            panels()
                .panel(
                    "left",
                    column((
                        label(format!("L{}", self.left), INK),
                        button("l", bump_left),
                    )),
                )
                .panel(
                    "right",
                    column((
                        label(format!("R{}", self.right), INK),
                        button("r", bump_right),
                    )),
                ),
        )
    }
}

#[test]
fn dragging_a_splitter_moves_the_boundary_not_widget_state() {
    let font = Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let mut host = Host::new(
        SplitPair { left: 0, right: 0 },
        &font,
        Vec2::new(800.0, 600.0),
    );

    let strips = splitter_rects(host.root_element());
    assert_eq!(strips.len(), 1, "one draggable boundary");
    let grab = center(strips[0]); // the cut, at x≈400
    let right_x_before = button_rects(host.root_element())[1].x;

    // Press on the strip, drag it 120px to the right, release.
    let w = Vec2::default();
    host.pointer(
        PointerInput {
            pos: grab,
            left_down: true,
            pressed: true,
            wheel: w,
            ..Default::default()
        },
        &font,
    );
    host.pointer(
        PointerInput {
            pos: Vec2::new(grab.x + 120.0, grab.y),
            left_down: true,
            pressed: false,
            wheel: w,
            ..Default::default()
        },
        &font,
    );
    host.pointer(
        PointerInput {
            pos: Vec2::new(grab.x + 120.0, grab.y),
            left_down: false,
            pressed: false,
            wheel: w,
            ..Default::default()
        },
        &font,
    );

    // The boundary moved right, so the right panel (and its button) shifted with
    // it — the layout decided the new placement.
    let right_x_after = button_rects(host.root_element())[1].x;
    assert!(
        right_x_after > right_x_before + 50.0,
        "the right panel followed the boundary right: {right_x_before} -> {right_x_after}"
    );

    // The drag is chrome, not a widget event: neither counter changed.
    assert_eq!(host.widget().left, 0);
    assert_eq!(host.widget().right, 0);
}

/// A grid panel filling the window with a floating overlay declared on top. Both
/// counters' buttons land at the top-left, so they overlap — the probe for
/// z-order: a click in the shared region must reach the overlay, not the base.
struct Overlaid {
    base: i32,
    overlay: i32,
}

fn bump_base(w: &mut Overlaid) {
    w.base += 1;
}

fn bump_overlay(w: &mut Overlaid) {
    w.overlay += 1;
}

/// One full-window grid panel `base` with a `top` overlay pinned to the
/// top-left — declared after the grid, so it renders (and hit-tests) on top.
fn overlay_layout() -> anyhow::Result<Layout> {
    Layout::builder()
        .row(["base"])
        .floating(
            "top",
            Edges {
                left: Some(0.0),
                top: Some(0.0),
                size: Vec2::new(200.0, 150.0),
                ..Edges::new()
            },
        )
        .build()
}

impl Widget for Overlaid {
    type View = LayoutView<Overlaid>;
    fn view(&self) -> Self::View {
        layout_view(
            overlay_layout,
            panels()
                .panel(
                    "base",
                    column((
                        label(format!("base {}", self.base), INK),
                        button("b", bump_base),
                    )),
                )
                .panel(
                    "top",
                    column((
                        label(format!("top {}", self.overlay), INK),
                        button("t", bump_overlay),
                    )),
                ),
        )
    }
}

#[test]
fn a_floating_overlay_occludes_the_grid_beneath_it() {
    let font = Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let mut host = Host::new(
        Overlaid {
            base: 0,
            overlay: 0,
        },
        &font,
        Vec2::new(800.0, 600.0),
    );

    // Both panels are laid out; both buttons sit at the top-left, overlapping —
    // base spans the whole window, the overlay covers its top-left corner.
    let buttons = button_rects(host.root_element());
    assert_eq!(buttons.len(), 2, "base + overlay each have a button");

    // A click in that shared region reaches the overlay (declared last → painted
    // last → on top), and the base beneath is occluded.
    host.click(center(buttons[0]), &font);
    assert_eq!(
        host.widget().overlay,
        1,
        "the overlay on top received the click"
    );
    assert_eq!(
        host.widget().base,
        0,
        "the base under the overlay is occluded"
    );
}

/// `base` fills the window and consumes a click anywhere; `top` is a small button
/// at the overlay's top-left, the rest of its 200×150 cell a transparent gap.
struct OverlayClicks {
    base: u32,
    overlay: u32,
    /// Declare `top` as a pass-through [`overlay`](panels) rather than a plain panel.
    pass_through: bool,
}

fn bump_oc_base(w: &mut OverlayClicks) {
    w.base += 1;
}

fn bump_oc_overlay(w: &mut OverlayClicks) {
    w.overlay += 1;
}

impl Widget for OverlayClicks {
    type View = LayoutView<OverlayClicks>;
    fn view(&self) -> Self::View {
        let set = panels().panel(
            "base",
            clickable(
                bump_oc_base,
                background(Color::rgb(0.1, 0.1, 0.1), label("base", INK)),
            ),
        );
        let set = if self.pass_through {
            set.overlay("top", button("t", bump_oc_overlay))
        } else {
            set.panel("top", button("t", bump_oc_overlay))
        };
        layout_view(overlay_layout, set)
    }
}

#[test]
fn a_pass_through_overlay_lets_a_gap_click_reach_the_panel_beneath() {
    let font = Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let mut host = Host::new(
        OverlayClicks {
            base: 0,
            overlay: 0,
            pass_through: true,
        },
        &font,
        Vec2::new(800.0, 600.0),
    );
    let btn = button_rects(host.root_element())[0];

    // A click on the overlay's button hits the overlay — it consumes, no fall-through.
    host.click(center(btn), &font);
    assert_eq!(
        host.widget().overlay,
        1,
        "the overlay button received its click"
    );
    assert_eq!(host.widget().base, 0, "the base did not");

    // A click in the overlay's gap (well below its button, still inside its cell)
    // falls through to the base beneath.
    host.click(Vec2::new(btn.x, btn.y + 100.0), &font);
    assert_eq!(
        host.widget().base,
        1,
        "the gap click fell through to the base"
    );
    assert_eq!(
        host.widget().overlay,
        1,
        "the overlay was not clicked again"
    );
}

#[test]
fn a_plain_overlay_occludes_a_gap_click() {
    let font = Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let mut host = Host::new(
        OverlayClicks {
            base: 0,
            overlay: 0,
            pass_through: false,
        },
        &font,
        Vec2::new(800.0, 600.0),
    );
    let btn = button_rects(host.root_element())[0];
    // The same gap click, but `top` is a plain panel — it occludes its whole cell,
    // so the click reaches neither its button nor the base beneath.
    host.click(Vec2::new(btn.x, btn.y + 100.0), &font);
    assert_eq!(host.widget().base, 0, "the plain overlay occluded the base");
    assert_eq!(
        host.widget().overlay,
        0,
        "the gap is not the overlay's button"
    );
}

#[test]
fn the_grid_re_solves_only_when_the_region_or_layout_changes() {
    let font = Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let mut host = Host::new(TwoPanels { a: 0, b: 0 }, &font, Vec2::new(800.0, 600.0));
    // The initial build laid out once.
    assert_eq!(layout_solves(host.root_element()), Some(1));

    // A relayout at the same size hits the dirty gate — no redundant re-solve.
    host.relayout(&font, Vec2::new(800.0, 600.0));
    assert_eq!(
        layout_solves(host.root_element()),
        Some(1),
        "same size → no re-solve"
    );

    // A different region forces a re-solve.
    host.relayout(&font, Vec2::new(1000.0, 600.0));
    assert_eq!(
        layout_solves(host.root_element()),
        Some(2),
        "a resize re-solves the grid"
    );

    // A click rebuilds the view (state changed) but, at an unchanged size, still
    // does not re-solve the grid.
    let button = first_button_rect(host.root_element()).expect("a button is laid out");
    host.click(center(button), &font);
    assert_eq!(host.widget().a + host.widget().b, 1, "the click routed");
    assert_eq!(
        layout_solves(host.root_element()),
        Some(2),
        "a same-size rebuild does not re-solve"
    );
}

/// Capturing closures: a runtime-length list whose buttons each **capture their own
/// index** and route to that slot — impossible with the old non-capturing `fn`
/// callbacks. The terminal/order-list shape.
struct Switches {
    on: Vec<bool>,
}

impl Widget for Switches {
    type View = Column<Vec<Box<dyn AnyView<Switches>>>>;
    fn view(&self) -> Self::View {
        let mut children: Vec<Box<dyn AnyView<Switches>>> = Vec::new();
        for index in 0..self.on.len() {
            // The handler closes over `index` — a captured value, not a constant.
            // (Button text is stable, so the laid-out rects don't shift on toggle.)
            children.push(
                button(format!("toggle {index}"), move |w: &mut Switches| {
                    w.on[index] = !w.on[index];
                })
                .boxed(),
            );
        }
        column(children)
    }
}

#[test]
fn capturing_closures_route_each_row_to_its_captured_index() {
    let font = Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let mut host = Host::new(
        Switches {
            on: vec![false, false, false],
        },
        &font,
        AVAIL,
    );
    let buttons = button_rects(host.root_element());
    assert_eq!(buttons.len(), 3, "one toggle per row");

    host.click(center(buttons[1]), &font);
    assert_eq!(
        host.widget().on,
        vec![false, true, false],
        "only the captured index toggled"
    );

    host.click(center(buttons[1]), &font);
    host.click(center(buttons[2]), &font);
    assert_eq!(
        host.widget().on,
        vec![false, false, true],
        "row 1 back off, row 2 on"
    );
}

/// A runtime-length list of child *widgets* composed via [`Adapt`] with a
/// **capturing** lens — each projects to its own `Vec` slot by captured index.
/// The list-of-sub-widgets shape (order rows with internal state), expressible
/// only now that lenses may capture.
struct Counters {
    each: Vec<LabelFirst>,
}

impl Widget for Counters {
    type View = Column<Vec<Box<dyn AnyView<Counters>>>>;
    fn view(&self) -> Self::View {
        let mut children: Vec<Box<dyn AnyView<Counters>>> = Vec::new();
        for index in 0..self.each.len() {
            children.push(
                adapt(
                    move |c: &mut Counters| &mut c.each[index],
                    self.each[index].view(),
                )
                .boxed(),
            );
        }
        column(children)
    }
}

#[test]
fn a_capturing_adapt_lens_routes_to_each_child_widget() {
    let font = Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let mut host = Host::new(
        Counters {
            each: vec![LabelFirst { count: 0 }, LabelFirst { count: 0 }],
        },
        &font,
        AVAIL,
    );
    let buttons = button_rects(host.root_element());
    assert_eq!(buttons.len(), 2, "one child counter per slot");

    host.click(center(buttons[1]), &font);
    assert_eq!(
        host.widget().each[0].count,
        0,
        "the lens projected only to slot 1"
    );
    assert_eq!(host.widget().each[1].count, 1);

    host.click(center(buttons[0]), &font);
    assert_eq!(host.widget().each[0].count, 1);
    assert_eq!(host.widget().each[1].count, 1);
}

/// A type-erased view as a **tuple** child mixed with a concrete one — the
/// regression for the double-box trap: a boxed child's element is `AnyElement`,
/// which round-trips through the tuple's `Box<dyn Element>` storage (a bare
/// `Box<dyn Element>` would lose its identity on `downcast` and panic on
/// rebuild). It must build, lay out, and route like any child.
struct MixedTuple {
    count: i32,
}

impl Widget for MixedTuple {
    type View = Column<(Label, Box<dyn AnyView<MixedTuple>>)>;
    fn view(&self) -> Self::View {
        column((
            label(format!("count: {}", self.count), INK),
            button("increment", |w: &mut MixedTuple| w.count += 1).boxed(),
        ))
    }
}

#[test]
fn a_boxed_view_is_a_valid_tuple_child() {
    let font = Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let mut host = Host::new(MixedTuple { count: 0 }, &font, AVAIL);
    assert_eq!(first_label_text(host.root_element()), Some("count: 0"));

    let button = first_button_rect(host.root_element()).expect("the boxed tuple child is laid out");
    host.click(center(button), &font);
    host.click(center(button), &font);
    assert_eq!(
        first_label_text(host.root_element()),
        Some("count: 2"),
        "the boxed child rebuilt in place across clicks"
    );
}

/// A [`Background`] fills its whole region (a panel cell) and is transparent to
/// routing — wrapping a view in a fill changes only its painting, the `ui.fill`
/// equivalent. A counter behind a fill still routes and reflects its state.
struct Filled {
    count: i32,
}

const FILL: Color = Color::rgb(0.10, 0.11, 0.14);

impl Widget for Filled {
    type View = Background<Column<(Label, Button<Filled>)>>;
    fn view(&self) -> Self::View {
        background(
            FILL,
            column((
                label(format!("count: {}", self.count), INK),
                button("inc", |w: &mut Filled| w.count += 1),
            )),
        )
    }
}

#[test]
fn background_fills_the_region_and_is_transparent_to_routing() {
    let font = Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let mut host = Host::new(Filled { count: 0 }, &font, AVAIL);

    // The fill takes the whole available region, not the content's intrinsic size.
    assert_eq!(
        host.root_element().size(),
        AVAIL,
        "the background fills its region"
    );

    // Inspection sees through the fill; the click routes through it.
    assert_eq!(first_label_text(host.root_element()), Some("count: 0"));
    let button =
        first_button_rect(host.root_element()).expect("the button behind the fill is laid out");
    host.click(center(button), &font);
    assert_eq!(
        first_label_text(host.root_element()),
        Some("count: 1"),
        "the click routed through the background to the widget's state"
    );
}

/// A `LayoutView` nested inside a panel of another (the `layout` example's
/// `main`-hosts-its-own-layout shape): placement and per-panel routing must work
/// *through* the nesting — a click in the inner layout reaches the inner state.
struct NestedDemo {
    outer: i32,
    inner: i32,
}

fn outer_grid() -> anyhow::Result<Layout> {
    Layout::builder().row(["top", "body"]).build()
}

fn inner_grid() -> anyhow::Result<Layout> {
    Layout::builder().row(["left", "right"]).build()
}

impl Widget for NestedDemo {
    type View = LayoutView<NestedDemo>;
    fn view(&self) -> Self::View {
        layout_view(
            outer_grid,
            panels()
                .panel(
                    "top",
                    column((
                        label(format!("outer {}", self.outer), INK),
                        button("o", |d: &mut NestedDemo| d.outer += 1),
                    )),
                )
                .panel(
                    "body",
                    layout_view(
                        inner_grid,
                        panels()
                            .panel(
                                "left",
                                column((
                                    label(format!("inner {}", self.inner), INK),
                                    button("i", |d: &mut NestedDemo| d.inner += 1),
                                )),
                            )
                            .panel("right", label("right", INK)),
                    ),
                ),
        )
    }
}

#[test]
fn a_nested_layout_places_and_routes_through_nesting() {
    let font = Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let mut host = Host::new(
        NestedDemo { outer: 0, inner: 0 },
        &font,
        Vec2::new(800.0, 600.0),
    );

    // Outer row: `top` left half, `body` right half. The inner button sits in
    // `body`, so it lands in the right half — one button per layout.
    let buttons = button_rects(host.root_element());
    assert_eq!(buttons.len(), 2, "the outer button and the nested one");
    assert!(
        buttons[0].x < 400.0,
        "the outer `top` button is in the left half"
    );
    assert!(
        buttons[1].x >= 400.0,
        "the nested button is in the right-half `body`"
    );

    host.click(center(buttons[1]), &font);
    assert_eq!(
        host.widget().inner,
        1,
        "the click routed through the nested layout"
    );
    assert_eq!(host.widget().outer, 0, "the outer state is untouched");

    host.click(center(buttons[0]), &font);
    assert_eq!(host.widget().outer, 1);
    assert_eq!(host.widget().inner, 1);
}

/// A [`Clickable`] makes its whole region a click target (a panel cell, a list
/// row): a press anywhere inside fires, the presentational child is not probed,
/// and a press outside does nothing.
struct ClickCell {
    clicks: u32,
}

impl Widget for ClickCell {
    type View = Clickable<ClickCell, Background<Label>>;
    fn view(&self) -> Self::View {
        clickable(
            |c: &mut ClickCell| c.clicks += 1,
            background(FILL, label(format!("clicks: {}", self.clicks), INK)),
        )
    }
}

#[test]
fn clickable_captures_its_whole_region() {
    let font = Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let mut host = Host::new(ClickCell { clicks: 0 }, &font, AVAIL);

    assert_eq!(
        host.root_element().size(),
        AVAIL,
        "the click region fills the available area"
    );
    assert_eq!(first_label_text(host.root_element()), Some("clicks: 0"));

    // A press deep inside the region (not on any sub-widget) fires.
    host.click(Vec2::new(AVAIL.x * 0.5, AVAIL.y * 0.5), &font);
    assert_eq!(host.widget().clicks, 1);
    assert_eq!(first_label_text(host.root_element()), Some("clicks: 1"));

    // A press outside the region does nothing.
    host.click(Vec2::new(AVAIL.x + 100.0, AVAIL.y + 100.0), &font);
    assert_eq!(
        host.widget().clicks,
        1,
        "a press outside the region does not fire"
    );
}

/// The full-window entry: `Host::frame` maps the windowing [`Input`]
/// onto the reactive pointer, routes it, rebuilds, and paints into the retained
/// list — what the reactive `Shell` calls each frame, with no panel offset (the
/// tree sits at the window origin).
#[test]
fn host_frame_maps_input_routes_and_paints() {
    let font = Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let mut host = Host::new(LabelFirst { count: 0 }, &font, AVAIL);
    let button = first_button_rect(host.root_element()).expect("a button is laid out");

    // A frame whose Input carries a press at the button.
    let press = Input {
        pointer: center(button),
        click: true,
        left_down: true,
        ..Default::default()
    };
    let list = host.frame(&font, AVAIL, &press);
    assert!(!list.is_empty(), "the frame painted a non-empty list");
    assert_eq!(
        first_label_text(host.root_element()),
        Some("count: 1"),
        "the press routed through frame() to the widget's state"
    );

    // A frame with no press leaves the state, and still paints.
    let idle = Input {
        pointer: center(button),
        ..Default::default()
    };
    host.frame(&font, AVAIL, &idle);
    assert_eq!(
        first_label_text(host.root_element()),
        Some("count: 1"),
        "an idle frame changes nothing"
    );
}

/// Hovering (or dragging) a splitter reports the resize cursor, which the host
/// surfaces to the backend.
#[test]
fn hovering_a_splitter_shows_the_resize_cursor() {
    let font = Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let window = Vec2::new(800.0, 600.0);
    let mut host = Host::new(SplitPair { left: 0, right: 0 }, &font, window);
    let grab = center(splitter_rects(host.root_element())[0]);

    // Hover the strip (no press) → the east-west resize cursor.
    host.frame(
        &font,
        window,
        &Input {
            pointer: grab,
            ..Default::default()
        },
    );
    assert_eq!(
        host.cursor(),
        CursorIcon::ResizeEw,
        "over a vertical splitter, the resize cursor"
    );

    // Off any strip → the default cursor.
    host.frame(
        &font,
        window,
        &Input {
            pointer: Vec2::new(50.0, 50.0),
            ..Default::default()
        },
    );
    assert_eq!(
        host.cursor(),
        CursorIcon::default(),
        "off a strip, the default cursor"
    );
}

/// Runtime docking: a `docked` flag adds/removes a `console` panel via
/// `dynamic_layout_view`. The revision bump rebuilds the retained `Layout`, and
/// the panel set reconciles by name — the docked panel appears, routes, and
/// disappears, while `main` (reused by name) keeps working.
struct Dockable {
    docked: bool,
    main: i32,
    console: i32,
}

fn dock_layout(docked: bool) -> anyhow::Result<Layout> {
    if docked {
        Layout::builder()
            .tree(col([panel("main"), panel("console").fixed_height(80.0)]))
            .build()
    } else {
        Layout::builder().row(["main"]).build()
    }
}

impl Widget for Dockable {
    type View = LayoutView<Dockable>;
    fn view(&self) -> Self::View {
        let docked = self.docked;
        let mut set = panels().panel(
            "main",
            column((
                label(format!("main {}", self.main), INK),
                button("inc-main", |d: &mut Dockable| d.main += 1),
                button("toggle", |d: &mut Dockable| d.docked = !d.docked),
            )),
        );
        if docked {
            set = set.panel(
                "console",
                column((
                    label(format!("console {}", self.console), INK),
                    button("inc-console", |d: &mut Dockable| d.console += 1),
                )),
            );
        }
        dynamic_layout_view(docked as u64, move || dock_layout(docked), set)
    }
}

#[test]
fn docking_adds_and_removes_a_panel_keyed_by_name() {
    let font = Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let window = Vec2::new(400.0, 400.0);
    let mut host = Host::new(
        Dockable {
            docked: false,
            main: 0,
            console: 0,
        },
        &font,
        window,
    );

    // Undocked: the `main` panel only — two buttons (inc-main, toggle).
    let buttons = button_rects(host.root_element());
    assert_eq!(buttons.len(), 2, "undocked → only the main panel's buttons");
    host.click(center(buttons[0]), &font); // inc-main
    assert_eq!(host.widget().main, 1);

    // Toggle → dock: the console panel appears (revision bump rebuilds the
    // Layout and reconciles in the new panel).
    host.click(center(buttons[1]), &font); // toggle
    assert!(host.widget().docked);
    let buttons = button_rects(host.root_element());
    assert_eq!(buttons.len(), 3, "docking added the console panel's button");
    assert_eq!(
        first_label_text(host.root_element()),
        Some("main 1"),
        "main survived the structural rebuild"
    );

    // The docked panel routes to its own state; main is untouched.
    host.click(center(buttons[2]), &font); // inc-console
    assert_eq!(host.widget().console, 1, "the docked panel routes");
    assert_eq!(host.widget().main, 1);

    // Toggle → undock: the console panel is dropped.
    let buttons = button_rects(host.root_element());
    host.click(center(buttons[1]), &font); // toggle
    assert!(!host.widget().docked);
    assert_eq!(
        button_rects(host.root_element()).len(),
        2,
        "undocking removed the console panel"
    );
}

/// A [`Canvas`] fills its region and paints directly into the frame's list.
struct Painted;

impl Widget for Painted {
    type View = Canvas;
    fn view(&self) -> Self::View {
        canvas(|list, area, _font| list.quad(area, Color::rgb(0.2, 0.2, 0.2)))
    }
}

#[test]
fn canvas_fills_its_region_and_paints() {
    let font = Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let mut host = Host::new(Painted, &font, AVAIL);
    assert_eq!(
        host.root_element().size(),
        AVAIL,
        "the canvas fills its region"
    );
    let list = host.frame(&font, AVAIL, &Input::default());
    assert!(!list.is_empty(), "the canvas painted into the frame");
}

/// `Widget::tick` advances time-based state before each frame, and the host
/// reports `wants_redraw` while it is still moving — the on-demand animation
/// loop: keep rendering while easing, idle once settled.
struct Animated {
    value: f32,
    target: f32,
}

impl Widget for Animated {
    type View = Label;
    fn view(&self) -> Self::View {
        label(format!("{:.0}", self.value), INK)
    }
    fn tick(&mut self, input: &Input, cx: &mut UpdateCx) {
        let blend = (input.dt * 8.0).min(1.0);
        self.value += (self.target - self.value) * blend;
        if (self.value - self.target).abs() > 0.05 {
            cx.request_redraw();
        } else {
            self.value = self.target;
        }
    }
}

#[test]
fn tick_animates_and_signals_redraw_until_settled() {
    let font = Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let mut host = Host::new(
        Animated {
            value: 0.0,
            target: 10.0,
        },
        &font,
        AVAIL,
    );
    let step = Input {
        dt: 0.1,
        ..Default::default()
    };

    host.frame(&font, AVAIL, &step);
    assert!(host.wants_redraw(), "still easing → another frame wanted");
    assert!(
        host.widget().value > 0.0,
        "tick advanced the value before view"
    );

    for _ in 0..500 {
        host.frame(&font, AVAIL, &step);
    }
    assert!(!host.wants_redraw(), "settled → the loop idles");
    assert!(
        (host.widget().value - 10.0).abs() < 1e-3,
        "reached the target"
    );
    // The view rebuilt from the ticked state every frame.
    assert_eq!(first_label_text(host.root_element()), Some("10"));
}

/// `tick` receives the full frame input, so a game reads the raw key stream
/// (focus-independent — no widget focused) and steps off `dt`. Here a counter
/// tallies every key press it sees in `tick`.
struct KeyCounter {
    count: u32,
}

impl Widget for KeyCounter {
    type View = Label;
    fn view(&self) -> Self::View {
        label(format!("{}", self.count), INK)
    }
    fn tick(&mut self, input: &Input, _cx: &mut UpdateCx) {
        for event in input.keys.events() {
            if event.phase == Phase::Down {
                self.count += 1;
            }
        }
    }
}

/// `UpdateCx::arena` is the host's frame bump: allocate during `tick`, reclaimed
/// on the next frame's reset (capacity kept).
struct ArenaProbe {
    /// Bytes the arena reported as allocated during the last `tick`.
    saw: usize,
}

impl Widget for ArenaProbe {
    type View = Label;
    fn view(&self) -> Self::View {
        label(format!("{}", self.saw), INK)
    }
    fn tick(&mut self, _input: &Input, cx: &mut UpdateCx) {
        let mut tmp: Vec<u8, &crate::FrameArena> = Vec::new_in(cx.arena());
        tmp.extend_from_slice(&[0u8; 256]);
        self.saw = cx.arena().allocated_bytes();
        assert!(self.saw >= 256, "tick scratch landed in the frame arena");
    }
}

#[test]
fn frame_arena_is_available_in_tick_and_resets_each_frame() {
    let font = Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let mut host = Host::new(ArenaProbe { saw: 0 }, &font, AVAIL);
    let idle = Input::default();

    host.frame(&font, AVAIL, &idle);
    assert!(
        host.widget().saw >= 256,
        "first frame tick used the frame arena"
    );
    let after_first = host.frame_arena().allocated_bytes();
    assert!(after_first >= 256);

    host.frame(&font, AVAIL, &idle);
    assert!(
        host.widget().saw >= 256,
        "second frame tick still has a live arena"
    );
    // Reset at the start of frame 2 means we do not stack two frames of scratch.
    let after_second = host.frame_arena().allocated_bytes();
    assert!(
        after_second <= after_first + 64,
        "per-frame arena use stays bounded (after_first={after_first}, after_second={after_second})"
    );
}

#[test]
fn tick_reads_the_raw_focus_independent_key_stream() {
    let font = Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let mut host = Host::new(KeyCounter { count: 0 }, &font, AVAIL);
    // Nothing is focused, yet `tick` sees the keys (a game's controls).
    host.frame(
        &font,
        AVAIL,
        &Input {
            keys: presses(&[KeyCode::ArrowUp, KeyCode::ArrowLeft]),
            ..Default::default()
        },
    );
    assert_eq!(
        host.widget().count,
        2,
        "tick saw both presses without focus"
    );
    assert_eq!(first_label_text(host.root_element()), Some("2"));
}

/// The incrementality / perf gate: a header that ticks every
/// frame forces a root rebuild, but a body memoized on its row count is not
/// reconstructed until that count changes — so its subtree is neither rebuilt
/// nor re-diffed, and its (boxed) callbacks are not reallocated. The body still
/// routes events while memoized. `builds` counts how many times the body's
/// `view_fn` actually ran.
struct Memoized {
    rows: usize,
    tick: u64,
    clicks: u32,
    builds: Rc<Cell<usize>>,
}

impl Widget for Memoized {
    type View = Column<Vec<Box<dyn AnyView<Memoized>>>>;
    fn view(&self) -> Self::View {
        let builds = self.builds.clone();
        let rows = self.rows;
        let mut top: Vec<Box<dyn AnyView<Memoized>>> = Vec::new();
        top.push(button("tick", |w: &mut Memoized| w.tick += 1).boxed());
        top.push(button("add row", |w: &mut Memoized| w.rows += 1).boxed());
        // The body depends only on `rows`; memoize on it. Reconstructing the
        // rows (the "expensive" subtree) runs only when `rows` changes.
        top.push(
            memoize(rows, move |&n| {
                builds.set(builds.get() + 1);
                let mut children: Vec<Box<dyn AnyView<Memoized>>> = Vec::new();
                for _ in 0..n {
                    children.push(button("row", |w: &mut Memoized| w.clicks += 1).boxed());
                }
                column(children)
            })
            .boxed(),
        );
        column(top)
    }
}

#[test]
fn memoize_skips_unchanged_subtrees_but_still_routes_events() {
    let font = Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let builds = Rc::new(Cell::new(0));
    let mut host = Host::new(
        Memoized {
            rows: 3,
            tick: 0,
            clicks: 0,
            builds: builds.clone(),
        },
        &font,
        AVAIL,
    );
    assert_eq!(builds.get(), 1, "the body's view_fn ran once at build");

    let buttons = button_rects(host.root_element());
    assert_eq!(buttons.len(), 5, "tick + add-row + 3 memoized rows");

    // Ticking changes root state and rebuilds the view, but the body's data
    // (`rows`) is unchanged — so the memoized body is not reconstructed.
    host.click(center(buttons[0]), &font);
    host.click(center(buttons[0]), &font);
    assert_eq!(host.widget().tick, 2);
    assert_eq!(builds.get(), 1, "ticking did not re-run the memoized body");

    // A click on a memoized row still routes (through the retained child view),
    // and — `rows` still unchanged — still does not reconstruct the body.
    host.click(center(buttons[2]), &font);
    assert_eq!(
        host.widget().clicks,
        1,
        "the row click routed through the memoized subtree"
    );
    assert_eq!(builds.get(), 1, "routing an event did not re-run the body");

    // Changing the body's data re-runs `view_fn` exactly once.
    host.click(center(buttons[1]), &font);
    assert_eq!(host.widget().rows, 4);
    assert_eq!(builds.get(), 2, "changing the data re-ran the body once");
    assert_eq!(
        button_rects(host.root_element()).len(),
        6,
        "the new row appeared"
    );
}

/// A paragraph of rich text (a single styled span here).
struct RichDoc;

impl Widget for RichDoc {
    type View = RichText;
    fn view(&self) -> Self::View {
        rich_text(vec![span(
            "the quick brown fox jumps over the lazy dog",
            FontId::DEFAULT,
            INK,
        )])
    }
}

#[test]
fn rich_text_wraps_to_width() {
    let font = Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    // Wide enough for one line.
    let wide = Host::new(RichDoc, &font, Vec2::new(2000.0, 600.0));
    let one_line = wide.root_element().size().y;
    // The same text at a narrow width wraps onto several lines → taller.
    let narrow = Host::new(RichDoc, &font, Vec2::new(80.0, 600.0));
    let many_lines = narrow.root_element().size().y;
    assert!(one_line >= font.line_height(), "at least one line tall");
    assert!(
        many_lines > one_line,
        "a narrower width wraps the run onto more lines"
    );
}

/// The greedy word-wrap (O(glyphs)) runs only when the width or bake scale changes,
/// not on every idle relayout — the same gate the grid uses for re-solving.
#[test]
fn rich_text_re_wraps_only_when_the_width_changes() {
    let font = Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let mut host = Host::new(RichDoc, &font, Vec2::new(300.0, 600.0));
    assert_eq!(
        rich_text_wraps(host.root_element()),
        Some(1),
        "built + wrapped once"
    );
    // An idle relayout at the same width hits the gate — no re-wrap.
    host.relayout(&font, Vec2::new(300.0, 600.0));
    assert_eq!(
        rich_text_wraps(host.root_element()),
        Some(1),
        "same width → no re-wrap"
    );
    // A narrower width must re-wrap.
    host.relayout(&font, Vec2::new(120.0, 600.0));
    assert_eq!(
        rich_text_wraps(host.root_element()),
        Some(2),
        "a resize re-wraps"
    );
}

/// A focusable button activates from the keyboard: Tab moves focus onto it, then
/// Space — and Enter — fire the same `on_click` a pointer click would, so
/// keyboard and mouse meet at one callback (the focus layer + opt-in keyboard
/// activation).
#[test]
fn a_focused_button_activates_on_space_and_enter() {
    let font = Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");

    struct Counter {
        count: i32,
    }
    impl Widget for Counter {
        type View = Button<Counter>;
        fn view(&self) -> Self::View {
            button("inc", |c: &mut Counter| c.count += 1)
        }
    }

    let mut host = Host::new(Counter { count: 0 }, &font, AVAIL);
    let space = || Input {
        keys: presses(&[KeyCode::Space]),
        ..Default::default()
    };

    // Unfocused: Space does nothing — activation requires focus.
    host.frame(&font, AVAIL, &space());
    assert_eq!(host.widget().count, 0, "unfocused: Space does not activate");

    // Tab moves focus onto the sole button, then Space activates it (the very
    // callback a pointer click routes to).
    host.frame(
        &font,
        AVAIL,
        &Input {
            keys: presses(&[KeyCode::Tab]),
            ..Default::default()
        },
    );
    host.frame(&font, AVAIL, &space());
    assert_eq!(host.widget().count, 1, "Space activates the focused button");

    // Enter activates it too.
    host.frame(
        &font,
        AVAIL,
        &Input {
            keys: presses(&[KeyCode::Enter]),
            ..Default::default()
        },
    );
    assert_eq!(host.widget().count, 2, "Enter activates the focused button");
}

/// A column whose only sized box is a `sized(Vec2::new(0.0, h), spacer())` fixed-gap spacer.
struct SpacerGapWindow;
impl Widget for SpacerGapWindow {
    type View = Column<(
        Label,
        crate::reactive::PreferredSized<crate::reactive::Spacer>,
    )>;
    fn view(&self) -> Self::View {
        column((
            label("hi", Color::WHITE),
            crate::reactive::sized(Vec2::new(0.0, 14.0), spacer()),
        ))
    }
}

#[test]
fn fixed_gap_spacer_does_not_collapse_window_size() {
    // Regression: a `sized(Vec2::new(0.0, h), spacer())` fixed-gap spacer used to report a window
    // initial-size hint of (0, h), which collapsed the whole window to ~0 width (plus padding). A
    // zero (flexible) dimension means "no preference on that axis", so it must not drive the window
    // size — the column then has no sized box and falls back to the default initial size.
    assert_eq!(
        crate::Shell::reactive(SpacerGapWindow).initial_size(),
        Vec2::new(1280.0, 720.0)
    );
}
