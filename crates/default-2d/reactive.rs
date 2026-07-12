//! Reactive-view + retained-element core: a static-generic view layer (the Xilem
//! shape) over a durable `Box<dyn Element>` tree. An app drives it through
//! [`Shell::reactive`](crate::shell::Shell::reactive).
//!
//! Decisions:
//! - [`Widget::view`] rebuilds from `&self`, so output reflects the *final* state
//!   — draw-order staleness is unrepresentable.
//! - [`View`] is statically typed and monomorphized ([`rebuild`](View::rebuild)
//!   diffs the same concrete type); children compose via [`ViewSequence`] (tuples)
//!   or a `Vec` of [`AnyView`] (dynamic lists).
//! - The retained tree lays out, paints to a [`default_draw::DrawList`], and
//!   hit-tests; pointer events bubble, semantic [`Event`]s and keyboard route to a
//!   callback by id-path.
//! - Three-entity model: [`LayoutView`] places named panels per a [`Layout`];
//!   [`Memoize`] gates a subtree on its input; callbacks are boxed `Fn`s (capture).
//!
//! The standard styled widgets live in the `default-components` crate; this core
//! ships only the neutral primitives ([`Label`], [`Column`], [`Background`],
//! [`Clickable`], [`Canvas`], [`LayoutView`], [`Adapt`], [`Memoize`], …).

use std::{any::Any, collections::HashMap, rc::Rc, time::Duration};

use default_draw::{Alloc, Color, DrawList, Rect, Vec2};
use default_host::{
    Clipboard, CursorIcon, FileDialog, FileDialogOptions, FileDialogRequest, Input, KeyCode,
    Keymap, Keys, Phase, Scope, WindowAction,
};

use crate::{
    layout::{Axis, Layout, Splitter},
    text::{Font, FontId},
};

// The standard components (the default design system) live in their own crate
// `default-components`, built on this neutral core (the event layers + the `tokens`
// below). The core no longer references them — an app composes the core with
// `default-components`, or with its own design system.

/// A no-op clipboard for the headless [`Host::frame`] test entry (the real
/// `Shell::reactive` path threads the platform clipboard through
/// [`Host::frame_clipboard`]). Copy/cut/paste are inert; everything else edits.
#[cfg(test)]
struct NoClipboard;

#[cfg(test)]
impl Clipboard for NoClipboard {
    fn set(&mut self, _item: default_host::ClipboardItem) {}
}

/// The design tokens (colours + spacing) the core primitives (`column`'s gap, the
/// focus ring) and the standard `components` both read — one replaceable set,
/// the hook a theme later fills. See [`tokens`].
pub mod tokens;
use tokens::*;

/// A value-widget's callback: runs with `&mut State` and the event's payload (a
/// slider's new value, a field's new text, a picked index). Boxed so it may
/// capture — the constructors take `impl Fn(..)` and box it.
pub type Callback<State, Arg> = Box<dyn Fn(&mut State, Arg) + 'static>;
/// A no-argument callback into the app state — a widget action (e.g. a submit).
pub type Action<State> = Box<dyn Fn(&mut State) + 'static>;

/// A [`Canvas`]'s paint closure: draws into the list within its window-space
/// region. Re-read each frame (swapped in on rebuild), so it tracks state.
type PaintFn = Rc<dyn Fn(&mut DrawList, Rect, &Font)>;
/// The pointer handler of a [`canvas_input`]: forwards a raw pointer (e.g. to a 3D
/// scene), returning [`Handled`] to stop or pass propagation.
type PointerFn = Rc<dyn Fn(&PointerInput, &mut EventCx) -> Handled>;

/// Stable identity of an element across rebuilds — allocated once at [`View::build`]
/// and threaded through for event routing (the id-path) and hit-testing.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct Id(u64);

/// Build-time context threaded through [`View::build`]: hands out the fresh
/// [`Id`]s that give each element its stable identity across rebuilds.
pub struct Cx {
    next_id: u64,
}

impl Cx {
    fn new() -> Self {
        Self { next_id: 0 }
    }

    pub fn alloc_id(&mut self) -> Id {
        let id = Id(self.next_id);
        self.next_id += 1;
        id
    }
}

/// A semantic event routed to a view's callback by id-path. A `Click` comes from
/// the host's hit-test; `Changed` is *emitted by an element* during pointer
/// handling (a slider drag) and carries its new value — the element owns the
/// geometry, so it computes the value and the view just stores it.
#[derive(Clone)]
pub enum Event {
    Click,
    /// A value-bearing element (a slider) reports its new value.
    Changed(f32),
    /// A text field reports its new text after applying this frame's edits.
    Edited(String),
    /// A drop-down reports the option index just picked.
    Picked(usize),
    /// A pointer press on an interactive paint surface: the position in canvas-local
    /// coordinates (relative to the canvas origin) and the canvas size, so the
    /// handler can map the press onto adaptively-sized content. See [`canvas_press`].
    Pressed(Vec2, Vec2),
}

/// Collected during the element tree's pointer handling: the semantic events an
/// element emitted (each with the id-path built as the recursion unwinds), plus
/// whether a leaf requested pointer capture. The host routes each event to its
/// view callback, then records the capture path so a drag survives the pointer
/// leaving the widget.
pub struct EventCx {
    events: Vec<(Vec<Id>, Event)>,
    capture: bool,
    /// Set by a focusable leaf pressed this frame (a text field) — the host
    /// takes keyboard focus to it. A press that sets none blurs.
    focus_request: Option<Id>,
    /// Set by the focused element to drop keyboard focus this frame without a
    /// click or Escape — e.g. a field that blurs on Enter (committing an inline
    /// edit). The host clears `focus` after the keyboard pass.
    blur_request: bool,
    /// Set by a non-focusable element pressed this frame that wants the current
    /// keyboard focus kept (a completion menu / toolbar clicked without stealing
    /// focus from the active field). Without it, a press that requests no focus
    /// blurs.
    retain_focus: bool,
    /// The cursor an element under the pointer requests (a splitter's resize
    /// arrow); `None` leaves the default. The host reports it to the backend.
    cursor: Option<CursorIcon>,
    /// Set during the focus pass by the focused *caret-bearing* element (a text
    /// field) — what drives the caret blink. A focused element with no caret (an
    /// open drop-down) leaves it `false`, so the host skips the blink wakeups.
    pub caret_focus: bool,
    /// A mask parallel to the frame's keys, sized before the focus pass: the
    /// focused element marks the strokes it acted on (a field's editing keys),
    /// so the keymap dispatched afterwards sees only the leftovers — the
    /// "swallow or pass on" discipline shared with the keymap's own consumption.
    consumed: Vec<bool>,
    /// The active scope under the pointer, recorded by the innermost
    /// [`LayoutElement`] during the pointer pass — the keymap's scope context
    /// (scoped keys act on the region the cursor is over). `None` when the
    /// pointer is over no panel (or the tree has none).
    scope: Option<Scope>,
    /// Set by a focused **modal** element during the keyboard pass (an open
    /// drop-down): it owns the keyboard this frame, so the routing stack's keymap
    /// and Tab levels are shadowed — the top of the keyboard routing stack.
    key_capture: bool,
    /// This frame's delta time in seconds — set by the shell so a focused element can run a
    /// per-frame animation (the caret blink advances its phase off this).
    pub dt: f32,
    /// A focused element's timed-redraw request (the caret blink's next edge); the shell folds it
    /// into this frame's `redraw_after` so the loop wakes to flip the caret.
    redraw_after: Option<Duration>,
}

impl EventCx {
    fn new() -> Self {
        Self {
            events: Vec::new(),
            capture: false,
            focus_request: None,
            blur_request: false,
            retain_focus: false,
            cursor: None,
            caret_focus: false,
            consumed: Vec::new(),
            scope: None,
            key_capture: false,
            dt: 0.0,
            redraw_after: None,
        }
    }

    /// Requests a redraw in at most `after` (the soonest request wins) — a focused element's
    /// animation tick, e.g. the caret blink scheduling its next flip.
    pub fn request_redraw_after(&mut self, after: Duration) {
        self.redraw_after = Some(self.redraw_after.map_or(after, |d| d.min(after)));
    }

    /// Marks stroke `index` consumed (in bounds only) — a focused element
    /// reporting it acted on that key, so the keymap skips it.
    pub fn mark_consumed(&mut self, index: usize) {
        if let Some(slot) = self.consumed.get_mut(index) {
            *slot = true;
        }
    }

    /// A focusable leaf (a text field) asks for keyboard focus (pressed).
    pub fn request_focus(&mut self, id: Id) {
        self.focus_request = Some(id);
    }

    /// The focused element asks to drop focus this frame (a field blurring on
    /// Enter to commit an inline edit) — the host clears `focus` after the pass.
    pub fn request_blur(&mut self) {
        self.blur_request = true;
    }

    /// A non-focusable element pressed this frame asks the host to keep the
    /// current keyboard focus rather than blur — a completion menu or toolbar the
    /// user can click without the active text field losing focus.
    pub fn retain_focus(&mut self) {
        self.retain_focus = true;
    }

    /// An element under the pointer requests `cursor` (a splitter's resize arrow).
    pub fn set_cursor(&mut self, cursor: CursorIcon) {
        self.cursor = Some(cursor);
    }

    /// A leaf emits a semantic event with an (initially empty) path; ancestors
    /// prepend their ids as the pointer recursion unwinds.
    pub fn emit(&mut self, event: Event) {
        self.events.push((Vec::new(), event));
    }

    /// A leaf asks to capture the pointer (a drag that should outlive leaving
    /// its bounds).
    pub fn request_capture(&mut self) {
        self.capture = true;
    }

    /// A focused **modal** element (an open drop-down) claims the keyboard this
    /// frame: the routing stack's keymap and Tab levels are shadowed, so even a
    /// Ctrl/Alt shortcut does not fire while it is open. The top of the keyboard
    /// routing stack; the focused element still receives the keys.
    pub fn capture_keys(&mut self) {
        self.key_capture = true;
    }

    /// Appends `id` to every event path recorded since `start` (accumulating
    /// paths bottom-up, to be reversed before routing).
    fn prepend(&mut self, start: usize, id: Id) {
        for (path, _) in &mut self.events[start..] {
            path.push(id);
        }
    }
}

/// The shift state of an *unconsumed* Tab key press this frame, if any — Tab
/// steps the keyboard focus ring (Shift+Tab backwards). Reads the logical key
/// first, so it is layout-aware; skips a Tab the keymap already claimed (a user
/// binding on Tab outranks the built-in traversal).
fn tab_press(keys: &Keys, consumed: &[bool]) -> Option<bool> {
    keys.events().iter().enumerate().find_map(|(index, event)| {
        (event.phase == Phase::Down
            && event.logical.unwrap_or(event.code) == KeyCode::Tab
            && !consumed.get(index).copied().unwrap_or(false))
        .then(|| keys.shift())
    })
}

/// Whether Escape was pressed this frame and the focused element left it unconsumed
/// — so it should blur. A text input with extra cursors consumes Escape to clear
/// them first (a second press, with none left, falls through to blur).
fn escape_press(keys: &Keys, consumed: &[bool]) -> bool {
    keys.events().iter().enumerate().any(|(i, event)| {
        event.phase == Phase::Down
            && event.logical.unwrap_or(event.code) == KeyCode::Escape
            && !consumed[i]
    })
}

/// One frame's pointer state as the retained tree consumes it, in window-space
/// (each element subtracts its own origin). Decoupled from the windowing
/// `default_host::Input` so the reactive core stands alone — the `Host` frame maps one
/// onto the other. Drives layout *chrome* (splitter drags) and widget drags (a
/// slider); a click routes through [`Event`]/the id-path.
#[derive(Clone, Copy, Default)]
pub struct PointerInput {
    /// Pointer position in window-space logical pixels.
    pub pos: Vec2,
    /// Whether the left button is held this frame (may have pressed earlier).
    pub left_down: bool,
    /// Whether the left button was *pressed* this frame (the click edge).
    pub pressed: bool,
    /// This frame's scroll-wheel delta in logical pixels (positive-up, the UI
    /// convention — see [`Input`]); a scroll container under the pointer
    /// consumes it. Zero when the wheel did not move.
    pub wheel: Vec2,
    /// Keyboard modifiers held this frame, for modified clicks (Alt-click adds a
    /// text cursor; Ctrl/Shift-click are available to other widgets).
    pub alt: bool,
    pub ctrl: bool,
    pub shift: bool,
}

/// Whether an element **consumed** a pointer event (stopping propagation) or
/// **ignored** it (letting it continue) — the stop/pass contract (DOM
/// `stopPropagation` / Qt accept-ignore). A consumed press is *engaged*, shielded
/// from falling through to a click. Keyboard routing uses [`EventCx`]'s per-stroke
/// `consumed` mask instead (see [`Element::on_key`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Handled {
    Consumed,
    Ignored,
}

impl Handled {
    /// Whether the event was consumed (its propagation stops here).
    pub fn is_consumed(self) -> bool {
        matches!(self, Handled::Consumed)
    }
}

// ---------------------------------------------------------------------------
// Retained element tree (dynamic — `Box<dyn Element>` children, like Masonry).
// ---------------------------------------------------------------------------

/// Intrinsic window-sizing an element bubbles up to the shell at build: the grid
/// [`Layout`] it (or a nested element) defines, plus the `initial`/`min` window
/// sizes derived from content. Returned by [`Element::window_hints`] in one pass,
/// so the shell never walks the element tree more than once for these.
#[derive(Default)]
pub struct WindowHints {
    pub layout: Option<Layout>,
    pub initial: Option<Vec2>,
    pub min: Option<Vec2>,
    pub preserve_min: bool,
}

/// A retained element node: the durable tree a [`View`] reconciles into. It lays
/// out, paints, and is hit-tested. `'static` so it can be stored across frames
/// and recovered by concrete type ([`as_any_mut`](Element::as_any_mut)) when its
/// view rebuilds it.
pub trait Element: 'static {
    #[cfg(test)]
    fn inner_element(&self) -> Option<&dyn Element> {
        None
    }
    fn id(&self) -> Id;
    /// The size from the last [`layout`](Element::layout).
    fn size(&self) -> Vec2;
    /// Whether this element is *flexible* on its parent stack's main axis — a
    /// [`spacer`] that grows to absorb leftover row/column space. Fixed by default;
    /// a [`row`]/[`column`](fn@column) splits the leftover among its flex children.
    fn flex(&self) -> bool {
        false
    }
    /// Computes and stores this element's size within `available` (the max box
    /// the parent imposes: a grid cell, the window, a column's width budget).
    fn layout(&mut self, font: &Font, available: Vec2) -> Vec2;
    /// Positions this element (and its children) with top-left at `origin`.
    fn place(&mut self, origin: Vec2);
    fn paint(&self, font: &Font, list: &mut DrawList);
    /// Hit-tests `point`; on a hit, prepends the id-path of the hit interactive
    /// element (from this node's children down) into `path`. Returns whether hit.
    fn hit(&self, point: Vec2, path: &mut Vec<Id>) -> bool;
    /// A raw pointer frame ([`PointerInput`]). Drives splitter chrome and widget
    /// drags, and routes down to the child under it, emitting value events into
    /// `cx` (paths built as the recursion unwinds) and possibly requesting
    /// capture/focus. Returns [`Handled::Consumed`] when *engaged* (chrome or a
    /// drag), shielding a click. Leaves ignore it.
    fn on_pointer(&mut self, _input: &PointerInput, _cx: &mut EventCx) -> Handled {
        Handled::Ignored
    }

    /// Clears any hover-derived state in this subtree. The root calls it once each
    /// frame *before* the [`on_pointer`](Element::on_pointer) pass, which re-sets
    /// hover on the single element actually under the pointer — so an element the
    /// cursor has left (and which therefore gets no `on_pointer`) does not keep a
    /// stale highlight. Containers forward to their children; a hover-tracking leaf
    /// resets its flag. Default: nothing to clear.
    fn clear_hover(&mut self) {}

    /// Advances any time-based animation in this subtree by `dt` seconds (this frame's
    /// delta). The shell runs this pass once per rendered frame, *whoever* has focus — so an
    /// unfocused element (a smooth-scroll viewport easing after the wheel released) animates
    /// too, unlike the focus-only [`on_key`](Element::on_key) path. An element that is still
    /// animating re-arms the next frame with [`EventCx::request_redraw_after`]; once nothing
    /// re-arms, the loop idles — no continuous repaint. Containers forward to their children.
    /// Default: nothing animates.
    fn animate(&mut self, _dt: f32, _cx: &mut EventCx) {}

    /// This frame's keyboard, routed to the focused element: the focused one
    /// applies the keys (using `clipboard` for copy/cut/paste) and marks consumed
    /// strokes in `cx`. Returns whether `focus` lies in this subtree (a container
    /// prepends its child's id to the emitted edits). Leaves have no keyboard
    /// behavior.
    fn on_key(
        &mut self,
        _focus: Option<Id>,
        _keys: &Keys,
        _typed: &str,
        _clipboard: &mut dyn Clipboard,
        _cx: &mut EventCx,
    ) -> bool {
        false
    }
    /// Whether this element takes keyboard focus (a text field) — used to set the
    /// caret on a click and to build the Tab ring. Default: not focusable.
    fn accepts_focus(&self) -> bool {
        false
    }
    /// Appends this subtree's focusable ids in tree order — the Tab ring.
    /// Default: a focusable leaf contributes itself.
    fn collect_focusables(&self, out: &mut Vec<Id>) {
        if self.accepts_focus() {
            out.push(self.id());
        }
    }
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;
    /// Intrinsic window-sizing this element contributes to its window — the grid
    /// layout it (or a nested element) defines, plus initial/min size hints from
    /// content. The shell reads it once at build (see [`WindowHints`]). Default:
    /// nothing.
    fn window_hints(&self) -> WindowHints {
        WindowHints::default()
    }
    /// Returns the active caret rectangle local to the element, if any.
    fn caret_rect(&self) -> Option<Rect> {
        None
    }
}

pub struct LabelElement {
    id: Id,
    text: String,
    color: Color,
    face: FontId,
    origin: Vec2,
    size: Vec2,
}

// The `Element::as_any`/`as_any_mut` pair — identical in every element (each must
// return its own concrete `self` so a container can recover the type by `downcast`
// on rebuild, see `element_mut`). Factored here so the impls don't repeat it.
macro_rules! element_as_any {
    () => {
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn as_any_mut(&mut self) -> &mut dyn Any {
            self
        }
    };
}

impl Element for LabelElement {
    fn id(&self) -> Id {
        self.id
    }
    fn size(&self) -> Vec2 {
        self.size
    }
    fn layout(&mut self, font: &Font, _available: Vec2) -> Vec2 {
        self.size = Vec2::new(
            font.measure_face(self.face, &self.text),
            font.line_height_face(self.face),
        );
        self.size
    }
    fn place(&mut self, origin: Vec2) {
        self.origin = origin;
    }
    fn paint(&self, font: &Font, list: &mut DrawList) {
        font.draw_text_face(
            list,
            self.face,
            &self.text,
            self.origin.x,
            self.origin.y + font.ascent_face(self.face),
            self.color,
        );
    }
    fn hit(&self, _point: Vec2, _path: &mut Vec<Id>) -> bool {
        false
    }
    element_as_any!();
}

/// The keyboard half of a click — the **focus layer**'s activation: while `id`
/// holds focus, Space or Enter emits a synthetic [`Event::Click`] (consuming the
/// stroke), so a focusable widget activates from the keyboard through the same
/// callback a pointer click routes to. Returns whether `id` is focused (the
/// focus-in-subtree, also used to paint the focus ring). Opt-in: only elements
/// reporting [`accepts_focus`](Element::accepts_focus) and calling this activate.
pub fn activate_on_key(id: Id, focus: Option<Id>, keys: &Keys, cx: &mut EventCx) -> bool {
    let focused = Some(id) == focus;
    if focused {
        for (index, event) in keys.events().iter().enumerate() {
            if event.phase == Phase::Down
                && matches!(
                    event.logical.unwrap_or(event.code),
                    KeyCode::Space | KeyCode::Enter
                )
            {
                cx.emit(Event::Click);
                cx.mark_consumed(index);
            }
        }
    }
    focused
}

/// Paints a [`FOCUS_RING`]-wide border just inside `[origin, origin+size]` — four
/// thin quads drawn *over* the element's content, so the cue shows regardless of
/// the element's fill. Paint-only; it does not affect layout/size.
pub fn paint_focus_ring(list: &mut DrawList, origin: Vec2, size: Vec2) {
    let w = FOCUS_RING;
    list.quad(Rect::new(origin.x, origin.y, size.x, w), FOCUS_RING_COLOR);
    list.quad(
        Rect::new(origin.x, origin.y + size.y - w, size.x, w),
        FOCUS_RING_COLOR,
    );
    list.quad(Rect::new(origin.x, origin.y, w, size.y), FOCUS_RING_COLOR);
    list.quad(
        Rect::new(origin.x + size.x - w, origin.y, w, size.y),
        FOCUS_RING_COLOR,
    );
}

pub struct ColumnElement {
    id: Id,
    children: Vec<Box<dyn Element>>,
    /// The child id holding the pointer capture (a drag in progress), if any —
    /// routing locks to it while the button is held, so a slider drag survives
    /// the pointer leaving its row. Cleared on release.
    captured_child: Option<Id>,
    origin: Vec2,
    size: Vec2,
    /// Stack along x (a row) rather than y (a column) — see [`row`]/[`column`](fn@column).
    horizontal: bool,
    /// Centre children on the cross axis instead of start-aligning them — opt-in via
    /// [`Column::center`]. (Default start-align keeps stacked columns from shifting
    /// when a sibling's size changes.)
    center_cross: bool,
    /// Space inserted between successive children (default [`GAP`]; overridable per
    /// instance via [`Column::gap`]).
    gap: f32,
}

impl Element for ColumnElement {
    fn id(&self) -> Id {
        self.id
    }
    fn size(&self) -> Vec2 {
        self.size
    }
    fn layout(&mut self, font: &Font, available: Vec2) -> Vec2 {
        // Pass 1: size the fixed (non-flex) children, summing their extent along the
        // stacking axis (`main`, plus a gap per slot) and the max across it (`cross`).
        // Flex children ([`spacer`]) are sized in pass 2 from the leftover.
        let mut fixed_main = 0.0_f32;
        let mut cross = 0.0_f32;
        let mut flex_count = 0u32;
        for (index, child) in self.children.iter_mut().enumerate() {
            if index > 0 {
                fixed_main += self.gap;
            }
            if child.flex() {
                flex_count += 1;
                continue;
            }
            let child_size = child.layout(font, available);
            let (m, c) = if self.horizontal {
                (child_size.x, child_size.y)
            } else {
                (child_size.y, child_size.x)
            };
            cross = cross.max(c);
            fixed_main += m;
        }
        // Pass 2: split the leftover main extent equally among the flex children.
        let main_avail = if self.horizontal {
            available.x
        } else {
            available.y
        };
        let leftover = (main_avail - fixed_main).max(0.0);
        if flex_count > 0 {
            let each = leftover / flex_count as f32;
            let give = if self.horizontal {
                Vec2::new(each, cross)
            } else {
                Vec2::new(cross, each)
            };
            for child in self.children.iter_mut().filter(|c| c.flex()) {
                child.layout(font, give);
            }
        }
        // With flex children present the stack fills the available main extent.
        let main = if flex_count > 0 {
            fixed_main + leftover
        } else {
            fixed_main
        };
        self.size = if self.horizontal {
            Vec2::new(main, cross)
        } else {
            Vec2::new(cross, main)
        };
        self.size
    }
    fn place(&mut self, origin: Vec2) {
        self.origin = origin;
        let mut pos = if self.horizontal { origin.x } else { origin.y };
        for child in self.children.iter_mut() {
            let s = child.size();
            // Optionally centre on the cross axis (a short checkbox beside a taller
            // button); otherwise start-align.
            let cross_off = if self.center_cross {
                let (full, child_cross) = if self.horizontal {
                    (self.size.y, s.y)
                } else {
                    (self.size.x, s.x)
                };
                (full - child_cross) / 2.0
            } else {
                0.0
            };
            let at = if self.horizontal {
                Vec2::new(pos, origin.y + cross_off)
            } else {
                Vec2::new(origin.x + cross_off, pos)
            };
            child.place(at);
            pos += (if self.horizontal { s.x } else { s.y }) + self.gap;
        }
    }
    fn paint(&self, font: &Font, list: &mut DrawList) {
        let clip = list.clip();
        let mut pos = if self.horizontal {
            self.origin.x
        } else {
            self.origin.y
        };
        for child in &self.children {
            let child_size = child.size();
            let cross_off = if self.center_cross {
                let (full, child_cross) = if self.horizontal {
                    (self.size.y, child_size.y)
                } else {
                    (self.size.x, child_size.x)
                };
                (full - child_cross) / 2.0
            } else {
                0.0
            };
            let child_rect = if self.horizontal {
                Rect::new(pos, self.origin.y + cross_off, child_size.x, child_size.y)
            } else {
                Rect::new(self.origin.x + cross_off, pos, child_size.x, child_size.y)
            };
            let intersect = clip.intersect(&child_rect);
            if intersect.size.x > 0.0 && intersect.size.y > 0.0 {
                child.paint(font, list);
            }
            pos += (if self.horizontal {
                child_size.x
            } else {
                child_size.y
            }) + self.gap;
        }
    }
    fn hit(&self, point: Vec2, path: &mut Vec<Id>) -> bool {
        // Last-placed child wins; push the hit child's id to accumulate path
        // bottom-up.
        for child in self.children.iter().rev() {
            if child.hit(point, path) {
                path.push(child.id());
                return true;
            }
        }
        false
    }
    fn on_pointer(&mut self, input: &PointerInput, cx: &mut EventCx) -> Handled {
        if !input.left_down {
            self.captured_child = None;
        }
        // Route to the captured child (locked mid-drag), else the child
        // whose stacked row holds the pointer — so a slider keeps the
        // drag when the pointer leaves its row.
        let index = match self.captured_child {
            Some(id) => self.children.iter().position(|child| child.id() == id),
            None => {
                let mut pos = if self.horizontal {
                    self.origin.x
                } else {
                    self.origin.y
                };
                let mut found = None;
                for (index, child) in self.children.iter().enumerate() {
                    let size = child.size();
                    let (extent, coord) = if self.horizontal {
                        (size.x, input.pos.x)
                    } else {
                        (size.y, input.pos.y)
                    };
                    if coord >= pos && coord < pos + extent {
                        found = Some(index);
                        break;
                    }
                    pos += extent + self.gap;
                }
                found
            }
        };
        let Some(index) = index else {
            return Handled::Ignored;
        };
        let child_id = self.children[index].id();
        let start = cx.events.len();
        let engaged = self.children[index].on_pointer(input, cx);
        cx.prepend(start, child_id);
        // A leaf below us asked to capture → lock routing to that child.
        if cx.capture && self.captured_child.is_none() {
            self.captured_child = Some(child_id);
        }
        engaged
    }
    fn clear_hover(&mut self) {
        for child in &mut self.children {
            child.clear_hover();
        }
    }
    fn animate(&mut self, dt: f32, cx: &mut EventCx) {
        for child in &mut self.children {
            child.animate(dt, cx);
        }
    }
    fn on_key(
        &mut self,
        focus: Option<Id>,
        keys: &Keys,
        typed: &str,
        clipboard: &mut dyn Clipboard,
        cx: &mut EventCx,
    ) -> bool {
        let mut found = false;
        for child in &mut self.children {
            let start = cx.events.len();
            if child.on_key(focus, keys, typed, clipboard, cx) {
                cx.prepend(start, child.id());
                found = true;
            }
        }
        found
    }
    fn collect_focusables(&self, out: &mut Vec<Id>) {
        for child in &self.children {
            child.collect_focusables(out);
        }
    }
    element_as_any!();
    fn window_hints(&self) -> WindowHints {
        // One pass: each child's hints, then stack the initial and min sizes.
        let hints: Vec<WindowHints> = self.children.iter().map(|c| c.window_hints()).collect();
        let preserve_min = hints.iter().any(|h| h.preserve_min);
        WindowHints {
            layout: None,
            initial: stack_window_size(hints.iter().filter_map(|h| h.initial), self.gap),
            min: stack_window_size(hints.iter().filter_map(|h| h.min), self.gap),
            preserve_min,
        }
    }
}

/// A vertical stack's window-size hint over its children's constraining `sizes`:
/// width = the widest, height = their sum plus the inter-child [`GAP`]s. `None`
/// when no child constrains the window. Shared by `ColumnElement`'s initial/min.
fn stack_window_size(sizes: impl Iterator<Item = Vec2>, gap: f32) -> Option<Vec2> {
    let mut width = 0.0_f32;
    let mut height = 0.0_f32;
    let mut count = 0usize;
    for size in sizes {
        width = width.max(size.x);
        height += size.y;
        count += 1;
    }
    (count > 0).then(|| Vec2::new(width, height + (count - 1) as f32 * gap))
}

// ---------------------------------------------------------------------------
// Static view layer.
// ---------------------------------------------------------------------------

/// A declarative description of part of the UI, produced fresh each cycle from
/// `&State`. Statically typed: the associated [`Element`](View::Element) and
/// [`ViewState`](View::ViewState) are concrete, and [`rebuild`](View::rebuild)
/// diffs against the *same* concrete `prev` view — monomorphized, no boxing.
/// `State` is the widget the callbacks act on.
pub trait View<State>: 'static {
    type Element: Element;
    /// Per-view state retained across rebuilds (child ids/states). Not app state.
    type ViewState;

    fn build(&self, cx: &mut Cx) -> (Id, Self::ViewState, Self::Element);

    /// Updates `element` in place to match `self`, diffing against `prev` (the
    /// previous view of this exact type). `id`/`view_state` are this view's
    /// retained identity and state.
    fn rebuild(
        &self,
        cx: &mut Cx,
        prev: &Self,
        id: &mut Id,
        view_state: &mut Self::ViewState,
        element: &mut Self::Element,
    );

    /// Routes an event to a callback. `id_path` is the remaining path *below*
    /// this view (empty means this view is the target).
    fn message(
        &self,
        id_path: &[Id],
        view_state: &mut Self::ViewState,
        event: Event,
        app: &mut State,
    );
}

/// A heterogeneous, statically-typed sequence of child views (a tuple). Builds
/// into the parent element's `Box<dyn Element>` child vec, rebuilds each child
/// in place (recovering its concrete element by downcast), and routes events to
/// the child the id-path selects.
pub trait ViewSequence<State>: 'static {
    type ViewState;

    fn build(&self, cx: &mut Cx) -> (Self::ViewState, Vec<Box<dyn Element>>);

    fn rebuild(
        &self,
        cx: &mut Cx,
        prev: &Self,
        view_state: &mut Self::ViewState,
        elements: &mut Vec<Box<dyn Element>>,
    );

    fn message(
        &self,
        id_path: &[Id],
        view_state: &mut Self::ViewState,
        event: Event,
        app: &mut State,
    );
}

/// A line of text.
pub struct Label {
    text: String,
    color: Color,
    face: FontId,
}

impl Label {
    /// Overrides the font face (default: [`FontId::DEFAULT`]).
    pub fn face(mut self, face: FontId) -> Self {
        self.face = face;
        self
    }
}

impl<State> View<State> for Label {
    type Element = LabelElement;
    type ViewState = ();

    fn build(&self, cx: &mut Cx) -> (Id, Self::ViewState, Self::Element) {
        let id = cx.alloc_id();
        (
            id,
            (),
            LabelElement {
                id,
                text: self.text.clone(),
                color: self.color,
                face: self.face,
                origin: Vec2::ZERO,
                size: Vec2::ZERO,
            },
        )
    }

    fn rebuild(
        &self,
        _cx: &mut Cx,
        prev: &Self,
        _id: &mut Id,
        _view_state: &mut Self::ViewState,
        element: &mut Self::Element,
    ) {
        if self.text != prev.text {
            element.text = self.text.clone();
        }
        if self.color != prev.color {
            element.color = self.color;
        }
        if self.face != prev.face {
            element.face = self.face;
        }
    }

    fn message(
        &self,
        _id_path: &[Id],
        _view_state: &mut Self::ViewState,
        _event: Event,
        _app: &mut State,
    ) {
        // Labels are inert.
    }
}

/// A stack of children (a static tuple via [`ViewSequence`]) — vertical
/// ([`column`](fn@column)) or horizontal ([`row`]).
pub struct Column<Seq> {
    children: Seq,
    /// Stack along x (a row) rather than y (a column).
    horizontal: bool,
    /// Centre children on the cross axis — see [`Column::center`].
    center_cross: bool,
    /// Space between successive children (default: the token [`GAP`]).
    gap: f32,
}

impl<Seq> Column<Seq> {
    /// Centres the children on the cross axis: in a [`row`] they line up vertically
    /// (a short checkbox beside a taller button), in a [`column`](fn@column) they
    /// centre horizontally. The default start-aligns.
    pub fn center(mut self) -> Self {
        self.center_cross = true;
        self
    }

    /// Overrides the space between children (default: [`GAP`]) — e.g. `0` for a
    /// flush stack, or a roomier gap for a toolbar.
    pub fn gap(mut self, gap: f32) -> Self {
        self.gap = gap.max(0.0);
        self
    }
}

impl<State, Seq: ViewSequence<State>> View<State> for Column<Seq> {
    type Element = ColumnElement;
    type ViewState = Seq::ViewState;

    fn build(&self, cx: &mut Cx) -> (Id, Self::ViewState, Self::Element) {
        let id = cx.alloc_id();
        let (view_state, children) = self.children.build(cx);
        (
            id,
            view_state,
            ColumnElement {
                id,
                children,
                captured_child: None,
                origin: Vec2::ZERO,
                size: Vec2::ZERO,
                horizontal: self.horizontal,
                center_cross: self.center_cross,
                gap: self.gap,
            },
        )
    }

    fn rebuild(
        &self,
        cx: &mut Cx,
        prev: &Self,
        _id: &mut Id,
        view_state: &mut Self::ViewState,
        element: &mut Self::Element,
    ) {
        element.horizontal = self.horizontal;
        element.center_cross = self.center_cross;
        element.gap = self.gap;
        self.children
            .rebuild(cx, &prev.children, view_state, &mut element.children);
    }

    fn message(
        &self,
        id_path: &[Id],
        view_state: &mut Self::ViewState,
        event: Event,
        app: &mut State,
    ) {
        // The column's own id was consumed by its parent; pass the remaining
        // path straight to the children sequence.
        self.children.message(id_path, view_state, event, app);
    }
}

/// Generates [`ViewSequence`] for a tuple of views of one arity. Each child
/// keeps a `(Id, ViewState)` pair: `build` pushes its element into the parent's
/// `Box<dyn Element>` vec, `rebuild` recovers each element by downcast and diffs
/// it in place, and `message` routes by matching the id-path head against the
/// stored child ids. Invoked once per arity below — the static-encoding cost of
/// heterogeneous children.
macro_rules! impl_view_sequence_tuple {
    ($( $view:ident : $index:tt ),+ $(,)?) => {
        impl<State, $($view: View<State>),+> ViewSequence<State> for ($($view,)+) {
            type ViewState = ( $( (Id, $view::ViewState), )+ );

            fn build(&self, cx: &mut Cx) -> (Self::ViewState, Vec<Box<dyn Element>>) {
                let mut elements: Vec<Box<dyn Element>> = Vec::new();
                let view_state = ( $( {
                    let (id, child_state, element) = self.$index.build(cx);
                    elements.push(Box::new(element));
                    (id, child_state)
                }, )+ );
                (view_state, elements)
            }

            fn rebuild(
                &self,
                cx: &mut Cx,
                prev: &Self,
                view_state: &mut Self::ViewState,
                elements: &mut Vec<Box<dyn Element>>,
            ) {
                $({
                    let (id, child_state) = &mut view_state.$index;
                    let element = element_mut::<$view::Element>(&mut elements[$index]);
                    self.$index.rebuild(cx, &prev.$index, id, child_state, element);
                })+
            }

            fn message(
                &self,
                id_path: &[Id],
                view_state: &mut Self::ViewState,
                event: Event,
                app: &mut State,
            ) {
                let Some((first, rest)) = id_path.split_first() else {
                    return;
                };
                $(
                    if *first == view_state.$index.0 {
                        self.$index.message(rest, &mut view_state.$index.1, event, app);
                        return;
                    }
                )+
            }
        }
    };
}

impl_view_sequence_tuple!(V0: 0);
impl_view_sequence_tuple!(V0: 0, V1: 1);
impl_view_sequence_tuple!(V0: 0, V1: 1, V2: 2);
impl_view_sequence_tuple!(V0: 0, V1: 1, V2: 2, V3: 3);
impl_view_sequence_tuple!(V0: 0, V1: 1, V2: 2, V3: 3, V4: 4);
impl_view_sequence_tuple!(V0: 0, V1: 1, V2: 2, V3: 3, V4: 4, V5: 5);
impl_view_sequence_tuple!(V0: 0, V1: 1, V2: 2, V3: 3, V4: 4, V5: 5, V6: 6);
impl_view_sequence_tuple!(V0: 0, V1: 1, V2: 2, V3: 3, V4: 4, V5: 5, V6: 6, V7: 7);

/// A text label in `color`.
pub fn label(text: impl Into<String>, color: Color) -> Label {
    Label {
        text: text.into(),
        color,
        face: FontId::DEFAULT,
    }
}

/// A vertical stack of `children` (a tuple of views).
pub fn column<Seq>(children: Seq) -> Column<Seq> {
    Column {
        children,
        horizontal: false,
        center_cross: false,
        gap: GAP,
    }
}

/// A horizontal stack of `children` — the row twin of [`column`](fn@column). Children keep
/// their measured widths (each as wide as it needs), stacked left-to-right with the
/// same inter-child gap; the row is as tall as its tallest child.
pub fn row<Seq>(children: Seq) -> Column<Seq> {
    Column {
        children,
        horizontal: true,
        center_cross: false,
        gap: GAP,
    }
}

/// A flexible gap — see [`spacer`]. Zero natural extent; the parent stack's flex
/// pass grows it to absorb leftover space.
pub struct SpacerElement {
    id: Id,
    size: Vec2,
}

impl Element for SpacerElement {
    fn id(&self) -> Id {
        self.id
    }
    fn size(&self) -> Vec2 {
        self.size
    }
    fn flex(&self) -> bool {
        true
    }
    fn layout(&mut self, _font: &Font, available: Vec2) -> Vec2 {
        // Fills exactly what the flex pass grants (zero when there is no leftover).
        self.size = available;
        self.size
    }
    fn place(&mut self, _origin: Vec2) {}
    fn paint(&self, _font: &Font, _list: &mut DrawList) {}
    fn hit(&self, _point: Vec2, _path: &mut Vec<Id>) -> bool {
        false
    }
    element_as_any!();
}

/// A flexible gap that absorbs the leftover space in a [`row`] or
/// [`column`](fn@column). See [`spacer`].
pub struct Spacer;

impl<State> View<State> for Spacer {
    type Element = SpacerElement;
    type ViewState = ();

    fn build(&self, cx: &mut Cx) -> (Id, Self::ViewState, Self::Element) {
        let id = cx.alloc_id();
        (
            id,
            (),
            SpacerElement {
                id,
                size: Vec2::ZERO,
            },
        )
    }

    fn rebuild(
        &self,
        _cx: &mut Cx,
        _prev: &Self,
        _id: &mut Id,
        _view_state: &mut Self::ViewState,
        _element: &mut Self::Element,
    ) {
    }

    fn message(
        &self,
        _id_path: &[Id],
        _view_state: &mut Self::ViewState,
        _event: Event,
        _app: &mut State,
    ) {
    }
}

/// A flexible gap that grows to absorb the leftover space in a [`row`] or
/// [`column`](fn@column): `row((left, spacer(), right))` pushes `right` to the far
/// edge — and lines such `right`s up across rows regardless of `left`'s width.
pub fn spacer() -> Spacer {
    Spacer
}

/// The retained element of a [`Flex`]: a *flexible* wrapper that fills the
/// leftover its parent stack grants (unlike a fixed child), forwarding everything
/// else to the inner element. Transparent to the id-path (reuses the child's id).
pub struct FlexElement<E> {
    child: E,
    origin: Vec2,
    size: Vec2,
}

impl<E: Element> Element for FlexElement<E> {
    fn id(&self) -> Id {
        self.child.id()
    }
    fn size(&self) -> Vec2 {
        self.size
    }
    fn flex(&self) -> bool {
        true
    }
    fn layout(&mut self, font: &Font, available: Vec2) -> Vec2 {
        // Fill exactly what the parent stack's flex pass grants this child.
        self.child.layout(font, available);
        self.size = available;
        self.size
    }
    fn place(&mut self, origin: Vec2) {
        self.origin = origin;
        self.child.place(origin);
    }
    fn paint(&self, font: &Font, list: &mut DrawList) {
        self.child.paint(font, list);
    }
    fn hit(&self, point: Vec2, path: &mut Vec<Id>) -> bool {
        self.child.hit(point, path)
    }
    fn on_pointer(&mut self, input: &PointerInput, cx: &mut EventCx) -> Handled {
        self.child.on_pointer(input, cx)
    }
    fn on_key(
        &mut self,
        focus: Option<Id>,
        keys: &Keys,
        typed: &str,
        clipboard: &mut dyn Clipboard,
        cx: &mut EventCx,
    ) -> bool {
        self.child.on_key(focus, keys, typed, clipboard, cx)
    }
    fn clear_hover(&mut self) {
        self.child.clear_hover();
    }
    fn animate(&mut self, dt: f32, cx: &mut EventCx) {
        self.child.animate(dt, cx);
    }
    fn accepts_focus(&self) -> bool {
        self.child.accepts_focus()
    }
    fn collect_focusables(&self, out: &mut Vec<Id>) {
        self.child.collect_focusables(out);
    }
    element_as_any!();
    fn window_hints(&self) -> WindowHints {
        self.child.window_hints()
    }
    fn caret_rect(&self) -> Option<Rect> {
        self.child.caret_rect()
    }
}

/// Makes `child` flexible on its parent [`row`]/[`column`](fn@column) main axis —
/// it grows to fill the leftover (after the fixed siblings), instead of taking
/// its intrinsic size. Like [`spacer`] but with content: `row((sized(a), flex(b),
/// sized(c)))` keeps `a`/`c` fixed and stretches `b` between them.
pub struct Flex<V> {
    child: V,
}

impl<State, V: View<State>> View<State> for Flex<V> {
    type Element = FlexElement<V::Element>;
    type ViewState = V::ViewState;

    fn build(&self, cx: &mut Cx) -> (Id, Self::ViewState, Self::Element) {
        let (id, view_state, element) = self.child.build(cx);
        (
            id,
            view_state,
            FlexElement {
                child: element,
                origin: Vec2::ZERO,
                size: Vec2::ZERO,
            },
        )
    }

    fn rebuild(
        &self,
        cx: &mut Cx,
        prev: &Self,
        id: &mut Id,
        view_state: &mut Self::ViewState,
        element: &mut Self::Element,
    ) {
        self.child
            .rebuild(cx, &prev.child, id, view_state, &mut element.child);
    }

    fn message(
        &self,
        id_path: &[Id],
        view_state: &mut Self::ViewState,
        event: Event,
        app: &mut State,
    ) {
        self.child.message(id_path, view_state, event, app);
    }
}

/// See [`Flex`] — stretches `child` to fill the leftover main-axis space.
pub fn flex<V>(child: V) -> Flex<V> {
    Flex { child }
}

/// Embeds a child *component*'s view in a parent's, re-targeting events from the
/// parent's `&mut Parent` to the child's `&mut Child` through a lens — how a
/// Composes child widgets: `Adapt` is transparent to layout/paint/the id-path (it
/// delegates build/rebuild and keeps the child's element + id), and only
/// [`message`](View::message) projects the state through the lens (a boxed `Fn`,
/// so it may capture).
pub struct Adapt<Parent, Child, V> {
    lens: Box<dyn Fn(&mut Parent) -> &mut Child + 'static>,
    child: V,
}

impl<Parent: 'static, Child: 'static, V: View<Child>> View<Parent> for Adapt<Parent, Child, V> {
    type Element = V::Element;
    type ViewState = V::ViewState;

    fn build(&self, cx: &mut Cx) -> (Id, Self::ViewState, Self::Element) {
        self.child.build(cx)
    }

    fn rebuild(
        &self,
        cx: &mut Cx,
        prev: &Self,
        id: &mut Id,
        view_state: &mut Self::ViewState,
        element: &mut Self::Element,
    ) {
        self.child.rebuild(cx, &prev.child, id, view_state, element);
    }

    fn message(
        &self,
        id_path: &[Id],
        view_state: &mut Self::ViewState,
        event: Event,
        app: &mut Parent,
    ) {
        let child = (self.lens)(app);
        self.child.message(id_path, view_state, event, child);
    }
}

/// Adapts `child` (a view over `Child` state) into a view over `Parent` state
/// via `lens` (`&mut Parent -> &mut Child`) — see [`Adapt`]. `lens` may capture
/// (a non-capturing closure still coerces).
pub fn adapt<Parent, Child, V: View<Child>>(
    lens: impl Fn(&mut Parent) -> &mut Child + 'static,
    child: V,
) -> Adapt<Parent, Child, V> {
    Adapt {
        lens: Box::new(lens),
        child,
    }
}

/// Embeds a child [`Widget`] that owns **its own state** into a parent's view,
/// projecting parent→child through `lens` — the composition primitive. The parent
/// holds the child as a field and writes `embed(|p| &mut p.field, &self.field)`;
/// the child mutates `&mut Child`, never the parent, so a component keeps its state
/// local. Sugar for [`adapt`]`(lens, child.view())`.
pub fn embed<Parent, W: Widget>(
    lens: impl Fn(&mut Parent) -> &mut W + 'static,
    child: &W,
) -> Adapt<Parent, W, W::View> {
    adapt(lens, child.view())
}

// ---------------------------------------------------------------------------
// Background: fills its region behind a child (the `ui.fill(color)` of a panel).
// ---------------------------------------------------------------------------

/// The retained element of a [`Background`]: it *fills* the region the parent
/// gives it (its layout size is the full `available`, unlike an intrinsic child)
/// and paints `color` behind the child. Transparent to the id-path — it reuses
/// the child's id and delegates hit/message — so wrapping a view in a background
/// changes only its painting, not its routing.
pub struct BackgroundElement<E> {
    color: Color,
    child: E,
    origin: Vec2,
    size: Vec2,
}

impl<E: Element> Element for BackgroundElement<E> {
    #[cfg(test)]
    fn inner_element(&self) -> Option<&dyn Element> {
        Some(&self.child)
    }
    fn id(&self) -> Id {
        self.child.id()
    }
    fn size(&self) -> Vec2 {
        self.size
    }
    fn layout(&mut self, font: &Font, available: Vec2) -> Vec2 {
        self.child.layout(font, available);
        // The background fills its region (a panel cell), not the child's
        // intrinsic size — so `ui.fill` covers the whole panel.
        self.size = available;
        self.size
    }
    fn place(&mut self, origin: Vec2) {
        self.origin = origin;
        self.child.place(origin);
    }
    fn paint(&self, font: &Font, list: &mut DrawList) {
        list.quad(Rect::at(self.origin, self.size), self.color);
        self.child.paint(font, list);
    }
    fn hit(&self, point: Vec2, path: &mut Vec<Id>) -> bool {
        self.child.hit(point, path)
    }
    fn on_pointer(&mut self, input: &PointerInput, cx: &mut EventCx) -> Handled {
        // Transparent (reuses the child's id), so no prepend — the parent
        // prepends this element's id, which is the child's.
        self.child.on_pointer(input, cx)
    }
    fn clear_hover(&mut self) {
        self.child.clear_hover();
    }
    fn animate(&mut self, dt: f32, cx: &mut EventCx) {
        self.child.animate(dt, cx);
    }
    fn on_key(
        &mut self,
        focus: Option<Id>,
        keys: &Keys,
        typed: &str,
        clipboard: &mut dyn Clipboard,
        cx: &mut EventCx,
    ) -> bool {
        self.child.on_key(focus, keys, typed, clipboard, cx)
    }
    fn collect_focusables(&self, out: &mut Vec<Id>) {
        self.child.collect_focusables(out);
    }
    element_as_any!();
    fn window_hints(&self) -> WindowHints {
        self.child.window_hints()
    }
}

/// Fills its region with `color` behind `child` — the reactive `ui.fill(color)`,
/// for a panel background. Sizes to the full region the parent gives it; the
/// child paints on top at its own size. Transparent to layout-below and the
/// id-path (it reuses the child's id), so it only adds the fill.
pub struct Background<V> {
    color: Color,
    child: V,
}

impl<State, V: View<State>> View<State> for Background<V> {
    type Element = BackgroundElement<V::Element>;
    type ViewState = V::ViewState;

    fn build(&self, cx: &mut Cx) -> (Id, Self::ViewState, Self::Element) {
        let (id, view_state, element) = self.child.build(cx);
        (
            id,
            view_state,
            BackgroundElement {
                color: self.color,
                child: element,
                origin: Vec2::ZERO,
                size: Vec2::ZERO,
            },
        )
    }

    fn rebuild(
        &self,
        cx: &mut Cx,
        prev: &Self,
        id: &mut Id,
        view_state: &mut Self::ViewState,
        element: &mut Self::Element,
    ) {
        if self.color != prev.color {
            element.color = self.color;
        }
        self.child
            .rebuild(cx, &prev.child, id, view_state, &mut element.child);
    }

    fn message(
        &self,
        id_path: &[Id],
        view_state: &mut Self::ViewState,
        event: Event,
        app: &mut State,
    ) {
        self.child.message(id_path, view_state, event, app);
    }
}

/// Fills the region behind `child` with `color` — the reactive `ui.fill`, for a
/// panel background. See [`Background`].
pub fn background<V>(color: Color, child: V) -> Background<V> {
    Background { color, child }
}

// ---------------------------------------------------------------------------
// Padding: insets a child within its region.
// ---------------------------------------------------------------------------

/// Retained element of a [`Padding`]: fills its region and insets its child by
/// `pad` on every side. The retained tree gives content no default inset, so this
/// is how a panel opts back into breathing room. Transparent to the id-path and
/// focus (reuses the child's id).
pub struct PaddingElement<E> {
    /// Inset per side: `pad.x` left and right, `pad.y` top and bottom.
    pad: Vec2,
    child: E,
    origin: Vec2,
    size: Vec2,
}

impl<E: Element> Element for PaddingElement<E> {
    #[cfg(test)]
    fn inner_element(&self) -> Option<&dyn Element> {
        Some(&self.child)
    }
    fn id(&self) -> Id {
        self.child.id()
    }
    fn size(&self) -> Vec2 {
        self.size
    }
    fn layout(&mut self, font: &Font, available: Vec2) -> Vec2 {
        // The child lays out inside the inset box; the padding itself fills the
        // region it was given (like a background), so it insets content within a
        // panel rather than shrink-wrapping it.
        let inner = Vec2::new(
            (available.x - 2.0 * self.pad.x).max(0.0),
            (available.y - 2.0 * self.pad.y).max(0.0),
        );
        self.child.layout(font, inner);
        self.size = available;
        self.size
    }
    fn place(&mut self, origin: Vec2) {
        self.origin = origin;
        self.child
            .place(Vec2::new(origin.x + self.pad.x, origin.y + self.pad.y));
    }
    fn paint(&self, font: &Font, list: &mut DrawList) {
        self.child.paint(font, list);
    }
    fn hit(&self, point: Vec2, path: &mut Vec<Id>) -> bool {
        self.child.hit(point, path)
    }
    fn on_pointer(&mut self, input: &PointerInput, cx: &mut EventCx) -> Handled {
        self.child.on_pointer(input, cx)
    }
    fn clear_hover(&mut self) {
        self.child.clear_hover();
    }
    fn animate(&mut self, dt: f32, cx: &mut EventCx) {
        self.child.animate(dt, cx);
    }
    fn on_key(
        &mut self,
        focus: Option<Id>,
        keys: &Keys,
        typed: &str,
        clipboard: &mut dyn Clipboard,
        cx: &mut EventCx,
    ) -> bool {
        self.child.on_key(focus, keys, typed, clipboard, cx)
    }
    fn collect_focusables(&self, out: &mut Vec<Id>) {
        self.child.collect_focusables(out);
    }
    element_as_any!();
    fn window_hints(&self) -> WindowHints {
        let inset = Vec2::new(2.0 * self.pad.x, 2.0 * self.pad.y);
        let mut h = self.child.window_hints();
        h.initial = h.initial.map(|s| s + inset);
        h.min = h.min.map(|s| s + inset);
        h
    }
    fn caret_rect(&self) -> Option<Rect> {
        self.child.caret_rect().map(|mut r| {
            r.x += self.pad.x;
            r.y += self.pad.y;
            r
        })
    }
}

/// Insets `child` by `pad` logical pixels on every side, filling the region it
/// is given — the explicit margin a panel's content needs, since the retained
/// tree places content flush to the panel edge by default. Transparent to
/// layout-below and the id-path (it reuses the child's id), so it only adds the
/// inset.
pub struct Padding<V> {
    /// Inset per side: `pad.x` left and right, `pad.y` top and bottom.
    pad: Vec2,
    child: V,
}

impl<State, V: View<State>> View<State> for Padding<V> {
    type Element = PaddingElement<V::Element>;
    type ViewState = V::ViewState;

    fn build(&self, cx: &mut Cx) -> (Id, Self::ViewState, Self::Element) {
        let (id, view_state, element) = self.child.build(cx);
        (
            id,
            view_state,
            PaddingElement {
                pad: self.pad,
                child: element,
                origin: Vec2::ZERO,
                size: Vec2::ZERO,
            },
        )
    }

    fn rebuild(
        &self,
        cx: &mut Cx,
        prev: &Self,
        id: &mut Id,
        view_state: &mut Self::ViewState,
        element: &mut Self::Element,
    ) {
        if self.pad != prev.pad {
            element.pad = self.pad;
        }
        self.child
            .rebuild(cx, &prev.child, id, view_state, &mut element.child);
    }

    fn message(
        &self,
        id_path: &[Id],
        view_state: &mut Self::ViewState,
        event: Event,
        app: &mut State,
    ) {
        self.child.message(id_path, view_state, event, app);
    }
}

/// Insets `child` by `pad` logical pixels on every side — the margin panel
/// content needs, since the retained tree places it flush to the edge. See
/// [`Padding`]; use [`padding_xy`] for different horizontal/vertical insets.
pub fn padding<V>(pad: f32, child: V) -> Padding<V> {
    Padding {
        pad: Vec2::new(pad, pad),
        child,
    }
}

/// Insets `child` by `x` on the left and right and `y` on the top and bottom —
/// for asymmetric margins (e.g. a roomier horizontal than vertical inset). See
/// [`padding`] for a uniform inset.
pub fn padding_xy<V>(x: f32, y: f32, child: V) -> Padding<V> {
    Padding {
        pad: Vec2::new(x, y),
        child,
    }
}

// ---------------------------------------------------------------------------
// Align: positions a child within the available region.
// ---------------------------------------------------------------------------

/// 2D alignment for [`Align`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Alignment {
    Center,
    TopLeft,
    TopRight,
    BottomLeft,
    BottomRight,
    TopCenter,
    BottomCenter,
    CenterLeft,
    CenterRight,
}

/// Retained element of an [`Align`]: fills the available space and positions
/// its child within it based on the alignment. Transparent to the id-path.
pub struct AlignElement<E> {
    alignment: Alignment,
    child: E,
    origin: Vec2,
    size: Vec2,
}

impl<E: Element> Element for AlignElement<E> {
    fn id(&self) -> Id {
        self.child.id()
    }
    fn size(&self) -> Vec2 {
        self.size
    }
    fn layout(&mut self, font: &Font, available: Vec2) -> Vec2 {
        self.child.layout(font, available);
        self.size = available;
        self.size
    }
    fn place(&mut self, origin: Vec2) {
        self.origin = origin;
        let child_size = self.child.size();
        let leftover = self.size - child_size;
        let offset = match self.alignment {
            Alignment::TopLeft => Vec2::ZERO,
            Alignment::TopCenter => Vec2::new(leftover.x / 2.0, 0.0),
            Alignment::TopRight => Vec2::new(leftover.x, 0.0),
            Alignment::CenterLeft => Vec2::new(0.0, leftover.y / 2.0),
            Alignment::Center => leftover / 2.0,
            Alignment::CenterRight => Vec2::new(leftover.x, leftover.y / 2.0),
            Alignment::BottomLeft => Vec2::new(0.0, leftover.y),
            Alignment::BottomCenter => Vec2::new(leftover.x / 2.0, leftover.y),
            Alignment::BottomRight => leftover,
        };
        self.child.place(origin + offset);
    }
    fn paint(&self, font: &Font, list: &mut DrawList) {
        self.child.paint(font, list);
    }
    fn hit(&self, point: Vec2, path: &mut Vec<Id>) -> bool {
        self.child.hit(point, path)
    }
    fn on_pointer(&mut self, input: &PointerInput, cx: &mut EventCx) -> Handled {
        self.child.on_pointer(input, cx)
    }
    fn window_hints(&self) -> WindowHints {
        self.child.window_hints()
    }
    fn accepts_focus(&self) -> bool {
        self.child.accepts_focus()
    }
    fn on_key(
        &mut self,
        focus: Option<Id>,
        keys: &Keys,
        typed: &str,
        clipboard: &mut dyn Clipboard,
        cx: &mut EventCx,
    ) -> bool {
        self.child.on_key(focus, keys, typed, clipboard, cx)
    }
    element_as_any!();
}

/// Aligns `child` within the region it is given. Sizes to the full region
/// the parent gives it; the child paints at its intrinsic size. Transparent to
/// layout-below and the id-path.
pub struct Align<V> {
    alignment: Alignment,
    child: V,
}

impl<State, V: View<State>> View<State> for Align<V> {
    type Element = AlignElement<V::Element>;
    type ViewState = V::ViewState;

    fn build(&self, cx: &mut Cx) -> (Id, Self::ViewState, Self::Element) {
        let (id, view_state, element) = self.child.build(cx);
        (
            id,
            view_state,
            AlignElement {
                alignment: self.alignment,
                child: element,
                origin: Vec2::ZERO,
                size: Vec2::ZERO,
            },
        )
    }

    fn rebuild(
        &self,
        cx: &mut Cx,
        prev: &Self,
        id: &mut Id,
        view_state: &mut Self::ViewState,
        element: &mut Self::Element,
    ) {
        element.alignment = self.alignment;
        self.child
            .rebuild(cx, &prev.child, id, view_state, &mut element.child);
    }

    fn message(
        &self,
        id_path: &[Id],
        view_state: &mut Self::ViewState,
        event: Event,
        app: &mut State,
    ) {
        self.child.message(id_path, view_state, event, app);
    }
}

/// Aligns `child` within its region. See [`Align`].
pub fn align<V>(alignment: Alignment, child: V) -> Align<V> {
    Align { alignment, child }
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// PreferredSized: wraps a child view and imposes a preferred layout/window size.
// ---------------------------------------------------------------------------

/// The retained element of a [`PreferredSized`]: overrides layout and window sizing
/// constraints to match the preferred size.
pub struct PreferredSizedElement<E> {
    child: E,
    preferred: Vec2,
    origin: Vec2,
    size: Vec2,
}

impl<E: Element> Element for PreferredSizedElement<E> {
    fn id(&self) -> Id {
        self.child.id()
    }
    fn size(&self) -> Vec2 {
        self.size
    }
    fn layout(&mut self, font: &Font, available: Vec2) -> Vec2 {
        // A `0` on an axis means "no preference there" (matching `window_hints`):
        // give the child the full available extent on that axis and take *its*
        // intrinsic size, so single-axis sizing works (e.g. fix the width, let the
        // height follow the content) instead of collapsing the unsized axis to 0.
        let pick = |pref: f32, avail: f32| (pref > 0.0).then(|| pref.min(avail));
        let inner_available = Vec2::new(
            pick(self.preferred.x, available.x).unwrap_or(available.x),
            pick(self.preferred.y, available.y).unwrap_or(available.y),
        );
        let child = self.child.layout(font, inner_available);
        self.size = Vec2::new(
            pick(self.preferred.x, available.x).unwrap_or(child.x),
            pick(self.preferred.y, available.y).unwrap_or(child.y),
        );
        self.size
    }
    fn place(&mut self, origin: Vec2) {
        self.origin = origin;
        self.child.place(origin);
    }
    fn paint(&self, font: &Font, list: &mut DrawList) {
        self.child.paint(font, list);
    }
    fn hit(&self, point: Vec2, path: &mut Vec<Id>) -> bool {
        self.child.hit(point, path)
    }
    fn on_pointer(&mut self, input: &PointerInput, cx: &mut EventCx) -> Handled {
        self.child.on_pointer(input, cx)
    }
    fn clear_hover(&mut self) {
        self.child.clear_hover();
    }
    fn animate(&mut self, dt: f32, cx: &mut EventCx) {
        self.child.animate(dt, cx);
    }
    fn on_key(
        &mut self,
        focus: Option<Id>,
        keys: &Keys,
        typed: &str,
        clipboard: &mut dyn Clipboard,
        cx: &mut EventCx,
    ) -> bool {
        self.child.on_key(focus, keys, typed, clipboard, cx)
    }
    fn collect_focusables(&self, out: &mut Vec<Id>) {
        self.child.collect_focusables(out);
    }
    element_as_any!();
    fn window_hints(&self) -> WindowHints {
        let child = self.child.window_hints();
        WindowHints {
            layout: child.layout,
            // A zero (flexible) dimension means "no preference on that axis", so only a fully sized
            // box (both axes > 0) drives the window's initial size — otherwise a fixed-gap spacer
            // like `sized(Vec2::new(0.0, 14.0), spacer())` would collapse the window to ~0 width.
            initial: (self.preferred.x > 0.0 && self.preferred.y > 0.0).then_some(self.preferred),
            min: child.min.or(Some(Vec2::ZERO)),
            preserve_min: child.preserve_min,
        }
    }
    fn caret_rect(&self) -> Option<Rect> {
        self.child.caret_rect()
    }
}

/// A view wrapper that imposes a preferred size constraint on its child.
pub struct PreferredSized<V> {
    preferred: Vec2,
    child: V,
}

impl<State, V: View<State>> View<State> for PreferredSized<V> {
    type Element = PreferredSizedElement<V::Element>;
    type ViewState = V::ViewState;

    fn build(&self, cx: &mut Cx) -> (Id, Self::ViewState, Self::Element) {
        let (id, view_state, element) = self.child.build(cx);
        (
            id,
            view_state,
            PreferredSizedElement {
                child: element,
                preferred: self.preferred,
                origin: Vec2::ZERO,
                size: Vec2::ZERO,
            },
        )
    }

    fn rebuild(
        &self,
        cx: &mut Cx,
        prev: &Self,
        id: &mut Id,
        view_state: &mut Self::ViewState,
        element: &mut Self::Element,
    ) {
        self.child
            .rebuild(cx, &prev.child, id, view_state, &mut element.child);
        element.preferred = self.preferred;
    }

    fn message(
        &self,
        id_path: &[Id],
        view_state: &mut Self::ViewState,
        event: Event,
        app: &mut State,
    ) {
        self.child.message(id_path, view_state, event, app);
    }
}

/// Sets a preferred size for the child view (capped by the available space), and
/// inherits its minimum size from content. A `0` on either axis means "no
/// preference there" — that axis follows the child's intrinsic size, so
/// `sized(Vec2::new(120.0, 0.0), child)` fixes the width and lets the height grow
/// with content.
pub fn sized<V>(preferred: Vec2, child: V) -> PreferredSized<V> {
    PreferredSized { preferred, child }
}

// ---------------------------------------------------------------------------
// Scroll: a clipped viewport over taller content, driven by the wheel.
// ---------------------------------------------------------------------------

/// The retained element of a [`Scroll`]: a fixed-size viewport that clips its
/// child and offsets it vertically. The child lays out at its intrinsic height
/// (unbounded), so content taller than the viewport scrolls under it; `offset`
/// is how far down the content the viewport sits — retained across frames and
/// clamped to the content each layout.
/// Exponential ease rate (per second) a `smooth` scroll closes the gap to its target at —
/// framerate-independent (the fraction closed depends on elapsed time, not frame count).
/// ~20 reproduces the old "0.3 of the remainder per frame at 60 fps" feel. See
/// [`ScrollElement::animate`].
const SCROLL_EASE_RATE: f32 = 20.0;

pub struct ScrollElement<E> {
    child: E,
    /// How far the content has scrolled up out of the viewport, in logical
    /// pixels (`0` = top of content). With `smooth` this eases toward `target`.
    offset: f32,
    /// Where the wheel wants the offset. Equals `offset` unless `smooth` is easing toward it.
    target: f32,
    /// Ease `offset` toward `target` over several frames instead of jumping (a smoother
    /// wheel feel). Assumes the host redraws continuously — the easing advances each layout.
    smooth: bool,
    /// The child's intrinsic size from the last layout — bounds the offset.
    content: Vec2,
    origin: Vec2,
    size: Vec2,
}

impl<E: Element> ScrollElement<E> {
    /// The furthest the content can scroll up: its overhang past the viewport,
    /// or `0` when it fits.
    fn max_offset(&self) -> f32 {
        (self.content.y - self.size.y).max(0.0)
    }
    fn viewport(&self) -> Rect {
        Rect::at(self.origin, self.size)
    }
}

impl<E: Element> Element for ScrollElement<E> {
    #[cfg(test)]
    fn inner_element(&self) -> Option<&dyn Element> {
        Some(&self.child)
    }
    fn id(&self) -> Id {
        // Transparent like a background: the viewport reuses the content's id,
        // so the id-path and focus reach straight through to the child.
        self.child.id()
    }
    fn size(&self) -> Vec2 {
        self.size
    }
    fn layout(&mut self, font: &Font, available: Vec2) -> Vec2 {
        // The child is free in height — its intrinsic size, possibly taller than
        // the viewport; the viewport itself fills the region the parent gives.
        // (Fill-height content inside a scroll is meaningless: the child must be
        // intrinsically tall — a column of rows, a log.)
        self.content = self
            .child
            .layout(font, Vec2::new(available.x, f32::INFINITY));
        self.size = available;
        if self.content.y < available.y {
            self.content.y = available.y;
            self.child.layout(font, available);
        }
        // Clamp after (re)layout: a resize or shrinking content must not leave
        // the viewport scrolled past the end. `place` runs right after and reads
        // the clamped value, so a wheel overshoot in `pointer` is corrected here
        // before anything is positioned.
        let max = self.max_offset();
        self.target = self.target.clamp(0.0, max);
        // Keep the caret in view (a text field inside the scroll); a caret jump is not eased.
        if let Some(caret) = self.child.caret_rect() {
            let caret_top = caret.y;
            let caret_bottom = caret.y + caret.size.y;
            if caret_top < self.target {
                self.target = caret_top;
            } else if caret_bottom > self.target + self.size.y {
                self.target = caret_bottom - self.size.y;
            }
            self.target = self.target.clamp(0.0, max);
            self.offset = self.target; // a caret jump is never eased
        }
        // A `smooth` scroll eases `offset` toward `target` in `animate` (driven each frame by
        // the shell); without it the offset tracks the target exactly. Either way, clamp into
        // the (possibly just-resized) content.
        if !self.smooth {
            self.offset = self.target;
        }
        self.offset = self.offset.clamp(0.0, max);
        self.size
    }
    fn place(&mut self, origin: Vec2) {
        self.origin = origin;
        // The content rides up by `offset`; the clip in `paint` hides the rest.
        self.child
            .place(Vec2::new(origin.x, origin.y - self.offset));
    }
    fn paint(&self, font: &Font, list: &mut DrawList) {
        // Clip to the viewport, nested inside whatever clip is already in effect
        // (a parent panel), then restore — so scrolled-out content is hidden and
        // the narrowing does not leak past this subtree.
        let outer = list.clip();
        let viewport_clip = outer.intersect(&self.viewport());
        if viewport_clip.size.x > 0.0 && viewport_clip.size.y > 0.0 {
            list.set_clip(viewport_clip);
            self.child.paint(font, list);
        }
        list.set_clip(outer);
    }
    fn hit(&self, point: Vec2, path: &mut Vec<Id>) -> bool {
        // Only what is visible is hit-testable — a row scrolled out of the
        // viewport is not under the cursor even where its coordinates land.
        self.viewport().contains(point.x, point.y) && self.child.hit(point, path)
    }
    fn on_pointer(&mut self, input: &PointerInput, cx: &mut EventCx) -> Handled {
        // The wheel scrolls only while the pointer is over the viewport; the
        // next `layout` clamps the result.
        let scrolled = input.wheel.y != 0.0 && self.viewport().contains(input.pos.x, input.pos.y);
        if scrolled {
            // Move the target; `animate` eases `offset` toward it (`layout` snaps when not
            // `smooth`). This frame already renders (the wheel is input), so the ease starts now.
            self.target -= input.wheel.y;
        }
        // Route to the child regardless: it is placed at the live offset, so an
        // in-viewport pointer lands on the right row by coordinates, and a drag
        // it captured survives leaving the viewport — the pass-through a
        // background does.
        let engaged = self.child.on_pointer(input, cx);
        if scrolled { Handled::Consumed } else { engaged }
    }
    fn clear_hover(&mut self) {
        self.child.clear_hover();
    }
    fn animate(&mut self, dt: f32, cx: &mut EventCx) {
        self.child.animate(dt, cx);
        if !self.smooth {
            return;
        }
        let max = self.max_offset();
        self.target = self.target.clamp(0.0, max);
        let delta = self.target - self.offset;
        // Snap the sub-pixel tail so the ease terminates (and the loop idles) instead of
        // crawling forever; otherwise close a framerate-independent fraction of the gap.
        if delta.abs() < 0.5 {
            self.offset = self.target;
            return;
        }
        self.offset =
            (self.offset + delta * (1.0 - (-SCROLL_EASE_RATE * dt).exp())).clamp(0.0, max);
        // Still moving: ask the shell to render the next frame as soon as it can.
        cx.request_redraw_after(Duration::ZERO);
    }
    fn on_key(
        &mut self,
        focus: Option<Id>,
        keys: &Keys,
        typed: &str,
        clipboard: &mut dyn Clipboard,
        cx: &mut EventCx,
    ) -> bool {
        // Keyboard passes straight through.
        self.child.on_key(focus, keys, typed, clipboard, cx)
    }
    fn collect_focusables(&self, out: &mut Vec<Id>) {
        self.child.collect_focusables(out);
    }
    element_as_any!();
    fn window_hints(&self) -> WindowHints {
        let mut h = self.child.window_hints();
        if !h.preserve_min {
            h.min = h.min.map(|mut s| {
                s.y = 0.0;
                s
            });
        }
        h
    }
}

/// A fixed-size viewport that clips `child` and scrolls it vertically with the
/// wheel — for content taller than its region (a log, a list, a long form).
/// Sizes to the region the parent gives it; the child lays out at its intrinsic
/// height above/below the fold. Transparent to the id-path and focus (it reuses
/// the child's id), so it only adds clipping and the scroll offset.
pub struct Scroll<V> {
    child: V,
    smooth: bool,
}

impl<V> Scroll<V> {
    /// Eases the wheel scroll toward its target over a few frames instead of jumping each
    /// notch — a smoother feel for long lists. Needs a host that redraws continuously (the
    /// easing advances per layout); otherwise it settles only on the next redraw.
    pub fn smooth(mut self) -> Self {
        self.smooth = true;
        self
    }
}

impl<State, V: View<State>> View<State> for Scroll<V> {
    type Element = ScrollElement<V::Element>;
    type ViewState = V::ViewState;

    fn build(&self, cx: &mut Cx) -> (Id, Self::ViewState, Self::Element) {
        let (id, view_state, element) = self.child.build(cx);
        (
            id,
            view_state,
            ScrollElement {
                child: element,
                offset: 0.0,
                target: 0.0,
                smooth: self.smooth,
                content: Vec2::ZERO,
                origin: Vec2::ZERO,
                size: Vec2::ZERO,
            },
        )
    }

    fn rebuild(
        &self,
        cx: &mut Cx,
        prev: &Self,
        id: &mut Id,
        view_state: &mut Self::ViewState,
        element: &mut Self::Element,
    ) {
        // Reconcile only the content; `offset`/`target`/`content`/`size` are retained
        // interaction state, untouched by a view diff.
        element.smooth = self.smooth;
        self.child
            .rebuild(cx, &prev.child, id, view_state, &mut element.child);
    }

    fn message(
        &self,
        id_path: &[Id],
        view_state: &mut Self::ViewState,
        event: Event,
        app: &mut State,
    ) {
        self.child.message(id_path, view_state, event, app);
    }
}

/// Wraps `child` in a vertically scrolling viewport — see [`Scroll`].
pub fn scroll<V>(child: V) -> Scroll<V> {
    Scroll {
        child,
        smooth: false,
    }
}

// ---------------------------------------------------------------------------
// VirtualList: a scroll viewport that materializes only the visible rows.
// ---------------------------------------------------------------------------

/// Retained element of a [`VirtualList`]: a scroll viewport holding only the rows
/// on screen. The content height is virtual (`count * row_height`); offset and
/// wheel work like [`ScrollElement`], but rows enter and leave the `rows` vec as
/// the window moves, so a million-row list costs a screenful. Rows are kept sorted
/// by absolute index, parallel to the view's per-row state.
/// A function that calculates a virtual table row's size.
pub type RowSizeFn = Rc<dyn Fn(usize, f32, &Font) -> Vec2>;

/// A function that produces a virtual table row's view.
pub type RowViewFn<State> = Box<dyn Fn(usize) -> Box<dyn AnyView<State>>>;

pub struct VirtualTableElement {
    id: Id,
    row_height: f32,
    row_size_fn: Option<RowSizeFn>,
    count: usize,
    /// How far the content has scrolled up, in logical pixels (`0` = top).
    offset: f32,
    /// How far the content has scrolled left, in logical pixels (`0` = origin) —
    /// only when `content_width > 0`.
    offset_x: f32,
    /// Each row's laid-out width when wider than the viewport (enables horizontal
    /// scroll); `0` keeps rows viewport-width.
    content_width: f32,
    computed_content_width: f32,
    /// WindowConfig: pin the viewport to the bottom (chat/log style) as rows append.
    follow_bottom: bool,
    /// Dynamic (only with `follow_bottom`): currently stuck to the bottom. Set
    /// false when the user scrolls up to read history, true again when they
    /// scroll back to the end.
    pinned: bool,
    /// The visible rows, `(absolute index, element)`, ascending by index.
    rows: Vec<(usize, Box<dyn Element>)>,
    /// The row holding the pointer capture mid-drag (by its id), if any.
    captured: Option<Id>,
    origin: Vec2,
    size: Vec2,
    y_coords: Vec<f32>,
    font: Option<Font>,
}

impl VirtualTableElement {
    fn update_y_coords(&mut self) {
        self.y_coords.clear();
        self.y_coords.push(0.0);
        let width = if self.content_width > 0.0 {
            self.content_width
        } else {
            self.size.x
        };
        let mut max_width = if self.content_width > 0.0 {
            self.content_width
        } else {
            0.0
        };
        if let (Some(f), Some(font)) = (&self.row_size_fn, &self.font) {
            let mut sum = 0.0;
            for i in 0..self.count {
                let sz = f(i, width, font);
                sum += sz.y;
                self.y_coords.push(sum);
                if sz.x > max_width {
                    max_width = sz.x;
                }
            }
        } else {
            let mut sum = 0.0;
            for _ in 0..self.count {
                sum += self.row_height;
                self.y_coords.push(sum);
            }
        }
        self.computed_content_width = max_width;
    }
    /// The total (virtual) height of all rows.
    fn content_height(&self) -> f32 {
        *self.y_coords.last().unwrap_or(&0.0)
    }
    /// The furthest the content can scroll up — its overhang past the viewport.
    fn max_offset(&self) -> f32 {
        (self.content_height() - self.size.y).max(0.0)
    }
    /// The furthest the content can scroll left — its horizontal overhang.
    fn max_offset_x(&self) -> f32 {
        (self.computed_content_width - self.size.x).max(0.0)
    }
    /// Settles the offset against the current content: snapped to the end while
    /// pinned to the bottom (so appended rows are followed), else clamped into
    /// range. Run both at reconcile (so the materialized window covers the new
    /// end) and at layout (so a resize re-settles).
    fn resolve_offset(&mut self) {
        let max = self.max_offset();
        self.offset = if self.follow_bottom && self.pinned {
            max
        } else {
            self.offset.clamp(0.0, max)
        };
    }
    fn viewport(&self) -> Rect {
        Rect::at(self.origin, self.size)
    }
    /// The half-open range of row indices the viewport currently shows, from the
    /// offset and viewport height — clamped to the row count. The reconcile
    /// materializes exactly these; everything else stays unbuilt.
    fn window(&self) -> (usize, usize) {
        if self.count == 0 || self.size.y <= 0.0 || self.y_coords.is_empty() {
            return (0, 0);
        }
        let offset = self.offset;
        let limit = offset + self.size.y;

        let first = match self.y_coords.binary_search_by(|&y| {
            if y <= offset {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Greater
            }
        }) {
            Ok(idx) => idx,
            Err(idx) => idx.saturating_sub(1),
        };

        let last = match self.y_coords.binary_search_by(|&y| {
            if y <= limit {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Greater
            }
        }) {
            Ok(idx) => idx,
            Err(idx) => idx,
        };

        (first.min(self.count), last.min(self.count))
    }
    /// The materialized row whose band contains window-space `y`, if any.
    fn row_at(&self, y: f32) -> Option<usize> {
        let local = y - self.origin.y + self.offset;
        if local < 0.0 || self.y_coords.is_empty() {
            return None;
        }
        let index = match self.y_coords.binary_search_by(|&yc| {
            if yc <= local {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Greater
            }
        }) {
            Ok(idx) => idx,
            Err(idx) => idx.saturating_sub(1),
        };
        if index >= self.count {
            return None;
        }
        self.rows
            .iter()
            .position(|(row_index, _)| *row_index == index)
    }
}

impl Element for VirtualTableElement {
    fn id(&self) -> Id {
        self.id
    }
    fn size(&self) -> Vec2 {
        self.size
    }
    fn layout(&mut self, font: &Font, available: Vec2) -> Vec2 {
        if self.follow_bottom && self.size.y > 0.0 && available.y != self.size.y {
            self.offset = self.offset + self.size.y - available.y;
        }
        self.font = Some(font.clone());
        self.size = available;
        self.update_y_coords();
        self.resolve_offset();
        self.offset_x = self.offset_x.clamp(0.0, self.max_offset_x());

        let row_w = if self.content_width > 0.0 {
            self.content_width
        } else {
            available.x
        };

        for (index, element) in &mut self.rows {
            let (w, h) = if let Some(ref f) = self.row_size_fn {
                let sz = f(*index, row_w, font);
                (sz.x, sz.y)
            } else {
                (row_w, self.row_height)
            };
            element.layout(font, Vec2::new(w, h));
        }
        self.size
    }
    fn place(&mut self, origin: Vec2) {
        self.origin = origin;
        for (index, element) in &mut self.rows {
            let y = origin.y + self.y_coords[*index] - self.offset;
            element.place(Vec2::new(origin.x - self.offset_x, y));
        }
    }
    fn paint(&self, font: &Font, list: &mut DrawList) {
        let outer = list.clip();
        list.set_clip(outer.intersect(&self.viewport()));
        for (_, element) in &self.rows {
            element.paint(font, list);
        }
        list.set_clip(outer);
    }
    fn hit(&self, point: Vec2, path: &mut Vec<Id>) -> bool {
        if !self.viewport().contains(point.x, point.y) {
            return false;
        }
        for (_, element) in self.rows.iter().rev() {
            if element.hit(point, path) {
                path.push(element.id());
                return true;
            }
        }
        false
    }
    fn on_pointer(&mut self, input: &PointerInput, cx: &mut EventCx) -> Handled {
        if !input.left_down {
            self.captured = None;
        }
        // The wheel scrolls only over the viewport; `layout` clamps it.
        if input.wheel.y != 0.0 && self.viewport().contains(input.pos.x, input.pos.y) {
            self.offset -= input.wheel.y;
            // Following the bottom is released by any scroll up off the
            // end, and re-engaged on scrolling back (1px tolerance).
            if self.follow_bottom {
                self.pinned = self.offset >= self.max_offset() - 1.0;
            }
        }
        // Horizontal wheel scrolls a wide table; `layout` clamps the range.
        if input.wheel.x != 0.0
            && self.content_width > 0.0
            && self.viewport().contains(input.pos.x, input.pos.y)
        {
            self.offset_x = (self.offset_x + input.wheel.x).clamp(0.0, self.max_offset_x());
        }
        // Route to the captured row (locked mid-drag) else the row under
        // the pointer — the same discipline as a column, so a slider in a
        // row keeps its drag when the pointer leaves the band.
        let position = match self.captured {
            Some(id) => self.rows.iter().position(|(_, element)| element.id() == id),
            None => self
                .viewport()
                .contains(input.pos.x, input.pos.y)
                .then(|| self.row_at(input.pos.y))
                .flatten(),
        };
        let Some(position) = position else {
            return Handled::Ignored;
        };
        let row_id = self.rows[position].1.id();
        let start = cx.events.len();
        let engaged = self.rows[position].1.on_pointer(input, cx);
        cx.prepend(start, row_id);
        if cx.capture && self.captured.is_none() {
            self.captured = Some(row_id);
        }
        engaged
    }
    fn animate(&mut self, dt: f32, cx: &mut EventCx) {
        for (_, row) in &mut self.rows {
            row.animate(dt, cx);
        }
    }
    fn on_key(
        &mut self,
        focus: Option<Id>,
        keys: &Keys,
        typed: &str,
        clipboard: &mut dyn Clipboard,
        cx: &mut EventCx,
    ) -> bool {
        let mut found = false;
        for (_, element) in &mut self.rows {
            let start = cx.events.len();
            if element.on_key(focus, keys, typed, clipboard, cx) {
                cx.prepend(start, element.id());
                found = true;
            }
        }
        found
    }
    fn collect_focusables(&self, out: &mut Vec<Id>) {
        // Only the on-screen rows are focusable — a scrolled-out row has no
        // element to focus. Tab therefore rings over what is visible.
        for (_, element) in &self.rows {
            element.collect_focusables(out);
        }
    }
    element_as_any!();
}

/// A vertically scrolling list of `count` uniform-height rows that builds only the
/// rows on screen — for thousands of rows with a viewport of dozens (an order
/// book, a log). `row(index)` produces a row's view on demand (a
/// [`Box<dyn AnyView>`](AnyView), so each may be any widget). The content height is
/// virtual (`count * row_height`), so cost is the window, not the count.
///
/// A row's interactive state lives only while on screen (scrolling out and back
/// rebuilds it); rows are reconciled by absolute index, keeping identity as the
/// window slides.
pub struct VirtualTable<State> {
    count: usize,
    row_height: f32,
    row_size_fn: Option<RowSizeFn>,
    follow_bottom: bool,
    content_width: f32,
    row: RowViewFn<State>,
}

impl<State> VirtualTable<State> {
    /// Pins the viewport to the bottom — chat/log style. As rows are appended
    /// the view follows the newest, but scrolling up to read history releases
    /// the pin until the user scrolls back to the end. Without this the list is
    /// top-anchored (the offset stays where the wheel left it).
    pub fn follow_bottom(mut self) -> Self {
        self.follow_bottom = true;
        self
    }

    /// Lays each row out at `width` (rather than filling the viewport) and scrolls
    /// horizontally with the wheel's x — for a row wider than the viewport (a wide
    /// table). `0` (the default) keeps rows viewport-width with no horizontal scroll.
    pub fn content_width(mut self, width: f32) -> Self {
        self.content_width = width;
        self
    }

    /// Configures custom row sizes using a callback function.
    pub fn row_size_fn(mut self, f: impl Fn(usize, f32, &Font) -> Vec2 + 'static) -> Self {
        self.row_size_fn = Some(Rc::new(f));
        self
    }
}

impl<State: 'static> View<State> for VirtualTable<State> {
    type Element = VirtualTableElement;
    /// The materialized rows' `(absolute index, id, erased view-state)`, kept
    /// ascending by index, parallel to the element's `rows`.
    type ViewState = Vec<(usize, Id, Box<dyn Any>)>;

    fn build(&self, cx: &mut Cx) -> (Id, Self::ViewState, Self::Element) {
        // The viewport is unknown until the first layout, so no rows are built
        // here; the next rebuild (with the laid-out size) materializes the
        // window. For a continuously-updating list this is invisible; a static
        // list shows one empty frame before its first paint.
        let id = cx.alloc_id();
        let mut element = VirtualTableElement {
            id,
            row_height: self.row_height,
            row_size_fn: self.row_size_fn.clone(),
            count: self.count,
            offset: 0.0,
            offset_x: 0.0,
            content_width: self.content_width,
            computed_content_width: 0.0,
            follow_bottom: self.follow_bottom,
            // Start at the bottom when following — a fresh log opens on its
            // newest line, not its first.
            pinned: true,
            rows: Vec::new(),
            captured: None,
            origin: Vec2::ZERO,
            size: Vec2::ZERO,
            y_coords: Vec::new(),
            font: None,
        };
        element.update_y_coords();
        (id, Vec::new(), element)
    }

    fn rebuild(
        &self,
        cx: &mut Cx,
        prev: &Self,
        _id: &mut Id,
        view_state: &mut Self::ViewState,
        element: &mut Self::Element,
    ) {
        element.row_height = self.row_height;
        element.row_size_fn = self.row_size_fn.clone();
        element.count = self.count;
        element.content_width = self.content_width;
        element.follow_bottom = self.follow_bottom;
        element.update_y_coords();
        // Settle the offset against the *new* count before windowing: a pinned
        // log that just grew snaps to the new end now, so the materialized
        // window covers the newest rows rather than the stale position (layout
        // re-settles too, but it runs after this, so the window would miss them).
        element.resolve_offset();
        // The window is read from the element's live offset (updated by this
        // frame's `pointer`) and last frame's viewport size — one frame stale on
        // a resize, corrected the next. Rows already on screen are diffed
        // against `prev.row(i)`; rows entering the window are built; rows leaving
        // it are dropped. Index-keyed, so a row is reconciled into its own slot
        // no matter where it sits in the window.
        let (first, last) = element.window();
        let mut old_states = std::mem::take(view_state);
        let mut old_rows = std::mem::take(&mut element.rows);
        let mut next_states = Vec::with_capacity(last - first);
        let mut next_rows = Vec::with_capacity(last - first);
        for index in first..last {
            let view = (self.row)(index);
            if let Some(slot) = old_states.iter().position(|(i, _, _)| *i == index) {
                let (_, mut row_id, mut state) = old_states.remove(slot);
                let row_slot = old_rows
                    .iter()
                    .position(|(i, _)| *i == index)
                    .expect("element rows track the view-state rows");
                let (_, mut row_element) = old_rows.remove(row_slot);
                view.rebuild(
                    cx,
                    &(prev.row)(index),
                    &mut row_id,
                    &mut state,
                    element_mut(&mut row_element),
                );
                next_states.push((index, row_id, state));
                next_rows.push((index, row_element));
            } else {
                let (row_id, state, row_element) = view.build(cx);
                next_states.push((index, row_id, state));
                next_rows.push((index, Box::new(row_element) as Box<dyn Element>));
            }
        }
        *view_state = next_states;
        element.rows = next_rows;
    }

    fn message(
        &self,
        id_path: &[Id],
        view_state: &mut Self::ViewState,
        event: Event,
        app: &mut State,
    ) {
        let Some((first, rest)) = id_path.split_first() else {
            return;
        };
        for (index, row_id, state) in view_state.iter_mut() {
            if *first == *row_id {
                // Rebuild the row's view to route through it — cheap, and it is
                // the current view (so the callback sees this frame's closure).
                (self.row)(*index).message(rest, state, event, app);
                return;
            }
        }
    }
}

/// A vertically scrolling table of `count` uniform-`row_height` rows that builds
/// only the rows on screen — `row(index)` produces each on demand. See
/// [`VirtualTable`].
pub fn virtual_table<State>(
    count: usize,
    row_height: f32,
    row: impl Fn(usize) -> Box<dyn AnyView<State>> + 'static,
) -> VirtualTable<State> {
    VirtualTable {
        count,
        row_height,
        row_size_fn: None,
        follow_bottom: false,
        content_width: 0.0,
        row: Box::new(row),
    }
}

// ---------------------------------------------------------------------------
// Clickable: a whole-region click target wrapping presentational content.
// ---------------------------------------------------------------------------

/// The retained element of a [`Clickable`]: it *fills* its region (like a
/// background) and is the click target for that whole region — the press lands on
/// it, not on `child` (which is presentational). Holds its own interactive id.
pub struct ClickableElement<E> {
    id: Id,
    child: E,
    /// Whether this region holds keyboard focus (focus-ring + activation).
    focused: bool,
    origin: Vec2,
    size: Vec2,
}

impl<E: Element> Element for ClickableElement<E> {
    #[cfg(test)]
    fn inner_element(&self) -> Option<&dyn Element> {
        Some(&self.child)
    }
    fn id(&self) -> Id {
        self.id
    }
    fn size(&self) -> Vec2 {
        self.size
    }
    fn layout(&mut self, font: &Font, available: Vec2) -> Vec2 {
        self.child.layout(font, available);
        // The whole region is the target (a panel cell, a list row), so it fills.
        self.size = available;
        self.size
    }
    fn place(&mut self, origin: Vec2) {
        self.origin = origin;
        self.child.place(origin);
    }
    fn paint(&self, font: &Font, list: &mut DrawList) {
        self.child.paint(font, list);
        if self.focused {
            paint_focus_ring(list, self.origin, self.size);
        }
    }
    fn hit(&self, point: Vec2, _path: &mut Vec<Id>) -> bool {
        // The whole region is one target; `child` is presentational, not probed.
        Rect::at(self.origin, self.size).contains(point.x, point.y)
    }
    fn clear_hover(&mut self) {
        self.child.clear_hover();
    }
    fn animate(&mut self, dt: f32, cx: &mut EventCx) {
        self.child.animate(dt, cx);
    }
    fn accepts_focus(&self) -> bool {
        true
    }
    fn on_key(
        &mut self,
        focus: Option<Id>,
        keys: &Keys,
        _typed: &str,
        _clipboard: &mut dyn Clipboard,
        cx: &mut EventCx,
    ) -> bool {
        self.focused = activate_on_key(self.id, focus, keys, cx);
        self.focused
    }
    element_as_any!();
    fn window_hints(&self) -> WindowHints {
        self.child.window_hints()
    }
}

/// Makes its whole region a click target, running `on_click` with `&mut State`
/// when pressed — the reactive "click anywhere in this area" (a panel cell, a
/// list row). `child` is presentational and fills the region; its own interactive
/// elements are *not* probed (the clickable captures the region), so wrap inert
/// content (a [`Background`] + [`Label`]). `on_click` may capture.
pub struct Clickable<State, V> {
    on_click: Box<dyn Fn(&mut State) + 'static>,
    child: V,
}

impl<State: 'static, V: View<State>> View<State> for Clickable<State, V> {
    type Element = ClickableElement<V::Element>;
    /// The child's id (for its in-place rebuild) and its retained state. The
    /// child's events are not routed — the clickable owns the region.
    type ViewState = (Id, V::ViewState);

    fn build(&self, cx: &mut Cx) -> (Id, Self::ViewState, Self::Element) {
        let id = cx.alloc_id();
        let (child_id, child_state, child_element) = self.child.build(cx);
        (
            id,
            (child_id, child_state),
            ClickableElement {
                id,
                child: child_element,
                focused: false,
                origin: Vec2::ZERO,
                size: Vec2::ZERO,
            },
        )
    }

    fn rebuild(
        &self,
        cx: &mut Cx,
        prev: &Self,
        _id: &mut Id,
        view_state: &mut Self::ViewState,
        element: &mut Self::Element,
    ) {
        let (child_id, child_state) = view_state;
        self.child
            .rebuild(cx, &prev.child, child_id, child_state, &mut element.child);
    }

    fn message(
        &self,
        id_path: &[Id],
        _view_state: &mut Self::ViewState,
        event: Event,
        app: &mut State,
    ) {
        if id_path.is_empty()
            && let Event::Click = event
        {
            (self.on_click)(app);
        }
    }
}

/// Makes `child`'s whole region a click target running `on_click` — see
/// [`Clickable`]. `on_click` may capture (a non-capturing closure still coerces).
pub fn clickable<State, V>(
    on_click: impl Fn(&mut State) + 'static,
    child: V,
) -> Clickable<State, V> {
    Clickable {
        on_click: Box::new(on_click),
        child,
    }
}

// ---------------------------------------------------------------------------
// Canvas: custom paint over a filled region (charts, game views, dense draws).
// ---------------------------------------------------------------------------

/// The retained element of a [`Canvas`]: it fills its region and paints by
/// calling the view's closure with that window-space rect and the font. The
/// closure is swapped in on each rebuild (it captures the current state), so the
/// drawing tracks the widget — at the cost of an allocation per frame, which a
/// [`Memoize`] around a static canvas avoids.
pub struct CanvasElement {
    id: Id,
    paint: PaintFn,
    /// Optional raw-pointer handler ([`canvas_input`]); `None` for an inert paint
    /// canvas. When set, the canvas is hit-tested and joins the pointer pass.
    on_pointer: Option<PointerFn>,
    /// Whether a press emits [`Event::Pressed`] with the canvas-local position
    /// ([`canvas_press`]) — the app-routed, state-mutating alternative to the raw
    /// `on_pointer` handler.
    emits_press: bool,
    origin: Vec2,
    size: Vec2,
}

impl Element for CanvasElement {
    fn id(&self) -> Id {
        self.id
    }
    fn size(&self) -> Vec2 {
        self.size
    }
    fn layout(&mut self, _font: &Font, available: Vec2) -> Vec2 {
        self.size = available;
        self.size
    }
    fn place(&mut self, origin: Vec2) {
        self.origin = origin;
    }
    fn paint(&self, font: &Font, list: &mut DrawList) {
        (self.paint)(list, Rect::at(self.origin, self.size), font);
    }
    fn hit(&self, point: Vec2, _path: &mut Vec<Id>) -> bool {
        // Targetable when it handles pointer (`canvas_input`, e.g. a 3D scene
        // panel) or routes presses (`canvas_press`); a plain paint canvas is inert.
        (self.on_pointer.is_some() || self.emits_press)
            && Rect::at(self.origin, self.size).contains(point.x, point.y)
    }
    fn on_pointer(&mut self, input: &PointerInput, cx: &mut EventCx) -> Handled {
        if self.emits_press
            && input.pressed
            && Rect::at(self.origin, self.size).contains(input.pos.x, input.pos.y)
        {
            // Report the press in canvas-local coordinates plus the canvas size; the
            // view routes it to the app's `on_press(&mut State, local, size)`.
            cx.emit(Event::Pressed(
                Vec2::new(input.pos.x - self.origin.x, input.pos.y - self.origin.y),
                self.size,
            ));
            return Handled::Consumed;
        }
        match &self.on_pointer {
            Some(handler) => handler(input, cx),
            None => Handled::Ignored,
        }
    }
    element_as_any!();
}

/// Custom paint over the widget's whole region: `paint(list, area, font)` draws
/// directly into the frame's [`DrawList`] within `area` (window-space) — for
/// charts, dense terminal grids, game views. Fills the region; inert to input
/// (wrap in [`Clickable`] to make it clickable). The closure captures state and
/// is re-read each frame.
pub struct Canvas {
    paint: PaintFn,
    on_pointer: Option<PointerFn>,
}

impl<State> View<State> for Canvas {
    type Element = CanvasElement;
    type ViewState = ();

    fn build(&self, cx: &mut Cx) -> (Id, Self::ViewState, Self::Element) {
        let id = cx.alloc_id();
        (
            id,
            (),
            CanvasElement {
                id,
                paint: self.paint.clone(),
                on_pointer: self.on_pointer.clone(),
                emits_press: false,
                origin: Vec2::ZERO,
                size: Vec2::ZERO,
            },
        )
    }

    fn rebuild(
        &self,
        _cx: &mut Cx,
        _prev: &Self,
        _id: &mut Id,
        _view_state: &mut Self::ViewState,
        element: &mut Self::Element,
    ) {
        // Swap in this frame's closures — they capture the current state.
        element.paint = self.paint.clone();
        element.on_pointer = self.on_pointer.clone();
    }

    fn message(
        &self,
        _id_path: &[Id],
        _view_state: &mut Self::ViewState,
        _event: Event,
        _app: &mut State,
    ) {
    }
}

/// Custom paint over a filled region: `paint(list, area, font)` draws directly
/// each frame. See [`Canvas`].
pub fn canvas(paint: impl Fn(&mut DrawList, Rect, &Font) + 'static) -> Canvas {
    Canvas {
        paint: Rc::new(paint),
        on_pointer: None,
    }
}

/// A [`canvas`] that also handles raw pointer input: `on_pointer(input, cx)`
/// returns [`Handled`] (consume / pass). Unlike a plain canvas it is hit-tested,
/// so the pointer pass + bubble gate it. Call [`EventCx::request_capture`] inside
/// it to keep a drag alive past the canvas bounds — e.g. a 3D scene panel
/// forwarding the pointer to its scene.
pub fn canvas_input(
    paint: impl Fn(&mut DrawList, Rect, &Font) + 'static,
    on_pointer: impl Fn(&PointerInput, &mut EventCx) -> Handled + 'static,
) -> Canvas {
    Canvas {
        paint: Rc::new(paint),
        on_pointer: Some(Rc::new(on_pointer)),
    }
}

/// A [`canvas`] whose presses are routed to the app: `on_press(&mut State, local,
/// size)` runs with the press position in **canvas-local** coordinates (relative to
/// the canvas origin) and the canvas size (to map onto adaptively-sized content).
/// Unlike [`canvas_input`] — whose raw handler is state-free and reports nothing
/// back — this is the idiomatic way to drive app state from a paint surface
/// (place/select on a board, pick a grid cell), so the app needs no shared interior
/// mutability. The `paint` closure still captures a snapshot of the state to draw.
pub struct CanvasPress<State> {
    paint: PaintFn,
    on_press: Callback<State, (Vec2, Vec2)>,
}

impl<State: 'static> View<State> for CanvasPress<State> {
    type Element = CanvasElement;
    type ViewState = ();

    fn build(&self, cx: &mut Cx) -> (Id, Self::ViewState, Self::Element) {
        let id = cx.alloc_id();
        (
            id,
            (),
            CanvasElement {
                id,
                paint: self.paint.clone(),
                on_pointer: None,
                emits_press: true,
                origin: Vec2::ZERO,
                size: Vec2::ZERO,
            },
        )
    }

    fn rebuild(
        &self,
        _cx: &mut Cx,
        _prev: &Self,
        _id: &mut Id,
        _view_state: &mut Self::ViewState,
        element: &mut Self::Element,
    ) {
        // Swap in this frame's paint closure (it captures the current state).
        element.paint = self.paint.clone();
    }

    fn message(
        &self,
        id_path: &[Id],
        _view_state: &mut Self::ViewState,
        event: Event,
        app: &mut State,
    ) {
        if id_path.is_empty()
            && let Event::Pressed(local, size) = event
        {
            (self.on_press)(app, (local, size));
        }
    }
}

/// A paint surface that routes presses to `on_press(&mut State, local, size)` — the
/// press position in canvas-local coordinates and the canvas size. See [`CanvasPress`].
pub fn canvas_press<State>(
    paint: impl Fn(&mut DrawList, Rect, &Font) + 'static,
    on_press: impl Fn(&mut State, Vec2, Vec2) + 'static,
) -> CanvasPress<State> {
    CanvasPress {
        paint: Rc::new(paint),
        on_press: Box::new(move |app, (local, size)| on_press(app, local, size)),
    }
}

// ---------------------------------------------------------------------------
// RichText: styled spans that flow and word-wrap together.
// ---------------------------------------------------------------------------

/// One styled run of a [`RichText`]: a substring drawn in a particular face
/// ([`FontId`] — bold/italic/monospace are registered faces of the run's
/// [`crate::FontManager`]) and colour. The building block for rich
/// text and markdown — a paragraph is a sequence of these.
#[derive(Clone, PartialEq)]
pub struct TextSpan {
    pub text: String,
    pub font: FontId,
    pub color: Color,
}

/// A styled run: `text` drawn in `font` (a registered face — e.g. bold, italic,
/// monospace) and `color`. See [`TextSpan`].
pub fn span(text: impl Into<String>, font: FontId, color: Color) -> TextSpan {
    TextSpan {
        text: text.into(),
        font,
        color,
    }
}

/// A word-wrapped segment placed by [`RichTextElement::layout`]: the word, its
/// face/colour, and its position local to the element's top-left.
struct Placed {
    text: String,
    font: FontId,
    color: Color,
    pos: Vec2,
}

/// The retained element of a [`RichText`]: lays its [`TextSpan`]s out as
/// word-wrapped lines (each word measured in its own face, so mixed faces flow
/// together) and paints each segment in its face and colour.
pub struct RichTextElement {
    id: Id,
    spans: Vec<TextSpan>,
    placed: Vec<Placed>,
    line_h: f32,
    /// The `(available.x, font.scale())` the retained `placed`/`size` were wrapped
    /// for; gates re-wrapping (word-wrap is O(glyphs)). `None` after a span change
    /// (set on rebuild) forces the next layout to re-wrap.
    wrapped_for: Option<(f32, f32)>,
    /// Test instrumentation: how many word-wraps ran, so a test can prove the gate
    /// skips the redundant re-wrap on an idle relayout.
    #[cfg(test)]
    wraps: usize,
    origin: Vec2,
    size: Vec2,
}

impl RichTextElement {
    /// Greedy word-wrap of the spans into `max_w`, filling `placed`/`line_h` and
    /// returning the line count. A `\n` in a span forces a break; runs of spaces
    /// collapse.
    fn wrap(&mut self, font: &Font, max_w: f32) -> usize {
        #[cfg(test)]
        {
            self.wraps += 1;
        }
        // One uniform line height across the paragraph: the tallest face used.
        self.line_h = self
            .spans
            .iter()
            .map(|s| font.line_height_face(s.font))
            .fold(font.line_height(), f32::max);
        self.placed.clear();
        let mut x = 0.0;
        let mut line = 0usize;
        let mut at_line_start = true;
        for span in &self.spans {
            for (segment_index, part) in span.text.split('\n').enumerate() {
                if segment_index > 0 {
                    // A hard newline within the span.
                    line += 1;
                    x = 0.0;
                    at_line_start = true;
                }
                for word in part.split(' ').filter(|w| !w.is_empty()) {
                    let word_w = font.measure_face(span.font, word);
                    let sep = if at_line_start {
                        0.0
                    } else {
                        font.measure_face(span.font, " ")
                    };
                    if !at_line_start && x + sep + word_w > max_w {
                        // Wrap: the inter-word space is dropped at the break; the
                        // wrapped word lands at the new line's start (`x == 0`).
                        line += 1;
                        x = 0.0;
                    } else {
                        x += sep;
                    }
                    self.placed.push(Placed {
                        text: word.to_string(),
                        font: span.font,
                        color: span.color,
                        pos: Vec2::new(x, line as f32 * self.line_h),
                    });
                    x += word_w;
                    // The next word on this line needs a leading space.
                    at_line_start = false;
                }
            }
        }
        line + 1
    }
}

impl Element for RichTextElement {
    fn id(&self) -> Id {
        self.id
    }
    fn size(&self) -> Vec2 {
        self.size
    }
    fn layout(&mut self, font: &Font, available: Vec2) -> Vec2 {
        // Re-wrap only when the width or bake scale changed, or a rebuild cleared
        // `wrapped_for` (a span change) — not every frame. The wrapped `placed`/`size`
        // persist, so a static paragraph (e.g. a chat message) wraps once.
        let key = (available.x, font.scale());
        if self.wrapped_for != Some(key) {
            let max_w = (available.x - 2.0 * PAD).max(0.0);
            let lines = self.wrap(font, max_w);
            self.size = Vec2::new(available.x, lines as f32 * self.line_h + 2.0 * FIELD_PAD_Y);
            self.wrapped_for = Some(key);
        }
        self.size
    }
    fn place(&mut self, origin: Vec2) {
        self.origin = origin;
    }
    fn hit(&self, _point: Vec2, _path: &mut Vec<Id>) -> bool {
        // Presentational — not a hit target (like a label).
        false
    }
    fn paint(&self, font: &Font, list: &mut DrawList) {
        let left = self.origin.x + PAD;
        let top = self.origin.y + FIELD_PAD_Y;
        for placed in &self.placed {
            font.draw_text_face(
                list,
                placed.font,
                &placed.text,
                left + placed.pos.x,
                top + placed.pos.y + font.ascent_face(placed.font),
                placed.color,
            );
        }
    }
    element_as_any!();
}

/// Word-wrapped **rich text**: a sequence of styled [`TextSpan`]s (each in its
/// own face and colour) that flow together across lines, sized to its content
/// at the available width. Presentational (no input); the basis for the
/// `markdown` renderer. Build with [`rich_text`]/[`span`].
pub struct RichText {
    spans: Vec<TextSpan>,
}

impl<State: 'static> View<State> for RichText {
    type Element = RichTextElement;
    type ViewState = ();

    fn build(&self, cx: &mut Cx) -> (Id, Self::ViewState, Self::Element) {
        let id = cx.alloc_id();
        (
            id,
            (),
            RichTextElement {
                id,
                spans: self.spans.clone(),
                placed: Vec::new(),
                line_h: 0.0,
                wrapped_for: None,
                #[cfg(test)]
                wraps: 0,
                origin: Vec2::ZERO,
                size: Vec2::ZERO,
            },
        )
    }

    fn rebuild(
        &self,
        _cx: &mut Cx,
        prev: &Self,
        _id: &mut Id,
        _view_state: &mut Self::ViewState,
        element: &mut Self::Element,
    ) {
        if self.spans != prev.spans {
            element.spans = self.spans.clone();
            element.wrapped_for = None; // content changed → re-wrap next layout
        }
    }

    fn message(
        &self,
        _id_path: &[Id],
        _view_state: &mut Self::ViewState,
        _event: Event,
        _app: &mut State,
    ) {
    }
}

/// Word-wrapped rich text from styled [`TextSpan`]s — see [`RichText`]. Each
/// span draws in its face ([`FontId`]) and colour; they flow across lines.
pub fn rich_text(spans: Vec<TextSpan>) -> RichText {
    RichText { spans }
}

// ---------------------------------------------------------------------------
// Incrementality: `Memoize` gates a subtree's rebuild on its input.
// ---------------------------------------------------------------------------

/// Skips rebuilding a subtree whose input is unchanged. `data` is what the subtree
/// depends on (cheap to hold and compare — a revision counter, an id, an `Rc`'s
/// ptr); `view_fn(&data)` runs **only** when `data` differs from last frame,
/// otherwise the retained element/view-state stand and the rebuild is one
/// `PartialEq`. So a body memoized on its row-revision is not reconstructed (its
/// boxed callbacks aren't reallocated, its tree isn't re-diffed) even as the root
/// rebuilds. **Contract:** `view_fn` must be a pure function of `data` (anything
/// else it reads goes stale while memoized). The built child view stays in the
/// view-state so events still route through it.
pub struct Memoize<Data, ViewFn> {
    data: Data,
    view_fn: ViewFn,
}

impl<State, Data, V, ViewFn> View<State> for Memoize<Data, ViewFn>
where
    State: 'static,
    Data: PartialEq + 'static,
    V: View<State>,
    ViewFn: Fn(&Data) -> V + 'static,
{
    type Element = V::Element;
    /// The built child view (so events route without re-running `view_fn`) and
    /// its own retained state.
    type ViewState = (V, V::ViewState);

    fn build(&self, cx: &mut Cx) -> (Id, Self::ViewState, Self::Element) {
        let child = (self.view_fn)(&self.data);
        let (id, child_state, element) = child.build(cx);
        (id, (child, child_state), element)
    }

    fn rebuild(
        &self,
        cx: &mut Cx,
        prev: &Self,
        id: &mut Id,
        view_state: &mut Self::ViewState,
        element: &mut Self::Element,
    ) {
        let (child_view, child_state) = view_state;
        if self.data == prev.data {
            // Memoized: identical input → the subtree is unchanged. Skip the
            // reconstruction *and* the diff; the retained element stands.
            return;
        }
        // Input changed: reconstruct the subtree and diff it against the kept one.
        let next_child = (self.view_fn)(&self.data);
        next_child.rebuild(cx, child_view, id, child_state, element);
        *child_view = next_child;
    }

    fn message(
        &self,
        id_path: &[Id],
        view_state: &mut Self::ViewState,
        event: Event,
        app: &mut State,
    ) {
        let (child_view, child_state) = view_state;
        child_view.message(id_path, child_state, event, app);
    }
}

/// Memoizes the subtree `view_fn(&data)` on `data`: it rebuilds only when `data`
/// changes (by [`PartialEq`]). See [`Memoize`] for the purity contract.
pub fn memoize<Data, V, ViewFn>(data: Data, view_fn: ViewFn) -> Memoize<Data, ViewFn>
where
    Data: PartialEq + 'static,
    ViewFn: Fn(&Data) -> V,
{
    Memoize { data, view_fn }
}

// ---------------------------------------------------------------------------
// Type erasure (`AnyView`) + dynamic children.
// ---------------------------------------------------------------------------

/// The element of a type-erased view ([`AnyView`]): a wrapper whose
/// [`as_any`](Element::as_any) returns *itself*, so a parent storing children as
/// `Box<dyn Element>` and recovering each by `downcast` round-trips an erased
/// child. A bare `Box<dyn Element>` couldn't (its `as_any` delegates to the
/// innermost element, so a double box is indistinguishable from the inner one).
/// Otherwise transparent — delegates to the inner element.
pub struct AnyElement(Box<dyn Element>);

impl Element for AnyElement {
    #[cfg(test)]
    fn inner_element(&self) -> Option<&dyn Element> {
        Some(self.0.as_ref())
    }
    fn id(&self) -> Id {
        self.0.id()
    }
    fn size(&self) -> Vec2 {
        self.0.size()
    }
    fn flex(&self) -> bool {
        // Forward flexibility, so a `flex(..).boxed()` / `spacer().boxed()` child is
        // still treated as flexible by its parent stack.
        self.0.flex()
    }
    fn layout(&mut self, font: &Font, available: Vec2) -> Vec2 {
        self.0.layout(font, available)
    }
    fn place(&mut self, origin: Vec2) {
        self.0.place(origin);
    }
    fn paint(&self, font: &Font, list: &mut DrawList) {
        self.0.paint(font, list);
    }
    fn hit(&self, point: Vec2, path: &mut Vec<Id>) -> bool {
        self.0.hit(point, path)
    }
    fn on_pointer(&mut self, input: &PointerInput, cx: &mut EventCx) -> Handled {
        self.0.on_pointer(input, cx)
    }
    fn clear_hover(&mut self) {
        self.0.clear_hover();
    }
    fn animate(&mut self, dt: f32, cx: &mut EventCx) {
        self.0.animate(dt, cx);
    }
    fn on_key(
        &mut self,
        focus: Option<Id>,
        keys: &Keys,
        typed: &str,
        clipboard: &mut dyn Clipboard,
        cx: &mut EventCx,
    ) -> bool {
        self.0.on_key(focus, keys, typed, clipboard, cx)
    }
    fn accepts_focus(&self) -> bool {
        self.0.accepts_focus()
    }
    fn collect_focusables(&self, out: &mut Vec<Id>) {
        self.0.collect_focusables(out);
    }
    element_as_any!();
    fn window_hints(&self) -> WindowHints {
        self.0.window_hints()
    }
}

/// Recovers a child element's concrete type `E` from the `Box<dyn Element>` a
/// parent sequence stores it in — the inverse of the `Box::new(element)` at
/// build. The element type is stable across rebuilds (positional reconcile), so
/// a miss is a bug, not a recoverable state.
fn element_mut<E: Element>(boxed: &mut Box<dyn Element>) -> &mut E {
    boxed
        .as_any_mut()
        .downcast_mut::<E>()
        .expect("a child keeps its element type across rebuilds")
}

/// A type-erased [`View`]: `Box<dyn AnyView<State>>` is itself a `View<State>`, so
/// views of differing concrete types compose in one collection (a dynamic list)
/// and a [`Widget`] can return `Box<dyn AnyView<Self>>` from `view()` without
/// naming the (often unnameable) concrete type. The erased element is
/// [`AnyElement`], the view-state `Box<dyn Any>`; `dyn_rebuild` recovers the
/// concrete types by downcast — the sanctioned dynamic boundary over the static
/// core.
pub trait AnyView<State> {
    fn dyn_build(&self, cx: &mut Cx) -> (Id, Box<dyn Any>, AnyElement);
    fn dyn_rebuild(
        &self,
        cx: &mut Cx,
        prev: &dyn AnyView<State>,
        id: &mut Id,
        view_state: &mut Box<dyn Any>,
        element: &mut AnyElement,
    );
    fn dyn_message(
        &self,
        id_path: &[Id],
        view_state: &mut Box<dyn Any>,
        event: Event,
        app: &mut State,
    );
    fn as_any(&self) -> &dyn Any;
}

impl<State, V> AnyView<State> for V
where
    V: View<State>,
    V::ViewState: 'static,
{
    fn dyn_build(&self, cx: &mut Cx) -> (Id, Box<dyn Any>, AnyElement) {
        let (id, view_state, element) = self.build(cx);
        (id, Box::new(view_state), AnyElement(Box::new(element)))
    }

    fn dyn_rebuild(
        &self,
        cx: &mut Cx,
        prev: &dyn AnyView<State>,
        id: &mut Id,
        view_state: &mut Box<dyn Any>,
        element: &mut AnyElement,
    ) {
        // Same concrete view type as last frame → diff in place; a changed type
        // rebuilds from scratch. (In a positional `Vec` the slot is fixed; a
        // reordering list uses [`keyed`] so an element moves to its key's slot.)
        if let (Some(prev), Some(view_state), Some(element)) = (
            prev.as_any().downcast_ref::<V>(),
            view_state.downcast_mut::<V::ViewState>(),
            element.0.as_any_mut().downcast_mut::<V::Element>(),
        ) {
            self.rebuild(cx, prev, id, view_state, element);
        } else {
            let (new_id, new_view_state, new_element) = self.build(cx);
            *id = new_id;
            *view_state = Box::new(new_view_state);
            *element = AnyElement(Box::new(new_element));
        }
    }

    fn dyn_message(
        &self,
        id_path: &[Id],
        view_state: &mut Box<dyn Any>,
        event: Event,
        app: &mut State,
    ) {
        if let Some(view_state) = view_state.downcast_mut::<V::ViewState>() {
            self.message(id_path, view_state, event, app);
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl<State: 'static> View<State> for Box<dyn AnyView<State>> {
    type Element = AnyElement;
    type ViewState = Box<dyn Any>;

    fn build(&self, cx: &mut Cx) -> (Id, Self::ViewState, Self::Element) {
        (**self).dyn_build(cx)
    }

    fn rebuild(
        &self,
        cx: &mut Cx,
        prev: &Self,
        id: &mut Id,
        view_state: &mut Self::ViewState,
        element: &mut Self::Element,
    ) {
        (**self).dyn_rebuild(cx, prev.as_ref(), id, view_state, element);
    }

    fn message(
        &self,
        id_path: &[Id],
        view_state: &mut Self::ViewState,
        event: Event,
        app: &mut State,
    ) {
        (**self).dyn_message(id_path, view_state, event, app);
    }
}

/// `ViewSequence` for a runtime-length `Vec` of children — a dynamic list sized by
/// business logic (rows, a chat log). A **homogeneous** `Vec<V>` needs **no per-row
/// boxing**: rows stay concrete `V` and the view-state is `Vec<(Id, V::ViewState)>`.
/// A **heterogeneous** list makes each row a [`Box<dyn AnyView>`](AnyView) (itself
/// a `View`), so `Vec<Box<dyn AnyView>>` is the same impl — boxing only what
/// varies. Reconciles positionally (diff the common prefix, build the new tail,
/// drop the removed tail) — right for append/truncate. For a list that reorders or
/// inserts/removes in the middle, wrap it in [`keyed`] to move elements by key.
impl<State: 'static, V: View<State>> ViewSequence<State> for Vec<V>
where
    V::ViewState: 'static,
{
    type ViewState = Vec<(Id, V::ViewState)>;

    fn build(&self, cx: &mut Cx) -> (Self::ViewState, Vec<Box<dyn Element>>) {
        let mut view_state = Vec::with_capacity(self.len());
        let mut elements = Vec::with_capacity(self.len());
        for view in self {
            let (id, state, element) = view.build(cx);
            view_state.push((id, state));
            elements.push(Box::new(element) as Box<dyn Element>);
        }
        (view_state, elements)
    }

    fn rebuild(
        &self,
        cx: &mut Cx,
        prev: &Self,
        view_state: &mut Self::ViewState,
        elements: &mut Vec<Box<dyn Element>>,
    ) {
        view_state.truncate(self.len());
        elements.truncate(self.len());
        for (index, view) in self.iter().enumerate() {
            if index < prev.len() {
                let (id, state) = &mut view_state[index];
                view.rebuild(
                    cx,
                    &prev[index],
                    id,
                    state,
                    element_mut::<V::Element>(&mut elements[index]),
                );
            } else {
                let (id, state, element) = view.build(cx);
                view_state.push((id, state));
                elements.push(Box::new(element));
            }
        }
    }

    fn message(
        &self,
        id_path: &[Id],
        view_state: &mut Self::ViewState,
        event: Event,
        app: &mut State,
    ) {
        let Some((first, rest)) = id_path.split_first() else {
            return;
        };
        for index in 0..self.len().min(view_state.len()) {
            if *first == view_state[index].0 {
                self[index].message(rest, &mut view_state[index].1, event, app);
                return;
            }
        }
    }
}

/// A **keyed** child sequence for [`column`](fn@column)/[`row`]: each child carries
/// a stable key, so a reorder, insertion or removal **moves** the matching retained
/// element — and its element-only state (a scroll offset, a caret, an in-flight
/// animation) — to its new slot, instead of rebuilding whatever sits at that index.
/// Prefer it over a plain `Vec` whenever the list reorders or inserts/removes
/// anywhere but the end; the plain `Vec`'s positional reconcile is right only for
/// append/truncate. Build with [`keyed`]. Keys must be unique (a duplicate's later
/// child is rebuilt fresh).
pub struct Keyed<K, V> {
    children: Vec<(K, V)>,
}

/// A [`Keyed`] child sequence from `(key, view)` pairs — see [`Keyed`].
pub fn keyed<K, V>(children: impl IntoIterator<Item = (K, V)>) -> Keyed<K, V> {
    Keyed {
        children: children.into_iter().collect(),
    }
}

impl<State, K, V> ViewSequence<State> for Keyed<K, V>
where
    State: 'static,
    K: Eq + std::hash::Hash + Clone + 'static,
    V: View<State>,
    V::ViewState: 'static,
{
    type ViewState = Vec<(K, Id, V::ViewState)>;

    fn build(&self, cx: &mut Cx) -> (Self::ViewState, Vec<Box<dyn Element>>) {
        let mut view_state = Vec::with_capacity(self.children.len());
        let mut elements = Vec::with_capacity(self.children.len());
        for (key, view) in &self.children {
            let (id, state, element) = view.build(cx);
            view_state.push((key.clone(), id, state));
            elements.push(Box::new(element) as Box<dyn Element>);
        }
        (view_state, elements)
    }

    fn rebuild(
        &self,
        cx: &mut Cx,
        prev: &Self,
        view_state: &mut Self::ViewState,
        elements: &mut Vec<Box<dyn Element>>,
    ) {
        // Map each previous key to its slot, then move the old states/elements out
        // (parallel to `prev.children`). Each new child reuses its key's slot —
        // rebuilt against the previous view there, so its element moves with the key
        // — or is built fresh; slots left untaken are removed children, dropped here.
        let slot_of: HashMap<&K, usize> = prev
            .children
            .iter()
            .enumerate()
            .map(|(i, (key, _))| (key, i))
            .collect();
        let mut old_states: Vec<Option<(Id, V::ViewState)>> = view_state
            .drain(..)
            .map(|(_, id, state)| Some((id, state)))
            .collect();
        let mut old_elements: Vec<Option<Box<dyn Element>>> =
            elements.drain(..).map(Some).collect();

        for (key, view) in &self.children {
            // The key's slot, if it exists and has not already been claimed (a
            // duplicate key claims it once, then falls through to a fresh build).
            let slot = slot_of
                .get(key)
                .copied()
                .filter(|&i| old_states.get(i).is_some_and(|s| s.is_some()));
            if let Some(i) = slot {
                let (mut id, mut state) = old_states[i].take().unwrap();
                let mut element = old_elements[i].take().unwrap();
                view.rebuild(
                    cx,
                    &prev.children[i].1,
                    &mut id,
                    &mut state,
                    element_mut::<V::Element>(&mut element),
                );
                view_state.push((key.clone(), id, state));
                elements.push(element);
            } else {
                let (id, state, element) = view.build(cx);
                view_state.push((key.clone(), id, state));
                elements.push(Box::new(element));
            }
        }
    }

    fn message(
        &self,
        id_path: &[Id],
        view_state: &mut Self::ViewState,
        event: Event,
        app: &mut State,
    ) {
        let Some((first, rest)) = id_path.split_first() else {
            return;
        };
        // Route by stored id — order-independent, so a reordered child still gets
        // its event (its id moved with it).
        if let Some(index) = view_state.iter().position(|(_, id, _)| *id == *first) {
            self.children[index]
                .1
                .message(rest, &mut view_state[index].2, event, app);
        }
    }
}

/// Type-erases `view` into a [`Box<dyn AnyView>`](AnyView) — for dynamic children
/// or an ergonomic `view()` return type that need not name the concrete view.
pub fn boxed<State, V>(view: V) -> Box<dyn AnyView<State>>
where
    V: View<State>,
    V::ViewState: 'static,
{
    Box::new(view)
}

// ---------------------------------------------------------------------------
// Layout container: a `Layout` places named `Panel`s (the three-entity model).
// ---------------------------------------------------------------------------

/// One placed panel inside a [`LayoutElement`]: the panel's name, its built
/// child element, the panel's slot in the layout's `panel_order` (its rect index
/// and back-to-front z), and the cell rect (layout-relative) last solved for it.
struct PanelSlot {
    name: String,
    element: Box<dyn Element>,
    /// Index in the layout's `panel_order` — the slot this panel's rect lands in
    /// after `solve_into`, and its back-to-front z (grid panels first, floating
    /// tail on top). `usize::MAX` when the layout never places the name (then the
    /// panel keeps a zero rect and renders nothing).
    z: usize,
    rect: Rect,
    /// Whether the pointer **passes through** this panel where its own content does
    /// not consume it — so a transparent overlay (a HUD over a 3D scene) routes its
    /// interactive children but lets the gaps reach the panel beneath. Default
    /// `false`: a panel occludes its whole cell (a press on its background is eaten).
    pass_through: bool,
}

/// A splitter drag in progress: which boundary, its drag axis, and the pointer's
/// origin-relative position along that axis as of the last applied step — so a
/// clamp the layout refuses is not banked and the strip stays under the pointer.
#[derive(Clone)]
struct SplitterDrag {
    id: usize,
    /// The boundary's resize axis — drives the cursor and which pointer coordinate
    /// moves it (via [`Axis::pick`]).
    axis: Axis,
    anchor: f32,
    /// Per-panel minimum sizes, captured once when the drag begins — the panels'
    /// content (and thus their mins) doesn't change during a pointer-only drag, so
    /// this avoids rebuilding the map (and re-walking every panel's `window_hints`)
    /// each held frame.
    min_sizes: HashMap<String, Vec2>,
}

/// The resize cursor for a splitter under the pointer: a `Horizontal` boundary (a
/// vertical strip dragged along x) is an east-west arrow; `Vertical` is north-south.
fn splitter_cursor(axis: Axis) -> CursorIcon {
    match axis {
        Axis::Horizontal => CursorIcon::ResizeEw,
        Axis::Vertical => CursorIcon::ResizeNs,
    }
}

/// The retained element of a [`LayoutView`]. It owns the grid [`Layout`]
/// (placement state — a splitter drag mutates it and persists across rebuilds)
/// and the panel elements, solving the grid to size and position each panel in
/// its cell. A `Panel` is just a name in the grid — it holds no element or state
/// of its own; the widget placed there does.
pub struct LayoutElement {
    id: Id,
    layout: Layout,
    /// The view-revision the retained `layout` was built for. A bump (a
    /// dock/undock) rebuilds the `Layout`; between bumps it is kept, so a
    /// dragged boundary survives.
    revision: u64,
    panels: Vec<PanelSlot>,
    /// Panel indices in back-to-front z-order (ascending [`PanelSlot::z`]): paint
    /// walks it forward (overlays last, on top), hit/pointer walk it backward
    /// (overlays first, occluding the grid beneath).
    z_order: Vec<usize>,
    // Reused scratch for `Layout::solve_into` (rects by panel order + splitter
    // grab strips).
    rects: Vec<Option<Rect>>,
    splitters: Vec<Splitter>,
    /// The splitter drag in progress, if any — retained across rebuilds, since a
    /// drag outlives the per-frame view diff.
    splitter_drag: Option<SplitterDrag>,
    /// The panel element holding a widget's pointer capture (a slider drag in
    /// that panel) — routing locks to it while held, so the drag survives the
    /// pointer leaving the panel. Cleared on release.
    captured_panel: Option<Id>,
    /// The `available` the grid was last solved for; with `layout_dirty` it gates
    /// re-solving — the grid distribution recomputes only when the region resizes
    /// or the layout mutates (a splitter drag), not every frame — the per-frame
    /// win for a deep grid.
    solved_for: Option<Vec2>,
    /// Set when a splitter drag mutates the layout, forcing the next solve.
    layout_dirty: bool,
    /// Test instrumentation: how many grid solves ran, so a test can prove the
    /// dirty gate skips the redundant re-solve.
    #[cfg(test)]
    solves: usize,
    origin: Vec2,
    size: Vec2,
}

impl LayoutElement {
    /// A panel's window-space cell rect (its layout-relative rect offset by the
    /// element's origin).
    fn cell(&self, slot: &PanelSlot) -> Rect {
        Rect::new(
            self.origin.x + slot.rect.x,
            self.origin.y + slot.rect.y,
            slot.rect.size.x,
            slot.rect.size.y,
        )
    }

    /// Whether `pos` (window-space) lands on a floating overlay — its panel sits
    /// in the order's floating tail. A floating overlay over a boundary occludes
    /// that boundary's grab strip, so a drag must not start under it.
    fn over_floating(&self, pos: Vec2) -> bool {
        let base = self.layout.floating_base();
        self.panels
            .iter()
            .any(|slot| slot.z >= base && self.cell(slot).contains(pos.x, pos.y))
    }
}

impl Element for LayoutElement {
    fn id(&self) -> Id {
        self.id
    }
    fn size(&self) -> Vec2 {
        self.size
    }
    fn layout(&mut self, font: &Font, available: Vec2) -> Vec2 {
        // Re-solve the grid only when the region changed or a drag mutated the
        // layout. Child views still lay out every pass — their content may have
        // changed on rebuild; wrap a static subtree in `Memoize` to skip it.
        if self.solved_for != Some(available) || self.layout_dirty {
            self.layout
                .solve_into(available, &mut self.rects, &mut self.splitters);
            for slot in &mut self.panels {
                slot.rect = self
                    .rects
                    .get(slot.z)
                    .copied()
                    .flatten()
                    .unwrap_or(Rect::new(0.0, 0.0, 0.0, 0.0));
            }
            self.solved_for = Some(available);
            self.layout_dirty = false;
            #[cfg(test)]
            {
                self.solves += 1;
            }
        }
        for slot in &mut self.panels {
            slot.element.layout(font, slot.rect.size);
        }
        self.size = available;
        self.size
    }
    fn place(&mut self, origin: Vec2) {
        self.origin = origin;
        for slot in &mut self.panels {
            slot.element
                .place(Vec2::new(origin.x + slot.rect.x, origin.y + slot.rect.y));
        }
    }
    fn paint(&self, font: &Font, list: &mut DrawList) {
        // Back-to-front: grid panels first, floating overlays last (on top).
        // Each panel is clipped to its cell, so overflow stays in its panel.
        let clip = list.clip();
        for &index in &self.z_order {
            let slot = &self.panels[index];
            let cell = self.cell(slot);
            let intersect = clip.intersect(&cell);
            if intersect.size.x > 0.0 && intersect.size.y > 0.0 {
                list.set_clip(cell);
                slot.element.paint(font, list);
            }
        }
        list.set_clip(clip);
    }
    fn hit(&self, point: Vec2, path: &mut Vec<Id>) -> bool {
        // Front-to-back: the first panel (topmost) whose cell holds the point and
        // whose content is hit wins. A miss on a normal panel's own background still
        // occludes (no fall-through to a panel behind); a [`pass_through`] overlay
        // instead lets the point fall through to the panel beneath it.
        for &index in self.z_order.iter().rev() {
            let slot = &self.panels[index];
            if self.cell(slot).contains(point.x, point.y) {
                if slot.element.hit(point, path) {
                    path.push(slot.element.id());
                    return true;
                }
                if !slot.pass_through {
                    return false;
                }
            }
        }
        false
    }
    fn on_pointer(&mut self, input: &PointerInput, cx: &mut EventCx) -> Handled {
        let local = Vec2::new(input.pos.x - self.origin.x, input.pos.y - self.origin.y);

        if !input.left_down {
            self.captured_panel = None;
        }

        // 0. A widget inside a panel captured the pointer (a slider drag): route
        //    there regardless of position until the button releases.
        if let Some(id) = self.captured_panel
            && let Some(index) = self.panels.iter().position(|slot| slot.element.id() == id)
        {
            let start = cx.events.len();
            let engaged = self.panels[index].element.on_pointer(input, cx);
            cx.prepend(start, id);
            return engaged;
        }

        // 1. An in-flight splitter drag owns the pointer until the button
        //    releases; each held frame moves the boundary by the pointer's travel
        //    since the last step (the clamp the layout refuses is not banked).
        if let Some(drag) = &mut self.splitter_drag {
            if input.left_down {
                let position = drag.axis.pick(local);
                let applied = self.layout.drag_splitter_with_min(
                    drag.id,
                    position - drag.anchor,
                    self.size,
                    &drag.min_sizes,
                );
                drag.anchor += applied;
                if applied != 0.0 {
                    self.layout_dirty = true;
                }
                cx.set_cursor(splitter_cursor(drag.axis));
                return Handled::Consumed;
            }
            self.splitter_drag = None;
        }

        // 2. A grab strip under the pointer (unless a floating overlay covers it):
        //    being over a strip engages the pointer (shields the panels), and a
        //    press starts a drag.
        if !self.over_floating(input.pos)
            && let Some(strip) = self
                .splitters
                .iter()
                .find(|strip| strip.rect.contains(local.x, local.y))
        {
            let (id, axis) = (strip.id, strip.axis);
            if input.pressed {
                // Capture the panel mins once, now — they're stable for the drag.
                let min_sizes = self
                    .panels
                    .iter()
                    .filter_map(|p| {
                        p.element
                            .window_hints()
                            .min
                            .map(|min| (p.name.clone(), min))
                    })
                    .collect();
                self.splitter_drag = Some(SplitterDrag {
                    id,
                    axis,
                    anchor: axis.pick(local),
                    min_sizes,
                });
            }
            cx.set_cursor(splitter_cursor(axis));
            return Handled::Consumed;
        }

        // 3. No chrome of our own under the pointer — drive the panels under it
        //    front-to-back, routing each one's drag/chrome and recording a capture a
        //    widget below requested. A normal panel occludes (stop after it,
        //    consumed or not); a `pass_through` overlay that does not consume lets
        //    the pointer fall through to the panel beneath (a HUD over a 3D scene).
        for i in (0..self.z_order.len()).rev() {
            let index = self.z_order[i];
            if !self
                .cell(&self.panels[index])
                .contains(input.pos.x, input.pos.y)
            {
                continue;
            }
            // The panel under the pointer is the keymap's scope context. Set it
            // before recursing, so a nested layout overrides with its deeper panel
            // (innermost wins); the panel that finally consumes sets it last.
            cx.scope = Some(Scope::new(self.panels[index].name.clone()));
            let panel_id = self.panels[index].element.id();
            let start = cx.events.len();
            let engaged = self.panels[index].element.on_pointer(input, cx);
            cx.prepend(start, panel_id);
            if cx.capture && self.captured_panel.is_none() {
                self.captured_panel = Some(panel_id);
            }
            if engaged == Handled::Consumed || !self.panels[index].pass_through {
                return engaged;
            }
            // A pass-through overlay that ignored: try the panel beneath.
        }
        Handled::Ignored
    }
    fn clear_hover(&mut self) {
        for slot in &mut self.panels {
            slot.element.clear_hover();
        }
    }
    fn animate(&mut self, dt: f32, cx: &mut EventCx) {
        for slot in &mut self.panels {
            slot.element.animate(dt, cx);
        }
    }
    fn on_key(
        &mut self,
        focus: Option<Id>,
        keys: &Keys,
        typed: &str,
        clipboard: &mut dyn Clipboard,
        cx: &mut EventCx,
    ) -> bool {
        let mut found = false;
        for slot in &mut self.panels {
            let start = cx.events.len();
            if slot.element.on_key(focus, keys, typed, clipboard, cx) {
                cx.prepend(start, slot.element.id());
                found = true;
            }
        }
        found
    }
    fn collect_focusables(&self, out: &mut Vec<Id>) {
        for slot in &self.panels {
            slot.element.collect_focusables(out);
        }
    }
    element_as_any!();
    fn window_hints(&self) -> WindowHints {
        // The window's min also honors each panel's content min, so a demanding
        // widget (e.g. a date picker's calendar) keeps the window wide enough.
        let content_min = |name: &str| {
            self.panels
                .iter()
                .find(|p| p.name == name)
                .and_then(|p| p.element.window_hints().min)
                .unwrap_or(Vec2::ZERO)
        };
        WindowHints {
            layout: Some(self.layout.clone()),
            initial: Some(self.layout.initial_size()),
            min: Some(self.layout.min_size_with(content_min)),
            preserve_min: false,
        }
    }
}

/// Panel indices sorted back-to-front by their layout z ([`PanelSlot::z`]): grid
/// panels (in template order) first, floating overlays last. Stable, so unplaced
/// panels (z `usize::MAX`) keep declaration order at the tail.
fn z_order_of(panels: &[PanelSlot]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..panels.len()).collect();
    order.sort_by_key(|&index| panels[index].z);
    order
}

/// A panel's index in the layout's `panel_order` — its slot in the solved rects
/// and its back-to-front z — or `usize::MAX` when the layout never places it.
fn z_of(layout: &Layout, name: &str) -> usize {
    layout
        .panel_order()
        .iter()
        .position(|placed| placed == name)
        .unwrap_or(usize::MAX)
}

/// A [`Layout`] placing named `Panel`s — the three-entity model. The grid
/// `Layout` (built by `build_layout`, retained) decides order and size; `panels`
/// are the per-name child views, type-erased (a heterogeneous name-keyed set). A
/// `Panel` is a virtual name only — the widget placed in it owns all state.
///
/// `revision` gates rebuilding the retained `Layout`: it stays put (so a dragged
/// splitter survives) until the revision changes, then `build_layout` re-runs —
/// runtime **docking** bumps it and adds/removes the panel (reconciled by name).
pub struct LayoutView<State> {
    build_layout: LayoutSource,
    revision: u64,
    /// Per-name child views; the `bool` is the panel's pass-through flag (see
    /// [`PanelSlot::pass_through`]).
    panels: Vec<(String, Box<dyn AnyView<State>>, bool)>,
}

/// How a [`LayoutView`] obtains its grid [`Layout`]. The common case is a fixed
/// builder run **once** and retained — a plain `fn` pointer, so re-emitting the
/// view every frame allocates nothing. Runtime docking keeps a boxed closure,
/// re-run only when the revision bumps.
enum LayoutSource {
    Fixed(fn() -> anyhow::Result<Layout>),
    Revised(Box<dyn Fn() -> anyhow::Result<Layout>>),
}

impl LayoutSource {
    fn build(&self) -> anyhow::Result<Layout> {
        match self {
            LayoutSource::Fixed(build) => build(),
            LayoutSource::Revised(build) => build(),
        }
    }
}

impl<State: 'static> View<State> for LayoutView<State> {
    type Element = LayoutElement;
    type ViewState = Vec<(Id, Box<dyn Any>)>;

    fn build(&self, cx: &mut Cx) -> (Id, Self::ViewState, Self::Element) {
        let id = cx.alloc_id();
        let layout = self.build_layout.build().expect("failed to build layout");
        let mut panels = Vec::with_capacity(self.panels.len());
        let mut view_state = Vec::with_capacity(self.panels.len());
        for (name, view, pass_through) in &self.panels {
            let (panel_id, panel_state, element) = view.build(cx);
            // The panel's slot in the order: where its rect lands and its z.
            let z = z_of(&layout, name);
            panels.push(PanelSlot {
                name: name.clone(),
                element: Box::new(element),
                z,
                rect: Rect::new(0.0, 0.0, 0.0, 0.0),
                pass_through: *pass_through,
            });
            view_state.push((panel_id, panel_state));
        }
        let z_order = z_order_of(&panels);
        (
            id,
            view_state,
            LayoutElement {
                id,
                layout,
                revision: self.revision,
                panels,
                z_order,
                rects: Vec::new(),
                splitters: Vec::new(),
                splitter_drag: None,
                captured_panel: None,
                solved_for: None,
                layout_dirty: false,
                #[cfg(test)]
                solves: 0,
                origin: Vec2::ZERO,
                size: Vec2::ZERO,
            },
        )
    }

    fn rebuild(
        &self,
        cx: &mut Cx,
        prev: &Self,
        _id: &mut Id,
        view_state: &mut Self::ViewState,
        element: &mut Self::Element,
    ) {
        // Structural change (a dock/undock): the revision bumped, so rebuild the
        // retained `Layout` and force a re-solve. Splitter drags reset — a
        // structural edit moves boundaries anyway. Between bumps the revision is
        // unchanged and the dragged `Layout` is kept.
        let structural = self.revision != element.revision;
        if structural {
            element.layout = self.build_layout.build().expect("failed to build layout");
            element.revision = self.revision;
            element.solved_for = None;
            element.layout_dirty = true;
            element.splitter_drag = None;
            element.captured_panel = None;
        }
        // Reconcile the panels **by name**: reuse a retained slot (rebuilding its
        // view in place), build a newly-docked panel, drop an undocked one. For a
        // stable set this matches one-to-one in order — a positional rebuild.
        let mut old_panels = std::mem::take(&mut element.panels);
        let mut old_state = std::mem::take(view_state);
        let mut set_changed = false;
        for (name, view, pass_through) in &self.panels {
            match old_panels.iter().position(|slot| slot.name == *name) {
                Some(pos) => {
                    let mut slot = old_panels.remove(pos);
                    slot.pass_through = *pass_through;
                    let (mut panel_id, mut panel_state) = old_state.remove(pos);
                    match prev.panels.iter().find(|(n, _, _)| n == name) {
                        Some((_, prev_view, _)) => view.rebuild(
                            cx,
                            prev_view,
                            &mut panel_id,
                            &mut panel_state,
                            element_mut(&mut slot.element),
                        ),
                        None => {
                            let (id, state, elem) = view.build(cx);
                            panel_id = id;
                            panel_state = state;
                            slot.element = Box::new(elem);
                        }
                    }
                    if structural {
                        slot.z = z_of(&element.layout, name);
                    }
                    element.panels.push(slot);
                    view_state.push((panel_id, panel_state));
                }
                None => {
                    set_changed = true;
                    let (panel_id, panel_state, elem) = view.build(cx);
                    element.panels.push(PanelSlot {
                        name: name.clone(),
                        element: Box::new(elem),
                        z: z_of(&element.layout, name),
                        rect: Rect::new(0.0, 0.0, 0.0, 0.0),
                        pass_through: *pass_through,
                    });
                    view_state.push((panel_id, panel_state));
                }
            }
        }
        // Anything left in `old_panels` is an undocked panel, dropped here.
        set_changed |= !old_panels.is_empty();
        if structural || set_changed {
            element.z_order = z_order_of(&element.panels);
        }
    }

    fn message(
        &self,
        id_path: &[Id],
        view_state: &mut Self::ViewState,
        event: Event,
        app: &mut State,
    ) {
        let Some((first, rest)) = id_path.split_first() else {
            return;
        };
        for index in 0..self.panels.len().min(view_state.len()) {
            if *first == view_state[index].0 {
                self.panels[index]
                    .1
                    .message(rest, &mut view_state[index].1, event, app);
                return;
            }
        }
    }
}

/// Builder for a [`LayoutView`]'s named panels: `panels().panel("main", view)…`.
/// The `bool` is the panel's pass-through flag (set by [`overlay`](Self::overlay)).
pub struct PanelSet<State> {
    items: Vec<(String, Box<dyn AnyView<State>>, bool)>,
}

impl<State: 'static> PanelSet<State> {
    /// Places `view` in the panel named `name`. The name must match one the grid
    /// `Layout` places; a panel the layout does not place renders nothing. The
    /// panel occludes its cell — a press on it never reaches a panel beneath.
    pub fn panel<V>(mut self, name: impl Into<String>, view: V) -> Self
    where
        V: View<State>,
        V::ViewState: 'static,
    {
        self.items.push((name.into(), view.boxed(), false));
        self
    }

    /// Places `view` as a **pass-through overlay** panel: its interactive children
    /// still handle the pointer, but a press where none of them consumes falls
    /// through to the panel beneath (a transparent HUD over a 3D scene). Pair with
    /// a floating layout slot to overlay another panel.
    pub fn overlay<V>(mut self, name: impl Into<String>, view: V) -> Self
    where
        V: View<State>,
        V::ViewState: 'static,
    {
        self.items.push((name.into(), view.boxed(), true));
        self
    }
}

/// Starts an empty [`PanelSet`] for [`layout_view`].
pub fn panels<State>() -> PanelSet<State> {
    PanelSet { items: Vec::new() }
}

/// A fixed [`Layout`] placing the named `panels` (each `Panel` a virtual name a
/// widget fills). `build_layout` is a stateless `fn` run **once** on first build
/// and retained, so re-emitting this view every frame allocates nothing. For a
/// runtime-changing layout (docking), see [`dynamic_layout_view`].
pub fn layout_view<State>(
    build_layout: fn() -> anyhow::Result<Layout>,
    panels: PanelSet<State>,
) -> LayoutView<State> {
    LayoutView {
        build_layout: LayoutSource::Fixed(build_layout),
        revision: 0,
        panels: panels.items,
    }
}

/// Like [`layout_view`], but the retained `Layout` is rebuilt from `build_layout`
/// whenever `revision` changes — for **runtime docking**: bump the revision (and
/// add/remove the panel in `panels`) from state to dock or undock. Between bumps
/// the dragged layout is kept, so splitter positions survive. `build_layout` may
/// capture the state the layout depends on.
pub fn dynamic_layout_view<State>(
    revision: u64,
    build_layout: impl Fn() -> anyhow::Result<Layout> + 'static,
    panels: PanelSet<State>,
) -> LayoutView<State> {
    LayoutView {
        build_layout: LayoutSource::Revised(Box::new(build_layout)),
        revision,
        panels: panels.items,
    }
}

// ---------------------------------------------------------------------------
// The user-facing component + the driver.
// ---------------------------------------------------------------------------

/// Host-side requests a [`Widget::tick`] can raise this frame. Stored on the
/// [`Host`] after the frame; the ephemeral [`UpdateCx`] that widgets see also
/// carries a [`FrameArena`](crate::FrameArena) handle for frame-local scratch.
#[derive(Default)]
struct FrameRequests {
    redraw: bool,
    redraw_after: Option<Duration>,
    pointer_lock: Option<bool>,
    fullscreen: Option<bool>,
    window_action: Option<WindowAction>,
    file_dialog: Option<FileDialogRequest>,
    screenshot: bool,
}

/// What a [`Widget::tick`] sees this frame: host requests (another frame, pointer
/// lock, fullscreen, …) plus the window's **frame-local** bump
/// [`arena`](Self::arena) for temp allocations (`Vec::new_in(cx.arena())`).
///
/// The arena is reset at the start of every frame — nothing allocated through it
/// may outlive `tick` / this frame. Long-lived draw data goes through
/// [`Alloc`](default_draw::Alloc) on the [`DrawList`], not here.
pub struct UpdateCx<'a> {
    requests: FrameRequests,
    arena: &'a crate::FrameArena,
}

impl<'a> UpdateCx<'a> {
    fn new(arena: &'a crate::FrameArena) -> Self {
        Self {
            requests: FrameRequests::default(),
            arena,
        }
    }

    /// Frame-scoped bump arena for this window — reset every frame. Use for
    /// scratch (`Vec::new_in(cx.arena())`); do not stash results past the frame.
    pub fn arena(&self) -> &'a crate::FrameArena {
        self.arena
    }

    /// Asks for another frame — the window keeps rendering while any widget does.
    pub fn request_redraw(&mut self) {
        self.requests.redraw = true;
    }
    /// Asks for one more frame *after* `after`, then idle — the on-demand,
    /// power-saving way to drive a fixed-cadence game step or a deferred task
    /// without rendering every frame ([`request_redraw`](Self::request_redraw)).
    /// The host wakes after the delay and ticks once; re-arm each tick to keep a
    /// steady cadence. The shortest request this frame wins.
    pub fn request_redraw_after(&mut self, after: Duration) {
        self.requests.redraw_after = Some(
            self.requests
                .redraw_after
                .map_or(after, |current| current.min(after)),
        );
    }
    /// Requests the pointer be locked (`true`, hidden + motion via
    /// [`Input::raw_motion`]) or released (`false`).
    pub fn set_pointer_lock(&mut self, locked: bool) {
        self.requests.pointer_lock = Some(locked);
    }
    /// Requests entering (`true`) or leaving (`false`) fullscreen.
    pub fn set_fullscreen(&mut self, fullscreen: bool) {
        self.requests.fullscreen = Some(fullscreen);
    }
    /// Requests a screenshot of the window.
    pub fn request_screenshot(&mut self) {
        self.requests.screenshot = true;
    }
    /// Requests a window action (close, minimize, maximize, move, resize).
    pub fn request_window_action(&mut self, action: WindowAction) {
        self.requests.window_action = Some(action);
    }
    /// Requests a file dialog.
    pub fn request_file_dialog(&mut self, options: FileDialogOptions) -> FileDialog {
        let dialog = FileDialog::new();
        self.requests.file_dialog = Some(FileDialogRequest {
            options,
            dialog: dialog.clone(),
        });
        dialog
    }
}

/// A component an app writes: it produces a [`View`] from its own state. The
/// view either draws (labels, buttons, a [`Canvas`]) or hosts a [`LayoutView`]
/// of nested panels — the same model recursing. `view(&self)` declares the UI
/// from the current state; `tick` advances per-frame logic before it.
pub trait Widget: Sized + 'static {
    type View: View<Self>;
    fn view(&self) -> Self::View;

    /// The per-frame logical update, run before each [`view`](Widget::view) with
    /// the full frame [`Input`] (`dt`, the raw key stream, the pointer,
    /// `raw_motion` while locked) — a game steps off `dt`/`keys`, an animation
    /// eases. Use `cx` to request another frame
    /// ([`request_redraw`](UpdateCx::request_redraw)), lock the pointer, go
    /// fullscreen, or allocate frame-local scratch via [`UpdateCx::arena`].
    /// Default: nothing.
    fn tick(&mut self, _input: &Input, _cx: &mut UpdateCx<'_>) {}

    /// A keymap command fired this frame, delivered by *name* (executing it is the
    /// app's job). Called after the focused element consumed its keys and before
    /// this frame's [`view`](Widget::view), so a mutation shows the same frame.
    /// Match the names installed via [`Shell::set_keymap`](crate::Shell::set_keymap).
    /// Default: nothing.
    fn command(&mut self, _command: &str) {}
}

/// Drives one root widget: it owns the widget, its committed view (for event
/// dispatch and as the `prev` to diff against) plus that view's retained state
/// and element tree. A reactive `Shell` holds one per window (built lazily by
/// [`ReactiveHost`]) and drives it with [`frame_clipboard`](Host::frame_clipboard).
pub(crate) struct Host<W: Widget> {
    widget: W,
    view: W::View,
    view_state: <W::View as View<W>>::ViewState,
    element: <W::View as View<W>>::Element,
    root_id: Id,
    cx: Cx,
    available: Vec2,
    /// Retained across frames and repainted in place, so the vertex/index/batch
    /// buffers keep capacity instead of reallocating (as `Shell` does its list).
    /// Allocates through the app-injected [`Alloc`], **not** the frame arena.
    list: DrawList,
    /// Frame-local bump arena (reset at the start of every frame). Widgets reach
    /// it via [`UpdateCx::arena`]; host scratch that does not hit `dyn Element`
    /// APIs can also allocate here.
    frame_arena: crate::FrameArena,
    /// What the last `frame`'s `tick` asked of the host (another
    /// frame, pointer-lock, fullscreen) — read back by the driver/Shell.
    update: FrameRequests,
    /// The element holding keyboard focus (a text field), if any — set by a press
    /// on a focusable, blurred by a press elsewhere or Escape, stepped by Tab.
    focus: Option<Id>,
    /// The cursor requested by the element under the pointer on the last frame
    /// (a splitter's resize arrow), default otherwise.
    cursor: CursorIcon,
    /// Whether a *caret-bearing* element (a text field) held focus on the last
    /// frame — what [`is_focused`](Self::is_focused) reports for the caret blink.
    /// An open drop-down holds focus but reads `false` (no caret to blink).
    caret_focus: bool,
    /// The window's keymap, when installed: dispatched each frame after the
    /// focused element consumed its keys, firing commands to the widget's
    /// [`command`](Widget::command) hook.
    keymap: Option<Keymap>,
    has_rendered: bool,
    prev_activity: bool,
    /// Reused hit-test / focus-ring scratch (cleared each use) — lives on the
    /// host so `dyn Element` methods that take `&mut Vec<Id>` need no allocator
    /// type parameter. Prefer [`frame_arena`](Self::frame_arena) for new
    /// frame-local work that does not cross that seam.
    scratch_ids: Vec<Id>,
}

impl<W: Widget> Host<W> {
    /// Builds the initial committed view/element trees from `widget`'s state.
    /// Global-allocator constructor used by the tests (production threads an
    /// [`Alloc`] through [`new_in`](Self::new_in)).
    #[cfg(test)]
    pub(crate) fn new(widget: W, font: &Font, available: Vec2) -> Self {
        Self::new_in(widget, font, available, Alloc::Global)
    }

    /// Like [`new`](Self::new), but the host's draw list allocates through `alloc`
    /// (the caller-controlled-allocation seam). Also owns a
    /// [`FrameArena`](crate::FrameArena) for per-frame scratch (widgets see it
    /// through [`UpdateCx::arena`]).
    pub(crate) fn new_in(widget: W, font: &Font, available: Vec2, alloc: Alloc) -> Self {
        let mut cx = Cx::new();
        let view = widget.view();
        let (root_id, view_state, mut element) = view.build(&mut cx);
        element.layout(font, available);
        element.place(Vec2::ZERO);
        Self {
            widget,
            view,
            view_state,
            element,
            root_id,
            cx,
            available,
            list: DrawList::new_in(alloc),
            // 64 KiB first block covers a typical idle frame without growing.
            frame_arena: crate::FrameArena::with_capacity(64 * 1024),
            update: FrameRequests::default(),
            focus: None,
            cursor: CursorIcon::default(),
            caret_focus: false,
            keymap: None,
            has_rendered: false,
            prev_activity: false,
            scratch_ids: Vec::new(),
        }
    }

    /// Installs (or replaces) the window's keymap — its commands reach the
    /// widget's [`command`](Widget::command) hook.
    pub(crate) fn set_keymap(&mut self, keymap: Keymap) {
        self.keymap = Some(keymap);
    }

    /// Mutable access to the installed keymap, for runtime additions
    /// ([`Keymap::add`](crate::keymap::Keymap::add)).
    pub(crate) fn keymap_mut(&mut self) -> Option<&mut Keymap> {
        self.keymap.as_mut()
    }

    /// Steps keyboard focus through the Tab ring (focusable ids in tree order):
    /// `forward` for Tab, else Shift+Tab. With no current focus, lands on the
    /// first (or last). A no-op with no focusables.
    fn step_focus(&mut self, forward: bool) {
        self.scratch_ids.clear();
        self.element.collect_focusables(&mut self.scratch_ids);
        if self.scratch_ids.is_empty() {
            return;
        }
        let next = match self
            .focus
            .and_then(|f| self.scratch_ids.iter().position(|&id| id == f))
        {
            Some(i) if forward => (i + 1) % self.scratch_ids.len(),
            Some(i) => (i + self.scratch_ids.len() - 1) % self.scratch_ids.len(),
            None if forward => 0,
            None => self.scratch_ids.len() - 1,
        };
        self.focus = Some(self.scratch_ids[next]);
    }

    /// Resolves a left click at `point` against the committed element tree (what
    /// is on screen), routes it by id-path to the widget's own state, then
    /// rebuilds the committed trees in place. A test driver — the live path
    /// routes clicks through [`frame`](Self::frame).
    #[cfg(test)]
    pub(crate) fn click(&mut self, point: Vec2, font: &Font) {
        self.dispatch_click(point);
        self.rebuild(font);
    }

    /// Routes a click at `point` (window-space) to the widget's own state by
    /// id-path against the committed tree. Does not rebuild — the caller decides
    /// whether the state change warrants a view diff.
    fn dispatch_click(&mut self, point: Vec2) {
        self.scratch_ids.clear();
        if self.element.hit(point, &mut self.scratch_ids) {
            self.scratch_ids.reverse();
            self.view.message(
                &self.scratch_ids,
                &mut self.view_state,
                Event::Click,
                &mut self.widget,
            );
        }
    }

    /// Routes the events an element emitted during pointer handling (a slider's
    /// new value) to the view callbacks, by the id-paths the recursion built.
    fn dispatch_events(&mut self, cx: &EventCx) {
        for (path, event) in &cx.events {
            let mut path = path.clone();
            path.reverse();
            self.view
                .message(&path, &mut self.view_state, event.clone(), &mut self.widget);
        }
    }

    /// Drives one frame of pointer interaction: chrome (a splitter) and widget
    /// drags (a slider, which emits value events) through the element tree, then
    /// a widget click if the pointer is not engaged. A drag or click changes
    /// state, so it rebuilds the view; an idle frame only re-lays-out (the dirty
    /// gate keeps it cheap). A test driver — the live path is [`frame`](Self::frame).
    #[cfg(test)]
    pub(crate) fn pointer(&mut self, input: PointerInput, font: &Font) {
        let mut cx = EventCx::new();
        let engaged = self.element.on_pointer(&input, &mut cx);
        let acted = !cx.events.is_empty();
        self.dispatch_events(&cx);
        if input.pressed && !engaged.is_consumed() {
            self.dispatch_click(input.pos);
            self.rebuild(font);
        } else if acted {
            self.rebuild(font);
        } else {
            self.element.layout(font, self.available);
            self.element.place(Vec2::ZERO);
        }
    }

    /// Rebuilds from the widget's *current* state, diffing against the committed
    /// view and updating the element tree in place. `view(&self)` reads the
    /// final state, so the painted output never depends on declaration order.
    fn rebuild(&mut self, font: &Font) {
        let next = self.widget.view();
        next.rebuild(
            &mut self.cx,
            &self.view,
            &mut self.root_id,
            &mut self.view_state,
            &mut self.element,
        );
        self.view = next;
        self.element.layout(font, self.available);
        self.element.place(Vec2::ZERO);
    }

    /// Re-lays-out and re-places the committed tree for a new available size.
    /// A test driver (for the dirty-gate test); the live path re-lays-out inside
    /// [`frame`](Self::frame).
    #[cfg(test)]
    pub(crate) fn relayout(&mut self, font: &Font, available: Vec2) {
        self.available = available;
        self.element.layout(font, available);
        self.element.place(Vec2::ZERO);
    }

    /// Drives one window frame: advance `tick`, route the pointer and keyboard,
    /// rebuild from the current state, and repaint into the retained list (mapping
    /// the windowing [`Input`] onto the reactive [`PointerInput`]). The tree
    /// sits at the window origin, so `input.pointer` is already in its coordinates.
    /// The shared body behind [`frame`](Self::frame)/[`frame_clipboard`](Self::frame_clipboard).
    fn frame_inner(
        &mut self,
        font: &Font,
        window: Vec2,
        input: &Input,
        clipboard: &mut dyn Clipboard,
    ) -> Option<&DrawList> {
        // Capture the resize *before* overwriting `available`, so skip_check below can see it
        // (otherwise `self.available == window` is trivially true and a pure-resize frame — a
        // configure with no pointer/key input — is wrongly skipped until the next input arrives).
        let resized = self.available != window;
        self.available = window;

        // Reclaim last frame's temp bump before any new scratch is taken. DrawList
        // is retained (its `Alloc`); only `frame_arena` is frame-scoped.
        self.frame_arena.reset();

        // Advance the per-frame logical update first, so this frame's `view`
        // reflects it (animation eased, a game stepped + steered off the keys).
        // `tick` asks the host for another frame / pointer-lock / fullscreen, and
        // may allocate frame-local scratch via `UpdateCx::arena`. The arena borrow
        // ends with this block so the rest of the frame can use `&mut self`.
        let mut update = {
            let mut cx = UpdateCx::new(&self.frame_arena);
            self.widget.tick(input, &mut cx);
            cx.requests
        };

        // Drive chrome (a splitter drag) and widget drags (a slider's value
        // events) against the on-screen tree.
        let mut cx = EventCx::new();
        cx.dt = input.dt; // a focused element advances its caret blink off this
        // Reset hover everywhere; the pointer pass below re-sets it on the element
        // under the cursor (elements the cursor left get no `on_pointer`).
        self.element.clear_hover();
        let engaged = self.element.on_pointer(
            &PointerInput {
                pos: input.pointer,
                left_down: input.left_down,
                pressed: input.click,
                wheel: input.scroll,
                alt: input.keys.alt(),
                ctrl: input.keys.ctrl(),
                shift: input.keys.shift(),
            },
            &mut cx,
        );
        // A press takes focus to the pressed focusable (a text field); with none it
        // blurs — unless an element under the pointer asked to keep focus (a
        // completion menu / toolbar clicked without stealing the field's focus).
        if input.click {
            self.focus = cx
                .focus_request
                .or(if cx.retain_focus { self.focus } else { None });
        }
        // Deliver this frame's keys to the focused element, which applies its
        // edits and marks the strokes it consumed (so the keymap below sees only
        // the leftovers).
        cx.consumed = vec![false; input.keys.events().len()];
        self.element
            .on_key(self.focus, &input.keys, &input.typed, clipboard, &mut cx);
        // Time-based animation pass: advance the whole tree by this frame's `dt` — not just
        // the focused element like `on_key` — so an unfocused animator (a smooth-scroll
        // viewport still easing) keeps moving. Each re-arms the next frame via
        // `request_redraw_after`, folded just below; once nothing re-arms, the loop idles.
        self.element.animate(cx.dt, &mut cx);
        // An element auto-focused itself during the key pass (a freshly-opened inline
        // editor taking focus on its first frame) — honour a focus request that didn't
        // come from a press. (A click already set focus above; idle frames request
        // nothing, so this only fires for the one-shot auto-focus.)
        if !input.click
            && let Some(id) = cx.focus_request
        {
            self.focus = Some(id);
        }
        // Escape blurs the keyboard focus — unless the focused element consumed it
        // (a text input clears its extra cursors first, blurring on a later press).
        if escape_press(&input.keys, &cx.consumed) {
            self.focus = None;
        }
        // A focused element asked to blur (a field committing an inline edit on Enter).
        if cx.blur_request {
            self.focus = None;
        }
        // A focused text field set this during the pass — drives the caret blink.
        self.caret_focus = cx.caret_focus;
        // Fold a focused element's animation request (the caret blink's next flip) into this frame's
        // timed redraw, so the loop wakes to flip the caret even with no input.
        if let Some(after) = cx.redraw_after {
            update.redraw_after = Some(
                update
                    .redraw_after
                    .map_or(after, |current| current.min(after)),
            );
        }
        // The cursor an element under the pointer asked for (a splitter's arrow).
        let new_cursor = cx.cursor.unwrap_or_default();
        // Route everything emitted (slider drags + text edits) to the callbacks.
        self.dispatch_events(&cx);
        if input.click && !engaged.is_consumed() {
            self.dispatch_click(input.pointer);
        }
        // Keymap: over the keys the focused element left unconsumed, fire app
        // commands (scoped to the context under the pointer; bare keys yield
        // while a field is focused). Skipped while a modal element captured the
        // keyboard (`cx.capture_keys` — an open drop-down owns it), which shadows
        // both the keymap and Tab below. Each fired command reaches the widget's
        // `command` hook before this frame's rebuild, so its effect shows the
        // same frame.
        let fired = match &mut self.keymap {
            Some(keymap) if !cx.key_capture => keymap.dispatch(
                &input.keys,
                &mut cx.consumed,
                self.focus.is_some(),
                cx.scope.as_ref(),
            ),
            _ => Vec::new(),
        };
        for command in &fired {
            self.widget.command(command);
        }
        // Tab steps the focus ring over the keys the keymap left (a user binding
        // on Tab outranks this); the move lands next frame. A modal capture shadows
        // it too.
        if !cx.key_capture
            && let Some(shift) = tab_press(&input.keys, &cx.consumed)
        {
            self.step_focus(!shift);
        }

        let skip_check = self.has_rendered
            && !self.prev_activity
            && !self.update.redraw
            && !input.click
            && input.scroll == Vec2::ZERO
            && !input.left_down
            && input.keys.events().is_empty()
            && input.typed.is_empty()
            && !resized
            && input.pointer_delta == Vec2::ZERO
            && input.raw_motion == Vec2::ZERO
            && !input.needs_redraw;

        let skip = skip_check
            && !update.redraw
            && cx.events.is_empty()
            && new_cursor == self.cursor
            && (cx.focus_request.is_none() || cx.focus_request == self.focus)
            && fired.is_empty();

        self.update = update;
        self.cursor = new_cursor;

        if skip {
            return None;
        }

        self.has_rendered = true;
        self.prev_activity =
            input.click || !input.keys.events().is_empty() || !input.typed.is_empty();

        // Re-run `view` from the current state (tick + edits + any click applied)
        // and repaint. `view(&self)` reads the final state, so output never
        // depends on declaration order; the layout dirty-gate keeps idle cheap.
        self.rebuild(font);
        self.list.clear();
        // The font carries the window's DPI scale; hand it to the draw list so
        // pixel-exact details (circle AA) stay crisp at any scale.
        self.list.set_scale(font.scale());
        self.element.paint(font, &mut self.list);
        self.list.finish();
        Some(&self.list)
    }

    /// Drives one window frame with no clipboard — copy/cut/paste in a text field
    /// are inert. A test driver; the live `Shell::reactive` path threads the
    /// platform clipboard through [`frame_clipboard`](Self::frame_clipboard).
    #[cfg(test)]
    pub(crate) fn frame(&mut self, font: &Font, window: Vec2, input: &Input) -> &DrawList {
        self.frame_inner(font, window, input, &mut NoClipboard);
        &self.list
    }

    /// Drives one window frame with the host's `clipboard`, so a text field's
    /// copy/cut/paste work — the `Shell::reactive` entry.
    pub(crate) fn frame_clipboard(
        &mut self,
        font: &Font,
        window: Vec2,
        input: &Input,
        clipboard: &mut dyn Clipboard,
    ) -> Option<&DrawList> {
        self.frame_inner(font, window, input, clipboard)
    }

    /// The list painted by the last frame (empty before the first) — for a
    /// driver that reads it separately from driving the frame.
    pub(crate) fn painted(&self) -> &DrawList {
        &self.list
    }

    /// Whether the last [`frame`](Self::frame) wants another (an animation or
    /// game loop in flight) — the driver keeps rendering while set.
    pub(crate) fn wants_redraw(&self) -> bool {
        self.update.redraw
    }

    /// The timed-redraw delay the last [`frame`](Self::frame) requested, if any.
    pub(crate) fn redraw_after(&self) -> Option<Duration> {
        self.update.redraw_after
    }

    /// The pointer-lock change the last [`frame`](Self::frame) requested, if any.
    pub(crate) fn pointer_lock_request(&self) -> Option<bool> {
        self.update.pointer_lock
    }

    /// The fullscreen change the last [`frame`](Self::frame) requested, if any.
    pub(crate) fn fullscreen_request(&self) -> Option<bool> {
        self.update.fullscreen
    }

    /// The frame-local arena (tests / diagnostics).
    #[cfg(test)]
    pub(crate) fn frame_arena(&self) -> &crate::FrameArena {
        &self.frame_arena
    }

    /// Whether a screenshot was requested on the last frame.
    pub(crate) fn screenshot_request(&self) -> bool {
        self.update.screenshot
    }

    /// The cursor the element under the pointer requested on the last
    /// [`frame`](Self::frame) (a splitter's resize arrow), default otherwise.
    pub(crate) fn cursor(&self) -> CursorIcon {
        self.cursor
    }

    /// Whether a caret-bearing element (a text field) held keyboard focus on the
    /// last [`frame`](Self::frame) — what the host blinks. An open drop-down
    /// holds focus but reports `false` (no caret), so the backends skip the
    /// blink wakeups.
    pub(crate) fn is_focused(&self) -> bool {
        self.caret_focus
    }

    /// The committed root element — for tests to inspect/hit-drive the tree.
    #[cfg(test)]
    pub(crate) fn root_element(&self) -> &dyn Element {
        &self.element
    }

    /// The committed widget — for tests to read back state.
    #[cfg(test)]
    pub(crate) fn widget(&self) -> &W {
        &self.widget
    }
}

/// A reactive root a [`Shell`](crate::shell::Shell) drives directly each frame — the
/// window loop runs the retained tree directly. Type-erased so
/// the non-generic `Shell` can
/// hold a [`Host`] of any widget. `frame` drives and repaints; `list` reads back
/// the painted list.
pub(crate) trait ReactiveRoot {
    fn frame(
        &mut self,
        font: &Font,
        window: Vec2,
        input: &Input,
        clipboard: &mut dyn Clipboard,
    ) -> bool;
    fn list(&self) -> &DrawList;
    /// Whether an animation or game loop in flight needs another frame.
    fn wants_redraw(&self) -> bool;
    /// A timed redraw a widget's `tick` requested this frame (wake once after the
    /// delay), if any.
    fn redraw_after(&self) -> Option<Duration>;
    /// A pointer-lock change a widget's `tick` requested this frame, if any.
    fn pointer_lock_request(&self) -> Option<bool>;
    /// A fullscreen change a widget's `tick` requested this frame, if any.
    fn fullscreen_request(&self) -> Option<bool>;
    /// A screenshot a widget's `tick` requested this frame.
    fn screenshot_request(&self) -> bool;
    /// A window action a widget's `tick` requested this frame, if any.
    fn window_action_request(&self) -> Option<WindowAction>;
    /// A file dialog a widget's `tick` requested this frame, if any.
    fn file_dialog_request(&mut self) -> Option<FileDialogRequest>;
    /// The cursor an element under the pointer requested (a splitter's resize
    /// arrow), default otherwise.
    fn cursor(&self) -> CursorIcon;
    /// Whether a caret-bearing element (a text field) holds keyboard focus —
    /// what drives the caret blink. `false` before the first frame.
    fn is_focused(&self) -> bool;
    /// Installs (or replaces) the window's keymap (held until the lazy `Host`
    /// is built, then dispatched each frame).
    fn set_keymap(&mut self, keymap: Keymap);
    /// Mutable access to the installed keymap, for runtime additions.
    fn keymap_mut(&mut self) -> Option<&mut Keymap>;
}

/// Hosts a reactive [`Widget`] as a [`Shell`](crate::shell::Shell)'s root,
/// building the [`Host`] lazily on the first frame — the backend creates the
/// font only at resume, after the shell is constructed, so construction defers
/// until a font is in hand.
struct ReactiveHost<W: Widget> {
    pending: Option<W>,
    /// A keymap installed before the lazy `Host` is built — moved into the host
    /// on the first frame.
    pending_keymap: Option<Keymap>,
    host: Option<Host<W>>,
    /// The allocator the lazily-built host's draw list uses — `Alloc::Global` unless
    /// the app injected one.
    alloc: Alloc,
}

impl<W: Widget> ReactiveRoot for ReactiveHost<W> {
    fn frame(
        &mut self,
        font: &Font,
        window: Vec2,
        input: &Input,
        clipboard: &mut dyn Clipboard,
    ) -> bool {
        let host = match &mut self.host {
            Some(host) => host,
            None => {
                let mut host = Host::new_in(
                    self.pending
                        .take()
                        .expect("the widget is present until the host is built"),
                    font,
                    window,
                    self.alloc.clone(),
                );
                if let Some(keymap) = self.pending_keymap.take() {
                    host.set_keymap(keymap);
                }
                self.host.insert(host)
            }
        };
        host.frame_clipboard(font, window, input, clipboard)
            .is_some()
    }

    fn list(&self) -> &DrawList {
        self.host
            .as_ref()
            .expect("frame runs before list within one Shell::frame")
            .painted()
    }

    fn wants_redraw(&self) -> bool {
        self.host.as_ref().is_some_and(Host::wants_redraw)
    }

    fn redraw_after(&self) -> Option<Duration> {
        self.host.as_ref().and_then(Host::redraw_after)
    }

    fn pointer_lock_request(&self) -> Option<bool> {
        self.host.as_ref().and_then(Host::pointer_lock_request)
    }

    fn fullscreen_request(&self) -> Option<bool> {
        self.host.as_ref().and_then(Host::fullscreen_request)
    }

    fn screenshot_request(&self) -> bool {
        self.host.as_ref().is_some_and(Host::screenshot_request)
    }

    fn window_action_request(&self) -> Option<WindowAction> {
        self.host.as_ref().and_then(|h| h.update.window_action)
    }

    fn file_dialog_request(&mut self) -> Option<FileDialogRequest> {
        self.host.as_mut().and_then(|h| h.update.file_dialog.take())
    }

    fn cursor(&self) -> CursorIcon {
        self.host
            .as_ref()
            .map_or_else(CursorIcon::default, Host::cursor)
    }

    fn is_focused(&self) -> bool {
        self.host.as_ref().is_some_and(Host::is_focused)
    }

    fn set_keymap(&mut self, keymap: Keymap) {
        match &mut self.host {
            Some(host) => host.set_keymap(keymap),
            None => self.pending_keymap = Some(keymap),
        }
    }

    fn keymap_mut(&mut self) -> Option<&mut Keymap> {
        match &mut self.host {
            Some(host) => host.keymap_mut(),
            None => self.pending_keymap.as_mut(),
        }
    }
}

pub(crate) fn reactive_root<W: Widget>(
    widget: W,
    alloc: Alloc,
) -> (Vec2, Vec2, Option<Layout>, Box<dyn ReactiveRoot>) {
    let mut cx = Cx::new();
    let view = widget.view();
    let (_, _, element) = view.build(&mut cx);
    let hints = element.window_hints();
    let initial_size = hints
        .initial
        .or_else(|| hints.layout.as_ref().map(|l| l.initial_size()))
        .unwrap_or(Vec2::new(1280.0, 720.0));
    let min_size = hints
        .min
        .or_else(|| hints.layout.as_ref().map(|l| l.min_size()))
        .unwrap_or(Vec2::ZERO);
    let layout = hints.layout;
    let host = ReactiveHost {
        pending: Some(widget),
        pending_keymap: None,
        host: None,
        alloc,
    };
    (initial_size, min_size, layout, Box::new(host))
}

#[cfg(test)]
fn peel(mut element: &dyn Element) -> &dyn Element {
    while let Some(child) = element.inner_element() {
        element = child;
    }
    element
}

// ---------------------------------------------------------------------------
// `Button` test fixture — a core-only intrinsic-sized clickable + focusable leaf.
//
// The styled `button` now lives in the `default-components` crate, which the core
// must not depend on. The core's own tests still need a concrete interactive leaf
// to exercise click routing, focus, the activation layer and rect probing, so they
// drive this behaviourally-identical stand-in (the same layout, hit-test,
// `Event::Click` routing and Space/Enter activation the styled button has). It
// lives here, not in `reactive_test`, so its rect-probe helpers can reach the
// private container fields (`ColumnElement::children`, etc.) and `peel`.
// ---------------------------------------------------------------------------

#[cfg(test)]
const BUTTON_EXTRA_HEIGHT: f32 = 8.0;

#[cfg(test)]
pub(crate) struct ButtonElement {
    id: Id,
    text: String,
    focused: bool,
    origin: Vec2,
    size: Vec2,
}

#[cfg(test)]
impl Element for ButtonElement {
    fn id(&self) -> Id {
        self.id
    }
    fn size(&self) -> Vec2 {
        self.size
    }
    fn layout(&mut self, font: &Font, _available: Vec2) -> Vec2 {
        self.size = Vec2::new(
            font.measure(&self.text) + 2.0 * PAD,
            font.line_height() + BUTTON_EXTRA_HEIGHT,
        );
        self.size
    }
    fn place(&mut self, origin: Vec2) {
        self.origin = origin;
    }
    fn paint(&self, font: &Font, list: &mut DrawList) {
        list.quad(Rect::at(self.origin, self.size), BUTTON_BG);
        let baseline = self.origin.y + BUTTON_EXTRA_HEIGHT / 2.0 + font.ascent();
        font.draw_text(list, &self.text, self.origin.x + PAD, baseline, BUTTON_INK);
        if self.focused {
            paint_focus_ring(list, self.origin, self.size);
        }
    }
    fn hit(&self, point: Vec2, _path: &mut Vec<Id>) -> bool {
        Rect::at(self.origin, self.size).contains(point.x, point.y)
    }
    fn accepts_focus(&self) -> bool {
        true
    }
    fn on_key(
        &mut self,
        focus: Option<Id>,
        keys: &Keys,
        _typed: &str,
        _clipboard: &mut dyn Clipboard,
        cx: &mut EventCx,
    ) -> bool {
        self.focused = activate_on_key(self.id, focus, keys, cx);
        self.focused
    }
    element_as_any!();
}

#[cfg(test)]
pub(crate) struct Button<State> {
    text: String,
    on_click: Box<dyn Fn(&mut State) + 'static>,
}

#[cfg(test)]
impl<State: 'static> View<State> for Button<State> {
    type Element = ButtonElement;
    type ViewState = ();

    fn build(&self, cx: &mut Cx) -> (Id, Self::ViewState, Self::Element) {
        let id = cx.alloc_id();
        (
            id,
            (),
            ButtonElement {
                id,
                text: self.text.clone(),
                focused: false,
                origin: Vec2::ZERO,
                size: Vec2::ZERO,
            },
        )
    }

    fn rebuild(
        &self,
        _cx: &mut Cx,
        prev: &Self,
        _id: &mut Id,
        _view_state: &mut Self::ViewState,
        element: &mut Self::Element,
    ) {
        if self.text != prev.text {
            element.text = self.text.clone();
        }
    }

    fn message(
        &self,
        id_path: &[Id],
        _view_state: &mut Self::ViewState,
        event: Event,
        app: &mut State,
    ) {
        if id_path.is_empty()
            && let Event::Click = event
        {
            (self.on_click)(app);
        }
    }
}

/// A clickable button test fixture labelled `text`, running `on_click` when
/// pressed — the core's stand-in for the styled `default_components::button`.
#[cfg(test)]
pub(crate) fn button<State>(
    text: impl Into<String>,
    on_click: impl Fn(&mut State) + 'static,
) -> Button<State> {
    Button {
        text: text.into(),
        on_click: Box::new(on_click),
    }
}

/// The laid-out rect of the first button fixture in a built element tree — for
/// driving a synthetic click at a known position.
#[cfg(test)]
pub(crate) fn first_button_rect(element: &dyn Element) -> Option<Rect> {
    let element = peel(element);
    if let Some(button) = element.as_any().downcast_ref::<ButtonElement>() {
        return Some(Rect::new(
            button.origin.x,
            button.origin.y,
            button.size.x,
            button.size.y,
        ));
    }
    if let Some(column) = element.as_any().downcast_ref::<ColumnElement>() {
        return column
            .children
            .iter()
            .find_map(|child| first_button_rect(child.as_ref()));
    }
    if let Some(layout) = element.as_any().downcast_ref::<LayoutElement>() {
        return layout
            .panels
            .iter()
            .find_map(|slot| first_button_rect(slot.element.as_ref()));
    }
    None
}

/// Every button-fixture rect in tree order — for tests driving clicks on more
/// than one (e.g. composed child widgets via [`Adapt`]).
#[cfg(test)]
pub(crate) fn button_rects(element: &dyn Element) -> Vec<Rect> {
    let mut out = Vec::new();
    collect_button_rects(element, &mut out);
    out
}

/// The ids of a column's direct children, in slot order — lets a test see that a
/// keyed reorder *moves* elements (their ids travel) rather than rebuilding slots.
#[cfg(test)]
pub(crate) fn child_ids(element: &dyn Element) -> Vec<Id> {
    let element = peel(element);
    element
        .as_any()
        .downcast_ref::<ColumnElement>()
        .map(|column| column.children.iter().map(|child| child.id()).collect())
        .unwrap_or_default()
}

#[cfg(test)]
fn collect_button_rects(element: &dyn Element, out: &mut Vec<Rect>) {
    let element = peel(element);
    if let Some(button) = element.as_any().downcast_ref::<ButtonElement>() {
        out.push(Rect::new(
            button.origin.x,
            button.origin.y,
            button.size.x,
            button.size.y,
        ));
    } else if let Some(column) = element.as_any().downcast_ref::<ColumnElement>() {
        for child in &column.children {
            collect_button_rects(child.as_ref(), out);
        }
    } else if let Some(layout) = element.as_any().downcast_ref::<LayoutElement>() {
        for slot in &layout.panels {
            collect_button_rects(slot.element.as_ref(), out);
        }
    } else if let Some(list) = element.as_any().downcast_ref::<VirtualTableElement>() {
        for (_, row) in &list.rows {
            collect_button_rects(row.as_ref(), out);
        }
    }
}

/// The text of the first label in a built element tree — what the
/// order-independence test reads back.
#[cfg(test)]
pub(crate) fn first_label_text(element: &dyn Element) -> Option<&str> {
    let element = peel(element);
    if let Some(label) = element.as_any().downcast_ref::<LabelElement>() {
        return Some(&label.text);
    }
    if let Some(column) = element.as_any().downcast_ref::<ColumnElement>() {
        return column
            .children
            .iter()
            .find_map(|child| first_label_text(child.as_ref()));
    }
    if let Some(layout) = element.as_any().downcast_ref::<LayoutElement>() {
        return layout
            .panels
            .iter()
            .find_map(|slot| first_label_text(slot.element.as_ref()));
    }
    None
}

/// The absolute row indices a [`VirtualTableElement`] has materialized (its
/// window), ascending — for asserting which rows a virtual table built.
#[cfg(test)]
pub(crate) fn virtual_table_indices(element: &dyn Element) -> Vec<usize> {
    element
        .as_any()
        .downcast_ref::<VirtualTableElement>()
        .map(|list| list.rows.iter().map(|(index, _)| *index).collect())
        .unwrap_or_default()
}

/// Every splitter grab strip's window-space rect, if `element` is a layout — for
/// a test to drive a synthetic drag at a known boundary. Empty for a non-layout
/// element or a layout with no draggable boundaries.
#[cfg(test)]
pub(crate) fn splitter_rects(element: &dyn Element) -> Vec<Rect> {
    let Some(layout) = peel(element).as_any().downcast_ref::<LayoutElement>() else {
        return Vec::new();
    };
    layout
        .splitters
        .iter()
        .map(|strip| {
            Rect::new(
                layout.origin.x + strip.rect.x,
                layout.origin.y + strip.rect.y,
                strip.rect.size.x,
                strip.rect.size.y,
            )
        })
        .collect()
}

/// How many grid solves a layout `element` has performed — a test reads it to
/// prove the dirty gate skips the redundant re-solve on an idle relayout.
#[cfg(test)]
pub(crate) fn layout_solves(element: &dyn Element) -> Option<usize> {
    peel(element)
        .as_any()
        .downcast_ref::<LayoutElement>()
        .map(|layout| layout.solves)
}

/// How many word-wraps a rich-text `element` has performed — a test reads it to
/// prove the gate skips the redundant re-wrap on an idle relayout.
#[cfg(test)]
pub(crate) fn rich_text_wraps(element: &dyn Element) -> Option<usize> {
    peel(element)
        .as_any()
        .downcast_ref::<RichTextElement>()
        .map(|rich| rich.wraps)
}

/// Extension trait for [`View`].
pub trait ViewExt<State>: View<State> + Sized {
    /// Type-erases `self` into a [`Box<dyn AnyView>`](AnyView) — for dynamic children
    /// or an ergonomic `view()` return type that need not name the concrete view.
    fn boxed(self) -> Box<dyn AnyView<State>>
    where
        Self::ViewState: 'static,
    {
        Box::new(self)
    }
}

impl<State, V: View<State>> ViewExt<State> for V {}
