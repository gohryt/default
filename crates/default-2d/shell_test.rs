use std::{
    any::Any,
    cell::{Cell, RefCell},
    rc::Rc,
};

use default_draw::{Color, DrawList, Rect, Vec2};
use default_host::Keymap;

use crate::{
    Clipboard, ClipboardItem, Input, KeyCode, KeyEvent, Keys, Phase,
    reactive::{
        AnyView, Cx, Element, Event, EventCx, Handled, Id, Label, PointerInput, UpdateCx, View,
        ViewExt, Widget, button, label,
    },
    shell::Shell,
    text::Font,
};

/// A clipboard stub for tests that don't exercise copy/paste.
struct NoClip;
impl Clipboard for NoClip {
    fn set(&mut self, _item: ClipboardItem) {}
}

/// Renders a 200×200 frame with no clipboard. Clones the shell's retained
/// list so tests can keep inspecting an owned snapshot.
fn frame(shell: &mut Shell, font: &Font, input: &Input) -> DrawList {
    shell.frame(
        font,
        Vec2::new(200.0, 200.0),
        input,
        &mut NoClip,
        &mut false,
    );
    shell.painted().clone()
}

fn click_at(x: f32, y: f32, click: bool) -> Input {
    Input {
        pointer: Vec2::new(x, y),
        click,
        ..Default::default()
    }
}

/// A reactive button driven directly by the shell: `Shell::frame` runs the
/// retained tree. The handler bumps a shared counter so the
/// test observes the routed click.
struct ReactiveButton {
    hits: Rc<Cell<u32>>,
}

impl Widget for ReactiveButton {
    type View = Box<dyn AnyView<ReactiveButton>>;
    fn view(&self) -> Self::View {
        button("go", |w: &mut ReactiveButton| {
            w.hits.set(w.hits.get() + 1);
        })
        .boxed()
    }
}

#[test]
fn a_reactive_shell_drives_the_tree_through_frame() {
    let font = Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let hits = Rc::new(Cell::new(0));
    let mut shell = Shell::reactive(ReactiveButton { hits: hits.clone() });

    // The first frame builds the lazy reactive `Host` (font now in hand) and
    // paints — a non-empty list.
    let list = frame(&mut shell, &font, &click_at(0.0, 0.0, false));
    assert!(!list.is_empty(), "the reactive shell rendered its tree");
    assert_eq!(hits.get(), 0, "hover without a press does not fire");

    // A press on the button (the full-window root sits at the window origin, so
    // there is no panel offset) routes through Shell::frame to the widget.
    frame(&mut shell, &font, &click_at(5.0, 10.0, true));
    assert_eq!(hits.get(), 1, "the press routed through the reactive shell");
}

/// A reactive widget whose `tick` asks the host to lock the pointer and go
/// fullscreen — the requests must reach the shell's backend-facing getters.
struct Locker;

impl Widget for Locker {
    type View = Label;
    fn view(&self) -> Self::View {
        label("locked", Color::rgb(1.0, 1.0, 1.0))
    }
    fn tick(&mut self, _input: &Input, cx: &mut UpdateCx) {
        cx.set_pointer_lock(true);
        cx.set_fullscreen(true);
    }
}

#[test]
fn a_reactive_tick_requests_pointer_lock_and_fullscreen() {
    let font = Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let mut shell = Shell::reactive(Locker);

    frame(&mut shell, &font, &Input::default());
    assert_eq!(
        shell.pointer_lock_request(),
        Some(true),
        "tick's pointer-lock reached the shell"
    );
    assert_eq!(
        shell.fullscreen_request(),
        Some(true),
        "tick's fullscreen reached the shell"
    );
}

/// A reactive widget with a focusable, editing-key-consuming cell that records the
/// keymap commands delivered to its `command` hook. A core-only stand-in for a text
/// field: like a field, once focused it marks `Ctrl+Z` (an editing key) consumed, so
/// the test can assert the keymap is shadowed on it — without depending on the
/// `default-components` crate the styled `field` now lives in.
struct CommandWidget {
    fired: Rc<RefCell<Vec<String>>>,
}

impl Widget for CommandWidget {
    type View = ConsumingField;
    fn view(&self) -> Self::View {
        ConsumingField
    }
    fn command(&mut self, command: &str) {
        self.fired.borrow_mut().push(command.to_string());
    }
}

struct ConsumingField;

impl View<CommandWidget> for ConsumingField {
    type Element = ConsumingFieldElement;
    type ViewState = ();
    fn build(&self, cx: &mut Cx) -> (Id, (), ConsumingFieldElement) {
        let id = cx.alloc_id();
        (
            id,
            (),
            ConsumingFieldElement {
                id,
                origin: Vec2::ZERO,
                size: Vec2::ZERO,
                focused: false,
            },
        )
    }
    fn rebuild(&self, _: &mut Cx, _: &Self, _: &mut Id, _: &mut (), _: &mut ConsumingFieldElement) {
    }
    fn message(&self, _: &[Id], _: &mut (), _: Event, _: &mut CommandWidget) {}
}

struct ConsumingFieldElement {
    id: Id,
    origin: Vec2,
    size: Vec2,
    focused: bool,
}

impl Element for ConsumingFieldElement {
    fn id(&self) -> Id {
        self.id
    }
    fn size(&self) -> Vec2 {
        self.size
    }
    fn layout(&mut self, font: &Font, available: Vec2) -> Vec2 {
        // Fill the width, one line tall — a press in the top row focuses it.
        self.size = Vec2::new(available.x, font.line_height());
        self.size
    }
    fn place(&mut self, origin: Vec2) {
        self.origin = origin;
    }
    fn paint(&self, _font: &Font, list: &mut DrawList) {
        list.quad(Rect::at(self.origin, self.size), Color::rgb(0.1, 0.1, 0.1));
    }
    fn hit(&self, _point: Vec2, _path: &mut Vec<Id>) -> bool {
        // Focus is taken in `on_pointer`; not routed as a click.
        false
    }
    fn accepts_focus(&self) -> bool {
        true
    }
    fn on_pointer(&mut self, input: &PointerInput, cx: &mut EventCx) -> Handled {
        if input.pressed && Rect::at(self.origin, self.size).contains(input.pos.x, input.pos.y) {
            cx.request_focus(self.id);
            return Handled::Consumed;
        }
        Handled::Ignored
    }
    fn on_key(
        &mut self,
        focus: Option<Id>,
        keys: &Keys,
        _typed: &str,
        _clipboard: &mut dyn Clipboard,
        cx: &mut EventCx,
    ) -> bool {
        self.focused = Some(self.id) == focus;
        if self.focused {
            cx.caret_focus = true;
            // Consume Ctrl+Z (an editing key — undo) so a keymap binding on the
            // same chord is shadowed while this cell is focused, exactly as a
            // real field shadows its editing keys.
            let ctrl = keys.ctrl();
            for (index, event) in keys.events().iter().enumerate() {
                if ctrl && event.code == KeyCode::Z {
                    cx.mark_consumed(index);
                }
            }
        }
        self.focused
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

fn ctrl_press(code: KeyCode) -> Input {
    Input {
        keys: Keys::synthesize(
            &[KeyCode::ControlLeft],
            vec![KeyEvent {
                code,
                logical: Some(code),
                phase: Phase::Down,
            }],
        ),
        ..Default::default()
    }
}

/// A keymap installed on a reactive shell fires command names to the widget's
/// `command` hook; a focused text field shadows a binding on its own editing
/// key (Ctrl+Z = undo), while a non-editing modifier binding still reaches it.
#[test]
fn a_keymap_fires_commands_through_the_reactive_shell() {
    let font = Font::system(&crate::text::TEST_DB, 16.0, 1.0)
        .expect("the test environment provides a system font");
    let fired = Rc::new(RefCell::new(Vec::new()));
    let mut shell = Shell::reactive(CommandWidget {
        fired: fired.clone(),
    });
    let mut keymap = Keymap::new();
    keymap.bind("ctrl+t", "test.fire").unwrap();
    keymap.bind("ctrl+z", "test.fire").unwrap();
    shell.set_keymap(keymap);

    // Unfocused: Ctrl+T fires its command to the widget's `command` hook.
    frame(&mut shell, &font, &ctrl_press(KeyCode::T));
    assert_eq!(
        *fired.borrow(),
        ["test.fire"],
        "the binding fired through the shell"
    );

    // Focus the field, then clear the log.
    frame(&mut shell, &font, &click_at(20.0, 10.0, true));
    fired.borrow_mut().clear();

    // Ctrl+Z is the field's undo — consumed, so the binding stays silent…
    frame(&mut shell, &font, &ctrl_press(KeyCode::Z));
    assert!(
        fired.borrow().is_empty(),
        "the focused field shadows Ctrl+Z"
    );

    // …while Ctrl+T (not an editing key) still reaches the keymap.
    frame(&mut shell, &font, &ctrl_press(KeyCode::T));
    assert_eq!(
        *fired.borrow(),
        ["test.fire"],
        "a non-editing binding still fires while focused"
    );
}
