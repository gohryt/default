use crate::{
    keymap::{Binding, Keymap, Scope},
    keys::{KeyCode, KeyEvent, KeySet, Keys, Phase},
};

/// A press of `code` (logical == physical, the latin keys these tests use).
fn down(code: KeyCode) -> KeyEvent {
    KeyEvent {
        code,
        logical: Some(code),
        phase: Phase::Down,
    }
}

/// A `Keys` with `held` down and one trigger `event`.
fn keys(held: &[KeyCode], event: KeyEvent) -> Keys {
    let mut set = KeySet::EMPTY;
    for &code in held {
        set.insert(code);
    }
    Keys {
        held: set,
        events: vec![event],
    }
}

/// Dispatches `event` with `held` keys down (unfocused, no panel under pointer).
fn fire(keymap: &mut Keymap, held: &[KeyCode], event: KeyEvent) -> Vec<String> {
    fire_ctx(keymap, held, event, false, None)
}

fn fire_ctx(
    keymap: &mut Keymap,
    held: &[KeyCode],
    event: KeyEvent,
    focused: bool,
    hovered: Option<&str>,
) -> Vec<String> {
    let keys = keys(held, event);
    let mut consumed = vec![false; keys.events().len()];
    let scope = hovered.map(Scope::new);
    keymap
        .dispatch(&keys, &mut consumed, focused, scope.as_ref())
        .iter()
        .map(|command| command.to_string())
        .collect()
}

#[test]
fn a_modifier_binding_matches_its_modifiers_exactly() {
    let mut keymap = Keymap::new();
    keymap.bind("ctrl+s", "file.save").unwrap();
    assert_eq!(
        fire(&mut keymap, &[KeyCode::ControlLeft], down(KeyCode::S)),
        ["file.save"]
    );
    assert_eq!(
        fire(&mut keymap, &[KeyCode::ControlRight], down(KeyCode::S)),
        ["file.save"],
        "either Control side fires it"
    );
    // The bare key, or an extra modifier, does not match (exact like VS Code).
    assert!(fire(&mut keymap, &[], down(KeyCode::S)).is_empty());
    assert!(
        fire(
            &mut keymap,
            &[KeyCode::ControlLeft, KeyCode::ShiftLeft],
            down(KeyCode::S)
        )
        .is_empty(),
        "Ctrl+Shift+S is a different binding from Ctrl+S"
    );
}

#[test]
fn any_held_key_can_be_the_modifier() {
    // "t+n": hold T, trigger N — no hardcoded modifier involved.
    let mut keymap = Keymap::new();
    keymap.bind("t+n", "tabs.next").unwrap();
    assert_eq!(
        fire(&mut keymap, &[KeyCode::T], down(KeyCode::N)),
        ["tabs.next"]
    );
    assert!(
        fire(&mut keymap, &[], down(KeyCode::N)).is_empty(),
        "without T held it does not fire"
    );
}

#[test]
fn a_later_binding_wins_and_an_empty_command_unbinds() {
    let mut keymap = Keymap::new();
    keymap.bind("ctrl+s", "file.save").unwrap();
    keymap.bind("ctrl+s", "file.save_as").unwrap();
    assert_eq!(
        fire(&mut keymap, &[KeyCode::ControlLeft], down(KeyCode::S)),
        ["file.save_as"],
        "the later binding shadows the earlier"
    );

    let mut keymap = Keymap::new();
    keymap.bind("ctrl+s", "file.save").unwrap();
    keymap.bind("ctrl+s", "").unwrap();
    let keys = keys(&[KeyCode::ControlLeft], down(KeyCode::S));
    let mut consumed = vec![false; keys.events().len()];
    let fired = keymap.dispatch(&keys, &mut consumed, false, None);
    assert!(fired.is_empty(), "the unbind fires nothing");
    assert!(consumed[0], "but still consumes the key");
}

#[test]
fn a_bare_key_yields_to_typing_while_focused() {
    let mut keymap = Keymap::new();
    keymap.bind("g", "tool.grab").unwrap();
    assert_eq!(
        fire_ctx(&mut keymap, &[], down(KeyCode::G), false, None),
        ["tool.grab"],
        "unfocused: the bare key fires"
    );
    assert!(
        fire_ctx(&mut keymap, &[], down(KeyCode::G), true, None).is_empty(),
        "focused: the bare key yields to typing"
    );
}

#[test]
fn a_ctrl_binding_stays_live_while_focused() {
    let mut keymap = Keymap::new();
    keymap.bind("ctrl+s", "file.save").unwrap();
    assert_eq!(
        fire_ctx(
            &mut keymap,
            &[KeyCode::ControlLeft],
            down(KeyCode::S),
            true,
            None
        ),
        ["file.save"],
        "Ctrl+S saves mid-edit"
    );
}

#[test]
fn while_focused_keeps_a_bare_binding_live() {
    let mut keymap = Keymap::new();
    keymap
        .add(Binding::new("h", "tool.hide").while_focused())
        .unwrap();
    assert_eq!(
        fire_ctx(&mut keymap, &[], down(KeyCode::H), true, None),
        ["tool.hide"],
        "an opted-in bare binding fires even while focused"
    );
}

#[test]
fn a_consumed_stroke_does_not_fire() {
    let mut keymap = Keymap::new();
    keymap.bind("ctrl+z", "scene.undo").unwrap();
    let keys = keys(&[KeyCode::ControlLeft], down(KeyCode::Z));
    // The focused field already acted on Ctrl+Z (its undo) and marked it.
    let mut consumed = vec![true; keys.events().len()];
    assert!(
        keymap.dispatch(&keys, &mut consumed, true, None).is_empty(),
        "the focused field shadows the binding"
    );
}

#[test]
fn a_panel_scoped_binding_needs_its_panel_under_the_pointer() {
    let mut keymap = Keymap::new();
    keymap
        .add(Binding::new("g", "viewport.grab").panel("viewport"))
        .unwrap();
    assert_eq!(
        fire_ctx(&mut keymap, &[], down(KeyCode::G), false, Some("viewport")),
        ["viewport.grab"]
    );
    assert!(
        fire_ctx(&mut keymap, &[], down(KeyCode::G), false, Some("inspector")).is_empty(),
        "the wrong panel does not fire it"
    );
    assert!(
        fire_ctx(&mut keymap, &[], down(KeyCode::G), false, None).is_empty(),
        "no panel under the pointer does not fire it"
    );
}

#[test]
fn a_more_specific_binding_wins() {
    // `t+n` (one held key) beats `n` (none) when T is held.
    let mut keymap = Keymap::new();
    keymap.bind("n", "global.n").unwrap();
    keymap.bind("t+n", "held.tn").unwrap();
    assert_eq!(
        fire(&mut keymap, &[KeyCode::T], down(KeyCode::N)),
        ["held.tn"],
        "more keys held = more specific"
    );
    assert_eq!(
        fire(&mut keymap, &[], down(KeyCode::N)),
        ["global.n"],
        "without T, the plain binding fires"
    );
}

#[test]
fn a_chord_fires_only_once_completed() {
    let mut keymap = Keymap::new();
    keymap.bind("ctrl+k ctrl+w", "panel.close_all").unwrap();

    // The prefix consumes its stroke and fires nothing yet.
    let keys = keys(&[KeyCode::ControlLeft], down(KeyCode::K));
    let mut consumed = vec![false; keys.events().len()];
    assert!(
        keymap
            .dispatch(&keys, &mut consumed, false, None)
            .is_empty()
    );
    assert!(consumed[0], "the prefix is consumed");

    // The continuation completes the chord (Ctrl still held).
    assert_eq!(
        fire(&mut keymap, &[KeyCode::ControlLeft], down(KeyCode::W)),
        ["panel.close_all"]
    );
}

#[test]
fn a_mistyped_chord_swallows_its_tail() {
    let mut keymap = Keymap::new();
    keymap.bind("ctrl+k ctrl+w", "panel.close_all").unwrap();
    keymap.bind("x", "tool.x").unwrap();

    // Start the chord…
    fire(&mut keymap, &[KeyCode::ControlLeft], down(KeyCode::K));
    // …then a key that does not continue it: the chord is abandoned and the
    // stray stroke is swallowed (it must not fire `tool.x` as a fresh press).
    assert!(
        fire(&mut keymap, &[], down(KeyCode::X)).is_empty(),
        "the mistyped tail fires nothing"
    );
    // The chord state is reset — a fresh `x` now fires normally.
    assert_eq!(fire(&mut keymap, &[], down(KeyCode::X)), ["tool.x"]);
}

#[cfg(feature = "json")]
#[test]
fn parses_a_keymap_from_json() {
    let keymap = Keymap::from_json(
        r#"[
            { "keys": "ctrl+z", "command": "scene.undo" },
            { "keys": "g", "command": "tool.grab", "panel": "viewport" }
        ]"#,
    );
    let mut keymap = keymap.unwrap();
    assert_eq!(
        fire(&mut keymap, &[KeyCode::ControlLeft], down(KeyCode::Z)),
        ["scene.undo"]
    );
    assert_eq!(
        fire_ctx(&mut keymap, &[], down(KeyCode::G), false, Some("viewport")),
        ["tool.grab"]
    );
}

#[cfg(feature = "json")]
#[test]
fn rejects_invalid_binding_syntax() {
    assert!(Keymap::from_json(r#"[{ "keys": "ctrl+??", "command": "x" }]"#).is_err());
}
