use crate::keys::{Chord, KeyCode, KeyEvent, KeySet, Keys, Phase, key};

fn ev(code: KeyCode, phase: Phase) -> KeyEvent {
    KeyEvent {
        code,
        logical: Some(code),
        phase,
    }
}

/// A `Keys` with `held` down and `events` this frame.
fn keys(held: &[KeyCode], events: Vec<KeyEvent>) -> Keys {
    let mut set = KeySet::EMPTY;
    for &code in held {
        set.insert(code);
    }
    Keys { held: set, events }
}

fn matches(chord: Chord, held: &[KeyCode], event: KeyEvent) -> bool {
    keys(held, vec![event]).chord(chord)
}

#[test]
fn keyset_membership_and_set_algebra() {
    let mut set = KeySet::EMPTY;
    set.insert(KeyCode::ControlLeft);
    set.insert(KeyCode::S);
    assert!(set.contains(KeyCode::S));
    assert!(!set.contains(KeyCode::T));
    let ctrl = KeySet::of(KeyCode::ControlLeft) | KeySet::of(KeyCode::ControlRight);
    assert!(
        set.intersects(ctrl),
        "left control is in the either-control group"
    );
    assert!(KeySet::of(KeyCode::S).subset_of(set));
    assert!(!KeySet::of(KeyCode::T).subset_of(set));
}

#[test]
fn a_held_key_acts_as_a_modifier() {
    // The user's case: hold T, press N — no hardcoded modifier involved.
    let chord = key(KeyCode::N).down().holding(KeyCode::T);
    assert!(matches(chord, &[KeyCode::T], ev(KeyCode::N, Phase::Down)));
    assert!(
        !matches(chord, &[], ev(KeyCode::N, Phase::Down)),
        "without T held it must not fire"
    );
    assert!(
        !matches(chord, &[KeyCode::T], ev(KeyCode::N, Phase::Up)),
        "the down trigger ignores the release edge"
    );
}

#[test]
fn tap_fires_on_release_with_a_held_modifier() {
    // "Ctrl held (not released), Tab pressed-and-released."
    let chord = key(KeyCode::Tab).tap().ctrl();
    assert!(matches(
        chord,
        &[KeyCode::ControlLeft],
        ev(KeyCode::Tab, Phase::Up)
    ));
    assert!(
        !matches(
            chord,
            &[KeyCode::ControlLeft],
            ev(KeyCode::Tab, Phase::Down)
        ),
        "tap waits for the release, not the press"
    );
    assert!(
        !matches(chord, &[], ev(KeyCode::Tab, Phase::Up)),
        "Ctrl must be held at the release"
    );
}

#[test]
fn ctrl_sugar_matches_either_side() {
    let chord = key(KeyCode::S).down().ctrl();
    assert!(matches(
        chord,
        &[KeyCode::ControlLeft],
        ev(KeyCode::S, Phase::Down)
    ));
    assert!(matches(
        chord,
        &[KeyCode::ControlRight],
        ev(KeyCode::S, Phase::Down)
    ));
    assert!(!matches(chord, &[], ev(KeyCode::S, Phase::Down)));
}

#[test]
fn exact_forbids_extra_modifiers() {
    let chord = key(KeyCode::W).down().exact();
    assert!(matches(chord, &[], ev(KeyCode::W, Phase::Down)), "W alone");
    assert!(
        !matches(chord, &[KeyCode::ShiftLeft], ev(KeyCode::W, Phase::Down)),
        "any extra held key breaks an exact match"
    );

    // Exact with a required hold: Ctrl+S but nothing else.
    let ctrl_s = key(KeyCode::S).down().ctrl().exact();
    assert!(matches(
        ctrl_s,
        &[KeyCode::ControlLeft],
        ev(KeyCode::S, Phase::Down)
    ));
    assert!(
        !matches(
            ctrl_s,
            &[KeyCode::ControlLeft, KeyCode::ShiftLeft],
            ev(KeyCode::S, Phase::Down)
        ),
        "Ctrl+Shift+S is not the exact Ctrl+S"
    );
}

#[test]
fn without_forbids_a_specific_key() {
    let chord = key(KeyCode::S).down().ctrl().without(KeyCode::ShiftLeft);
    assert!(matches(
        chord,
        &[KeyCode::ControlLeft],
        ev(KeyCode::S, Phase::Down)
    ));
    assert!(
        !matches(
            chord,
            &[KeyCode::ControlLeft, KeyCode::ShiftLeft],
            ev(KeyCode::S, Phase::Down)
        ),
        "the forbidden Shift blocks it"
    );
    // A different modifier (Alt) is still allowed — `without` is per-key, not exact.
    assert!(matches(
        chord,
        &[KeyCode::ControlLeft, KeyCode::AltLeft],
        ev(KeyCode::S, Phase::Down)
    ));
}

#[test]
fn logical_by_default_physical_on_request() {
    // A US-physical Z position carrying a logical Y (a layout remap).
    let remapped = KeyEvent {
        code: KeyCode::Z,
        logical: Some(KeyCode::Y),
        phase: Phase::Down,
    };
    // Default matches the logical key…
    assert!(keys(&[], vec![remapped]).chord(key(KeyCode::Y)));
    assert!(!keys(&[], vec![remapped]).chord(key(KeyCode::Z)));
    // …`.physical()` matches the position instead.
    assert!(keys(&[], vec![remapped]).chord(key(KeyCode::Z).physical()));
    assert!(!keys(&[], vec![remapped]).chord(key(KeyCode::Y).physical()));
}

#[test]
fn keys_state_and_edge_queries() {
    let frame = keys(
        &[KeyCode::ControlLeft],
        vec![ev(KeyCode::S, Phase::Down), ev(KeyCode::T, Phase::Up)],
    );
    assert!(
        frame.held(KeyCode::ControlLeft),
        "held is the current state"
    );
    assert!(frame.ctrl(), "either-control sugar");
    assert!(
        !frame.held(KeyCode::S),
        "S is an edge this frame, not in the held-set"
    );
    assert!(frame.just_pressed(KeyCode::S));
    assert!(!frame.just_pressed(KeyCode::T));
    assert!(frame.just_released(KeyCode::T));
}

#[test]
fn hold_count_orders_specificity() {
    assert_eq!(key(KeyCode::N).hold_count(), 0);
    assert_eq!(key(KeyCode::N).holding(KeyCode::T).hold_count(), 1);
    assert_eq!(key(KeyCode::N).ctrl().shift().hold_count(), 2);
}
