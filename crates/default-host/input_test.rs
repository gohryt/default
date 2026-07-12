//! Tests for the platform-neutral input accumulation in `host/input.rs`.
//!
//! `push_utf16` mirrors Win32 `WM_CHAR` delivery (one UTF-16 code unit per
//! call) and is exercised here on any platform; `resize_edge_at` is pure
//! geometry.

use default_draw::Vec2;

use crate::{InputState, KeyCode, Phase, ResizeEdge, resize_edge_at};

/// Feeds a key event (logical == physical) into `input`.
fn feed(input: &mut InputState, code: KeyCode, phase: Phase) {
    input.key(code, Some(code), phase, None);
}

/// Drives `push_utf16` over `units`, then returns the text taken for the frame.
fn typed(units: &[u16]) -> String {
    let mut input = InputState::default();
    for &unit in units {
        input.push_utf16(unit);
    }
    input.take_frame(0.0).typed
}

#[test]
fn utf16_input_handles_bmp_surrogates_and_control_units() {
    let cases: &[(&str, &[u16], &str)] = &[
        ("BMP character", &[0x0061], "a"),
        ("surrogate pair", &[0xD83D, 0xDE00], "😀"),
        ("lone low surrogate", &[0xDE00], ""),
        ("orphaned high surrogate", &[0xD83D, 0x0061], "a"),
        ("control unit", &[0x0008], ""),
        (
            "consecutive surrogate pairs",
            &[0xD83D, 0xDE00, 0xD83D, 0xDE01],
            "😀😁",
        ),
    ];

    for &(case, units, expected) in cases {
        assert_eq!(typed(units), expected, "{case}");
    }
}

#[test]
fn focus_loss_synthesizes_releases_for_held_keys() {
    let mut input = InputState::default();
    feed(&mut input, KeyCode::W, Phase::Down);
    feed(&mut input, KeyCode::A, Phase::Down);
    let _ = input.take_frame(0.0); // the presses reach the frame

    // Focus moves to another window: it gets the real releases, we synthesize.
    input.release_held_keys();
    let frame = input.take_frame(0.0);
    let released: Vec<_> = frame
        .keys
        .events()
        .iter()
        .filter(|event| event.phase == Phase::Up)
        .map(|event| event.code)
        .collect();
    assert_eq!(released, [KeyCode::W, KeyCode::A]);
    assert!(
        !frame.keys.held(KeyCode::W) && !frame.keys.held(KeyCode::A),
        "the held-set is cleared on focus loss"
    );
}

#[test]
fn released_keys_are_not_resynthesized() {
    let mut input = InputState::default();
    feed(&mut input, KeyCode::W, Phase::Down);
    feed(&mut input, KeyCode::W, Phase::Up);
    let _ = input.take_frame(0.0);

    input.release_held_keys();
    assert!(
        input.take_frame(0.0).keys.events().is_empty(),
        "a key already released must not get a second release"
    );
}

#[test]
fn focus_loss_drops_a_pending_surrogate() {
    let mut input = InputState::default();
    // The high half of 😀 arrives, then focus moves away mid-pair: the low
    // half is delivered to the other window. A low surrogate seen after
    // refocus belongs to a *different* pair and must not combine with the
    // stale high half into a wrong character.
    input.push_utf16(0xD83D);
    input.release_held_keys();
    input.push_utf16(0xDE00);
    assert_eq!(input.take_frame(0.0).typed, "");
}

#[test]
fn key_repeats_hold_a_key_once() {
    let mut input = InputState::default();
    feed(&mut input, KeyCode::W, Phase::Down);
    feed(&mut input, KeyCode::W, Phase::Repeat);
    feed(&mut input, KeyCode::W, Phase::Repeat);
    let _ = input.take_frame(0.0);

    input.release_held_keys();
    assert_eq!(
        input.take_frame(0.0).keys.events().len(),
        1,
        "repeats must not multiply the synthesized release"
    );
}

#[test]
fn rapid_clicks_in_place_chain_into_a_streak() {
    let mut input = InputState::default();
    input.motion(50.0, 50.0);

    // Three quick presses at the same spot: 1 → 2 → 3 (test wall time is far
    // inside the multi-click interval).
    for expected in 1..=3u8 {
        input.left(true);
        input.left(false);
        let frame = input.take_frame(0.0);
        assert!(frame.click);
        assert_eq!(frame.click_count, expected);
    }

    // A fourth stays capped at triple.
    input.left(true);
    assert_eq!(input.take_frame(0.0).click_count, 3);
}

#[test]
fn a_click_far_away_restarts_the_streak() {
    let mut input = InputState::default();
    input.motion(50.0, 50.0);
    input.left(true);
    input.left(false);
    let _ = input.take_frame(0.0);

    // Beyond the chaining radius: back to a single click.
    input.motion(120.0, 50.0);
    input.left(true);
    assert_eq!(input.take_frame(0.0).click_count, 1);
}

#[test]
fn left_down_reports_the_held_button() {
    let mut input = InputState::default();
    input.left(true);
    assert!(input.take_frame(0.0).left_down);
    // Still held next frame, though the click edge is gone.
    let frame = input.take_frame(0.0);
    assert!(frame.left_down && !frame.click);
    input.left(false);
    assert!(!input.take_frame(0.0).left_down);
}

#[test]
fn relative_motion_accumulates_without_moving_the_cursor() {
    let mut input = InputState::default();
    input.motion(100.0, 100.0);
    let _ = input.take_frame(0.0);

    // A locked pointer delivers raw deltas; the cursor must stay put and the
    // accumulator must reset with the frame.
    input.relative_motion(3.0, -2.0);
    input.relative_motion(1.0, 1.0);
    let frame = input.take_frame(0.0);
    assert_eq!(frame.raw_motion, Vec2::new(4.0, -1.0));
    assert_eq!(frame.pointer, Vec2::new(100.0, 100.0), "cursor frozen");
    assert_eq!(frame.pointer_delta, Vec2::default(), "no cursor delta");
    assert!(!frame.drag, "raw motion is not a drag");

    let next = input.take_frame(0.0);
    assert_eq!(next.raw_motion, Vec2::default(), "resets per frame");
}

#[test]
fn resize_edge_at_reports_each_region() {
    let size = Vec2::new(100.0, 100.0);
    let border = 8.0;
    // Corners take priority over the bare edges.
    assert_eq!(
        resize_edge_at(0.0, 0.0, size, border),
        Some(ResizeEdge::TopLeft)
    );
    assert_eq!(
        resize_edge_at(100.0, 0.0, size, border),
        Some(ResizeEdge::TopRight)
    );
    assert_eq!(
        resize_edge_at(0.0, 100.0, size, border),
        Some(ResizeEdge::BottomLeft)
    );
    assert_eq!(
        resize_edge_at(100.0, 100.0, size, border),
        Some(ResizeEdge::BottomRight)
    );
    // Mid-edge points hit the four straight edges.
    assert_eq!(
        resize_edge_at(50.0, 0.0, size, border),
        Some(ResizeEdge::Top)
    );
    assert_eq!(
        resize_edge_at(50.0, 100.0, size, border),
        Some(ResizeEdge::Bottom)
    );
    assert_eq!(
        resize_edge_at(0.0, 50.0, size, border),
        Some(ResizeEdge::Left)
    );
    assert_eq!(
        resize_edge_at(100.0, 50.0, size, border),
        Some(ResizeEdge::Right)
    );
    // The interior is not near any edge.
    assert_eq!(resize_edge_at(50.0, 50.0, size, border), None);
}
