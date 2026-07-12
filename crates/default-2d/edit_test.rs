use default_host::{EditAction, EditPress};

use crate::{
    Clipboard, ClipboardItem, Cursor, KeyCode, KeyEvent, Phase, TextEditState,
    edit::{apply, edit_actions, selection_range},
};

/// A press of `code` under a QWERTY-style layout (logical == physical).
fn down(code: KeyCode) -> KeyEvent {
    KeyEvent {
        code,
        logical: Some(code),
        phase: Phase::Down,
    }
}

#[test]
fn maps_raw_events_to_editing_actions() {
    // Named keys become navigation/editing actions (shift extends the selection).
    let mapped = edit_actions(
        &[down(KeyCode::ArrowLeft), down(KeyCode::Backspace)],
        false,
        true,
        false,
    );
    assert_eq!(mapped.len(), 2);
    assert_eq!(mapped[0].action, EditAction::Left);
    assert!(mapped[0].shift);
    assert_eq!(mapped[1].action, EditAction::Backspace);

    // Ctrl turns letters into shortcuts.
    assert_eq!(
        edit_actions(&[down(KeyCode::C)], true, false, false)[0].action,
        EditAction::Copy
    );
    assert_eq!(
        edit_actions(&[down(KeyCode::Z)], true, false, false)[0].action,
        EditAction::Undo
    );
    assert_eq!(
        edit_actions(&[down(KeyCode::Z)], true, true, false)[0].action,
        EditAction::Redo
    );
}

/// Shortcuts follow the *logical* layout, with the physical code as the
/// fallback when the layout produces nothing the enum can name.
#[test]
fn shortcuts_follow_the_logical_layout() {
    // AZERTY: the physical W position is the logical Z — Ctrl there is undo.
    let azerty_undo = KeyEvent {
        code: KeyCode::W,
        logical: Some(KeyCode::Z),
        phase: Phase::Down,
    };
    assert_eq!(
        edit_actions(&[azerty_undo], true, false, false)[0].action,
        EditAction::Undo
    );

    // ... and the physical Z position is the logical W — no action there.
    let azerty_w = KeyEvent {
        code: KeyCode::Z,
        logical: Some(KeyCode::W),
        phase: Phase::Down,
    };
    assert!(edit_actions(&[azerty_w], true, false, false).is_empty());

    // Cyrillic: the layout yields no latin logical key, so the shortcut
    // falls back to the physical position — the desktop convention.
    let cyrillic_undo = KeyEvent {
        code: KeyCode::Z,
        logical: None,
        phase: Phase::Down,
    };
    assert_eq!(
        edit_actions(&[cyrillic_undo], true, false, false)[0].action,
        EditAction::Undo
    );
}

#[test]
fn drops_releases_and_non_editing_keys() {
    // Plain letters (typed separately) and key releases produce no actions.
    assert!(edit_actions(&[down(KeyCode::W)], false, false, false).is_empty());
    let release = KeyEvent {
        code: KeyCode::Backspace,
        logical: Some(KeyCode::Backspace),
        phase: Phase::Up,
    };
    assert!(edit_actions(&[release], false, false, false).is_empty());
}

/// A synchronous test clipboard: `request_paste` arms the read, and the very
/// next `take_paste` returns the held text (the in-app sync fast path), so a
/// paste still resolves within a single `apply`.
#[derive(Default)]
struct TestClipboard {
    content: Option<String>,
    requested: bool,
}

impl TestClipboard {
    fn with(content: &str) -> Self {
        Self {
            content: Some(content.to_string()),
            requested: false,
        }
    }
}

impl Clipboard for TestClipboard {
    fn set(&mut self, item: ClipboardItem) {
        self.content = item.as_text();
    }
    fn request_paste(&mut self, _mimes: &[&str]) {
        self.requested = true;
    }
    fn take_paste(&mut self) -> Option<ClipboardItem> {
        std::mem::take(&mut self.requested)
            .then(|| self.content.as_deref().map(ClipboardItem::text))
            .flatten()
    }
}

fn kp(action: EditAction) -> EditPress {
    EditPress {
        action,
        shift: false,
        ctrl: false,
    }
}

fn kp_shift(action: EditAction) -> EditPress {
    EditPress {
        action,
        shift: true,
        ctrl: false,
    }
}

fn kp_ctrl(action: EditAction) -> EditPress {
    EditPress {
        action,
        shift: false,
        ctrl: true,
    }
}

fn run(
    text: &str,
    caret: usize,
    anchor: Option<usize>,
    typed: &str,
    keys: &[EditPress],
) -> (String, TextEditState) {
    run_with(
        text,
        caret,
        anchor,
        typed,
        keys,
        &mut TestClipboard::default(),
    )
}

fn run_with(
    text: &str,
    caret: usize,
    anchor: Option<usize>,
    typed: &str,
    keys: &[EditPress],
    clipboard: &mut dyn Clipboard,
) -> (String, TextEditState) {
    let mut text = text.to_string();
    let mut state = TextEditState {
        cursors: vec![Cursor { caret, anchor }],
        ..Default::default()
    };
    apply(&mut text, &mut state, typed, keys, clipboard, None);
    (text, state)
}

#[test]
fn typing_inserts_at_caret() {
    let (text, state) = run("ac", 1, None, "b", &[]);
    assert_eq!(text, "abc");
    assert_eq!(state.cur().caret, 2);
}

#[test]
fn backspace_removes_previous_char() {
    let (text, state) = run("abc", 2, None, "", &[kp(EditAction::Backspace)]);
    assert_eq!(text, "ac");
    assert_eq!(state.cur().caret, 1);
}

#[test]
fn up_keeps_column() {
    let (_text, state) = run("one\ntwo", 6, None, "", &[kp(EditAction::Up)]);
    assert_eq!(state.cur().caret, 2);
}

#[test]
fn ctrl_arrow_keymap_wires_word_jump() {
    // The keymap now produces Ctrl+arrow (it used to fall through to no action, so
    // word-jump worked in the engine but not from the keyboard).
    let keys = edit_actions(&[down(KeyCode::ArrowLeft)], true, false, false);
    assert!(!keys.is_empty(), "Ctrl+Left is mapped");
    let (_t, state) = run("foo bar", 7, None, "", &keys);
    assert_eq!(state.cur().caret, 4, "jumped to the start of 'bar'");
}

#[test]
fn ctrl_shift_left_keymap_selects_a_word() {
    let keys = edit_actions(&[down(KeyCode::ArrowLeft)], true, true, false);
    let (_t, state) = run("foo bar", 7, None, "", &keys);
    assert_eq!(selection_range(&state), Some((4, 7)), "selected 'bar'");
}

#[test]
fn ctrl_backspace_deletes_a_word() {
    let keys = edit_actions(&[down(KeyCode::Backspace)], true, false, false);
    let (text, _s) = run("foo bar", 7, None, "", &keys);
    assert_eq!(text, "foo ", "removed the word 'bar'");
}

#[test]
fn ctrl_delete_deletes_the_next_word() {
    let keys = edit_actions(&[down(KeyCode::Delete)], true, false, false);
    let (text, _s) = run("foo bar", 0, None, "", &keys);
    assert_eq!(text, "bar", "removed 'foo ' forward");
}

#[test]
fn ctrl_home_and_end_reach_the_document_ends() {
    let home = edit_actions(&[down(KeyCode::Home)], true, false, false);
    let (_t, state) = run("one\ntwo", 6, None, "", &home);
    assert_eq!(state.cur().caret, 0, "Ctrl+Home → document start");
    let end = edit_actions(&[down(KeyCode::End)], true, false, false);
    let (_t, state) = run("one\ntwo", 0, None, "", &end);
    assert_eq!(state.cur().caret, 7, "Ctrl+End → document end");
}

#[test]
fn alt_up_moves_the_line_up() {
    let keys = edit_actions(&[down(KeyCode::ArrowUp)], false, false, true);
    let (text, state) = run("one\ntwo", 5, None, "", &keys);
    assert_eq!(text, "two\none", "the line swapped upward");
    assert_eq!(
        state.cur().caret,
        1,
        "the caret followed the line, keeping its column"
    );
}

#[test]
fn alt_down_moves_the_line_down() {
    let keys = edit_actions(&[down(KeyCode::ArrowDown)], false, false, true);
    let (text, state) = run("one\ntwo", 1, None, "", &keys);
    assert_eq!(text, "two\none");
    assert_eq!(state.cur().caret, 5, "the caret followed 'one' below 'two'");
}

#[test]
fn ctrl_alt_shift_down_duplicates_the_line() {
    let keys = edit_actions(&[down(KeyCode::ArrowDown)], true, true, true);
    let (text, state) = run("abc", 1, None, "", &keys);
    assert_eq!(text, "abc\nabc");
    assert_eq!(state.cur().caret, 5, "the caret followed the lower copy");
}

#[test]
fn ctrl_shift_k_deletes_the_line() {
    let keys = edit_actions(&[down(KeyCode::K)], true, true, false);
    let (text, _s) = run("one\ntwo\nthree", 5, None, "", &keys);
    assert_eq!(text, "one\nthree", "removed the middle line");
}

#[test]
fn ctrl_l_selects_the_line_including_its_newline() {
    let keys = edit_actions(&[down(KeyCode::L)], true, false, false);
    let (_t, state) = run("one\ntwo", 1, None, "", &keys);
    assert_eq!(selection_range(&state), Some((0, 4)), "selected 'one\\n'");
}

#[test]
fn tab_inserts_one_indent_at_the_caret() {
    let keys = edit_actions(&[down(KeyCode::Tab)], false, false, false);
    let (text, state) = run("abc", 1, None, "", &keys);
    assert_eq!(text, "a    bc", "Tab with no selection inserts an indent");
    assert_eq!(state.cur().caret, 5);
}

#[test]
fn tab_indents_a_multi_line_selection() {
    let keys = edit_actions(&[down(KeyCode::Tab)], false, false, false);
    let (text, state) = run("one\ntwo", 7, Some(0), "", &keys);
    assert_eq!(
        text, "    one\n    two",
        "each selected line gained an indent"
    );
    assert_eq!(
        selection_range(&state),
        Some((0, 15)),
        "the selection still spans both lines"
    );
}

#[test]
fn shift_tab_outdents_selected_lines() {
    let keys = edit_actions(&[down(KeyCode::Tab)], false, true, false);
    let (text, _s) = run("    one\n    two", 15, Some(0), "", &keys);
    assert_eq!(text, "one\ntwo", "each selected line lost a leading indent");
}

#[test]
fn shift_tab_outdents_the_caret_line_without_selection() {
    let keys = edit_actions(&[down(KeyCode::Tab)], false, true, false);
    let (text, state) = run("    abc", 7, None, "", &keys);
    assert_eq!(text, "abc");
    assert_eq!(
        state.cur().caret,
        3,
        "the caret followed the de-indented text"
    );
}

#[test]
fn shift_right_extends_selection() {
    let (_text, state) = run(
        "abcd",
        1,
        None,
        "",
        &[kp_shift(EditAction::Right), kp_shift(EditAction::Right)],
    );
    assert_eq!(state.cur().caret, 3);
    assert_eq!(state.cur().anchor, Some(1));
    assert_eq!(selection_range(&state), Some((1, 3)));
}

#[test]
fn typing_replaces_selection() {
    // select "bc" (anchor 1, caret 3), type "X"
    let (text, state) = run("abcd", 3, Some(1), "X", &[]);
    assert_eq!(text, "aXd");
    assert_eq!(state.cur().caret, 2);
    assert_eq!(state.cur().anchor, None);
}

#[test]
fn backspace_deletes_selection() {
    let (text, state) = run("abcd", 3, Some(1), "", &[kp(EditAction::Backspace)]);
    assert_eq!(text, "ad");
    assert_eq!(state.cur().caret, 1);
    assert_eq!(state.cur().anchor, None);
}

#[test]
fn unshifted_arrow_collapses_selection() {
    // selection (1,3); Left collapses to 1, Right would collapse to 3.
    let (_text, state) = run("abcd", 3, Some(1), "", &[kp(EditAction::Left)]);
    assert_eq!(state.cur().caret, 1);
    assert_eq!(state.cur().anchor, None);
}

#[test]
fn ctrl_right_jumps_by_word() {
    // from start of "foo bar" → past "foo " to start of "bar".
    let (_text, state) = run("foo bar", 0, None, "", &[kp_ctrl(EditAction::Right)]);
    assert_eq!(state.cur().caret, 4);
}

#[test]
fn ctrl_left_jumps_by_word() {
    let (_text, state) = run("foo bar", 7, None, "", &[kp_ctrl(EditAction::Left)]);
    assert_eq!(state.cur().caret, 4);
}

#[test]
fn select_all_selects_everything() {
    let (_text, state) = run("abc\ndef", 2, None, "", &[kp(EditAction::SelectAll)]);
    assert_eq!(selection_range(&state), Some((0, 7)));
}

#[test]
fn copy_then_paste_duplicates_selection() {
    let mut clipboard = TestClipboard::default();
    // select "bc", copy it
    run_with(
        "abcd",
        3,
        Some(1),
        "",
        &[kp(EditAction::Copy)],
        &mut clipboard,
    );
    assert_eq!(clipboard.content.as_deref(), Some("bc"));
    // paste at the end of "axd" (caret 3, no selection)
    let (text, state) = run_with("axd", 3, None, "", &[kp(EditAction::Paste)], &mut clipboard);
    assert_eq!(text, "axdbc");
    assert_eq!(state.cur().caret, 5);
}

#[test]
fn paste_normalizes_crlf_and_bare_cr() {
    // The Win32 clipboard delivers CRLF (and legacy sources bare CR); the
    // document must only ever contain `\n`, or the line index desyncs.
    let mut clipboard = TestClipboard::with("one\r\ntwo\rthree");
    let (text, state) = run_with("", 0, None, "", &[kp(EditAction::Paste)], &mut clipboard);
    assert_eq!(text, "one\ntwo\nthree");
    assert_eq!(state.cur().caret, text.len());
    assert_eq!(state.line_starts, vec![0, 4, 8]);
}

#[test]
fn cut_copies_and_removes_selection() {
    let mut clipboard = TestClipboard::default();
    let (text, state) = run_with(
        "abcd",
        3,
        Some(1),
        "",
        &[kp(EditAction::Cut)],
        &mut clipboard,
    );
    assert_eq!(clipboard.content.as_deref(), Some("bc"));
    assert_eq!(text, "ad");
    assert_eq!(state.cur().caret, 1);
    assert_eq!(state.cur().anchor, None, "cut collapses the selection");
}

#[test]
fn undo_then_redo_round_trips() {
    let mut text = String::new();
    let mut state = TextEditState::default();
    let mut clipboard = TestClipboard::default();

    apply(&mut text, &mut state, "hello", &[], &mut clipboard, None);
    assert_eq!(text, "hello");

    apply(
        &mut text,
        &mut state,
        "",
        &[kp(EditAction::Undo)],
        &mut clipboard,
        None,
    );
    assert_eq!(text, "", "undo reverts the insert");

    apply(
        &mut text,
        &mut state,
        "",
        &[kp(EditAction::Redo)],
        &mut clipboard,
        None,
    );
    assert_eq!(text, "hello", "redo re-applies it");
}

#[test]
fn undo_restores_caret_and_selection() {
    // Select "bc" (anchor 1, caret 3) and replace it with "X".
    let mut text = "abcd".to_string();
    let mut state = TextEditState {
        cursors: vec![Cursor {
            caret: 3,
            anchor: Some(1),
        }],
        ..Default::default()
    };
    let mut clipboard = TestClipboard::default();

    apply(&mut text, &mut state, "X", &[], &mut clipboard, None);
    assert_eq!(text, "aXd");

    apply(
        &mut text,
        &mut state,
        "",
        &[kp(EditAction::Undo)],
        &mut clipboard,
        None,
    );
    assert_eq!(text, "abcd");
    assert_eq!(
        selection_range(&state),
        Some((1, 3)),
        "undo restores the pre-edit selection"
    );
}

#[test]
fn typed_insertions_coalesce_into_word_sized_undo_steps() {
    let mut text = String::new();
    let mut state = TextEditState::default();
    let mut clipboard = TestClipboard::default();

    // Typing arrives in per-frame chunks; consecutive ones coalesce, and a
    // chunk opening with whitespace starts a new undo group.
    apply(&mut text, &mut state, "he", &[], &mut clipboard, None);
    apply(&mut text, &mut state, "llo", &[], &mut clipboard, None);
    apply(&mut text, &mut state, " wor", &[], &mut clipboard, None);
    apply(&mut text, &mut state, "ld", &[], &mut clipboard, None);
    assert_eq!(text, "hello world");

    apply(
        &mut text,
        &mut state,
        "",
        &[kp(EditAction::Undo)],
        &mut clipboard,
        None,
    );
    assert_eq!(text, "hello", "undo steps back a word, not a frame chunk");
    apply(
        &mut text,
        &mut state,
        "",
        &[kp(EditAction::Undo)],
        &mut clipboard,
        None,
    );
    assert_eq!(text, "");

    apply(
        &mut text,
        &mut state,
        "",
        &[kp(EditAction::Redo)],
        &mut clipboard,
        None,
    );
    assert_eq!(text, "hello", "redo replays the coalesced group whole");
}

#[test]
fn moved_caret_breaks_insertion_coalescing() {
    let mut text = String::new();
    let mut state = TextEditState::default();
    let mut clipboard = TestClipboard::default();

    apply(&mut text, &mut state, "ab", &[], &mut clipboard, None);
    // Move away and back-insert at the start: no continuity with "ab".
    apply(
        &mut text,
        &mut state,
        "",
        &[kp(EditAction::Home)],
        &mut clipboard,
        None,
    );
    apply(&mut text, &mut state, "x", &[], &mut clipboard, None);
    assert_eq!(text, "xab");

    apply(
        &mut text,
        &mut state,
        "",
        &[kp(EditAction::Undo)],
        &mut clipboard,
        None,
    );
    assert_eq!(text, "ab", "the discontiguous insertion undoes alone");
}

#[test]
fn redo_stack_is_dropped_by_a_new_edit() {
    let mut text = String::new();
    let mut state = TextEditState::default();
    let mut clipboard = TestClipboard::default();

    apply(&mut text, &mut state, "a", &[], &mut clipboard, None);
    apply(
        &mut text,
        &mut state,
        "",
        &[kp(EditAction::Undo)],
        &mut clipboard,
        None,
    );
    // A fresh edit diverges history, so the redo of "a" is gone.
    apply(&mut text, &mut state, "b", &[], &mut clipboard, None);
    apply(
        &mut text,
        &mut state,
        "",
        &[kp(EditAction::Redo)],
        &mut clipboard,
        None,
    );
    assert_eq!(text, "b", "redo after a new edit is a no-op");
}

#[test]
fn external_text_replacement_resyncs_state() {
    let mut text = "hello\nworld".to_string();
    let mut state = TextEditState::default();
    let mut clipboard = TestClipboard::default();
    // Build the index, select everything (caret 11, anchor 0), bank an edit.
    apply(
        &mut text,
        &mut state,
        "",
        &[kp(EditAction::SelectAll)],
        &mut clipboard,
        None,
    );
    assert_eq!(selection_range(&state), Some((0, 11)));

    // The host replaces the document behind the state's back.
    text = "hi".to_string();
    apply(&mut text, &mut state, "!", &[], &mut clipboard, None);
    assert_eq!(
        text, "hi!",
        "the caret clamps to the new end and the stale selection is dropped"
    );

    // Undo only reverts the post-replacement edit; the old-text history is
    // gone (its offsets would splice garbage against the new document).
    apply(
        &mut text,
        &mut state,
        "",
        &[kp(EditAction::Undo)],
        &mut clipboard,
        None,
    );
    assert_eq!(text, "hi");
    apply(
        &mut text,
        &mut state,
        "",
        &[kp(EditAction::Undo)],
        &mut clipboard,
        None,
    );
    assert_eq!(
        text, "hi",
        "history from before the replacement was dropped"
    );
}

#[test]
fn external_replacement_snaps_caret_to_char_boundary() {
    let mut text = "abc".to_string();
    let mut state = TextEditState::default();
    let mut clipboard = TestClipboard::default();
    apply(
        &mut text,
        &mut state,
        "",
        &[kp(EditAction::End)],
        &mut clipboard,
        None,
    );
    assert_eq!(state.cur().caret, 3);

    // The replacement is longer, so the caret survives the length clamp but
    // lands mid-'ф' (a 2-byte char) — it must snap back to a boundary.
    text = "ффф".to_string();
    apply(&mut text, &mut state, "x", &[], &mut clipboard, None);
    assert_eq!(text, "фxфф");
}

#[test]
fn external_replacement_drops_extra_cursors() {
    // An extra caret indexes the old text; after the host shrinks it behind the
    // state's back, the next edit must drop the now-out-of-bounds cursor, not panic.
    let mut text = "hello world".to_string();
    let mut state = TextEditState {
        cursors: vec![
            Cursor {
                caret: 11,
                anchor: None,
            },
            Cursor {
                caret: 6,
                anchor: None,
            },
        ],
        ..Default::default()
    };
    let mut clipboard = TestClipboard::default();
    apply(&mut text, &mut state, "", &[], &mut clipboard, None); // build the index

    text = "hi".to_string();
    apply(&mut text, &mut state, "!", &[], &mut clipboard, None);
    assert_eq!(text, "hi!");
    assert!(
        state.cursors.len() == 1,
        "the stale extra cursor was dropped"
    );
}

#[test]
fn multiline_edits_keep_the_line_index() {
    // `splice_text`'s debug_assert validates the incremental line index against a
    // fresh scan on every mutation, so exercising newline-moving edits here is a
    // real correctness check.
    let mut text = "one\ntwo\nthree".to_string();
    let mut state = TextEditState::default();
    let mut clipboard = TestClipboard::default();
    apply(&mut text, &mut state, "", &[], &mut clipboard, None); // build the index

    state.place_caret(5); // between 't' and 'w' on line 2
    apply(&mut text, &mut state, "\nX", &[], &mut clipboard, None);
    assert_eq!(text, "one\nt\nXwo\nthree");

    // Delete back across the inserted newline, then undo everything.
    apply(
        &mut text,
        &mut state,
        "",
        &[
            kp(EditAction::Backspace),
            kp(EditAction::Backspace),
            kp(EditAction::Backspace),
        ],
        &mut clipboard,
        None,
    );
    apply(
        &mut text,
        &mut state,
        "",
        &[
            kp(EditAction::Undo),
            kp(EditAction::Undo),
            kp(EditAction::Undo),
            kp(EditAction::Undo),
        ],
        &mut clipboard,
        None,
    );
    assert_eq!(text, "one\ntwo\nthree", "undo restores the original text");
}

// ── Multi-cursor (extra cursors injected directly; gestures land in a later step) ──

#[test]
fn typing_inserts_at_every_cursor() {
    let mut text = "ab".to_string();
    let mut state = TextEditState {
        cursors: vec![
            Cursor {
                caret: 0,
                anchor: None,
            },
            Cursor {
                caret: 1,
                anchor: None,
            },
            Cursor {
                caret: 2,
                anchor: None,
            },
        ],
        ..Default::default()
    };
    let mut clip = TestClipboard::default();
    apply(&mut text, &mut state, "X", &[], &mut clip, None);
    assert_eq!(text, "XaXbX", "each cursor inserted, offsets tracked");
    assert_eq!(state.cur().caret, 1);
    assert_eq!((state.cursors.len() - 1), 2, "still three cursors");
}

#[test]
fn backspace_at_every_cursor() {
    // Carets sit just after each 'X' (positions 2 and 4); Backspace removes both.
    let mut text = "aXbXc".to_string();
    let mut state = TextEditState {
        cursors: vec![
            Cursor {
                caret: 2,
                anchor: None,
            },
            Cursor {
                caret: 4,
                anchor: None,
            },
        ],
        ..Default::default()
    };
    let mut clip = TestClipboard::default();
    apply(
        &mut text,
        &mut state,
        "",
        &[kp(EditAction::Backspace)],
        &mut clip,
        None,
    );
    assert_eq!(text, "abc");
}

#[test]
fn cursors_that_collide_merge() {
    // Two carets; Home sends both to the line start, so they coincide and dedup.
    let mut text = "abc".to_string();
    let mut state = TextEditState {
        cursors: vec![
            Cursor {
                caret: 0,
                anchor: None,
            },
            Cursor {
                caret: 1,
                anchor: None,
            },
        ],
        ..Default::default()
    };
    let mut clip = TestClipboard::default();
    apply(
        &mut text,
        &mut state,
        "",
        &[kp(EditAction::Home)],
        &mut clip,
        None,
    );
    assert_eq!(state.cur().caret, 0);
    assert_eq!(state.cursors.len(), 1, "collided cursors merged into one");
}

#[test]
fn copy_joins_each_cursors_selection_with_newlines() {
    // Cursor 1 selects "a", cursor 2 selects "d" → clipboard holds "a\nd".
    let mut text = "abcd".to_string();
    let mut state = TextEditState {
        cursors: vec![
            Cursor {
                caret: 1,
                anchor: Some(0),
            },
            Cursor {
                caret: 4,
                anchor: Some(3),
            },
        ],
        ..Default::default()
    };
    let mut clip = TestClipboard::default();
    apply(
        &mut text,
        &mut state,
        "",
        &[kp(EditAction::Copy)],
        &mut clip,
        None,
    );
    assert_eq!(clip.content.as_deref(), Some("a\nd"));
}

#[test]
fn escape_collapses_to_a_single_cursor() {
    let mut text = "abc".to_string();
    let mut state = TextEditState {
        cursors: vec![
            Cursor {
                caret: 0,
                anchor: None,
            },
            Cursor {
                caret: 2,
                anchor: None,
            },
        ],
        ..Default::default()
    };
    let mut clip = TestClipboard::default();
    apply(
        &mut text,
        &mut state,
        "",
        &[kp(EditAction::Escape)],
        &mut clip,
        None,
    );
    assert!(
        state.cursors.len() == 1,
        "Escape dropped the secondary cursor"
    );
}

#[test]
fn ctrl_alt_down_adds_a_cursor_below() {
    let keys = edit_actions(&[down(KeyCode::ArrowDown)], true, false, true); // ctrl+alt+down
    let (_t, state) = run("one\ntwo\nthree", 1, None, "", &keys);
    assert_eq!(state.cur().caret, 1, "the primary stayed on line 1");
    assert_eq!((state.cursors.len() - 1), 1);
    assert_eq!(
        state.cursors[1].caret, 5,
        "the new cursor is one line below, same column"
    );
}

#[test]
fn ctrl_d_first_press_selects_the_word() {
    let keys = edit_actions(&[down(KeyCode::D)], true, false, false);
    let (_t, state) = run("foo bar foo", 1, None, "", &keys);
    assert_eq!(
        selection_range(&state),
        Some((0, 3)),
        "selected the word under the caret"
    );
    assert_eq!(state.cursors.len(), 1, "no extra cursor yet");
}

#[test]
fn ctrl_d_second_press_adds_the_next_occurrence() {
    // The word "foo" is already selected (anchor 0, caret 3).
    let keys = edit_actions(&[down(KeyCode::D)], true, false, false);
    let (_t, state) = run("foo bar foo", 3, Some(0), "", &keys);
    assert_eq!((state.cursors.len() - 1), 1, "a cursor was added");
    assert_eq!(
        state.cursors[1].selection(),
        Some((8, 11)),
        "it selects the next 'foo'"
    );
}

#[test]
fn ctrl_shift_l_selects_all_occurrences() {
    let keys = edit_actions(&[down(KeyCode::L)], true, true, false); // ctrl+shift+l
    let (_t, state) = run("foo bar foo", 1, None, "", &keys);
    assert_eq!(selection_range(&state), Some((0, 3)), "the first 'foo'");
    assert_eq!(
        (state.cursors.len() - 1),
        1,
        "one more cursor for the second 'foo'"
    );
    assert_eq!(state.cursors[1].selection(), Some((8, 11)));
}

#[test]
fn one_undo_reverts_a_whole_multi_cursor_edit() {
    // Two carets (0 and 2); typing inserts at both as one grouped edit.
    let mut text = "ab".to_string();
    let mut state = TextEditState {
        cursors: vec![
            Cursor {
                caret: 0,
                anchor: None,
            },
            Cursor {
                caret: 2,
                anchor: None,
            },
        ],
        ..Default::default()
    };
    let mut clip = TestClipboard::default();
    apply(&mut text, &mut state, "X", &[], &mut clip, None);
    assert_eq!(text, "XabX", "both cursors inserted");

    apply(
        &mut text,
        &mut state,
        "",
        &[kp(EditAction::Undo)],
        &mut clip,
        None,
    );
    assert_eq!(text, "ab", "a single undo reverted both insertions");

    apply(
        &mut text,
        &mut state,
        "",
        &[kp(EditAction::Redo)],
        &mut clip,
        None,
    );
    assert_eq!(text, "XabX", "a single redo re-applied the whole group");
}

#[test]
fn alt_click_within_a_selection_removes_just_that_cursor() {
    // Two cursors: a bare one at 0, and one selecting (anchor 2 → caret 5). Alt-clicking *inside*
    // that selection (index 3, not the exact caret) must remove that cursor and keep the other —
    // not miss the match and add a third, nor collapse to one.
    let mut state = TextEditState {
        cursors: vec![
            Cursor {
                caret: 0,
                anchor: None,
            },
            Cursor {
                caret: 5,
                anchor: Some(2),
            },
        ],
        primary: 1,
        ..Default::default()
    };
    state.toggle_caret(3);
    assert_eq!(
        state.cursors.len(),
        1,
        "only the clicked cursor was removed"
    );
    assert_eq!(state.cursors[0].caret, 0, "the other cursor stayed");
    assert_eq!(state.primary, 0, "primary clamped onto the survivor");
}

#[test]
fn overlapping_selections_merge_into_one_cursor() {
    // Selecting "aa" then "select all" finds touching matches (0,2) and (2,4), which
    // merge into a single (0,4) selection.
    let keys = edit_actions(&[down(KeyCode::L)], true, true, false); // ctrl+shift+l
    let (_t, state) = run("aaaa", 2, Some(0), "", &keys);
    assert_eq!(
        selection_range(&state),
        Some((0, 4)),
        "touching matches unioned"
    );
    assert_eq!(state.cursors.len(), 1, "merged into one cursor");
}

#[test]
fn paste_distributes_one_line_per_cursor() {
    // Two carets and a two-line clipboard: each cursor gets its own line.
    let mut text = "ab".to_string();
    let mut state = TextEditState {
        cursors: vec![
            Cursor {
                caret: 0,
                anchor: None,
            },
            Cursor {
                caret: 2,
                anchor: None,
            },
        ],
        ..Default::default()
    };
    let mut clip = TestClipboard::with("X\nY");
    apply(
        &mut text,
        &mut state,
        "",
        &[kp(EditAction::Paste)],
        &mut clip,
        None,
    );
    assert_eq!(text, "XabY", "line 0 → top cursor, line 1 → bottom cursor");
}

#[test]
fn paste_without_matching_line_count_goes_whole_to_each() {
    // One clipboard line, two cursors: the whole text lands at each.
    let mut text = "ab".to_string();
    let mut state = TextEditState {
        cursors: vec![
            Cursor {
                caret: 0,
                anchor: None,
            },
            Cursor {
                caret: 2,
                anchor: None,
            },
        ],
        ..Default::default()
    };
    let mut clip = TestClipboard::with("Z");
    apply(
        &mut text,
        &mut state,
        "",
        &[kp(EditAction::Paste)],
        &mut clip,
        None,
    );
    assert_eq!(text, "ZabZ");
}

#[test]
fn undo_history_drops_its_oldest_entries_at_the_cap() {
    let mut text = String::new();
    let mut state = TextEditState::default();
    let mut clipboard = TestClipboard::default();

    // Each insertion opens with whitespace, so none coalesce: one undo entry
    // per `apply` — enough to overflow the retention cap.
    for _ in 0..crate::edit::UNDO_CAP + 8 {
        apply(&mut text, &mut state, " x", &[], &mut clipboard, None);
    }
    assert_eq!(
        state.undo.len(),
        crate::edit::UNDO_CAP,
        "history retains at most UNDO_CAP edits"
    );

    // The retained entries still undo cleanly; the document loses only the
    // *history* of its oldest edits, never their effect.
    let len_before = text.len();
    apply(
        &mut text,
        &mut state,
        "",
        &[kp(EditAction::Undo)],
        &mut clipboard,
        None,
    );
    assert_eq!(
        text.len(),
        len_before - 2,
        "the newest edit undoes as usual"
    );
}
