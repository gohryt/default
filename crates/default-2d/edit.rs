//! Plain-text editing on a `String` with a [`TextEditState`] (byte-index caret +
//! optional selection anchor; all indices on UTF-8 boundaries). Every mutation
//! flows through `splice`, which records an inverse edit for undo and maintains
//! [`TextEditState::line_starts`] incrementally (no per-frame newline rescan).

use std::ops::Range;

use default_host::{Clipboard, ClipboardItem, EditAction, EditPress, KeyCode, KeyEvent, Phase};

/// A field's caret, optional selection anchor (byte indices) and editing history;
/// a field element owns one (the editing *model* the [`edit`](self) engine operates
/// on — kept in the neutral core so any visual layer, not just the standard
/// components, can build a text field on it). It tracks the text it last synced
/// with, so an external `String` replacement of a different length is detected by
/// `sync_state` (rebuild the line index, clamp the caret, drop the stale
/// selection/history). A *same-length* replacement is undetectable — reset the
/// state alongside it.
#[derive(Clone)]
pub struct TextEditState {
    /// The cursors, sorted by position and kept disjoint — **always non-empty**.
    /// A single-caret field holds exactly one; multi-cursor editing adds more. Every
    /// edit/motion is applied to each (see `for_each_cursor`). The model matches
    /// CodeMirror/Helix (`ranges` + a primary index) rather than a primary-plus-rest
    /// split.
    pub cursors: Vec<Cursor>,
    /// Index into [`cursors`](Self::cursors) of the primary cursor — the one whose
    /// caret drives scroll-to-view and the one helpers read/write (`cur`/`cur_mut`).
    /// During a multi-cursor pass it tracks the cursor being edited.
    pub primary: usize,
    /// The byte offset where each line starts (always begins with `0`). Built
    /// once for fresh text, then maintained incrementally by `edit`, so line
    /// lookups are index/binary-search instead of scanning for newlines.
    pub line_starts: Vec<usize>,
    /// Length of the text `line_starts` was built/maintained for — the cheap
    /// external-mutation detector behind `sync_state`.
    pub indexed_len: usize,
    /// Undo / redo stacks of reversible edits. The undo side is a deque so the
    /// history can drop its *oldest* entries once it reaches `UNDO_CAP` (the
    /// bound's rationale lives there); the redo side never exceeds it.
    pub undo: std::collections::VecDeque<Edit>,
    pub redo: Vec<Edit>,
    /// How Tab / Shift+Tab indent this field (default: 4 spaces).
    pub indent: IndentStyle,
}

/// How a text field indents — what one Tab inserts and one Shift+Tab removes. A
/// field's editing convention, not baked in: default is 4 spaces, but a code
/// editor can choose tabs or a different width.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndentStyle {
    /// `n` spaces per level.
    Spaces(usize),
    /// A tab character per level.
    Tabs,
}

impl Default for IndentStyle {
    fn default() -> Self {
        IndentStyle::Spaces(4)
    }
}

impl IndentStyle {
    /// The text one indent level inserts.
    pub fn unit(self) -> String {
        match self {
            IndentStyle::Spaces(n) => " ".repeat(n),
            IndentStyle::Tabs => "\t".to_string(),
        }
    }

    /// Bytes one outdent removes from the start of `line`: a leading tab, else up
    /// to one level's worth of leading spaces.
    fn outdent_len(self, line: &str) -> usize {
        if line.starts_with('\t') {
            return 1;
        }
        let level = match self {
            IndentStyle::Spaces(n) => n,
            IndentStyle::Tabs => 4,
        };
        line.bytes().take(level).take_while(|&b| b == b' ').count()
    }
}

impl Default for TextEditState {
    fn default() -> Self {
        // Always one cursor at the origin — the non-empty invariant baked into
        // construction.
        Self {
            cursors: vec![Cursor::default()],
            primary: 0,
            line_starts: Vec::new(),
            indexed_len: 0,
            undo: std::collections::VecDeque::new(),
            redo: Vec::new(),
            indent: IndentStyle::default(),
        }
    }
}

impl TextEditState {
    /// The primary cursor (read-only) — the one helpers and the caret renderer act on.
    pub fn cur(&self) -> &Cursor {
        &self.cursors[self.primary]
    }
    fn cur_mut(&mut self) -> &mut Cursor {
        &mut self.cursors[self.primary]
    }
    /// Drops the secondary cursors, keeping only the primary (Escape, undo/redo).
    pub fn collapse(&mut self) {
        let primary = *self.cur();
        self.cursors.clear();
        self.cursors.push(primary);
        self.primary = 0;
    }
    /// Places a single bare caret at `caret`, dropping any selection and secondary
    /// cursors — a plain click, or an external reset clamped into bounds.
    pub fn place_caret(&mut self, caret: usize) {
        self.cursors.clear();
        self.cursors.push(Cursor {
            caret,
            anchor: None,
        });
        self.primary = 0;
    }
    /// Extends the primary selection to `caret` (anchoring at the old caret when
    /// there was no selection) — a drag.
    pub fn extend_primary(&mut self, caret: usize) {
        let cur = self.cur_mut();
        if cur.anchor.is_none() {
            cur.anchor = Some(cur.caret);
        }
        cur.caret = caret;
    }
    /// Alt-click: removes the cursor the click lands on — its bare caret, or
    /// anywhere within its selection (so a selected caret is removable without
    /// hitting its exact end) — promoting a neighbour to primary; else adds a bare
    /// caret there as the new primary. The lone cursor stays.
    pub fn toggle_caret(&mut self, caret: usize) {
        let hit = self.cursors.iter().position(|c| {
            c.caret == caret
                || c.selection()
                    .is_some_and(|(lo, hi)| (lo..=hi).contains(&caret))
        });
        match hit {
            Some(i) if self.cursors.len() > 1 => {
                self.cursors.remove(i);
                if self.primary >= i {
                    self.primary = self.primary.saturating_sub(1);
                }
            }
            Some(_) => {}
            None => {
                self.cursors.push(Cursor {
                    caret,
                    anchor: None,
                });
                self.primary = self.cursors.len() - 1;
            }
        }
    }
}

/// One caret with its optional selection anchor (byte indices, UTF-8 boundaries).
/// A [`TextEditState`] holds one or more in [`cursors`](TextEditState::cursors).
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct Cursor {
    pub caret: usize,
    pub anchor: Option<usize>,
}

impl Cursor {
    /// The selection `(low, high)` byte range, or `None` when the caret is bare.
    pub fn selection(self) -> Option<(usize, usize)> {
        self.anchor
            .and_then(|a| (a != self.caret).then(|| (a.min(self.caret), a.max(self.caret))))
    }
}

/// Translates a batch of key events into editing actions under the given
/// modifier state, dropping those with no editing meaning. The reactive text input
/// maps events through [`edit_action`]; this batch form exists for tests.
#[cfg(test)]
pub(crate) fn edit_actions(
    events: &[KeyEvent],
    ctrl: bool,
    shift: bool,
    alt: bool,
) -> Vec<EditPress> {
    events
        .iter()
        .filter_map(|event| edit_action(event, ctrl, shift, alt))
        .collect()
}

/// The editing action an event maps to under `ctrl`/`shift`, or `None` for a
/// release or a key with no editing meaning. A repeat edits like a press; typed
/// text is handled separately via [`Input::typed`](default_host::Input::typed).
/// Shortcuts follow the *logical* layout (Ctrl+Z is undo wherever Z sits); a
/// non-latin layout falls back to the physical code (the desktop convention).
pub fn edit_action(event: &KeyEvent, ctrl: bool, shift: bool, alt: bool) -> Option<EditPress> {
    if !matches!(event.phase, Phase::Down | Phase::Repeat) {
        return None;
    }
    let key = event.logical.unwrap_or(event.code);
    // Alt line operations: Alt+Up/Down moves the line; Ctrl+Alt+Shift+Up/Down
    // duplicates it.
    if alt {
        let line_op = match (key, ctrl, shift) {
            (KeyCode::ArrowUp, false, false) => Some(EditAction::MoveLineUp),
            (KeyCode::ArrowDown, false, false) => Some(EditAction::MoveLineDown),
            (KeyCode::ArrowUp, true, true) => Some(EditAction::DuplicateLineUp),
            (KeyCode::ArrowDown, true, true) => Some(EditAction::DuplicateLineDown),
            // Ctrl+Alt+Up/Down add a cursor above/below.
            (KeyCode::ArrowUp, true, false) => Some(EditAction::AddCursorUp),
            (KeyCode::ArrowDown, true, false) => Some(EditAction::AddCursorDown),
            _ => None,
        };
        if let Some(action) = line_op {
            return Some(EditPress {
                action,
                shift,
                ctrl,
            });
        }
    }
    // Ctrl-only editing shortcuts take priority. Other Ctrl combos are *modified
    // navigation/edits* — Ctrl+arrow jumps by word, Ctrl+Backspace/Delete deletes a
    // word, Ctrl+Home/End goes to the document ends — so they fall through to the
    // keys below, carrying `ctrl` in the press for the apply step to interpret.
    if ctrl {
        let shortcut = match key {
            KeyCode::A => Some(EditAction::SelectAll),
            KeyCode::C => Some(EditAction::Copy),
            KeyCode::X => Some(EditAction::Cut),
            KeyCode::V => Some(EditAction::Paste),
            // Ctrl+Z undoes, Ctrl+Shift+Z and Ctrl+Y redo.
            KeyCode::Z if shift => Some(EditAction::Redo),
            KeyCode::Z => Some(EditAction::Undo),
            KeyCode::Y => Some(EditAction::Redo),
            // Ctrl+D selects the next occurrence; Ctrl+Shift+L selects all of them.
            KeyCode::D => Some(EditAction::SelectNextOccurrence),
            KeyCode::L if shift => Some(EditAction::SelectAllOccurrences),
            // Ctrl+L selects the line; Ctrl+Shift+K deletes it.
            KeyCode::L => Some(EditAction::SelectLine),
            KeyCode::K if shift => Some(EditAction::DeleteLine),
            _ => None,
        };
        if let Some(action) = shortcut {
            return Some(EditPress {
                action,
                shift,
                ctrl,
            });
        }
    }
    let action = match key {
        KeyCode::Backspace => EditAction::Backspace,
        KeyCode::Delete => EditAction::Delete,
        KeyCode::Enter => EditAction::Enter,
        KeyCode::Escape => EditAction::Escape,
        KeyCode::ArrowLeft => EditAction::Left,
        KeyCode::ArrowRight => EditAction::Right,
        KeyCode::ArrowUp => EditAction::Up,
        KeyCode::ArrowDown => EditAction::Down,
        KeyCode::Home => EditAction::Home,
        KeyCode::End => EditAction::End,
        // Tab indents, Shift+Tab outdents (a multi-line input captures Tab; a
        // single-line one lets it pass through for focus traversal).
        KeyCode::Tab if shift => EditAction::Outdent,
        KeyCode::Tab => EditAction::Indent,
        _ => return None,
    };
    Some(EditPress {
        action,
        shift,
        ctrl,
    })
}

/// How many reversible edits the undo history retains; pushing past it drops
/// the *oldest* edit. Insertions coalesce by word, so this is thousands of
/// words of history — a bound on what a session *retains*, not on what can
/// be edited (the hardware-bounded-capacity principle is about content;
/// history kept forever only leaks).
pub(crate) const UNDO_CAP: usize = 4096;

/// A single reversible edit: `text[start..start + after.len()]` currently holds
/// `after` and held `before` just prior. `caret`/`anchor` are the selection to
/// restore when the edit is undone.
#[derive(Clone)]
pub struct Edit {
    pub start: usize,
    pub before: String,
    pub after: String,
    pub caret: usize,
    pub anchor: Option<usize>,
    /// True when this edit continues into the next one as part of a single
    /// user action (a multi-cursor edit), so undo/redo replay the whole group as
    /// one step. False on a standalone edit and on a group's last edit.
    pub grouped: bool,
}

/// The MIME types a text-field paste accepts, in preference order.
pub const PASTE_MIMES: &[&str] = &[ClipboardItem::TEXT, "text/plain"];

/// Applies this frame's typed text and key presses to `text`/`state` (using
/// `clipboard` for copy/cut/paste). `pasted` is an out-of-band clipboard read (the
/// async Wayland path), inserted exactly like a synchronous paste.
pub fn apply(
    text: &mut String,
    state: &mut TextEditState,
    typed: &str,
    keys: &[EditPress],
    clipboard: &mut dyn Clipboard,
    pasted: Option<&ClipboardItem>,
) {
    // Build the index for fresh text and re-sync after an external mutation;
    // every `splice` below then maintains it incrementally. (A caller that
    // already synced this frame gets a cheap no-op; tests and fresh callers get
    // a self-contained `apply`.)
    sync_state(state, text);
    // A paste delivered out-of-band lands first (at every cursor), as its own step.
    if let Some(text_in) = pasted.and_then(ClipboardItem::as_text) {
        paste(text, state, &normalize_newlines(&text_in));
    }
    if !typed.is_empty() {
        for_each_cursor(text, state, |t, s| insert_typed(t, s, typed));
    }
    for press in keys {
        apply_press(text, state, press, clipboard);
    }
}

/// Applies one key press. Whole-field actions (select-all, copy/cut/paste,
/// undo/redo, escape) act once; per-caret edits and motions run at every cursor via
/// [`for_each_cursor`].
fn apply_press(
    text: &mut String,
    state: &mut TextEditState,
    press: &EditPress,
    clipboard: &mut dyn Clipboard,
) {
    match press.action {
        EditAction::SelectAll => {
            state.collapse();
            if !text.is_empty() {
                state.cur_mut().anchor = Some(0);
                state.cur_mut().caret = text.len();
            }
        }
        // Escape drops the secondary cursors; the component blurs only once there
        // were none left to clear.
        EditAction::Escape => state.collapse(),
        EditAction::Copy => copy_selections(text, state, clipboard),
        EditAction::Cut => {
            copy_selections(text, state, clipboard);
            for_each_cursor(text, state, |t, s| {
                if selection_range(s).is_some() {
                    delete_selection(t, s);
                }
            });
        }
        EditAction::Paste => {
            clipboard.request_paste(PASTE_MIMES);
            // A synchronous backend (in-app fallback, Win32, tests) answers at once;
            // the async Wayland backend answers later, arriving via `pasted`.
            if let Some(contents) = clipboard.take_paste().and_then(|item| item.as_text()) {
                let pasted = normalize_newlines(&contents);
                paste(text, state, &pasted);
            }
        }
        // Undo/redo replay recorded edits (one cursor's worth each) and collapse to
        // a single caret.
        EditAction::Undo => {
            state.collapse();
            undo(text, state);
        }
        EditAction::Redo => {
            state.collapse();
            redo(text, state);
        }
        // Multi-cursor gestures: add/select cursors based on the whole cursor set.
        EditAction::AddCursorUp => add_cursor_vertical(text, state, false),
        EditAction::AddCursorDown => add_cursor_vertical(text, state, true),
        EditAction::SelectNextOccurrence => select_next_occurrence(text, state),
        EditAction::SelectAllOccurrences => select_all_occurrences(text, state),
        action => {
            let (shift, ctrl) = (press.shift, press.ctrl);
            for_each_cursor(text, state, move |t, s| {
                apply_caret_action(t, s, action, shift, ctrl)
            });
        }
    }
}

/// One per-cursor edit or motion (everything except the whole-field actions handled
/// in [`apply_press`]), operating on the inline primary cursor.
fn apply_caret_action(
    text: &mut String,
    state: &mut TextEditState,
    action: EditAction,
    shift: bool,
    ctrl: bool,
) {
    match action {
        // Backspace and Delete agree while a selection exists: remove it.
        EditAction::Backspace | EditAction::Delete if selection_range(state).is_some() => {
            delete_selection(text, state);
        }
        EditAction::Backspace if ctrl => delete_word_left(text, state),
        EditAction::Delete if ctrl => delete_word_right(text, state),
        EditAction::Backspace => backspace(text, state),
        EditAction::Delete => delete_forward(text, state),
        EditAction::Enter => replace_selection(text, state, "\n"),
        EditAction::Left => horizontal(text, state, shift, ctrl, false),
        EditAction::Right => horizontal(text, state, shift, ctrl, true),
        // Ctrl+Home/End jump to the document ends; plain Home/End to the line.
        EditAction::Home => {
            move_to(
                state,
                shift,
                if ctrl {
                    0
                } else {
                    line_start(text, state.cur().caret)
                },
            );
        }
        EditAction::End => {
            move_to(
                state,
                shift,
                if ctrl {
                    text.len()
                } else {
                    line_end(text, state.cur().caret)
                },
            );
        }
        EditAction::Up => {
            if let Some(target) = vertical_target(text, state, true) {
                move_to(state, shift, target);
            }
        }
        EditAction::Down => {
            if let Some(target) = vertical_target(text, state, false) {
                move_to(state, shift, target);
            }
        }
        EditAction::SelectLine => select_line(text, state),
        EditAction::DeleteLine => delete_line(text, state),
        EditAction::MoveLineUp => move_line(text, state, true),
        EditAction::MoveLineDown => move_line(text, state, false),
        EditAction::DuplicateLineUp => duplicate_line(text, state, true),
        EditAction::DuplicateLineDown => duplicate_line(text, state, false),
        EditAction::Indent => reindent(text, state, true),
        EditAction::Outdent => reindent(text, state, false),
        // Whole-field / cursor-set actions are handled in `apply_press`.
        EditAction::Escape
        | EditAction::SelectAll
        | EditAction::Copy
        | EditAction::Cut
        | EditAction::Paste
        | EditAction::Undo
        | EditAction::Redo
        | EditAction::AddCursorUp
        | EditAction::AddCursorDown
        | EditAction::SelectNextOccurrence
        | EditAction::SelectAllOccurrences => {}
    }
}

/// Normalizes pasted line endings to `\n` (the Win32 clipboard delivers CRLF). The
/// editing layer treats `\n` as the one separator, so a stray `\r` would desync
/// columns/End/the line index. Typed text needs no pass — control chars are
/// already filtered.
fn normalize_newlines(text: &str) -> std::borrow::Cow<'_, str> {
    if !text.contains('\r') {
        return std::borrow::Cow::Borrowed(text);
    }
    std::borrow::Cow::Owned(text.replace("\r\n", "\n").replace('\r', "\n"))
}

/// The selected byte range `(low, high)`, or `None` when nothing is selected.
pub fn selection_range(state: &TextEditState) -> Option<(usize, usize)> {
    primary(state).selection()
}

pub(crate) fn primary(state: &TextEditState) -> Cursor {
    *state.cur()
}

/// A snapshot of all cursors — for gestures that grow the set then re-store it.
pub(crate) fn cursors(state: &TextEditState) -> Vec<Cursor> {
    state.cursors.clone()
}

/// Runs a single-cursor edit/motion `op` (which reads and writes the primary cursor,
/// `cur`/`cur_mut`) at **every** cursor. Cursors are visited low byte-offset first,
/// each made primary in turn with `primary` carrying a running offset so it lands at
/// the right place after earlier edits shift the text; the results are then
/// re-sorted and merged (see [`store_cursors`]). One cursor is a direct call.
fn for_each_cursor(
    text: &mut String,
    state: &mut TextEditState,
    op: impl Fn(&mut String, &mut TextEditState),
) {
    if state.cursors.len() == 1 {
        op(text, state);
        return;
    }
    state.cursors.sort_by_key(|c| (c.caret, c.anchor));
    let n = state.cursors.len();
    let mut offset = 0isize;
    let mut out = Vec::with_capacity(n);
    let undo_start = state.undo.len();
    for i in 0..n {
        // Make cursor `i` the active one, shifted by the edits already applied.
        let c = state.cursors[i];
        state.primary = i;
        state.cur_mut().caret = (c.caret as isize + offset).max(0) as usize;
        state.cur_mut().anchor = c.anchor.map(|a| (a as isize + offset).max(0) as usize);
        let before = text.len() as isize;
        op(text, state);
        offset += text.len() as isize - before;
        out.push(*state.cur());
    }
    store_cursors(state, out);
    // Tie this action's edits into one undo group: mark all but the last as
    // continuations, so a single undo/redo replays the whole multi-cursor edit.
    // Clamped because a history overflow mid-action (`splice` dropping the oldest at
    // `UNDO_CAP`) shifts indices — it then groups fewer edits, never a wrong slot.
    let last = state.undo.len().saturating_sub(1);
    for edit in state.undo.range_mut(undo_start.min(last)..last) {
        edit.grouped = true;
    }
}

/// Re-sorts `result` cursors low-to-high and merges any whose spans overlap, touch
/// or coincide (a bare caret is a zero-width span), then stores them as the new
/// [`cursors`](TextEditState::cursors) with the lowest as primary. The union keeps
/// the set disjoint and non-empty after a gesture or an edit brings two together.
fn store_cursors(state: &mut TextEditState, mut result: Vec<Cursor>) {
    let span = |c: Cursor| c.selection().unwrap_or((c.caret, c.caret));
    result.sort_by_key(|c| span(*c));
    let mut merged: Vec<Cursor> = Vec::with_capacity(result.len());
    for c in result {
        let (lo, hi) = span(c);
        if let Some(last) = merged.last_mut() {
            let (last_lo, last_hi) = span(*last);
            if lo <= last_hi {
                let (nlo, nhi) = (last_lo.min(lo), last_hi.max(hi));
                *last = if nlo == nhi {
                    Cursor {
                        caret: nlo,
                        anchor: None,
                    }
                } else {
                    Cursor {
                        caret: nhi,
                        anchor: Some(nlo),
                    }
                };
                continue;
            }
        }
        merged.push(c);
    }
    state.cursors = merged;
    state.primary = 0;
}

/// Copies every cursor's selection to the clipboard, joined top-to-bottom by `\n`
/// (so a multi-cursor copy round-trips as one-line-per-cursor). No-op with no
/// selections.
fn copy_selections(text: &str, state: &TextEditState, clipboard: &mut dyn Clipboard) {
    let mut all = cursors(state);
    all.sort_by_key(|c| c.caret);
    let parts: Vec<&str> = all
        .iter()
        .filter_map(|c| c.selection().map(|(lo, hi)| &text[lo..hi]))
        .collect();
    if !parts.is_empty() {
        clipboard.set(ClipboardItem::text(&parts.join("\n")));
    }
}

/// Inserts `pasted` at every cursor (replacing selections). When the clipboard has
/// exactly one line per cursor, each cursor receives its own line — the inverse of a
/// multi-cursor [`copy_selections`]; otherwise the whole text goes to each cursor.
fn paste(text: &mut String, state: &mut TextEditState, pasted: &str) {
    let count = state.cursors.len();
    let lines: Vec<&str> = pasted.split('\n').collect();
    if count > 1 && lines.len() == count {
        let next = std::cell::Cell::new(0usize);
        for_each_cursor(text, state, |t, s| {
            let i = next.get();
            next.set(i + 1);
            replace_selection(t, s, lines[i]);
        });
    } else {
        for_each_cursor(text, state, |t, s| replace_selection(t, s, pasted));
    }
}

/// Adds a secondary cursor one line below the bottom cursor (`down`) or above the
/// top one, at the same column. No-op at the document edge.
fn add_cursor_vertical(text: &str, state: &mut TextEditState, down: bool) {
    let all = cursors(state);
    let edge = if down {
        all.iter().max_by_key(|c| c.caret)
    } else {
        all.iter().min_by_key(|c| c.caret)
    }
    .copied()
    .unwrap_or_else(|| primary(state));

    // `vertical_target` reads the inline caret/line index; aim it from the edge.
    let saved = primary(state);
    state.cur_mut().caret = edge.caret;
    let target = vertical_target(text, state, !down);
    state.cur_mut().caret = saved.caret;
    state.cur_mut().anchor = saved.anchor;

    if let Some(caret) = target {
        let mut list = all;
        list.push(Cursor {
            caret,
            anchor: None,
        });
        store_cursors(state, list);
    }
}

/// The word (alphanumeric + `_`) straddling `caret`, as a `(start, end)` byte range;
/// an empty range when the caret is not on a word.
fn word_at(text: &str, caret: usize) -> (usize, usize) {
    let is_word = |c: char| c.is_alphanumeric() || c == '_';
    let start = text[..caret]
        .char_indices()
        .rev()
        .take_while(|(_, c)| is_word(*c))
        .last()
        .map_or(caret, |(i, _)| i);
    let mut end = caret;
    for (i, c) in text[caret..].char_indices() {
        if is_word(c) {
            end = caret + i + c.len_utf8();
        } else {
            break;
        }
    }
    (start, end)
}

/// Ctrl+D: select the word under the caret if nothing is selected yet; otherwise add
/// a cursor selecting the next occurrence of the selection (wrapping around).
fn select_next_occurrence(text: &str, state: &mut TextEditState) {
    let Some((lo, hi)) = primary(state).selection() else {
        let (start, end) = word_at(text, state.cur().caret);
        if start != end {
            state.cur_mut().anchor = Some(start);
            state.cur_mut().caret = end;
        }
        return;
    };
    let needle = text[lo..hi].to_string();
    let all = cursors(state);
    let max_end = all
        .iter()
        .filter_map(|c| c.selection().map(|(_, h)| h))
        .max()
        .unwrap_or(hi);
    let found = text[max_end..]
        .find(&needle)
        .map(|p| max_end + p)
        .or_else(|| text.find(&needle));
    if let Some(start) = found {
        let end = start + needle.len();
        if all.iter().all(|c| c.selection() != Some((start, end))) {
            let mut list = all;
            list.push(Cursor {
                caret: end,
                anchor: Some(start),
            });
            store_cursors(state, list);
        }
    }
}

/// Ctrl+Shift+L: replace the cursors with one per occurrence of the current
/// selection (or the word under the caret if nothing is selected).
fn select_all_occurrences(text: &str, state: &mut TextEditState) {
    let needle = match primary(state).selection() {
        Some((lo, hi)) => text[lo..hi].to_string(),
        None => {
            let (start, end) = word_at(text, state.cur().caret);
            if start == end {
                return;
            }
            text[start..end].to_string()
        }
    };
    let mut list = Vec::new();
    let mut from = 0;
    while let Some(p) = text[from..].find(&needle) {
        let start = from + p;
        let end = start + needle.len();
        list.push(Cursor {
            caret: end,
            anchor: Some(start),
        });
        from = end;
    }
    if !list.is_empty() {
        store_cursors(state, list);
    }
}

/// Inserts typed text at the caret (replacing any selection), coalescing with
/// the previous edit when that was itself a plain insertion ending exactly at
/// the caret and the new text does not open a new word — so undo steps back
/// over words, not over the per-frame keystroke chunks the input arrives in.
fn insert_typed(text: &mut String, state: &mut TextEditState, typed: &str) {
    let coalesce = selection_range(state).is_none()
        && !typed.starts_with(char::is_whitespace)
        && state.undo.back().is_some_and(|edit| {
            edit.before.is_empty() && edit.start + edit.after.len() == state.cur().caret
        });
    if !coalesce {
        replace_selection(text, state, typed);
        return;
    }
    // Extend the previous insertion in place: the text mutation happens as
    // usual, but the undo entry grows instead of multiplying. A fresh edit
    // still diverges history, so the redo stack drops like in `splice`.
    splice_text(text, state, state.cur().caret..state.cur().caret, typed);
    let edit = state.undo.back_mut().expect("checked by `coalesce` above");
    edit.after.push_str(typed);
    state.cur_mut().caret += typed.len();
    state.cur_mut().anchor = None;
    state.redo.clear();
}

/// The one mutation primitive: replace `text[range]` with `replacement`,
/// recording the inverse for undo and clearing the redo stack (a fresh edit
/// diverges history). Leaves the caret after the inserted text, no selection.
fn splice(text: &mut String, state: &mut TextEditState, range: Range<usize>, replacement: &str) {
    state.undo.push_back(Edit {
        start: range.start,
        before: text[range.clone()].to_string(),
        after: replacement.to_string(),
        caret: state.cur().caret,
        anchor: state.cur().anchor,
        grouped: false,
    });
    // Retention bound: the oldest edit falls off, the document is untouched.
    if state.undo.len() > UNDO_CAP {
        state.undo.pop_front();
    }
    state.redo.clear();
    splice_text(text, state, range.clone(), replacement);
    state.cur_mut().caret = range.start + replacement.len();
    state.cur_mut().anchor = None;
}

/// Re-syncs `state` to `text`. A fresh state gets its line index built (caret/
/// selection snapped into bounds). A state whose indexed length disagrees with
/// `text` was externally replaced (the length check catches any size-changing
/// edit; a *same-length* one is the caller's contract, see
/// [`TextEditState`]): rebuild the index, drop the
/// selection + undo/redo history (their offsets refer to the old text).
pub(crate) fn sync_state(state: &mut TextEditState, text: &str) {
    let fresh = state.line_starts.is_empty();
    if !fresh && state.indexed_len == text.len() {
        return;
    }
    rebuild_line_starts(&mut state.line_starts, text);
    state.indexed_len = text.len();
    state.cur_mut().caret = snap_to_boundary(text, state.cur().caret);
    if fresh {
        state.cur_mut().anchor = state
            .cur()
            .anchor
            .map(|anchor| snap_to_boundary(text, anchor));
    } else {
        // The old text's byte offsets — see the externally-replaced case above. The
        // extra cursors index the old text too, so drop them (avoiding an
        // out-of-bounds caret on the next edit), collapsing to the primary.
        state.cur_mut().anchor = None;
        state.collapse();
        state.undo.clear();
        state.redo.clear();
    }
}

/// Clamps `i` to the text's length and snaps it down onto a char boundary.
fn snap_to_boundary(text: &str, mut i: usize) -> usize {
    i = i.min(text.len());
    while !text.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// Performs the text + line-index mutation with no history bookkeeping — shared
/// by [`splice`], [`undo`], and [`redo`].
fn splice_text(
    text: &mut String,
    state: &mut TextEditState,
    range: Range<usize>,
    replacement: &str,
) {
    update_line_starts(&mut state.line_starts, range.clone(), replacement);
    text.replace_range(range, replacement);
    state.indexed_len = text.len();
    #[cfg(debug_assertions)]
    {
        let mut fresh = Vec::new();
        rebuild_line_starts(&mut fresh, text);
        debug_assert_eq!(state.line_starts, fresh, "incremental line index diverged");
    }
}

fn undo(text: &mut String, state: &mut TextEditState) {
    if undo_one(text, state).is_none() {
        return;
    }
    // Keep reversing while the new top is a grouped continuation (a multi-cursor
    // edit reverts as one step).
    while state.undo.back().is_some_and(|e| e.grouped) {
        undo_one(text, state);
    }
}

/// Reverses the most recent edit. Returns `None` when the undo stack is empty.
fn undo_one(text: &mut String, state: &mut TextEditState) -> Option<()> {
    let edit = state.undo.pop_back()?;
    let range = edit.start..edit.start + edit.after.len();
    splice_text(text, state, range, &edit.before);
    state.cur_mut().caret = edit.caret.min(text.len());
    state.cur_mut().anchor = edit.anchor;
    state.redo.push(edit);
    Some(())
}

fn redo(text: &mut String, state: &mut TextEditState) {
    // Replay the edit; while it was a grouped continuation, replay the rest.
    let mut grouped = match redo_one(text, state) {
        Some(g) => g,
        None => return,
    };
    while grouped {
        match redo_one(text, state) {
            Some(g) => grouped = g,
            None => break,
        }
    }
}

/// Re-applies the most recently undone edit, returning its `grouped` flag (whether
/// the group continues). `None` when the redo stack is empty.
fn redo_one(text: &mut String, state: &mut TextEditState) -> Option<bool> {
    let edit = state.redo.pop()?;
    let grouped = edit.grouped;
    let range = edit.start..edit.start + edit.before.len();
    splice_text(text, state, range, &edit.after);
    state.cur_mut().caret = edit.start + edit.after.len();
    state.cur_mut().anchor = None;
    state.undo.push_back(edit);
    Some(grouped)
}

fn replace_selection(text: &mut String, state: &mut TextEditState, s: &str) {
    let range = selection_range(state)
        .map_or(state.cur().caret..state.cur().caret, |(low, high)| {
            low..high
        });
    splice(text, state, range, s);
}

fn delete_selection(text: &mut String, state: &mut TextEditState) {
    if let Some((low, high)) = selection_range(state) {
        splice(text, state, low..high, "");
    }
}

fn backspace(text: &mut String, state: &mut TextEditState) {
    if state.cur().caret > 0 {
        let prev = prev_boundary(text, state.cur().caret);
        splice(text, state, prev..state.cur().caret, "");
    } else {
        state.cur_mut().anchor = None;
    }
}

fn delete_forward(text: &mut String, state: &mut TextEditState) {
    if state.cur().caret < text.len() {
        let next = next_boundary(text, state.cur().caret);
        splice(text, state, state.cur().caret..next, "");
    } else {
        state.cur_mut().anchor = None;
    }
}

/// Deletes from the caret back to the previous word start (Ctrl+Backspace). Only
/// reached with no selection (the selection case deletes that instead).
fn delete_word_left(text: &mut String, state: &mut TextEditState) {
    let target = prev_word(text, state.cur().caret);
    if target < state.cur().caret {
        splice(text, state, target..state.cur().caret, "");
    } else {
        state.cur_mut().anchor = None;
    }
}

/// Deletes from the caret forward to the next word start (Ctrl+Delete).
fn delete_word_right(text: &mut String, state: &mut TextEditState) {
    let target = next_word(text, state.cur().caret);
    if target > state.cur().caret {
        splice(text, state, state.cur().caret..target, "");
    } else {
        state.cur_mut().anchor = None;
    }
}

/// Start of the line after the one containing `i` (just past its newline), or
/// `text.len()` for the last line.
fn next_line_start(text: &str, i: usize) -> usize {
    let end = line_end(text, i);
    if end < text.len() { end + 1 } else { end }
}

/// Selects the whole line(s) the caret/selection spans, including the trailing
/// newline. With a selection already present, repeating grows it downward by a line.
fn select_line(text: &str, state: &mut TextEditState) {
    let (lo, hi) = selection_range(state).unwrap_or((state.cur().caret, state.cur().caret));
    state.cur_mut().anchor = Some(line_start(text, lo));
    state.cur_mut().caret = next_line_start(text, hi);
}

/// Deletes the whole line(s) the caret/selection spans. On the last line (no
/// trailing newline) it eats the preceding newline so no blank line is left.
fn delete_line(text: &mut String, state: &mut TextEditState) {
    let (lo, hi) = selection_range(state).unwrap_or((state.cur().caret, state.cur().caret));
    let mut start = line_start(text, lo);
    let end = next_line_start(text, hi);
    if end == text.len() && start > 0 {
        start -= 1; // the newline joining this line to the one above
    }
    splice(text, state, start..end, "");
}

/// Swaps the caret's line with the one above (`up`) or below — keeping the column.
/// Operates on the caret's line only (a multi-line selection is collapsed).
fn move_line(text: &mut String, state: &mut TextEditState, up: bool) {
    let cur_start = line_start(text, state.cur().caret);
    let cur_end = line_end(text, state.cur().caret);
    let col = state.cur().caret - cur_start;
    if up {
        if cur_start == 0 {
            return; // already the first line
        }
        let nl = cur_start - 1; // the '\n' between the previous line and this one
        let prev_start = line_start(text, nl);
        let cur_line = text[cur_start..cur_end].to_string();
        let prev_line = text[prev_start..nl].to_string();
        splice(
            text,
            state,
            prev_start..cur_end,
            &format!("{cur_line}\n{prev_line}"),
        );
        state.cur_mut().caret = prev_start + col;
    } else {
        if cur_end >= text.len() {
            return; // already the last line (no newline after it)
        }
        let next_start = cur_end + 1; // text[cur_end] is '\n'
        let next_end = line_end(text, next_start);
        let cur_line = text[cur_start..cur_end].to_string();
        let next_line = text[next_start..next_end].to_string();
        splice(
            text,
            state,
            cur_start..next_end,
            &format!("{next_line}\n{cur_line}"),
        );
        state.cur_mut().caret = cur_start + next_line.len() + 1 + col;
    }
    state.cur_mut().anchor = None;
}

/// Copies the caret's line above (`up`) or below, the caret following the copy.
fn duplicate_line(text: &mut String, state: &mut TextEditState, up: bool) {
    let start = line_start(text, state.cur().caret);
    let end = line_end(text, state.cur().caret);
    let col = state.cur().caret - start;
    let line = text[start..end].to_string();
    if up {
        splice(text, state, start..start, &format!("{line}\n"));
        state.cur_mut().caret = start + col;
    } else {
        splice(text, state, end..end, &format!("\n{line}"));
        state.cur_mut().caret = end + 1 + col;
    }
    state.cur_mut().anchor = None;
}

/// Indents (`add`) or outdents the line(s) the caret/selection touches, preserving
/// the caret + selection — using the field's [`IndentStyle`]. Tab with no — or a
/// single-line — selection just inserts one indent level at the caret; a
/// multi-line selection (and any outdent) is a whole-line operation done as one
/// undoable splice.
fn reindent(text: &mut String, state: &mut TextEditState, add: bool) {
    let indent = state.indent;
    let unit = indent.unit();
    let selection = selection_range(state);
    let spans_lines =
        selection.is_some_and(|(lo, hi)| line_start(text, lo) != line_start(text, hi));
    if add && !spans_lines {
        replace_selection(text, state, &unit);
        return;
    }
    let (lo, hi) = selection.unwrap_or((state.cur().caret, state.cur().caret));
    let block_start = line_start(text, lo);
    let block_end = line_end(text, hi);

    // Rebuild the block line-by-line, recording each line start and its byte delta
    // so the caret/anchor can be shifted to follow the text.
    let block = text[block_start..block_end].to_string();
    let mut rebuilt = String::with_capacity(block.len() + unit.len());
    let mut deltas: Vec<(usize, isize)> = Vec::new();
    let mut pos = block_start;
    for (i, line) in block.split('\n').enumerate() {
        if i > 0 {
            rebuilt.push('\n');
            pos += 1;
        }
        if add {
            rebuilt.push_str(&unit);
            rebuilt.push_str(line);
            deltas.push((pos, unit.len() as isize));
        } else {
            let removed = indent.outdent_len(line);
            rebuilt.push_str(&line[removed..]);
            deltas.push((pos, -(removed as isize)));
        }
        pos += line.len();
    }

    let (caret, anchor) = (state.cur().caret, state.cur().anchor);
    splice(text, state, block_start..block_end, &rebuilt);
    state.cur_mut().caret = shift_indexed(caret, &deltas);
    state.cur_mut().anchor = anchor.map(|a| shift_indexed(a, &deltas));
}

/// Shifts a byte position by [`reindent`]'s per-line deltas (ascending by line
/// start). Insertions move only positions strictly past the line start (so a
/// column-0 caret stays put); removals clamp a position inside the stripped run to
/// the new line start.
fn shift_indexed(pos: usize, deltas: &[(usize, isize)]) -> usize {
    let mut shift = 0isize;
    for &(line_start, delta) in deltas {
        if line_start > pos {
            break;
        }
        if delta >= 0 {
            if line_start < pos {
                shift += delta;
            }
        } else {
            shift -= ((-delta) as usize).min(pos - line_start) as isize;
        }
    }
    (pos as isize + shift).max(0) as usize
}

/// Left/right movement (by char, or by word when `ctrl`). Without shift, an
/// existing selection collapses to its near edge; with shift, it extends.
fn horizontal(text: &str, state: &mut TextEditState, shift: bool, ctrl: bool, right: bool) {
    if !shift
        && !ctrl
        && let Some((low, high)) = selection_range(state)
    {
        state.cur_mut().caret = if right { high } else { low };
        state.cur_mut().anchor = None;
        return;
    }
    let target = match (right, ctrl) {
        (true, false) => next_boundary(text, state.cur().caret),
        (false, false) => prev_boundary(text, state.cur().caret),
        (true, true) => next_word(text, state.cur().caret),
        (false, true) => prev_word(text, state.cur().caret),
    };
    move_to(state, shift, target);
}

/// Byte index of the start of the next word: skip the rest of the current word,
/// then any whitespace.
fn next_word(text: &str, mut i: usize) -> usize {
    while i < text.len() && !char_at(text, i).is_whitespace() {
        i = next_boundary(text, i);
    }
    while i < text.len() && char_at(text, i).is_whitespace() {
        i = next_boundary(text, i);
    }
    i
}

/// Byte index of the start of the previous word: skip preceding whitespace,
/// then the word characters.
fn prev_word(text: &str, mut i: usize) -> usize {
    while i > 0 && char_before(text, i).is_whitespace() {
        i = prev_boundary(text, i);
    }
    while i > 0 && !char_before(text, i).is_whitespace() {
        i = prev_boundary(text, i);
    }
    i
}

fn char_at(text: &str, i: usize) -> char {
    text[i..].chars().next().unwrap_or(' ')
}

fn char_before(text: &str, i: usize) -> char {
    text[..i].chars().next_back().unwrap_or(' ')
}

/// Moves the caret to `target`, extending the selection if `shift` is held and
/// clearing it otherwise.
fn move_to(state: &mut TextEditState, shift: bool, target: usize) {
    if shift {
        if state.cur().anchor.is_none() {
            state.cur_mut().anchor = Some(state.cur().caret);
        }
    } else {
        state.cur_mut().anchor = None;
    }
    state.cur_mut().caret = target;
}

fn prev_boundary(text: &str, i: usize) -> usize {
    text[..i].char_indices().next_back().map_or(0, |(b, _)| b)
}

fn next_boundary(text: &str, i: usize) -> usize {
    text[i..]
        .char_indices()
        .nth(1)
        .map_or(text.len(), |(b, _)| i + b)
}

/// Byte index of the start of the line containing `i`.
pub(crate) fn line_start(text: &str, i: usize) -> usize {
    text[..i].rfind('\n').map_or(0, |p| p + 1)
}

/// Byte index of the end of the line containing `i` (before the newline).
pub(crate) fn line_end(text: &str, i: usize) -> usize {
    text[i..].find('\n').map_or(text.len(), |p| i + p)
}

/// Target byte index for an up/down move keeping the column, or `None` at the
/// document's first/last line. Reads the line containing the caret from the
/// maintained [`line_starts`](TextEditState::line_starts) index rather than
/// rescanning for newlines, like the rest of the editing layer.
fn vertical_target(text: &str, state: &TextEditState, up: bool) -> Option<usize> {
    let starts = &state.line_starts;
    let line = line_at(starts, state.cur().caret);
    let (start, _) = line_span(starts, text.len(), line);
    let column = text[start..state.cur().caret].chars().count();
    let target = if up {
        line.checked_sub(1)?
    } else if line + 1 < starts.len() {
        line + 1
    } else {
        return None;
    };
    let (target_start, target_end) = line_span(starts, text.len(), target);
    Some(byte_at_column(text, target_start, target_end, column))
}

/// Byte index of the `column`-th char within `[start, end)`, clamped to `end`.
fn byte_at_column(text: &str, start: usize, end: usize, column: usize) -> usize {
    text[start..end]
        .char_indices()
        .nth(column)
        .map_or(end, |(offset, _)| start + offset)
}

/// Rebuilds `starts` from scratch: the byte offset where each line of `text`
/// begins (always starting with `0`). Used by [`sync_state`] for fresh or
/// externally-replaced text; edits then maintain it via
/// [`update_line_starts`]. `starts.len()` is the line count.
fn rebuild_line_starts(starts: &mut Vec<usize>, text: &str) {
    starts.clear();
    starts.push(0);
    starts.extend(text.match_indices('\n').map(|(index, _)| index + 1));
}

/// Patches `starts` for a splice without rescanning: drop the starts inside the
/// replaced span, shift those after by the size delta, splice in the
/// replacement's new newlines. Work is bounded by the lines *after* the edit.
fn update_line_starts(starts: &mut Vec<usize>, range: Range<usize>, replacement: &str) {
    let Range { start, end } = range;
    let delta = replacement.len() as isize - (end - start) as isize;
    // The suffix the edit touches: `pos..after` are line starts in
    // `(start, end]` (they sat on removed newlines), everything from `after`
    // on just shifts by the splice's size delta.
    let pos = starts.partition_point(|&p| p <= start);
    let after = pos + starts[pos..].partition_point(|&p| p <= end);
    for p in &mut starts[after..] {
        *p = (*p as isize + delta) as usize;
    }
    // The dropped span is replaced by the new lines `replacement` adds.
    let new_starts = replacement
        .match_indices('\n')
        .map(|(offset, _)| start + offset + 1);
    starts.splice(pos..after, new_starts);
}

/// Byte range `[start, end)` of line `index` (the `end` excludes the newline).
pub(crate) fn line_span(starts: &[usize], text_len: usize, index: usize) -> (usize, usize) {
    let start = starts[index];
    let end = starts.get(index + 1).map_or(text_len, |&next| next - 1);
    (start, end)
}

/// Index of the line containing byte `offset` (binary search over the starts).
pub(crate) fn line_at(starts: &[usize], offset: usize) -> usize {
    starts
        .partition_point(|&start| start <= offset)
        .saturating_sub(1)
}
