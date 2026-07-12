//! The keyboard vocabulary. Two orthogonal axes (the winit/Bevy/ImGui-1.87
//! convergence):
//! - **Keys are events with a [`Phase`]** (`Down`/`Up`/`Repeat`); query a *state*
//!   ([`Keys::held`]) or an *edge* ([`Keys::just_pressed`]/[`Keys::just_released`]).
//! - **Modifiers are ordinary keys** — Ctrl/Shift/Alt/Super are [`KeyCode`]s in
//!   the held-set, so any key can act as a modifier (no fixed modifier triple).
//!
//! [`Keys`] is the per-frame state; a [`Chord`] (built with [`key`]) is an
//! allocation-free matcher: trigger + phase + required holds.
//!
//! ```
//! # use default_host::{KeyCode, key};
//! key(KeyCode::Tab).tap().ctrl();              // Ctrl held, Tab pressed-and-released
//! key(KeyCode::N).down().holding(KeyCode::T);  // hold T, press N — arbitrary keys
//! key(KeyCode::W).down().exact();              // W with no other key held
//! ```

/// A toolkit-independent key identity. One enum serves both halves of a
/// [`KeyEvent`]: [`code`](KeyEvent::code) is the *physical position* (WASD stays
/// layout-independent), [`logical`](KeyEvent::logical) the meaning under the active
/// layout (Ctrl+Z is undo wherever Z sits). Modifiers are ordinary variants in the
/// held-set.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum KeyCode {
    A,
    B,
    C,
    D,
    E,
    F,
    G,
    H,
    I,
    J,
    K,
    L,
    M,
    N,
    O,
    P,
    Q,
    R,
    S,
    T,
    U,
    V,
    W,
    X,
    Y,
    Z,
    Digit0,
    Digit1,
    Digit2,
    Digit3,
    Digit4,
    Digit5,
    Digit6,
    Digit7,
    Digit8,
    Digit9,
    Space,
    Enter,
    Backspace,
    Delete,
    Tab,
    Escape,
    ArrowLeft,
    ArrowRight,
    ArrowUp,
    ArrowDown,
    Home,
    End,
    PageUp,
    PageDown,
    ControlLeft,
    ControlRight,
    ShiftLeft,
    ShiftRight,
    AltLeft,
    AltRight,
    SuperLeft,
    SuperRight,
    /// Any key the host did not translate to a known code.
    Unidentified,
}

/// The letter keys in alphabetical order and the digit keys in numeric order
/// — the one char→key mapping behind [`KeyCode::from_latin`].
const LETTERS: [KeyCode; 26] = {
    use KeyCode::*;
    [
        A, B, C, D, E, F, G, H, I, J, K, L, M, N, O, P, Q, R, S, T, U, V, W, X, Y, Z,
    ]
};
const DIGITS: [KeyCode; 10] = {
    use KeyCode::*;
    [
        Digit0, Digit1, Digit2, Digit3, Digit4, Digit5, Digit6, Digit7, Digit8, Digit9,
    ]
};

impl KeyCode {
    /// The key a latin letter or digit names, case-folded — the one
    /// char→key mapping shared by the backends (building a stroke's logical
    /// half from an xkb keysym or a Win32 layout character) and the keymap
    /// parser. `None` for anything else: a Cyrillic letter, a symbol, a
    /// dead key — the callers then fall back to the physical code.
    pub fn from_latin(ch: char) -> Option<Self> {
        match ch.to_ascii_lowercase() {
            ch @ 'a'..='z' => Some(LETTERS[(ch as u8 - b'a') as usize]),
            ch @ '0'..='9' => Some(DIGITS[(ch as u8 - b'0') as usize]),
            _ => None,
        }
    }

    /// Parse a lowercase or mixed-case key name into a `KeyCode`.
    pub fn from_name(name: &str) -> Option<Self> {
        let name = name.to_ascii_lowercase();
        let mut chars = name.chars();
        if let (Some(ch), None) = (chars.next(), chars.next())
            && let Some(key) = Self::from_latin(ch)
        {
            return Some(key);
        }
        Some(match name.as_str() {
            "space" => KeyCode::Space,
            "enter" => KeyCode::Enter,
            "backspace" => KeyCode::Backspace,
            "delete" => KeyCode::Delete,
            "tab" => KeyCode::Tab,
            "escape" | "esc" => KeyCode::Escape,
            "left" => KeyCode::ArrowLeft,
            "right" => KeyCode::ArrowRight,
            "up" => KeyCode::ArrowUp,
            "down" => KeyCode::ArrowDown,
            "home" => KeyCode::Home,
            "end" => KeyCode::End,
            "pageup" | "pgup" => KeyCode::PageUp,
            "pagedown" | "pgdn" => KeyCode::PageDown,
            "ctrl" => KeyCode::ControlLeft,
            "shift" => KeyCode::ShiftLeft,
            "alt" => KeyCode::AltLeft,
            "super" | "cmd" | "meta" => KeyCode::SuperLeft,
            _ => return None,
        })
    }
}

/// What a key event is: a key going down, a key going up, or a repeat from
/// holding it. The two halves of the old `pressed`/`repeat` pair, made explicit.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Phase {
    Down,
    Up,
    Repeat,
}

/// One key event this frame. Carries the key's two identities — match game-style
/// binds (a WASD cluster) on [`code`](Self::code), text shortcuts (Ctrl+Z) on
/// [`logical`](Self::logical) with a fallback to `code` — and its [`Phase`].
/// Modifiers are *not* fields here: they live in the held-set ([`Keys`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct KeyEvent {
    /// The key's *physical position*, independent of the active layout.
    pub code: KeyCode,
    /// The key's meaning under the *active layout*, when it lands on a key this
    /// enum can name; `None` otherwise (a non-latin layout, a symbol). Shortcut
    /// matching falls back to `code` then — the desktop convention for e.g.
    /// Cyrillic layouts, where Ctrl+Z follows the latin key under the С.
    pub logical: Option<KeyCode>,
    pub phase: Phase,
}

/// A set of keys, one bit per [`KeyCode`] (there are fewer than 64). The held-set
/// is one of these; so is each "must be held" group inside a [`Chord`]. All
/// operations are a single machine word — no allocation, `Copy`.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct KeySet(u64);

impl KeySet {
    pub const EMPTY: KeySet = KeySet(0);

    /// The singleton set holding just `code`.
    pub const fn of(code: KeyCode) -> KeySet {
        KeySet(1 << code as u32)
    }

    /// Whether `code` is in the set.
    pub const fn contains(self, code: KeyCode) -> bool {
        self.0 & (1 << code as u32) != 0
    }

    /// Whether the two sets share any key.
    pub const fn intersects(self, other: KeySet) -> bool {
        self.0 & other.0 != 0
    }

    /// Whether every key in this set is also in `other` (subset test).
    pub const fn subset_of(self, other: KeySet) -> bool {
        self.0 & !other.0 == 0
    }

    pub fn insert(&mut self, code: KeyCode) {
        self.0 |= 1 << code as u32;
    }
}

impl std::ops::BitOr for KeySet {
    type Output = KeySet;
    fn bitor(self, rhs: KeySet) -> KeySet {
        KeySet(self.0 | rhs.0)
    }
}

/// The per-frame keyboard state: the set of keys currently held (modifiers
/// included, as ordinary keys) plus this frame's edge events. The host
/// maintains the held-set across frames and snapshots it here; widgets query it
/// in the UI core's per-frame `tick` — as state ([`held`](Self::held))
/// or edges ([`just_pressed`](Self::just_pressed)), or against a [`Chord`].
#[derive(Clone, Default)]
pub struct Keys {
    pub(crate) held: KeySet,
    pub(crate) events: Vec<KeyEvent>,
}

impl Keys {
    /// Synthesize a one-frame keyboard snapshot from a held-set (`held`, modifiers
    /// included as ordinary keys) and this frame's edge `events`. A backend builds
    /// the equivalent incrementally across frames through the window driver; this
    /// is the one-shot form for code that produces input directly rather than from
    /// an OS event stream — input replay, scripting, a custom driver, or a test
    /// driving a widget without a real backend.
    pub fn synthesize(held: &[KeyCode], events: Vec<KeyEvent>) -> Keys {
        let mut set = KeySet::EMPTY;
        for &code in held {
            set.insert(code);
        }
        Keys { held: set, events }
    }

    /// A one-frame snapshot from an already-built held [`KeySet`] and this frame's
    /// edge `events` — the form a windowing backend's input accumulator uses (it
    /// maintains the [`KeySet`] across frames; `synthesize` is the from-`KeyCode`s
    /// convenience).
    pub fn from_held(held: KeySet, events: Vec<KeyEvent>) -> Keys {
        Keys { held, events }
    }

    /// Whether `code` is held down right now (a *state* — true every frame from
    /// press to release). What a game polls for continuous movement.
    pub fn held(&self, code: KeyCode) -> bool {
        self.held.contains(code)
    }

    /// Whether `code` went down this frame (the press *edge*).
    pub fn just_pressed(&self, code: KeyCode) -> bool {
        self.events
            .iter()
            .any(|event| event.code == code && event.phase == Phase::Down)
    }

    /// Whether `code` went up this frame (the release edge — the completed
    /// press→release a "tap" fires on).
    pub fn just_released(&self, code: KeyCode) -> bool {
        self.events
            .iter()
            .any(|event| event.code == code && event.phase == Phase::Up)
    }

    /// Whether either Control key is held.
    pub fn ctrl(&self) -> bool {
        self.held(KeyCode::ControlLeft) || self.held(KeyCode::ControlRight)
    }

    /// Whether either Shift key is held.
    pub fn shift(&self) -> bool {
        self.held(KeyCode::ShiftLeft) || self.held(KeyCode::ShiftRight)
    }

    /// Whether either Alt key is held.
    pub fn alt(&self) -> bool {
        self.held(KeyCode::AltLeft) || self.held(KeyCode::AltRight)
    }

    /// This frame's edge events, in order — the lossless stream for an app that
    /// wants to handle keys by hand instead of through [`held`](Self::held) /
    /// [`chord`](Self::chord).
    pub fn events(&self) -> &[KeyEvent] {
        &self.events
    }

    /// Whether this frame produced the event `want` describes (its trigger's
    /// phase fired with the required keys held).
    pub fn chord(&self, want: Chord) -> bool {
        self.events
            .iter()
            .any(|event| want.matches_event(event, self.held))
    }
}

/// A precise key-combination matcher: a trigger, the [`Phase`] to fire on, and the
/// keys that must be held. Built fluently with [`key`]; `Copy` and allocation-free.
/// Holds match the held-set, so *any* key is a "modifier" (`Ctrl+S` and `T+N` are
/// the same construction); a hold is permissive by default ([`exact`](Self::exact)
/// forbids extras).
#[derive(Clone, Copy)]
pub struct Chord {
    trigger: KeyCode,
    phase: Phase,
    /// Match the trigger's logical key (default, for text shortcuts) or its
    /// physical code (for game binds).
    logical: bool,
    /// Each non-empty group must intersect the held-set — a group with more than
    /// one key is an OR (e.g. left-or-right Control from [`ctrl`](Self::ctrl)).
    holds: [KeySet; 4],
    hold_count: u8,
    /// Keys that must *not* be held.
    forbid: KeySet,
    /// When set, no key may be held beyond the trigger and the holds.
    exact: bool,
}

/// Starts a [`Chord`] triggered by `trigger`. Defaults to the press edge, the
/// logical key, and no held requirement — refine with the builder methods.
pub fn key(trigger: KeyCode) -> Chord {
    Chord {
        trigger,
        phase: Phase::Down,
        logical: true,
        holds: [KeySet::EMPTY; 4],
        hold_count: 0,
        forbid: KeySet::EMPTY,
        exact: false,
    }
}

impl Chord {
    /// Fire on the trigger's press edge (the default).
    #[must_use]
    pub fn down(mut self) -> Self {
        self.phase = Phase::Down;
        self
    }

    /// Fire on the trigger's release edge.
    #[must_use]
    pub fn up(mut self) -> Self {
        self.phase = Phase::Up;
        self
    }

    /// Fire on the trigger's release edge — the readable name for "pressed and
    /// released" (a completed tap). Same as [`up`](Self::up).
    #[must_use]
    pub fn tap(self) -> Self {
        self.up()
    }

    /// Fire on the trigger's auto-repeat edge (held long enough to repeat).
    #[must_use]
    pub fn repeat(mut self) -> Self {
        self.phase = Phase::Repeat;
        self
    }

    /// Match the trigger by physical position instead of its logical key (for a
    /// WASD-style bind that must ignore the layout).
    #[must_use]
    pub fn physical(mut self) -> Self {
        self.logical = false;
        self
    }

    /// Require `code` to be held when the trigger fires. Chain it for more keys.
    #[must_use]
    pub fn holding(mut self, code: KeyCode) -> Self {
        self.push_hold(KeySet::of(code));
        self
    }

    /// Require either Control key held (sugar over [`holding`](Self::holding)).
    #[must_use]
    pub fn ctrl(mut self) -> Self {
        self.push_hold(KeySet::of(KeyCode::ControlLeft) | KeySet::of(KeyCode::ControlRight));
        self
    }

    /// Require either Shift key held.
    #[must_use]
    pub fn shift(mut self) -> Self {
        self.push_hold(KeySet::of(KeyCode::ShiftLeft) | KeySet::of(KeyCode::ShiftRight));
        self
    }

    /// Require either Alt key held.
    #[must_use]
    pub fn alt(mut self) -> Self {
        self.push_hold(KeySet::of(KeyCode::AltLeft) | KeySet::of(KeyCode::AltRight));
        self
    }

    /// Require either Super (logo / command) key held.
    #[must_use]
    pub fn super_(mut self) -> Self {
        self.push_hold(KeySet::of(KeyCode::SuperLeft) | KeySet::of(KeyCode::SuperRight));
        self
    }

    /// Forbid `code` from being held (e.g. `Ctrl+S` but not `Ctrl+Shift+S`).
    #[must_use]
    pub fn without(mut self, code: KeyCode) -> Self {
        self.forbid = self.forbid | KeySet::of(code);
        self
    }

    /// Forbid *any* key beyond the trigger and the required holds — the strict
    /// form, when an extra modifier should mean a different binding.
    #[must_use]
    pub fn exact(mut self) -> Self {
        self.exact = true;
        self
    }

    fn push_hold(&mut self, set: KeySet) {
        let slot = self.hold_count as usize;
        if slot < self.holds.len() {
            self.holds[slot] = set;
            self.hold_count += 1;
        }
    }

    /// Whether `event` (with `held` the keys down at the time) is the event this
    /// chord describes.
    pub(crate) fn matches_event(&self, event: &KeyEvent, held: KeySet) -> bool {
        if event.phase != self.phase {
            return false;
        }
        let key = if self.logical {
            event.logical.unwrap_or(event.code)
        } else {
            event.code
        };
        if key != self.trigger {
            return false;
        }
        for group in &self.holds[..self.hold_count as usize] {
            if !held.intersects(*group) {
                return false;
            }
        }
        if held.intersects(self.forbid) {
            return false;
        }
        if self.exact {
            let mut allowed = KeySet::of(self.trigger);
            for group in &self.holds[..self.hold_count as usize] {
                allowed = allowed | *group;
            }
            if !held.subset_of(allowed) {
                return false;
            }
        }
        true
    }

    /// The number of held groups required — the keymap's specificity tie-break
    /// (more held keys = a more specific binding).
    pub(crate) fn hold_count(&self) -> usize {
        self.hold_count as usize
    }

    /// Whether this chord requires Ctrl or Alt held — the keymap keeps such
    /// bindings live while a text field is focused (a bare or Shift-only binding
    /// yields to typing instead). Shift alone does not count (Shift+letter is a
    /// capital being typed).
    pub(crate) fn live_while_focused(&self) -> bool {
        let mods = KeySet::of(KeyCode::ControlLeft)
            | KeySet::of(KeyCode::ControlRight)
            | KeySet::of(KeyCode::AltLeft)
            | KeySet::of(KeyCode::AltRight);
        self.holds[..self.hold_count as usize]
            .iter()
            .any(|group| group.intersects(mods))
    }
}

/// An editing action (everything that is not literal typed text), derived from a
/// [`KeyEvent`] by the UI core's `edit` module.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EditAction {
    Backspace,
    Delete,
    Enter,
    Left,
    Right,
    Up,
    Down,
    Home,
    End,
    /// Blurs the focused text field.
    Escape,
    /// Selects the entire text.
    SelectAll,
    /// Copies the selection to the clipboard.
    Copy,
    /// Copies the selection to the clipboard and removes it.
    Cut,
    /// Inserts the clipboard contents (replacing the selection).
    Paste,
    /// Reverts the most recent edit.
    Undo,
    /// Re-applies the most recently undone edit.
    Redo,
    /// Selects the caret's whole line (incl. its newline); repeats grow downward.
    SelectLine,
    /// Deletes the caret's whole line(s).
    DeleteLine,
    /// Swaps the caret's line with the one above / below (Alt+Up / Alt+Down).
    MoveLineUp,
    MoveLineDown,
    /// Copies the caret's line above / below, the caret following the copy.
    DuplicateLineUp,
    DuplicateLineDown,
    /// Indents / outdents the caret's line(s) by one level (Tab / Shift+Tab in a
    /// multi-line input).
    Indent,
    Outdent,
    /// Adds a secondary cursor one line above / below the edge cursor, same column
    /// (Ctrl+Alt+Up / Ctrl+Alt+Down).
    AddCursorUp,
    AddCursorDown,
    /// Selects the word under the caret, then each press adds a cursor selecting the
    /// next occurrence of it (Ctrl+D).
    SelectNextOccurrence,
    /// Selects every occurrence of the current word/selection at once (Ctrl+Shift+L).
    SelectAllOccurrences,
}

/// An editing action with its modifiers. Shift extends the selection; ctrl turns
/// arrow movement into word movement.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct EditPress {
    pub action: EditAction,
    pub shift: bool,
    pub ctrl: bool,
}
