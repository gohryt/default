//! Platform-neutral input vocabulary + accumulation (backend-facing): the
//! per-frame [`Input`] a UI consumes, the [`Clipboard`] seam, the [`CursorIcon`] /
//! [`ResizeEdge`] / [`WindowAction`] a UI asks for, and [`InputState`] — a backend
//! translates native events into its calls and takes one [`Input`] per frame, so
//! every backend shares the per-frame semantics and only writes the translation.

use std::time::{Duration, Instant};

use default_draw::Vec2;

use crate::{KeyCode, KeyEvent, KeySet, Keys, Phase};

/// A clipboard payload: a MIME type and its raw bytes. Text is the common case
/// ([`text`](Self::text) / [`as_text`](Self::as_text)); other types (HTML,
/// images, app-specific formats) carry their bytes verbatim.
#[derive(Clone, Debug)]
pub struct ClipboardItem {
    pub mime: String,
    pub content: Vec<u8>,
}

impl ClipboardItem {
    /// The canonical UTF-8 plain-text MIME type.
    pub const TEXT: &'static str = "text/plain;charset=utf-8";

    /// A UTF-8 text item.
    pub fn text(text: &str) -> Self {
        Self {
            mime: Self::TEXT.to_string(),
            content: text.as_bytes().to_vec(),
        }
    }

    /// A raw item with an explicit MIME type.
    pub fn bytes(mime: impl Into<String>, content: Vec<u8>) -> Self {
        Self {
            mime: mime.into(),
            content,
        }
    }

    /// The content decoded as UTF-8 text, if it is valid UTF-8.
    pub fn as_text(&self) -> Option<String> {
        String::from_utf8(self.content.clone()).ok()
    }
}

/// The system clipboard, supplied by the host so the UI stays platform-agnostic;
/// both ends speak [`ClipboardItem`]s. Reading is a two-step *command*:
/// [`request_paste`](Self::request_paste) starts a read,
/// [`take_paste`](Self::take_paste) collects it. A synchronous backend answers at
/// once; the Wayland backend reads the selection pipe off the loop (so a
/// slow/same-process source never stalls it) and fulfils a later `take_paste`.
/// [`set`](Self::set) publishes a selection.
pub trait Clipboard {
    /// Publishes `item` as the selection.
    fn set(&mut self, item: ClipboardItem);

    /// Starts a read of the current selection, preferring `mimes` in order. The
    /// result is collected later via [`take_paste`](Self::take_paste). Inert by
    /// default (a clipboard that never pastes).
    fn request_paste(&mut self, _mimes: &[&str]) {}

    /// Takes a completed paste, if one is ready, consuming it. `None` while a
    /// request is still in flight (or none was made). Inert by default.
    fn take_paste(&mut self) -> Option<ClipboardItem> {
        None
    }
}

/// Input accumulated for a single frame.
#[derive(Clone, Default)]
pub struct Input {
    /// Pointer position in logical window pixels.
    pub pointer: Vec2,
    /// Cursor movement since the previous frame, in logical pixels.
    pub pointer_delta: Vec2,
    /// Whether the left button was pressed this frame (at `pointer`). One flag per
    /// frame deliberately: multiple presses in one frame (only at throttled rates)
    /// collapse into one click — a click is a hit test against this frame's
    /// geometry, and a repeat at the same point adds nothing
    /// [`click_count`](Self::click_count) doesn't. Keys take the lossless route
    /// ([`keys`](Self::keys) carries every edge).
    pub click: bool,
    /// Multi-click streak: `1` single, `2`/`3` double/triple (presses close in time
    /// and space; `0` when `click` is false). A field selects a word on `2`, a line
    /// on `3`.
    pub click_count: u8,
    /// Whether the left button is currently held (the press may have been in
    /// an earlier frame — `click` marks only the press edge).
    pub left_down: bool,
    /// Whether the pointer moved with the left button held this frame (a drag).
    pub drag: bool,
    /// Whether the right button is currently held.
    pub right_down: bool,
    /// Whether the middle button is currently held.
    pub middle_down: bool,
    /// Scroll this frame, in pixels (`x` horizontal; `y` positive scrolls
    /// content up).
    pub scroll: Vec2,
    /// Relative pointer motion in **unaccelerated device units** (a 3D camera wants
    /// this, applying its own sensitivity). Non-zero only while the pointer is
    /// locked (where the cursor freezes — so this is the only motion signal).
    pub raw_motion: Vec2,
    /// Seconds elapsed since the previous frame (for time-based animation).
    pub dt: f32,
    /// Printable text typed this frame.
    pub typed: String,
    /// Whether a redraw was explicitly requested by the window host/backend
    /// (e.g. on window expose, configure, or frame pacing release).
    pub needs_redraw: bool,
    /// The keyboard this frame: the held-set (modifiers are ordinary keys) plus
    /// this frame's edge events. Query it with [`Keys::held`] / [`Keys::chord`]
    /// — held modifiers are read through [`Keys::ctrl`] etc., not a flag here.
    pub keys: Keys,
}

/// The mouse cursor a widget wants shown while the pointer is over it. The
/// windowing backend maps it to the native cursor; resize cursors at a
/// borderless window's edges are added by the backend, not requested here.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum CursorIcon {
    /// The normal arrow.
    #[default]
    Default,
    /// An I-beam, over editable text.
    Text,
    /// A pointing hand, over something clickable.
    Pointer,
    /// A horizontal (east-west) resize arrow, over a vertical splitter.
    ResizeEw,
    /// A vertical (north-south) resize arrow, over a horizontal splitter.
    ResizeNs,
}

/// A window edge or corner, for resizing a borderless window. The windowing
/// backend interprets it (e.g. `xdg_toplevel.resize` on Wayland).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ResizeEdge {
    Top,
    Bottom,
    Left,
    Right,
    TopLeft,
    TopRight,
    BottomLeft,
    BottomRight,
}

/// A window-management request, performed by the windowing backend after the
/// frame. Used by a borderless window's custom chrome (a draggable title bar, a
/// resize grip). Without a backend that supports it, the request is a no-op.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum WindowAction {
    /// Begin an interactive move of the window (drag a custom title bar).
    Move,
    /// Begin an interactive resize from the given edge/corner.
    Resize(ResizeEdge),
    /// Minimize (iconify) the window.
    Minimize,
    /// Toggle the maximized state of the window.
    ToggleMaximize,
    /// Close the window (ends the run when it is the last one).
    Close,
}

/// How close (logical px) to a window edge a press starts a borderless
/// resize — the UX convention every backend shares.
pub const RESIZE_BORDER: f32 = 8.0;
/// One wheel notch (discrete step) is treated as this many logical pixels —
/// the scroll convention every backend shares.
pub const SCROLL_PIXELS_PER_NOTCH: f32 = 48.0;
/// A press within this of the previous one continues a multi-click streak
/// (double/triple click) — the desktop convention.
const MULTI_CLICK_INTERVAL: Duration = Duration::from_millis(400);
/// …and within this many logical pixels of it; further away starts over.
const MULTI_CLICK_RADIUS: f32 = 4.0;

/// Which window edge/corner the cursor at logical `(x, y)` is within `border` of,
/// for borderless resize. `None` when not near an edge. Backend-facing.
pub fn resize_edge_at(x: f32, y: f32, size: Vec2, border: f32) -> Option<ResizeEdge> {
    let left = x <= border;
    let right = x >= size.x - border;
    let top = y <= border;
    let bottom = y >= size.y - border;
    Some(match (top, bottom, left, right) {
        (true, _, true, _) => ResizeEdge::TopLeft,
        (true, _, _, true) => ResizeEdge::TopRight,
        (_, true, true, _) => ResizeEdge::BottomLeft,
        (_, true, _, true) => ResizeEdge::BottomRight,
        (true, ..) => ResizeEdge::Top,
        (_, true, ..) => ResizeEdge::Bottom,
        (_, _, true, _) => ResizeEdge::Left,
        (_, _, _, true) => ResizeEdge::Right,
        _ => return None,
    })
}

/// Per-frame input accumulation shared by every backend. Backend-facing: the
/// backend feeds native events in and takes one [`Input`] per frame.
#[derive(Default)]
pub struct InputState {
    pointer: Vec2,
    pointer_delta: Vec2,
    left_down: bool,
    pending_click: bool,
    /// Multi-click streak (1 = single, 2 = double, 3 = triple, capped):
    /// presses chained within [`MULTI_CLICK_INTERVAL`] and
    /// [`MULTI_CLICK_RADIUS`] continue it.
    click_streak: u8,
    last_click: Option<Instant>,
    last_click_pos: Vec2,
    pending_click_count: u8,
    pending_drag: bool,
    right_down: bool,
    middle_down: bool,
    pending_scroll: Vec2,
    /// Unaccelerated relative pointer motion accumulated for this frame —
    /// fed by the backend while the pointer is locked (Wayland relative
    /// pointer / Win32 Raw Input).
    pending_raw_motion: Vec2,
    pending_text: String,
    pending_events: Vec<KeyEvent>,
    /// Keys currently held, by physical code — the source of both the per-frame
    /// held-set snapshot ([`Keys::held`]) and, on keyboard-focus loss (whose
    /// real releases go to another window), a synthesized release for each via
    /// [`release_held_keys`](Self::release_held_keys). Modifiers live here too
    /// (they are ordinary keys). A `Vec` over a set: a hand holds a few keys,
    /// and `KeyCode` is `Copy`.
    held_keys: Vec<KeyCode>,
    /// A high surrogate from a prior `WM_CHAR` awaiting its low surrogate to
    /// reassemble a non-BMP character (see [`push_utf16`](Self::push_utf16)).
    pending_surrogate: Option<u16>,
}

impl InputState {
    /// The current pointer position (surface-local logical px). A backend reads it e.g. to hint a
    /// pointer lock's release position so the cursor doesn't jump on unlock.
    pub fn pointer(&self) -> Vec2 {
        self.pointer
    }

    /// Pointer moved to logical position `(x, y)`.
    pub fn motion(&mut self, x: f32, y: f32) {
        self.pointer_delta.x += x - self.pointer.x;
        self.pointer_delta.y += y - self.pointer.y;
        self.pointer = Vec2::new(x, y);
        if self.left_down {
            self.pending_drag = true;
        }
    }

    /// The compositor teleported the pointer (`wl_pointer.warp`, e.g. on pointer-lock release) — set
    /// the position WITHOUT contributing a delta or starting a drag; a warp is not a user move.
    pub fn warp(&mut self, x: f32, y: f32) {
        self.pointer = Vec2::new(x, y);
    }

    /// Left button pressed/released (a press is a click this frame). Presses
    /// close in time and space chain into a multi-click streak, surfaced as
    /// [`Input::click_count`] (2 = double, 3 = triple).
    pub fn left(&mut self, pressed: bool) {
        if pressed {
            let now = Instant::now();
            let near = (self.pointer.x - self.last_click_pos.x).abs() <= MULTI_CLICK_RADIUS
                && (self.pointer.y - self.last_click_pos.y).abs() <= MULTI_CLICK_RADIUS;
            let chained = near
                && self
                    .last_click
                    .is_some_and(|at| now.duration_since(at) <= MULTI_CLICK_INTERVAL);
            self.click_streak = if chained {
                (self.click_streak + 1).min(3)
            } else {
                1
            };
            self.last_click = Some(now);
            self.last_click_pos = self.pointer;
            self.pending_click = true;
            self.pending_click_count = self.click_streak;
            self.left_down = true;
        } else {
            self.left_down = false;
        }
    }

    pub fn right(&mut self, pressed: bool) {
        self.right_down = pressed;
    }

    pub fn middle(&mut self, pressed: bool) {
        self.middle_down = pressed;
    }

    /// Relative pointer motion in unaccelerated device units — delivered by
    /// the backend while the pointer is locked, where the cursor itself stops
    /// moving. Accumulates into [`Input::raw_motion`]; deliberately does not
    /// touch the cursor position or drag state (a locked pointer drives a
    /// camera, not the UI).
    pub fn relative_motion(&mut self, dx: f32, dy: f32) {
        self.pending_raw_motion.x += dx;
        self.pending_raw_motion.y += dy;
    }

    /// Whether either Shift key is held (modifiers are ordinary keys in
    /// `held_keys` now, not a separate flag).
    fn shift_held(&self) -> bool {
        self.held_keys.contains(&KeyCode::ShiftLeft)
            || self.held_keys.contains(&KeyCode::ShiftRight)
    }

    /// Whether either Control key is held.
    fn ctrl_held(&self) -> bool {
        self.held_keys.contains(&KeyCode::ControlLeft)
            || self.held_keys.contains(&KeyCode::ControlRight)
    }

    /// Scroll by `(horizontal, vertical)` logical pixels; shift routes the wheel
    /// to horizontal scroll (for long lines), the common desktop convention.
    pub fn scroll(&mut self, horizontal: f32, vertical: f32) {
        if self.shift_held() {
            self.pending_scroll.x += horizontal + vertical;
        } else {
            self.pending_scroll.x += horizontal;
            self.pending_scroll.y += vertical;
        }
    }

    /// A key event by physical `code` and (layout) `logical` key, with the typed
    /// text (if any) for a press. Modifiers arrive through this same path — a
    /// `Control_L` press is a `KeyCode::ControlLeft` `Down` — so the held-set
    /// tracks them like any other key.
    pub fn key(
        &mut self,
        code: KeyCode,
        logical: Option<KeyCode>,
        phase: Phase,
        text: Option<&str>,
    ) {
        match phase {
            // A repeat re-reports the same code; hold each key once.
            Phase::Down => {
                if !self.held_keys.contains(&code) {
                    self.held_keys.push(code);
                }
            }
            Phase::Up => self.held_keys.retain(|&held| held != code),
            Phase::Repeat => {}
        }
        self.pending_events.push(KeyEvent {
            code,
            logical,
            phase,
        });
        // Printable text on a press or repeat, but not under Ctrl (shortcuts).
        if matches!(phase, Phase::Down | Phase::Repeat)
            && !self.ctrl_held()
            && let Some(text) = text
        {
            self.pending_text
                .extend(text.chars().filter(|c| !c.is_control()));
        }
    }

    /// Appends one typed UTF-16 code unit, dropping control characters — for
    /// backends that deliver text separately from keys (Win32 `WM_CHAR`). Since
    /// `WM_CHAR` sends one unit per message, a non-BMP character arrives as a
    /// surrogate pair: the high half waits in `pending_surrogate` to combine with
    /// the next low half; a lone/unmatched surrogate is dropped (not U+FFFD).
    pub fn push_utf16(&mut self, unit: u16) {
        let ch = if (0xD800..=0xDBFF).contains(&unit) {
            // High surrogate: wait for the low half, replacing any stale one.
            self.pending_surrogate = Some(unit);
            return;
        } else if (0xDC00..=0xDFFF).contains(&unit) {
            // Low surrogate: pair it with the pending high surrogate; with none,
            // drop the orphaned unit.
            let Some(high) = self.pending_surrogate.take() else {
                return;
            };
            char::decode_utf16([high, unit]).next().and_then(Result::ok)
        } else {
            // A plain BMP code unit: any pending high surrogate is now orphaned.
            self.pending_surrogate = None;
            char::from_u32(unit as u32)
        };
        if let Some(ch) = ch
            && !ch.is_control()
        {
            self.pending_text.push(ch);
        }
    }

    /// Synthesizes a release for every key still held and resets the modifier
    /// state. Backends call this when the window loses keyboard focus: the
    /// real releases will be delivered to whichever window gains it, so a
    /// widget tracking held keys off the raw stream (a WASD cluster) would
    /// otherwise see them stuck down forever. The synthesized strokes carry
    /// the modifiers as last known — the state the presses were seen with.
    pub fn release_held_keys(&mut self) {
        for code in std::mem::take(&mut self.held_keys) {
            // Held keys are tracked by physical code alone; a release a
            // raw-stream widget matches by `code` needs no layout half. Emptying
            // `held_keys` also clears any held modifier — a stale held Ctrl would
            // turn the next focus-gain keystroke into a phantom shortcut.
            self.pending_events.push(KeyEvent {
                code,
                logical: None,
                phase: Phase::Up,
            });
        }
        // A surrogate pair split by the focus switch never completes: its low
        // half went to the other window, and pairing the stale high half with
        // a *later* low surrogate would type the wrong character.
        self.pending_surrogate = None;
    }

    /// Whether this frame carried an interaction whose settled result needs one
    /// more frame to display (a click, a key, or typed text).
    pub fn has_activity(&self) -> bool {
        self.pending_click || !self.pending_events.is_empty() || !self.pending_text.is_empty()
    }

    /// Builds this frame's [`Input`] and resets the per-frame accumulators
    /// (held state — cursor, buttons, modifiers — persists).
    pub fn take_frame(&mut self, dt: f32) -> Input {
        // The held-set snapshot: this frame's keyboard state for `Keys::held` /
        // chord matching (built from the held physical codes, modifiers among
        // them).
        let mut held = KeySet::EMPTY;
        for &code in &self.held_keys {
            held.insert(code);
        }
        let input = Input {
            pointer: self.pointer,
            pointer_delta: self.pointer_delta,
            click: self.pending_click,
            click_count: self.pending_click_count,
            left_down: self.left_down,
            drag: self.pending_drag,
            right_down: self.right_down,
            middle_down: self.middle_down,
            scroll: self.pending_scroll,
            raw_motion: self.pending_raw_motion,
            dt,
            typed: std::mem::take(&mut self.pending_text),
            needs_redraw: false,
            keys: Keys::from_held(held, std::mem::take(&mut self.pending_events)),
        };
        self.pending_click = false;
        self.pending_click_count = 0;
        self.pending_drag = false;
        self.pending_scroll = Vec2::default();
        self.pending_raw_motion = Vec2::default();
        self.pointer_delta = Vec2::default();
        input
    }
}
