//! Translating Linux evdev keycodes (as delivered by Wayland's `wl_keyboard`) to
//! `default-2d`'s toolkit-agnostic [`KeyCode`](default_host::KeyCode).
//!
//! These are *physical* positions (the codes from `linux/input-event-codes.h`),
//! so the WASD cluster and shortcuts stay layout-independent. The Win32
//! backend (`default-windows`) has its own table mapping Win32 scancodes.

use default_host::KeyCode::{self, *};

/// Maps an xkb keysym to the key's identity under the *active layout* — the logical
/// half of a key event; the physical half comes from [`keycode_from_evdev`]. Latin
/// letter/digit keysyms equal their codepoints, so [`KeyCode::from_latin`] applies
/// (case-folded); anything else (a Cyrillic letter, a shifted AZERTY symbol) is
/// `None` and shortcut matching falls back to the physical code. Special keys need
/// no entries — their two identities agree.
pub fn keycode_from_keysym(raw: u32) -> Option<KeyCode> {
    char::from_u32(raw).and_then(KeyCode::from_latin)
}

/// Maps a raw evdev keycode to a [`KeyCode`]. Unknown keys map to
/// [`KeyCode::Unidentified`]; printable text flows separately via `KeyEvent::utf8`.
pub fn keycode_from_evdev(code: u32) -> KeyCode {
    match code {
        // Letter rows (KEY_Q = 16, KEY_A = 30, KEY_Z = 44, …).
        30 => A,
        48 => B,
        46 => C,
        32 => D,
        18 => E,
        33 => F,
        34 => G,
        35 => H,
        23 => I,
        36 => J,
        37 => K,
        38 => L,
        50 => M,
        49 => N,
        24 => O,
        25 => P,
        16 => Q,
        19 => R,
        31 => S,
        20 => T,
        22 => U,
        47 => V,
        17 => W,
        45 => X,
        21 => Y,
        44 => Z,
        // Number row (KEY_1 = 2 … KEY_9 = 10, KEY_0 = 11).
        2 => Digit1,
        3 => Digit2,
        4 => Digit3,
        5 => Digit4,
        6 => Digit5,
        7 => Digit6,
        8 => Digit7,
        9 => Digit8,
        10 => Digit9,
        11 => Digit0,
        57 => Space,
        28 => Enter,
        14 => Backspace,
        111 => Delete,
        15 => Tab,
        1 => Escape,
        105 => ArrowLeft,
        106 => ArrowRight,
        103 => ArrowUp,
        108 => ArrowDown,
        102 => Home,
        107 => End,
        104 => PageUp,
        109 => PageDown,
        // Modifiers are ordinary keys now (the held-set tracks them). xkb also
        // reports the modifier mask, which the backend syncs as a fallback.
        29 => ControlLeft,
        97 => ControlRight,
        42 => ShiftLeft,
        54 => ShiftRight,
        56 => AltLeft,
        100 => AltRight,
        125 => SuperLeft,
        126 => SuperRight,
        _ => Unidentified,
    }
}
