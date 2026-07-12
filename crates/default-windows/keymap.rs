//! Translating Win32 PS/2 set-1 scancodes (from `WM_KEY*`) to `default-2d`'s
//! toolkit-agnostic [`KeyCode`](default_host::KeyCode).
//!
//! These are *physical* positions, so the WASD cluster and shortcuts stay
//! layout-independent. The Wayland backend (`default-wayland`) has its own
//! table mapping evdev keycodes.

#![cfg(windows)]

use default_host::KeyCode;
use windows::Win32::UI::Input::KeyboardAndMouse::{
    VIRTUAL_KEY, VK_DELETE, VK_DOWN, VK_END, VK_HOME, VK_LEFT, VK_NEXT, VK_PRIOR, VK_RIGHT, VK_UP,
};

/// Maps the character a key produces under the *active layout*
/// (`MapVirtualKeyW(vk, MAPVK_VK_TO_CHAR)`) to the logical half of a key event; the
/// physical half comes from [`keycode_from_scancode`]. [`KeyCode::from_latin`] does
/// the work (case-folded); anything outside latin letters/digits (a Cyrillic
/// letter, a symbol, a dead key) is `None` and shortcut matching falls back to the
/// physical code. Special keys need no entries — their two identities agree.
pub fn keycode_from_layout_char(ch: u32) -> Option<KeyCode> {
    char::from_u32(ch).and_then(KeyCode::from_latin)
}

/// Maps a Win32 PS/2 set-1 scancode (from `WM_KEY*` lParam bits 16–23, with the
/// extended flag from bit 24) to a [`KeyCode`]. Like the evdev map, these are
/// physical positions; printable text flows separately via `WM_CHAR`. `vk` is
/// the message's virtual key, consulted only for the NumLock-off numpad (see
/// below).
pub fn keycode_from_scancode(scancode: u32, extended: bool, vk: u16) -> KeyCode {
    use KeyCode::*;
    if extended {
        // The arrow/navigation cluster (as opposed to the numpad) is the
        // extended variant of these scancodes.
        return match scancode {
            0x4B => ArrowLeft,
            0x4D => ArrowRight,
            0x48 => ArrowUp,
            0x50 => ArrowDown,
            0x47 => Home,
            0x4F => End,
            0x49 => PageUp,
            0x51 => PageDown,
            0x53 => Delete,
            0x1C => Enter, // numpad Enter
            // Right-hand modifiers and the Windows keys are the extended
            // variants — modifiers are ordinary keys now, tracked in the held-set.
            0x1D => ControlRight,
            0x38 => AltRight,
            0x5B => SuperLeft,
            0x5C => SuperRight,
            _ => Unidentified,
        };
    }
    // With NumLock off the numpad acts as a navigation cluster: Win32 then
    // delivers *non-extended* scancodes (0x47–0x53) but navigation virtual
    // keys — the VK is how it reports what the key currently does, so map it
    // first. With NumLock on the same scancodes arrive as `VK_NUMPAD*`
    // (unmatched here): the digit flows through `WM_CHAR` as text.
    let key = VIRTUAL_KEY(vk);
    if key == VK_UP {
        return ArrowUp;
    } else if key == VK_DOWN {
        return ArrowDown;
    } else if key == VK_LEFT {
        return ArrowLeft;
    } else if key == VK_RIGHT {
        return ArrowRight;
    } else if key == VK_HOME {
        return Home;
    } else if key == VK_END {
        return End;
    } else if key == VK_PRIOR {
        return PageUp;
    } else if key == VK_NEXT {
        return PageDown;
    } else if key == VK_DELETE {
        return Delete;
    }
    match scancode {
        0x1E => A,
        0x30 => B,
        0x2E => C,
        0x20 => D,
        0x12 => E,
        0x21 => F,
        0x22 => G,
        0x23 => H,
        0x17 => I,
        0x24 => J,
        0x25 => K,
        0x26 => L,
        0x32 => M,
        0x31 => N,
        0x18 => O,
        0x19 => P,
        0x10 => Q,
        0x13 => R,
        0x1F => S,
        0x14 => T,
        0x16 => U,
        0x2F => V,
        0x11 => W,
        0x2D => X,
        0x15 => Y,
        0x2C => Z,
        0x02 => Digit1,
        0x03 => Digit2,
        0x04 => Digit3,
        0x05 => Digit4,
        0x06 => Digit5,
        0x07 => Digit6,
        0x08 => Digit7,
        0x09 => Digit8,
        0x0A => Digit9,
        0x0B => Digit0,
        0x39 => Space,
        0x1C => Enter,
        0x0E => Backspace,
        0x0F => Tab,
        0x01 => Escape,
        // Left-hand modifiers (and the unique-scancode right Shift) — ordinary
        // keys in the held-set. Right Ctrl/Alt are the extended forms above.
        0x1D => ControlLeft,
        0x2A => ShiftLeft,
        0x36 => ShiftRight,
        0x38 => AltLeft,
        _ => Unidentified,
    }
}
