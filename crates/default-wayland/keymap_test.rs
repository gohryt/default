use default_host::KeyCode;

use crate::keymap::{keycode_from_evdev, keycode_from_keysym};

/// Latin letter keysyms map to their letters, with uppercase (shifted)
/// keysyms folded — Shift+Z stays the logical Z.
#[test]
fn keysyms_map_latin_letters_case_folded() {
    assert_eq!(keycode_from_keysym(u32::from(b'a')), Some(KeyCode::A));
    assert_eq!(keycode_from_keysym(u32::from(b'z')), Some(KeyCode::Z));
    assert_eq!(keycode_from_keysym(u32::from(b'Z')), Some(KeyCode::Z));
    assert_eq!(keycode_from_keysym(u32::from(b'5')), Some(KeyCode::Digit5));
}

/// Keys the enum cannot name — a Cyrillic letter (XK_Cyrillic_ya), a symbol —
/// have no logical half; shortcut matching then falls back to the physical
/// code.
#[test]
fn unnameable_keysyms_yield_none() {
    assert_eq!(keycode_from_keysym(0x06D1), None); // XK_Cyrillic_ya (я)
    assert_eq!(keycode_from_keysym(u32::from(b'!')), None); // shifted AZERTY digit
}

/// The physical map stays layout-independent: KEY_Z (44) is the Z position
/// regardless of what the layout makes it produce.
#[test]
fn evdev_codes_stay_physical() {
    assert_eq!(keycode_from_evdev(44), KeyCode::Z);
    assert_eq!(keycode_from_evdev(17), KeyCode::W);
}
