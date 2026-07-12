//! The standard design system's **tokens** — the named colour/spacing values that
//! the core primitives (e.g. `column`'s gap, the focus ring) and the standard
//! `components` both read. Grouped here as one replaceable set rather than scattered
//! private consts — the hook a future theme overrides.
//! `pub` so the components can read them across the eventual crate boundary.

use default_draw::Color;

/// Inner padding of controls and the gap between stacked elements.
pub const PAD: f32 = 10.0;
pub const GAP: f32 = 4.0;
/// The neutral control background — a button/field/select surface.
pub const BUTTON_BG: Color = Color::rgba(1.0, 1.0, 1.0, 0.06);
/// Foreground ink on a control.
pub const BUTTON_INK: Color = Color::rgb(0.85, 0.86, 0.90);
/// Accent fill — a checked box, a slider's filled track.
pub const CHECK_INK: Color = Color::rgb(0.30, 0.50, 0.85);
/// Width of the keyboard-focus ring (the focus layer's visible cue).
pub const FOCUS_RING: f32 = 2.0;
/// Colour of the keyboard-focus ring.
pub const FOCUS_RING_COLOR: Color = Color::rgba(0.45, 0.62, 0.95, 0.9);
/// Vertical padding of editable text widgets (field / text area / select).
pub const FIELD_PAD_Y: f32 = 4.0;
