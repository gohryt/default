//! The system appearance the platform exposes — the OS colour scheme and accent —
//! a neutral contract a backend fills (the XDG `org.freedesktop.appearance` portal
//! on Linux) and the design system maps onto its theme. No UI dependency.

/// The OS colour-scheme preference (the XDG `color-scheme` setting: `0`/`1`/`2`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ColorScheme {
    /// No preference expressed — the app keeps its own default.
    #[default]
    NoPreference,
    /// Prefer a dark theme.
    Dark,
    /// Prefer a light theme.
    Light,
}

/// What a backend read from the OS appearance settings: the colour-scheme
/// preference and the accent colour (RGB in `0..=1`, `None` when the platform
/// exposes none). Neutral — the design system turns it into a theme. Default is no
/// preference and no accent (a platform that reports nothing).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Appearance {
    pub color_scheme: ColorScheme,
    pub accent: Option<[f64; 3]>,
}
