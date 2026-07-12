//! The windowing seam — now defined in the UI-free `default-host` crate, so a
//! backend (`default-wayland`/`default-windows`) drives it without naming this UI.
//! This module keeps the `default_2d::host::*` paths working and holds the UI
//! [`FontManager`] (which bakes the `Font` shaper, so it stays on the UI side; a
//! [`ReactiveSurface`](crate::ReactiveSurface) bundles it into a `default-host`
//! [`Surface`] the backend drives).

mod fonts;

pub use default_host::{
    CursorTarget, EVENT_PACING_FALLBACK, Host, InputState, RESIZE_BORDER, SCROLL_PIXELS_PER_NOTCH,
    Surface, Waker, Window, WindowCommand, WindowConfig, WindowDriver, WindowId, WindowManager,
    WindowSet, resize_edge_at,
};
pub use fonts::{DefaultFontManager, Face, FontId, FontManager};
