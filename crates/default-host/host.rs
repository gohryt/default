//! The neutral platform-services contract: framework-agnostic types a windowing
//! backend (`default-wayland`, `default-windows`) or a service backend
//! (`default-dbus`'s XDG portal) speaks, with **no dependency on the UI core**.
//! `default-2d` consumes the same contract and re-exports it for its own callers,
//! so a backend (and this crate) stays usable inside another UI framework.
//!
//! It holds the full contract: the windowing seam (`Window`/`Host`/`WindowDriver`/
//! `WindowSet`), the input/keymap/keys layer, and the self-contained services — the
//! file-dialog seam ([`FilePicker`]/[`FileDialog`]) and the app [`Waker`].
//! (`default-2d::host` keeps only the UI-specific font atlas.)

mod appearance;
mod config;
mod driver;
mod file_dialog;
mod font;
mod input;
mod keymap;
mod keys;
mod runtime;
mod wake;
mod window;
mod window_set;

#[cfg(test)]
mod input_test;
#[cfg(test)]
mod keymap_test;
#[cfg(test)]
mod keys_test;

pub use appearance::{Appearance, ColorScheme};
pub use config::WindowConfig;
pub use driver::{CursorTarget, EVENT_PACING_FALLBACK, WindowDriver};
pub use file_dialog::{
    FileDialog, FileDialogKind, FileDialogOptions, FileDialogOutcome, FileDialogRequest,
    FileFilter, FilePicker,
};
pub use font::FontAtlas;
pub use input::{
    Clipboard, ClipboardItem, CursorIcon, Input, InputState, RESIZE_BORDER, ResizeEdge,
    SCROLL_PIXELS_PER_NOTCH, WindowAction, resize_edge_at,
};
pub use keymap::{Binding, Keymap, Scope};
pub use keys::{Chord, EditAction, EditPress, KeyCode, KeyEvent, KeySet, Keys, Phase, key};
pub use runtime::{Host, Surface, WindowCommand, WindowManager};
// The Linux-only dmabuf present seam (Wayland-native backend).
#[cfg(target_os = "linux")]
pub use runtime::{PlaneLayout, RenderedFrame, WaylandPresenter};
pub use wake::Waker;
pub use window::{Window, WindowId};
pub use window_set::WindowSet;
