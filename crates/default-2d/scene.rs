//! Default UI framework.
//!
//! The composition model is built from three entities — Layout, Panel and
//! Widget — expressed as a retained widget tree with a Xilem-style reactive
//! view layer (the [`reactive`] module). A [`Shell`] hosts a reactive
//! [`Widget`](reactive::Widget) and turns input into a [`DrawList`](default_draw::DrawList)
//! each frame; it is GPU-agnostic and owns no windows. The [`host`] module is
//! the seam a windowing backend (`default-wayland`, `default-windows`, …)
//! implements against: the application picks a backend crate with `cfg` and
//! hands it a [`Shell`] plus a [`Host`].
#![feature(allocator_api)]

pub mod arena;
pub mod edit;
pub mod host;
pub mod layout;
pub mod reactive;
pub mod shell;
pub mod surface;
pub mod text;

#[cfg(test)]
mod driver_test;
#[cfg(test)]
mod edit_test;
#[cfg(test)]
mod reactive_test;
#[cfg(test)]
mod shell_test;

pub use arena::FrameArena;
pub use default_draw::ImageId;
// The platform-services + input contract lives in `default-host` (UI-free, so the
// backends can use it without our UI); re-exported here for this crate's own callers.
pub use default_host::{
    Appearance, Binding, Chord, Clipboard, ClipboardItem, ColorScheme, CursorIcon, FileDialog,
    FileDialogKind, FileDialogOptions, FileDialogOutcome, FileDialogRequest, FileFilter,
    FilePicker, FontAtlas, Input, KeyCode, KeyEvent, Keymap, Keys, Phase, ResizeEdge, Scope, Waker,
    WindowAction, key,
};
// The Linux-only dmabuf present seam (Wayland-native backend).
#[cfg(target_os = "linux")]
pub use default_host::{PlaneLayout, RenderedFrame, WaylandPresenter};
// Re-export the shared bump arena under its framework name as well.
pub use default_memory::Arena;
pub use edit::{Cursor, IndentStyle, TextEditState};
pub use host::{
    DefaultFontManager, Face, FontId, FontManager, Host, Surface, Window, WindowConfig, WindowId,
    WindowManager,
};
pub use layout::{Axis, Dock, Edges, Layout, Side, Splitter};
pub use shell::Shell;
pub use surface::{ReactiveSurface, surfaces};
pub use text::{Font, FontData};
