//! The Wayland windowing backend — implements the [`default_host`] seam over **our own wire
//! protocol** (`default-wayland-wire`) and a dmabuf present path. There is **no
//! libwayland** (`smithay-client-toolkit`/`wayland-client`/`wayland-backend`/`raw-window-handle`
//! are gone): the backend speaks the Wayland wire protocol directly and presents via exported
//! dmabuf `wl_buffer`s instead of a `VK_KHR_wayland_surface` swapchain. Linux-only in practice (the
//! wire crate is `#![cfg(target_os = "linux")]`); `#![cfg(unix)]`, so it compiles to nothing
//! off-platform.

#![cfg(target_os = "linux")]

// Toolkit-agnostic keycode mapping (evdev/keysym → `default_host::KeyCode`), shared by the wire
// backend; pure functions, no libwayland.
mod keymap;

// The Wayland-native backend on our wire protocol: connection/registry, the event loop,
// dmabuf present, seat input (+ C libxkbcommon), scale, decoration, clipboard, multi-window, and the
// file-dialog/waker plumbing.
#[cfg(target_os = "linux")]
mod wire_backend;
// Entries the GPU glue calls: `run` (drives one or more `Surface`s + a `WaylandPresenter` over
// the wire) and `present_demo` (the static-UI milestone validator).
#[cfg(target_os = "linux")]
pub use wire_backend::{present_demo, run};

#[cfg(test)]
mod keymap_test;
