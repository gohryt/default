//! Window identity + the raw-window-handle source a renderer host builds a GPU
//! surface from — backend-facing, no UI.

use raw_window_handle::{
    DisplayHandle, HandleError, HasDisplayHandle, HasWindowHandle, RawDisplayHandle,
    RawWindowHandle, WindowHandle,
};

/// A handle to the platform window, enough to create a GPU surface from it:
/// implements `raw-window-handle`'s [`HasWindowHandle`] + [`HasDisplayHandle`], so
/// a host hands it to e.g. a Vulkan constructor. `Copy` (raw handles + size);
/// the handles stay valid for the window's life, which the backend guarantees.
#[derive(Clone, Copy)]
pub struct Window {
    raw_window: RawWindowHandle,
    raw_display: RawDisplayHandle,
    width: u32,
    height: u32,
}

impl Window {
    /// Wraps a backend's raw window/display handles + the drawable's physical pixel
    /// size. Backend-facing.
    ///
    /// # Safety
    /// The pointers inside `raw_window`/`raw_display` must be valid for as
    /// long as this `Window` (or any of its copies) can be used — the
    /// [`HasWindowHandle`]/[`HasDisplayHandle`] impls hand out borrows that
    /// claim validity without further checks.
    pub unsafe fn new(
        raw_window: RawWindowHandle,
        raw_display: RawDisplayHandle,
        width: u32,
        height: u32,
    ) -> Self {
        Self {
            raw_window,
            raw_display,
            width,
            height,
        }
    }

    /// Physical pixel width of the drawable surface (logical × HiDPI scale), for
    /// sizing the initial GPU swapchain.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Physical pixel height of the drawable surface.
    pub fn height(&self) -> u32 {
        self.height
    }
}

impl HasWindowHandle for Window {
    fn window_handle(&self) -> Result<WindowHandle<'_>, HandleError> {
        // SAFETY: validity is the constructor's contract — the backend keeps
        // the native window alive for as long as this handle is used.
        Ok(unsafe { WindowHandle::borrow_raw(self.raw_window) })
    }
}

impl HasDisplayHandle for Window {
    fn display_handle(&self) -> Result<DisplayHandle<'_>, HandleError> {
        // SAFETY: as above — the display outlives the call.
        Ok(unsafe { DisplayHandle::borrow_raw(self.raw_display) })
    }
}

/// Identifies one window in a multi-window run (a backend's `run_multi`).
/// Stable for the window's lifetime; the value is its position in the spec list
/// passed to `run_multi`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WindowId(pub usize);
