//! Hosts a reactive [`Widget`](crate::reactive::Widget) and drives one frame:
//! route input/keyboard/focus through the retained tree, paint to a [`DrawList`],
//! and surface what the frame asked of the backend (redraw, fullscreen/pointer-
//! lock, a file dialog).

use std::time::Duration;

use default_draw::{Alloc, DrawList, Vec2};
use default_host::{Clipboard, CursorIcon, FileDialogRequest, Input, Keymap, WindowAction};

use crate::{
    layout::Layout,
    reactive::{ReactiveRoot, reactive_root},
    text::Font,
};

/// What a frame asked of the host, for the windowing backend to read back through
/// the [`Shell`] getters: another frame, a window move/resize, a fullscreen or
/// pointer-lock change, a native file dialog. The [`Shell`] rebuilds one per frame
/// from the reactive root's requests.
#[derive(Default)]
pub(crate) struct Requests {
    pub redraw: bool,
    /// A *timed* redraw (`request_redraw_after`): one more frame after this delay,
    /// then idle — the power-saving alternative to `redraw` for a fixed-cadence
    /// step. Shortest request wins.
    pub redraw_after: Option<Duration>,
    pub window_action: Option<WindowAction>,
    /// A fullscreen state change (`Some(target)`).
    pub fullscreen: Option<bool>,
    /// A pointer-lock state change (`Some(target)`).
    pub pointer_lock: Option<bool>,
    /// A native file dialog a widget asked to open this frame, for the backend to
    /// fulfill off-thread.
    pub file_dialog: Option<FileDialogRequest>,
    pub screenshot: bool,
}

/// Owns the window's reactive root and the `Requests` the last frame produced.
pub struct Shell {
    /// Sizing suggestion for window initialization.
    initial_size: Vec2,
    /// The minimum boundary the window can be resized to.
    min_size: Vec2,
    /// The layout of the window, if the root represents a layout grid.
    layout: Option<Layout>,
    /// What the widget asked of the host on the last `frame` (another frame, a
    /// fullscreen or pointer-lock change, a file dialog), for the windowing
    /// backend to read through the getters below.
    requests: Requests,
    /// The reactive retained tree this shell drives each frame.
    reactive: Box<dyn ReactiveRoot>,
}

impl Shell {
    /// A shell whose content is a reactive [`Widget`](crate::reactive::Widget)
    /// driven directly by the window loop. The widget's view tree provides the
    /// window layout (its initial / minimum size) dynamically.
    pub fn reactive<W: crate::reactive::Widget>(widget: W) -> Self {
        Self::reactive_in(widget, Alloc::Global)
    }

    /// Like [`reactive`](Self::reactive), but the reactive tree's **draw list**
    /// allocates through `alloc` — the PMR-style [`Alloc`] seam for retained
    /// vertex/index buffers (see `custom_allocator` example). Frame-local scratch
    /// is separate: each window host owns a [`crate::FrameArena`], resets it every
    /// frame, and exposes it via [`UpdateCx::arena`](crate::reactive::UpdateCx::arena).
    /// Do not wrap that arena in `Alloc::Custom` for the draw list — it would free
    /// GPU-uploadable buffers on reset.
    pub fn reactive_in<W: crate::reactive::Widget>(widget: W, alloc: Alloc) -> Self {
        let (initial_size, min_size, layout, reactive) = reactive_root(widget, alloc);
        Self {
            initial_size,
            min_size,
            layout,
            requests: Requests::default(),
            reactive,
        }
    }

    /// The window's layout, if any.
    pub fn layout(&self) -> Option<&Layout> {
        self.layout.as_ref()
    }

    /// Sizing suggestion for window initialization.
    pub fn initial_size(&self) -> Vec2 {
        self.initial_size
    }

    /// The minimum boundary the window can be resized to.
    pub fn min_size(&self) -> Vec2 {
        self.min_size
    }

    /// Installs (or replaces) the window's [`Keymap`]: its key chords fire
    /// command names to the hosted widget's
    /// [`command`](crate::reactive::Widget::command) hook, dispatched each frame
    /// after the focused element consumed its keys. Can be set before the first
    /// frame (held until the reactive host is built) or swapped at runtime.
    pub fn set_keymap(&mut self, keymap: Keymap) {
        self.reactive.set_keymap(keymap);
    }

    /// Mutable access to the installed keymap, for runtime additions
    /// ([`Keymap::add`]). `None` before any keymap is set.
    pub fn keymap_mut(&mut self) -> Option<&mut Keymap> {
        self.reactive.keymap_mut()
    }

    /// Whether a caret-bearing widget (a text field) held keyboard focus on the
    /// last frame — what drives the caret blink. Focus held by a caret-less
    /// widget (an open drop-down's "focus = open" state) reads `false`
    /// deliberately: there is no caret to blink, so the backends skip the blink
    /// wakeups entirely.
    pub fn is_focused(&self) -> bool {
        self.reactive.is_focused()
    }

    /// Whether the widget requested another frame on the last `frame` call (an
    /// animation or game loop in progress). The host uses this to keep rendering.
    pub fn wants_redraw(&self) -> bool {
        self.requests.redraw
    }

    /// The timed-redraw delay the last frame requested
    /// ([`UpdateCx::request_redraw_after`](crate::reactive::UpdateCx::request_redraw_after)),
    /// if any — the backend wakes after it for one more frame, then idles. The
    /// power-saving alternative to [`wants_redraw`](Self::wants_redraw) for a
    /// fixed-cadence game step or a deferred task.
    pub fn redraw_after(&self) -> Option<std::time::Duration> {
        self.requests.redraw_after
    }

    /// Whether the widget requested a screenshot on the last `frame` call.
    pub fn screenshot_request(&self) -> bool {
        self.requests.screenshot
    }

    /// A window move/resize a widget requested on the last `frame`, for the
    /// windowing backend to perform (custom title bar / resize grip).
    pub fn window_action(&self) -> Option<WindowAction> {
        self.requests.window_action
    }

    /// A fullscreen state change a widget requested on the last `frame`
    /// ([`UpdateCx::set_fullscreen`](crate::reactive::UpdateCx::set_fullscreen)),
    /// for the windowing backend to apply.
    pub fn fullscreen_request(&self) -> Option<bool> {
        self.requests.fullscreen
    }

    /// A pointer-lock change a widget requested on the last `frame`
    /// ([`UpdateCx::set_pointer_lock`](crate::reactive::UpdateCx::set_pointer_lock)),
    /// for the backend to apply: lock hides the cursor and routes motion into
    /// `Input::raw_motion`.
    pub fn pointer_lock_request(&self) -> Option<bool> {
        self.requests.pointer_lock
    }

    /// Takes the native file dialog a widget asked to open on the last `frame`,
    /// for the windowing backend to fulfill off-thread. One-shot: returns the
    /// request once, then `None` until the next request.
    pub fn take_file_dialog_request(&mut self) -> Option<FileDialogRequest> {
        self.requests.file_dialog.take()
    }

    /// The cursor the hovered widget requested on the last `frame`, for the
    /// windowing backend to apply.
    pub fn cursor(&self) -> CursorIcon {
        self.reactive.cursor()
    }

    /// Renders one frame: drives the retained tree (input, keyboard, focus),
    /// repaints it, mirrors what the frame asked of the host into the request
    /// getters above, and returns the painted list.
    pub fn frame(
        &mut self,
        font: &Font,
        window: Vec2,
        input: &Input,
        clipboard: &mut dyn Clipboard,
        screenshot: &mut bool,
    ) -> Option<&DrawList> {
        // Glyphs rasterized last frame that needed the atlas to grow are packed
        // now, before any quad is emitted — the atlas size (which glyph UVs are
        // normalized against) only ever changes here, between frames.
        font.flush_pending();
        let changed = self.reactive.frame(font, window, input, clipboard);
        // A widget's `tick` can ask for another frame, pointer-lock or
        // fullscreen; a glyph awaiting atlas growth needs one more frame too.
        self.requests = Requests {
            redraw: self.reactive.wants_redraw() || font.has_pending(),
            redraw_after: self.reactive.redraw_after(),
            pointer_lock: self.reactive.pointer_lock_request(),
            fullscreen: self.reactive.fullscreen_request(),
            window_action: self.reactive.window_action_request(),
            file_dialog: self.reactive.file_dialog_request(),
            screenshot: self.reactive.screenshot_request(),
        };
        *screenshot = self.requests.screenshot;
        if changed {
            Some(self.reactive.list())
        } else {
            None
        }
    }

    /// The list painted by the last frame.
    pub fn painted(&self) -> &DrawList {
        self.reactive.list()
    }
}
