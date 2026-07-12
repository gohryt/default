//! The Win32 windowing backend: implements the `default_host::host` seam — one
//! window class whose `window_proc` finds per-window state by `HWND` (the shared
//! `App` is stashed in `GWLP_USERDATA`), translates `WM_*` into `InputState`,
//! drives on-demand redraw (caret blink via `WM_TIMER`), and presents through a
//! `Host`. Runtime open/close via the `WindowManager` from `Host::render`. Never
//! paints with GDI.
//!
//! # Re-entrancy
//!
//! Win32 dispatches messages *synchronously* (`DefWindowProcW` modal loops,
//! `SetWindowPos`/`DestroyWindow`/activation all re-enter `window_proc`). So the
//! shared `App` lives behind a raw pointer, accessed only through short borrows
//! that end *before* any dispatching call; widget-requested move/resize is
//! deferred to the main loop (`perform_window_actions`).
//!
//! # Rendering inside modal loops
//!
//! A modal move/size loop blocks the main loop inside `DispatchMessageW`, so the
//! re-entrant `WM_SIZE`/`WM_PAINT`/`WM_TIMER` handlers render directly
//! (`render_during_modal`) — safe because presenting (Vulkan WSI) dispatches no
//! messages; a render error is parked in `App::pending_error`.

#![cfg(windows)]

#[cfg(test)]
mod dialog_test;
#[cfg(test)]
mod windows_test;

use std::{
    mem,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, bail};
use default_draw::Vec2;
use default_host::{
    CursorIcon, CursorTarget, FilePicker, Host, InputState, ResizeEdge, SCROLL_PIXELS_PER_NOTCH,
    Surface, Waker, Window, WindowAction, WindowCommand, WindowConfig, WindowDriver, WindowId,
    WindowManager, WindowSet,
};
use default_runner_windows::Runtime;
use raw_window_handle::{
    RawDisplayHandle, RawWindowHandle, Win32WindowHandle, WindowsDisplayHandle,
};
use windows::{
    Win32::{
        Foundation::{HINSTANCE, HWND, LPARAM, LRESULT, POINT, RECT, WPARAM},
        Graphics::Gdi::{
            DEVMODEW, ENUM_CURRENT_SETTINGS, EnumDisplaySettingsW, GetMonitorInfoW, HBRUSH,
            MONITOR_DEFAULTTONEAREST, MONITORINFO, MONITORINFOEXW, MonitorFromWindow, ValidateRect,
        },
        System::{
            LibraryLoader::GetModuleHandleW,
            Threading::{GetCurrentThreadId, INFINITE},
        },
        UI::{
            HiDpi::{
                AdjustWindowRectExForDpi, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2,
                GetDpiForWindow, SetProcessDpiAwarenessContext,
            },
            Input::{
                GetRawInputData, HRAWINPUT,
                KeyboardAndMouse::{MAPVK_VK_TO_CHAR, MapVirtualKeyW, ReleaseCapture, SetCapture},
                MOUSE_MOVE_ABSOLUTE, RAWINPUT, RAWINPUTDEVICE, RAWINPUTDEVICE_FLAGS,
                RAWINPUTHEADER, RID_INPUT, RIM_TYPEMOUSE, RegisterRawInputDevices,
            },
            WindowsAndMessaging::{
                CW_USEDEFAULT, ClipCursor, CreateWindowExW, DefWindowProcW, DestroyWindow,
                DispatchMessageW, GWL_STYLE, GWLP_USERDATA, GetClientRect, GetCursorPos,
                GetWindowLongPtrW, GetWindowPlacement, HICON, HTBOTTOM, HTBOTTOMLEFT,
                HTBOTTOMRIGHT, HTCAPTION, HTCLIENT, HTLEFT, HTRIGHT, HTTOP, HTTOPLEFT, HTTOPRIGHT,
                HWND_TOP, IDC_ARROW, IDC_HAND, IDC_IBEAM, IDC_SIZENESW, IDC_SIZENS, IDC_SIZENWSE,
                IDC_SIZEWE, IsZoomed, LoadCursorW, MINMAXINFO, MSG, MsgWaitForMultipleObjects,
                PM_REMOVE, PeekMessageW, PostMessageW, PostThreadMessageW, QS_ALLINPUT,
                RegisterClassW, SW_MAXIMIZE, SW_MINIMIZE, SW_RESTORE, SW_SHOW, SWP_FRAMECHANGED,
                SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE, SWP_NOZORDER, SendMessageW, SetCursor,
                SetTimer, SetWindowLongPtrW, SetWindowPlacement, SetWindowPos, ShowCursor,
                ShowWindow, TranslateMessage, UnregisterClassW, WHEEL_DELTA, WINDOW_EX_STYLE,
                WINDOW_STYLE, WINDOWPLACEMENT, WM_APP, WM_CAPTURECHANGED, WM_CHAR, WM_CLOSE,
                WM_DESTROY, WM_DISPLAYCHANGE, WM_DPICHANGED, WM_ENTERSIZEMOVE, WM_EXITSIZEMOVE,
                WM_GETMINMAXINFO, WM_INPUT, WM_KEYDOWN, WM_KEYUP, WM_KILLFOCUS, WM_LBUTTONDOWN,
                WM_LBUTTONUP, WM_MBUTTONDOWN, WM_MBUTTONUP, WM_MOUSEHWHEEL, WM_MOUSEMOVE,
                WM_MOUSEWHEEL, WM_NCLBUTTONDOWN, WM_PAINT, WM_QUIT, WM_RBUTTONDOWN, WM_RBUTTONUP,
                WM_SETCURSOR, WM_SETFOCUS, WM_SIZE, WM_SYSCHAR, WM_SYSKEYDOWN, WM_SYSKEYUP,
                WM_TIMER, WNDCLASS_STYLES, WNDCLASSW, WS_EX_APPWINDOW, WS_OVERLAPPEDWINDOW,
                WS_POPUP,
            },
        },
    },
    core::PCWSTR,
};

use crate::{
    clipboard::SystemClipboard,
    keymap::{keycode_from_layout_char, keycode_from_scancode},
};

mod clipboard;
pub mod dialog;
mod keymap;

/// Timer interval while a modal move/size loop runs: `WM_TIMER` is the only
/// steady message source inside the loop, so it paces animation frames there
/// (~60 Hz; the floor is `USER_TIMER_MINIMUM` = 10 ms).
const MODAL_TIMER: Duration = Duration::from_millis(15);
/// Heartbeat interval for the idle redraw timer — paces the steady WM_TIMER that lets the focused
/// field's caret blink advance (the blink itself is the shell's animation; this is just the wakeup).
const BLINK: Duration = Duration::from_millis(530);
/// Timer id for the blink/idle wakeup.
const TIMER_ID: usize = 1;
/// 60 Hz frame interval — the display-pacing floor used when the hosting
/// monitor's real refresh rate can't be queried.
const FALLBACK_REFRESH: Duration = Duration::from_nanos(16_666_667);
/// The window class every window of the run is created from.
const CLASS_NAME: &str = "DefaultWin32Window";
/// Posted by the host's present-wait2 pacer thread when a presented frame
/// reaches the screen — the display-event wakeup this backend releases the
/// driver's frame hold on (the Win32 counterpart of Wayland's
/// `wl_surface.frame` callback).
const WM_APP_FRAME_SHOWN: u32 = WM_APP + 1;
/// Posted (as a thread message) by the app [`Waker`] to wake the message loop
/// from a background thread; `apply_wake` then forces the redraw.
const WM_APP_WAKE: u32 = WM_APP + 2;

/// Encodes a `&str` as a NUL-terminated UTF-16 buffer for the `W` Win32 APIs.
pub(crate) fn wide(text: &str) -> Vec<u16> {
    text.encode_utf16().chain(std::iter::once(0)).collect()
}

/// The key's identity under the active layout — the logical half of a
/// stroke (see [`keycode_from_layout_char`]). Dispatches nothing.
unsafe fn logical_keycode(vk: u16) -> Option<default_host::KeyCode> {
    let ch = unsafe { MapVirtualKeyW(vk as u32, MAPVK_VK_TO_CHAR) };
    keycode_from_layout_char(ch)
}

/// Low/high signed 16-bit halves of a 32-bit value (`LOWORD`/`HIWORD`).
fn loword(value: u32) -> i16 {
    (value & 0xFFFF) as u16 as i16
}
fn hiword(value: u32) -> i16 {
    ((value >> 16) & 0xFFFF) as u16 as i16
}

/// Decodes the signed client-area coordinates carried by mouse-message
/// `lParam` and maps physical pixels to the UI's logical coordinate space.
fn client_point(value: u32, scale: f32) -> Vec2 {
    Vec2::new(loword(value) as f32 / scale, hiword(value) as f32 / scale)
}

/// The system cursor (`IDC_*`) for the UI's requested cursor.
fn idc_for_ui(icon: CursorIcon) -> windows::core::PCWSTR {
    match icon {
        CursorIcon::Default => IDC_ARROW,
        CursorIcon::Text => IDC_IBEAM,
        CursorIcon::Pointer => IDC_HAND,
        CursorIcon::ResizeEw => IDC_SIZEWE,
        CursorIcon::ResizeNs => IDC_SIZENS,
    }
}

/// The directional resize cursor (`IDC_*`) for a window edge/corner.
fn idc_for_edge(edge: ResizeEdge) -> windows::core::PCWSTR {
    match edge {
        ResizeEdge::Left | ResizeEdge::Right => IDC_SIZEWE,
        ResizeEdge::Top | ResizeEdge::Bottom => IDC_SIZENS,
        ResizeEdge::TopLeft | ResizeEdge::BottomRight => IDC_SIZENWSE,
        ResizeEdge::TopRight | ResizeEdge::BottomLeft => IDC_SIZENESW,
    }
}

/// The window style/ex-style pair for decorated vs borderless windows, shared
/// by window creation and the min-size computation.
fn window_style(decorations: bool) -> (u32, u32) {
    if decorations {
        (WS_OVERLAPPEDWINDOW.0, 0)
    } else {
        (WS_POPUP.0, WS_EX_APPWINDOW.0)
    }
}

/// The outer (window) size whose *client* area is `width`×`height` physical
/// pixels under `style` at `dpi` — decorations included, so layout sizes (which
/// describe the client area) translate to the window sizes Win32 wants.
unsafe fn outer_size(width: i32, height: i32, style: (u32, u32), dpi: u32) -> (i32, i32) {
    let mut rect = RECT {
        left: 0,
        top: 0,
        right: width,
        bottom: height,
    };
    unsafe {
        let _ = AdjustWindowRectExForDpi(
            &mut rect,
            WINDOW_STYLE(style.0),
            false,
            WINDOW_EX_STYLE(style.1),
            dpi.max(96),
        );
    }
    (rect.right - rect.left, rect.bottom - rect.top)
}

/// Maps a resize edge to the Win32 hit-test code the non-client drag loop uses.
fn ht_for_edge(edge: ResizeEdge) -> u32 {
    match edge {
        ResizeEdge::Top => HTTOP,
        ResizeEdge::Bottom => HTBOTTOM,
        ResizeEdge::Left => HTLEFT,
        ResizeEdge::Right => HTRIGHT,
        ResizeEdge::TopLeft => HTTOPLEFT,
        ResizeEdge::TopRight => HTTOPRIGHT,
        ResizeEdge::BottomLeft => HTBOTTOMLEFT,
        ResizeEdge::BottomRight => HTBOTTOMRIGHT,
    }
}

/// Opens one window per `(Shell, WindowConfig)` spec and runs the message loop,
/// delegating each window's rendering to `host` (keyed by [`WindowId`] = spec
/// index). `file_dialog`/`waker` are the run-wide capabilities (the app waker, the
/// file-dialog fulfiller override). Blocks until the last window closes or an
/// unrecoverable error occurs.
pub fn run<H: Host + 'static>(
    runtime: Runtime,
    specs: Vec<(Box<dyn Surface>, WindowConfig)>,
    host: H,
    file_dialog: Option<std::sync::Arc<dyn FilePicker>>,
    waker: Option<Waker>,
) -> Result<()> {
    if specs.is_empty() {
        bail!("run needs at least one window");
    }
    unsafe {
        let hmodule = GetModuleHandleW(None).context("GetModuleHandleW")?;
        let hinstance = HINSTANCE(hmodule.0);
        let class_name = wide(CLASS_NAME);
        let class = WNDCLASSW {
            style: WNDCLASS_STYLES(0),
            lpfnWndProc: Some(window_proc::<H>),
            cbClsExtra: 0,
            cbWndExtra: 0,
            hInstance: hinstance,
            hIcon: HICON(std::ptr::null_mut()),
            hCursor: LoadCursorW(None, IDC_ARROW).unwrap_or_default(),
            hbrBackground: HBRUSH(std::ptr::null_mut()),
            lpszMenuName: PCWSTR(std::ptr::null()),
            lpszClassName: PCWSTR(class_name.as_ptr()),
        };
        // The class is unregistered at the end of the run (see teardown): the
        // window proc is monomorphized over `H`, so a later run — possibly
        // with a *different* host type — must register its own proc rather
        // than inherit this one through a leftover class.
        if RegisterClassW(&class) == 0 {
            bail!("RegisterClassW failed");
        }
        // Per-monitor HiDPI so `GetDpiForWindow` / `WM_DPICHANGED` are meaningful.
        let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);

        // Raw mouse input for pointer locks: WM_INPUT deltas keep flowing
        // while the cursor is clipped + hidden. Registered once for the run;
        // a null target makes delivery follow the keyboard focus.
        let raw_mouse = RAWINPUTDEVICE {
            usUsagePage: 0x01, // HID generic desktop
            usUsage: 0x02,     // mouse
            dwFlags: RAWINPUTDEVICE_FLAGS(0),
            hwndTarget: HWND(std::ptr::null_mut()),
        };
        if RegisterRawInputDevices(&[raw_mouse], size_of::<RAWINPUTDEVICE>() as u32).is_err() {
            tracing::warn!("RegisterRawInputDevices failed; pointer-lock motion unavailable");
        }

        // The run-wide capabilities: the waker armed to post a thread message to
        // this loop, the fulfiller (if any) overriding the backend's own dialog.
        // (Fonts live inside each `Surface` now — the UI's glue baked them in.)
        let main_thread = GetCurrentThreadId();
        let app_waker = waker.unwrap_or_default();
        let app_fulfiller = file_dialog;
        app_waker.arm(Box::new(move || {
            // A queued thread message wakes `WaitMessage` /
            // `MsgWaitForMultipleObjects`; `apply_wake` does the redraw.
            let _ = PostThreadMessageW(main_thread, WM_APP_WAKE, WPARAM(0), LPARAM(0));
        }));
        let next_id = specs.len();

        // The app lives behind a raw pointer for the whole run (see the module
        // docs on re-entrancy): every access — here and in `window_proc` — is a
        // short scoped borrow that never spans a Win32 call that dispatches
        // messages. Re-boxed below for teardown.
        let app_ptr = Box::into_raw(Box::new(App {
            host,
            clipboard: SystemClipboard::new(),
            windows: WindowSet::new(),
            hinstance,
            pending: Vec::new(),
            pending_actions: Vec::new(),
            pending_error: None,
            next_id,
            waker: app_waker,
            file_dialog: app_fulfiller,
        }));

        for (i, (surface, config)) in specs.into_iter().enumerate() {
            open_window(app_ptr, WindowId(i), surface, config);
        }

        // The app-provided IOCP runtime backs its async work (e.g. the daemon client). The loop
        // installs it as the thread's ambient runtime — so dispatched code spawns frames via the free
        // `default_runner_windows::spawn` — pumps it each iteration, and waits on its completion port
        // alongside the message queue.
        let _runtime_guard = runtime.enter();

        let mut msg: MSG = mem::zeroed();
        let result = loop {
            // No borrow is held while pumping: `DispatchMessageW` re-enters
            // `window_proc`, which takes its own scoped borrows.
            let mut quit = false;
            while PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE).as_bool() {
                if msg.message == WM_QUIT {
                    quit = true;
                    break;
                }
                let _ = TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
            // We never post WM_QUIT ourselves (closing one window must not
            // end the loop), but honor an external one as a clean shutdown.
            if quit {
                break Ok(());
            }
            // An error from a re-entrant modal-loop render ends the run the
            // same way a main-loop render error would.
            let modal_error = {
                let app = &mut *app_ptr;
                app.pending_error.take()
            };
            if let Some(error) = modal_error {
                break Err(error);
            }
            // Advance the runtime: run ready frames + reap completed IO (the daemon
            // client's connect/read/write), so their results reach the UI this frame.
            runtime.pump();
            process_commands(app_ptr);
            if let Err(error) = reap_closed(app_ptr) {
                break Err(error);
            }
            {
                let app = &mut *app_ptr;
                app.apply_wake();
            }
            let rendered = {
                let app = &mut *app_ptr;
                if app.windows.is_empty() {
                    break Ok(());
                }
                app.render_all()
            };
            if let Err(error) = rendered {
                break Err(error);
            }
            // Move/resize requests queued during rendering start modal message
            // loops, so they run only now, with no app borrow alive.
            perform_window_actions(app_ptr);
            // How long the loop may sleep — the same tri-state encoding the
            // Wayland backend's `timeout()` uses: `None` blocks until a
            // message arrives (nothing wants a frame; WM_TIMER paces the
            // caret blink), `Some(ZERO)` renders now, `Some(t)` waits out
            // the nearest deferred-work deadline (a not-ready backoff or a
            // coalesced resize — see `WindowDriver::frame_deadline`).
            let wait = {
                let app = &*app_ptr;
                // The shared tri-state lives in `WindowSet`. A `WM_TIMER` paces the caret blink, so
                // `next_wakeup` deliberately does not fold it into the wait.
                app.windows.next_wakeup(Instant::now())
            };
            // Fold the runtime's nearest timer into the wait, and wait on its completion
            // port too: the port handle signals when a frame's IO completes, so the loop
            // wakes to `pump` it (the wait leaves the packet for `pump` to dequeue).
            let combined = match (wait, runtime.next_timeout()) {
                (Some(zero), _) if zero.is_zero() => Some(Duration::ZERO),
                (Some(a), Some(b)) => Some(a.min(b)),
                (Some(only), None) | (None, Some(only)) => Some(only),
                (None, None) => None,
            };
            let iocp = [runtime.iocp()];
            match combined {
                Some(timeout) if timeout.is_zero() => {}
                Some(timeout) => {
                    // Wake on a message, an IO completion, or the nearest deadline.
                    let _ = MsgWaitForMultipleObjects(
                        Some(&iocp),
                        false,
                        timeout.as_millis().clamp(1, 60_000) as u32,
                        QS_ALLINPUT,
                    );
                }
                None => {
                    // Nothing scheduled: wait for a message or an IO completion.
                    let _ = MsgWaitForMultipleObjects(Some(&iocp), false, INFINITE, QS_ALLINPUT);
                }
            }
        };

        // Tear down: free GPU resources (host Drop) before destroying the windows.
        let app = Box::from_raw(app_ptr);
        let hwnds: Vec<HWND> = app.windows.iter().map(|w| w.hwnd).collect();
        for &hwnd in &hwnds {
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
        }
        drop(app);
        for &hwnd in &hwnds {
            let _ = DestroyWindow(hwnd);
        }
        // Release the class so a later `run` — whose proc is monomorphized
        // over its own host type — registers fresh instead of inheriting this
        // run's `window_proc` through the leftover registration.
        let _ = UnregisterClassW(PCWSTR(class_name.as_ptr()), Some(hinstance));
        result
    }
}

/// Creates a top-level window for `(shell, config)`, registers its
/// [`WindowState`] with the app, wires `GWLP_USERDATA` to `app_ptr`, and shows
/// it. Creating, showing, or activating a window dispatches messages
/// synchronously — to this window (`GWLP_USERDATA` still unset → DefWindowProc)
/// and to existing ones (activation) — so no app borrow is live across any of
/// those calls.
unsafe fn open_window<H: Host + 'static>(
    app_ptr: *mut App<H>,
    id: WindowId,
    surface: Box<dyn Surface>,
    config: WindowConfig,
) {
    unsafe {
        let hinstance = (*app_ptr).hinstance;
        let class_name = wide(CLASS_NAME);
        let title = wide(config.title());
        let init = surface.initial_size();
        let style = window_style(config.is_decorated());
        let hwnd = match CreateWindowExW(
            WINDOW_EX_STYLE(style.1),
            PCWSTR(class_name.as_ptr()),
            PCWSTR(title.as_ptr()),
            WINDOW_STYLE(style.0),
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            init.x as i32,
            init.y as i32,
            None,
            None,
            Some(hinstance),
            None,
        ) {
            Ok(hwnd) => hwnd,
            Err(_) => {
                tracing::error!("CreateWindowExW failed for a window");
                return;
            }
        };
        let dpi = GetDpiForWindow(hwnd);
        let scale = if dpi == 0 { 1.0 } else { dpi as f32 / 96.0 };

        // `CreateWindowExW` takes the *outer* size, and the monitor's DPI is
        // only known once the window exists — so resize now for a client area
        // of exactly the layout's initial size at this scale. USERDATA is not
        // wired yet, so the synchronous WM_SIZE lands in DefWindowProc.
        let (w, h) = outer_size(
            (init.x * scale).round() as i32,
            (init.y * scale).round() as i32,
            style,
            dpi,
        );
        let _ = SetWindowPos(
            hwnd,
            None,
            0,
            0,
            w,
            h,
            SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE,
        );

        let wants_fullscreen = config.is_fullscreen();
        let mut state = WindowState::new(id, hwnd, surface, config, init, scale);
        // The driver's display-pacing gate: the hosting monitor's real
        // refresh, so a modal-resize WM_SIZE storm cannot rebuild swapchains
        // at message rate; a 60 Hz floor when the OS reports none.
        state.driver.refresh_interval = monitor_refresh(hwnd).unwrap_or(FALLBACK_REFRESH);
        // Seed the size from the client rect (the first paint can happen before
        // any `WM_SIZE`).
        let mut rect: RECT = mem::zeroed();
        if GetClientRect(hwnd, &mut rect).is_ok() {
            let w = (rect.right - rect.left).max(1) as f32 / scale;
            let h = (rect.bottom - rect.top).max(1) as f32 / scale;
            state.driver.logical_size = Vec2::new(w, h);
            state.driver.configured = true;
        }
        {
            let app = &mut *app_ptr;
            app.windows.push(state);
        }

        // Now the window is in the list, so messages route to it. `ShowWindow`
        // delivers WM_SIZE/WM_PAINT synchronously; no borrow is live here.
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, app_ptr as isize);
        let _ = ShowWindow(hwnd, SW_SHOW);
        SetTimer(Some(hwnd), TIMER_ID, BLINK.as_millis() as u32, None);
        if wants_fullscreen {
            // `WindowConfig::fullscreen` — the same toggle the runtime request
            // uses; no borrow is live here either.
            apply_fullscreen::<H>(app_ptr, hwnd, true);
        }
    }
}

/// Per-window state: its window, UI shell, input accumulation and redraw timing.
struct WindowState {
    driver: WindowDriver<Box<dyn Surface>>,
    hwnd: HWND,
    scale: f32,
    /// Mouse buttons currently held — non-zero while the window holds mouse
    /// capture, so a drag keeps streaming `WM_MOUSEMOVE` past the window edge
    /// (Win32 has no implicit grab, unlike Wayland).
    held_buttons: u32,
    /// Inside a `DefWindowProcW` modal move/size loop (between
    /// `WM_ENTERSIZEMOVE` and `WM_EXITSIZEMOVE`): the main loop is blocked, so
    /// the re-entrant handlers render this window themselves.
    modal: bool,
    /// Whether the app wants the pointer locked (cursor frozen by a 1×1 clip
    /// at its position, hidden, deltas via Raw Input — see
    /// [`clip_to_cursor`]). The *desire* survives focus loss: the OS clip is
    /// suspended on `WM_KILLFOCUS` and re-engaged on `WM_SETFOCUS` —
    pointer_locked: bool,
    /// Whether we decremented the cursor show counter (`ShowCursor` counts;
    /// this keeps hide/show balanced to exactly one step).
    cursor_hidden: bool,
    /// Borderless-fullscreen state, plus the windowed style/placement to
    /// restore when leaving it.
    fullscreen: bool,
    saved_style: isize,
    saved_placement: Option<WINDOWPLACEMENT>,
    /// Whether the host's display-event pacer engaged for this window
    /// (present-wait2): frames then hold after each present until the
    /// pacer's [`WM_APP_FRAME_SHOWN`] releases them.
    event_paced: bool,
}

impl WindowState {
    fn new(
        id: WindowId,
        hwnd: HWND,
        surface: Box<dyn Surface>,
        config: WindowConfig,
        logical: Vec2,
        scale: f32,
    ) -> Self {
        Self {
            driver: WindowDriver::new(id, surface, config, logical),
            hwnd,
            scale,
            held_buttons: 0,
            modal: false,
            pointer_locked: false,
            cursor_hidden: false,
            fullscreen: false,
            saved_style: 0,
            saved_placement: None,
            event_paced: false,
        }
    }

    /// Physical pixel size at the window's current scale — the shared
    /// rounding rule lives in [`WindowDriver::physical`].
    fn physical(&self) -> (u32, u32) {
        self.driver.physical(self.scale)
    }

    fn host_window(&self, hinstance: HINSTANCE) -> Window {
        let (width, height) = self.physical();
        let mut window = Win32WindowHandle::new(
            core::num::NonZeroIsize::new(self.hwnd.0 as isize).expect("HWND must be non-null"),
        );
        window.hinstance = core::num::NonZeroIsize::new(hinstance.0 as isize);
        let raw_window = RawWindowHandle::Win32(window);
        let raw_display = RawDisplayHandle::Windows(WindowsDisplayHandle::new());
        // SAFETY: the HWND lives until `DestroyWindow`, which only runs after
        // the host released its per-window resources; the host only uses the
        // handle within the callback it receives it in.
        unsafe { Window::new(raw_window, raw_display, width, height) }
    }

    /// Tracks a button press; `true` when this is the first held button — the
    /// window should take mouse capture.
    fn button_pressed(&mut self) -> bool {
        self.held_buttons += 1;
        self.held_buttons == 1
    }

    /// Tracks a button release; `true` when no buttons remain held — the
    /// window should release mouse capture.
    fn button_released(&mut self) -> bool {
        self.held_buttons = self.held_buttons.saturating_sub(1);
        self.held_buttons == 0
    }
}

impl std::ops::Deref for WindowState {
    type Target = WindowDriver<Box<dyn Surface>>;
    fn deref(&self) -> &Self::Target {
        &self.driver
    }
}

impl std::ops::DerefMut for WindowState {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.driver
    }
}

struct App<H: Host> {
    host: H,
    clipboard: SystemClipboard,
    windows: WindowSet<WindowState>,
    hinstance: HINSTANCE,
    /// Open/close requests queued by the host this frame.
    pending: Vec<WindowCommand>,
    /// Native operations queued during rendering, performed by the main loop
    /// once no app borrow is live — they start modal message loops or
    /// dispatch messages (see [`perform_window_actions`]).
    pending_actions: Vec<(HWND, DeferredAction)>,
    /// An error raised inside a message handler — a host resize from
    /// `WM_SIZE`/`WM_DPICHANGED`, or a render inside a modal move/size loop —
    /// where nothing can return it; the main loop picks it up after pumping
    /// and ends the run, the same way a main-loop render error would.
    pending_error: Option<anyhow::Error>,
    /// Next window id to hand out (initial windows took `0..specs.len()`).
    next_id: usize,
    /// The app waker, armed to post [`WM_APP_WAKE`]; `apply_wake` polls it.
    waker: Waker,
    /// An app-provided file-dialog fulfiller override; unset uses the backend's
    /// own native [`dialog`].
    file_dialog: Option<std::sync::Arc<dyn FilePicker>>,
}

impl<H: Host> Drop for App<H> {
    fn drop(&mut self) {
        self.waker.disarm();
    }
}

impl<H: Host + 'static> App<H> {
    /// If a background thread woke the loop (via the armed [`Waker`]), force a
    /// redraw on every window so the next pass renders the new state.
    fn apply_wake(&mut self) {
        if self.waker.take_woken() {
            for window in self.windows.iter_mut() {
                window.driver.needs_redraw = true;
            }
        }
    }
}

/// Applies the host's queued open/close requests. A free function over the raw
/// app pointer: opening a window dispatches messages synchronously, so no app
/// borrow may be live across [`open_window`].
unsafe fn process_commands<H: Host + 'static>(app_ptr: *mut App<H>) {
    unsafe {
        let pending = std::mem::take(&mut (*app_ptr).pending);
        for command in pending {
            match command {
                WindowCommand::Open {
                    id,
                    surface,
                    config,
                } => {
                    open_window(app_ptr, id, surface, config);
                }
                WindowCommand::Close(id) => {
                    let app = &mut *app_ptr;
                    if let Some(i) = app.windows.position_by_id(id) {
                        app.windows[i].driver.closed = true;
                    }
                }
            }
        }
    }
}

/// Destroys windows marked closed, notifying the host. The host teardown and
/// list removal happen under a scoped borrow; `DestroyWindow` itself runs with
/// none, because it synchronously messages the dying window (its USERDATA and
/// list entry are already gone) and possibly others (activation changes).
unsafe fn reap_closed<H: Host + 'static>(app_ptr: *mut App<H>) -> Result<()> {
    unsafe {
        loop {
            let doomed = {
                let app = &mut *app_ptr;
                match app.windows.iter().position(|w| w.driver.closed) {
                    Some(i) => {
                        // The renderer must release the window's GPU surface
                        // before the native window is destroyed.
                        let id = app.windows[i].driver.id();
                        app.host.closed(id).context("host window close")?;
                        if app.windows[i].pointer_locked {
                            app.apply_pointer_lock(i, false);
                        }
                        let hwnd = app.windows[i].hwnd;
                        app.windows.remove(i);
                        Some(hwnd)
                    }
                    None => None,
                }
            };
            let Some(hwnd) = doomed else {
                return Ok(());
            };
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
            let _ = DestroyWindow(hwnd);
        }
    }
}

/// A native operation a widget requested mid-frame, deferred to the main loop
/// because performing it dispatches messages (`SetWindowPos`) or runs a whole
/// modal loop (`WM_NCLBUTTONDOWN`) — neither may happen under an app borrow.
enum DeferredAction {
    Window(WindowAction),
    Fullscreen(bool),
}

/// Performs the native operations queued during rendering. Runs from the main
/// loop with no app borrow live: `WM_NCLBUTTONDOWN` makes DefWindowProc run
/// its modal drag/resize loop (dispatching messages back into
/// [`window_proc`] until the button is released), and the fullscreen toggle
/// delivers `WM_STYLECHANGED`/`WM_SIZE` synchronously.
unsafe fn perform_window_actions<H: Host + 'static>(app_ptr: *mut App<H>) {
    unsafe {
        let actions = std::mem::take(&mut (*app_ptr).pending_actions);
        for (hwnd, action) in actions {
            match action {
                DeferredAction::Window(action) => match action {
                    // Move/resize run DefWindowProc's modal loop via a
                    // synthesized non-client press.
                    WindowAction::Move | WindowAction::Resize(_) => {
                        let hit = match action {
                            WindowAction::Resize(edge) => ht_for_edge(edge),
                            _ => HTCAPTION,
                        };
                        let _ = ReleaseCapture();
                        SendMessageW(
                            hwnd,
                            WM_NCLBUTTONDOWN,
                            Some(WPARAM(hit as usize)),
                            Some(LPARAM(0)),
                        );
                    }
                    WindowAction::Minimize => {
                        let _ = ShowWindow(hwnd, SW_MINIMIZE);
                    }
                    WindowAction::ToggleMaximize => {
                        let show = if IsZoomed(hwnd).as_bool() {
                            SW_RESTORE
                        } else {
                            SW_MAXIMIZE
                        };
                        let _ = ShowWindow(hwnd, show);
                    }
                    WindowAction::Close => {
                        let _ = PostMessageW(Some(hwnd), WM_CLOSE, WPARAM(0), LPARAM(0));
                    }
                },
                DeferredAction::Fullscreen(on) => apply_fullscreen::<H>(app_ptr, hwnd, on),
            }
        }
    }
}

/// Toggles borderless fullscreen for `hwnd`: the windowed style + placement
/// are saved, the window is restyled to a bare popup covering its monitor;
/// leaving restores both. The standard Win32 recipe (what games and browsers
/// do). State is read/written under scoped borrows; `SetWindowLongPtrW` /
/// `SetWindowPos` / `SetWindowPlacement` dispatch messages
/// (`WM_STYLECHANGED`, `WM_SIZE`) and therefore run with no borrow alive.
unsafe fn apply_fullscreen<H: Host + 'static>(app_ptr: *mut App<H>, hwnd: HWND, on: bool) {
    unsafe {
        if on {
            let monitor_rect = {
                let app = &mut *app_ptr;
                let Some(i) = app.index_of(hwnd) else { return };
                let ws = &mut app.windows[i];
                if ws.fullscreen {
                    return;
                }
                // `GetWindowLongPtrW`/`GetWindowPlacement`/monitor queries
                // dispatch nothing, so they may run under the borrow.
                ws.saved_style = GetWindowLongPtrW(hwnd, GWL_STYLE);
                let mut placement: WINDOWPLACEMENT = mem::zeroed();
                placement.length = size_of::<WINDOWPLACEMENT>() as u32;
                if GetWindowPlacement(hwnd, &mut placement).is_ok() {
                    ws.saved_placement = Some(placement);
                }
                ws.fullscreen = true;
                let mut info: MONITORINFO = mem::zeroed();
                info.cbSize = size_of::<MONITORINFO>() as u32;
                let _ =
                    GetMonitorInfoW(MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST), &mut info);
                info.rcMonitor
            };
            let style = GetWindowLongPtrW(hwnd, GWL_STYLE) & !(WS_OVERLAPPEDWINDOW.0 as isize);
            SetWindowLongPtrW(hwnd, GWL_STYLE, style);
            let _ = SetWindowPos(
                hwnd,
                Some(HWND_TOP),
                monitor_rect.left,
                monitor_rect.top,
                monitor_rect.right - monitor_rect.left,
                monitor_rect.bottom - monitor_rect.top,
                SWP_FRAMECHANGED,
            );
        } else {
            let restore = {
                let app = &mut *app_ptr;
                let Some(i) = app.index_of(hwnd) else { return };
                let ws = &mut app.windows[i];
                if !ws.fullscreen {
                    return;
                }
                ws.fullscreen = false;
                (ws.saved_style, ws.saved_placement.take())
            };
            SetWindowLongPtrW(hwnd, GWL_STYLE, restore.0);
            if let Some(placement) = restore.1 {
                let _ = SetWindowPlacement(hwnd, &placement);
            }
            let _ = SetWindowPos(
                hwnd,
                None,
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_FRAMECHANGED,
            );
        }
    }
}

/// The current refresh period of the monitor hosting `hwnd` — the cadence of
/// the driver's display-pacing gate (the Wayland backend reads the same from
/// the `wl_output` mode). `None` when the OS reports no usable rate
/// (`dmDisplayFrequency` of 0/1 means "hardware default" per the `DEVMODEW`
/// contract); the caller then keeps its previous value. Dispatches nothing.
unsafe fn monitor_refresh(hwnd: HWND) -> Option<Duration> {
    unsafe {
        let monitor = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
        let mut info: MONITORINFOEXW = mem::zeroed();
        info.monitorInfo.cbSize = size_of::<MONITORINFOEXW>() as u32;
        // The EXW form's first field is the plain MONITORINFO; `cbSize`
        // tells the API to fill the device name too.
        if !GetMonitorInfoW(monitor, &mut info.monitorInfo).as_bool() {
            return None;
        }
        let mut mode: DEVMODEW = mem::zeroed();
        mode.dmSize = size_of::<DEVMODEW>() as u16;
        if !EnumDisplaySettingsW(
            PCWSTR(info.szDevice.as_ptr()),
            ENUM_CURRENT_SETTINGS,
            &mut mode,
        )
        .as_bool()
        {
            return None;
        }
        (mode.dmDisplayFrequency > 1)
            .then(|| Duration::from_nanos(1_000_000_000 / mode.dmDisplayFrequency as u64))
    }
}

/// Clips the cursor to its current position (a 1×1 rect) — the OS half of a pointer
/// lock. The cursor can't move, so no `WM_MOUSEMOVE` arrives and the
/// `Input::raw_motion` contract holds (motion flows through Raw Input `WM_INPUT`
/// alone), as under Wayland's locked pointer. Dispatches nothing.
unsafe fn clip_to_cursor() {
    unsafe {
        let mut point = POINT { x: 0, y: 0 };
        if GetCursorPos(&mut point).is_err() {
            return;
        }
        let clip = RECT {
            left: point.x,
            top: point.y,
            right: point.x + 1,
            bottom: point.y + 1,
        };
        let _ = ClipCursor(Some(&clip));
    }
}

/// Renders window `i` immediately while *any* window sits inside a modal move/size
/// loop. Those loops block the main loop, dispatching messages re-entrantly, so the
/// `WM_SIZE`/`WM_PAINT`/`WM_TIMER` handlers render from here — the dragged window
/// stays live and siblings' timers keep animating. The app borrow spans only the
/// shell frame and Vulkan present (neither dispatches messages); a render error is
/// parked in [`App::pending_error`]. A no-op while no modal loop runs.
unsafe fn render_during_modal<H: Host + 'static>(ptr: *mut App<H>, i: usize) {
    unsafe {
        let app = &mut *ptr;
        if !app.windows.iter().any(|w| w.modal) {
            return;
        }
        if let Err(error) = app.render_window(i)
            && app.pending_error.is_none()
        {
            app.pending_error = Some(error);
        }
    }
}

/// Feeds a mouse-button edge into window `i` (`feed` is the `InputState`
/// method for the button) and maintains the mouse capture that keeps drags
/// streaming past the window edge (Win32 has no implicit grab). The borrow
/// ends before `SetCapture`/`ReleaseCapture`, which deliver
/// `WM_CAPTURECHANGED` synchronously. The left *press* stays special-cased in
/// [`handle_message`] (borderless resize, caret touch).
unsafe fn mouse_button<H: Host + 'static>(
    ptr: *mut App<H>,
    i: usize,
    hwnd: HWND,
    lparam: LPARAM,
    feed: fn(&mut InputState, bool),
    pressed: bool,
) {
    unsafe {
        let toggle_capture = {
            let app = &mut *ptr;
            let ws = &mut app.windows[i];
            // Button messages carry the authoritative client position. Feed
            // it before the edge so a click works even when Windows coalesced
            // or omitted the immediately preceding WM_MOUSEMOVE.
            let point = client_point(lparam.0 as u32, ws.scale);
            ws.driver.input.motion(point.x, point.y);
            ws.driver.pointer_pos = point;
            feed(&mut ws.driver.input, pressed);
            ws.driver.note_input();
            if pressed {
                ws.button_pressed()
            } else {
                ws.button_released()
            }
        };
        if toggle_capture {
            if pressed {
                SetCapture(hwnd);
            } else {
                let _ = ReleaseCapture();
            }
        }
    }
}

impl<H: Host + 'static> App<H> {
    fn index_of(&self, hwnd: HWND) -> Option<usize> {
        self.windows.iter().position(|w| w.hwnd == hwnd)
    }

    fn render_all(&mut self) -> Result<()> {
        for i in 0..self.windows.len() {
            self.resume_window(i)?;
            self.render_window(i)?;
        }
        Ok(())
    }

    /// Builds window `i`'s renderer on first size (the shared driver no-ops
    /// until then, and ever after the first success), then asks the host for
    /// display-event pacing once.
    fn resume_window(&mut self, i: usize) -> Result<()> {
        let was_resumed = self.windows[i].driver.resumed();
        let window = self.windows[i].host_window(self.hinstance);
        let scale = self.windows[i].scale;
        self.windows[i]
            .driver
            .resume(&mut self.host, &window, scale)?;
        if !was_resumed && self.windows[i].driver.resumed() {
            // The renderer exists now: ask for a present-wait2 pacer. The
            // notify closure runs on the pacer's thread — `PostMessageW` is
            // documented thread-safe, and the HWND travels as raw bits (a
            // pointer is not `Send`; the window outlives the host's pacer,
            // which `Host::closed` tears down with the renderer).
            let hwnd_bits = self.windows[i].hwnd.0 as usize;
            let id = self.windows[i].driver.id();
            self.windows[i].event_paced = self.host.start_frame_pacing(
                id,
                Box::new(move || unsafe {
                    let _ = PostMessageW(
                        Some(HWND(hwnd_bits as *mut core::ffi::c_void)),
                        WM_APP_FRAME_SHOWN,
                        WPARAM(0),
                        LPARAM(0),
                    );
                }),
            );
        }
        Ok(())
    }

    /// Renders window `i` a frame if anything asked for one — the frame
    /// protocol is the shared driver's; only the Win32-native follow-ups
    /// (the cursor cache, deferred move/resize) live here.
    fn render_window(&mut self, i: usize) -> Result<()> {
        // One clock for the whole turn: `render_frame` paces its present
        // against it, and the hold below starts from it, so the hold spans
        // exactly the frame it guards.
        let now = Instant::now();
        let scale = self.windows[i].scale;
        let mut manager = WindowManager::new(&mut self.pending, &mut self.next_id);
        let rendered = self.windows[i].driver.render_frame(
            now,
            &mut self.host,
            &mut manager,
            &mut self.clipboard,
            scale,
        )?;
        if rendered {
            // The frame is queued for the display: hold further frames until
            // the pacer's WM_APP_FRAME_SHOWN reports it on screen (the Win32
            // counterpart of the Wayland backend's frame-callback hold).
            if self.windows[i].event_paced {
                self.windows[i].driver.hold_frames(now);
            }
            if let Some(action) = self.windows[i].driver.surface.window_action() {
                // Deferred: beginning a move/resize runs a modal message loop,
                // which must not re-enter while this `&mut self` is alive.
                self.pending_actions
                    .push((self.windows[i].hwnd, DeferredAction::Window(action)));
            }
            if let Some(on) = self.windows[i].driver.surface.fullscreen_request() {
                // Deferred for the same reason: the toggle dispatches
                // WM_STYLECHANGED/WM_SIZE synchronously.
                self.pending_actions
                    .push((self.windows[i].hwnd, DeferredAction::Fullscreen(on)));
            }
            if let Some(on) = self.windows[i].driver.surface.pointer_lock_request() {
                // ClipCursor/ShowCursor dispatch nothing — safe to apply now.
                self.apply_pointer_lock(i, on);
            }
            // A native file dialog the frame requested: fulfilled off-thread, so
            // no modal re-entrancy — safe to start inline.
            if let Some(request) = self.windows[i].driver.surface.take_file_dialog_request() {
                if let Some(fulfiller) = &self.file_dialog {
                    fulfiller.fulfill(request, Some(self.waker.clone()));
                } else {
                    dialog::fulfill(request, Some(self.waker.clone()));
                }
            }
        }
        Ok(())
    }

    /// Applies the OS side of a pointer lock for window `i`: the cursor is
    /// frozen in place (clipped to a 1×1 rect) and hidden, and motion arrives
    /// as Raw Input deltas (`WM_INPUT`) instead. Releasing restores both.
    /// Dispatches no messages, so it may run under the app borrow.
    fn apply_pointer_lock(&mut self, i: usize, locked: bool) {
        let ws = &mut self.windows[i];
        ws.pointer_locked = locked;
        unsafe {
            if locked {
                clip_to_cursor();
                if !ws.cursor_hidden {
                    ShowCursor(false);
                    ws.cursor_hidden = true;
                }
            } else {
                let _ = ClipCursor(None);
                if ws.cursor_hidden {
                    ShowCursor(true);
                    ws.cursor_hidden = false;
                }
            }
        }
    }
}

/// The window class callback. Looks up the shared [`App`] from
/// `GWLP_USERDATA` and routes the message via [`handle_message`]; unhandled
/// messages fall through to `DefWindowProcW` *after* every app borrow has
/// ended, so a modal loop it may start (caption drag, system resize) re-enters
/// this proc with no borrow alive.
unsafe extern "system" fn window_proc<H: Host + 'static>(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    unsafe {
        let ptr = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *mut App<H>;
        if ptr.is_null() {
            return DefWindowProcW(hwnd, msg, wparam, lparam);
        }
        match handle_message(ptr, hwnd, msg, wparam, lparam) {
            Some(result) => result,
            None => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    }
}

/// Handles one window message, or returns `None` to fall through to
/// `DefWindowProcW`. Every borrow of `*ptr` is scoped and never live across a
/// Win32 call that dispatches messages synchronously (`SetWindowPos`,
/// `SendMessageW`); the window list only changes from the main loop, never
/// re-entrantly, so an index resolved here stays valid across such a call.
unsafe fn handle_message<H: Host + 'static>(
    ptr: *mut App<H>,
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> Option<LRESULT> {
    unsafe {
        let i = {
            let app = &*ptr;
            app.index_of(hwnd)?
        };
        match msg {
            WM_CLOSE => {
                let app = &mut *ptr;
                app.windows[i].driver.closed = true;
                Some(LRESULT(0))
            }
            // Do not `PostQuitMessage`: closing one window must not end the loop;
            // the run ends when the last window is reaped.
            WM_DESTROY => Some(LRESULT(0)),
            WM_GETMINMAXINFO => {
                // Enforce the layout's minimum size, as an outer (window) size
                // — the Wayland backend does the same via `set_min_size`. The
                // MINMAXINFO arrives pre-filled; only the min track size is
                // raised.
                let (width, height, style, dpi) = {
                    let app = &mut *ptr;
                    let ws = &app.windows[i];
                    let min = ws.driver.surface.min_size();
                    (
                        (min.x.max(1.0) * ws.scale).ceil() as i32,
                        (min.y.max(1.0) * ws.scale).ceil() as i32,
                        window_style(ws.driver.config.is_decorated()),
                        (ws.scale * 96.0).round() as u32,
                    )
                };
                let (w, h) = outer_size(width, height, style, dpi);
                let info = &mut *(lparam.0 as *mut MINMAXINFO);
                info.ptMinTrackSize.x = w;
                info.ptMinTrackSize.y = h;
                Some(LRESULT(0))
            }
            WM_SIZE => {
                let lp = lparam.0 as u32;
                // Not `loword`/`hiword`: those sign-extend (right for the
                // signed client coordinates of mouse messages), but a client
                // size is unsigned 16-bit — a width past 32767 would come
                // back negative and read as "minimized".
                let (w, h) = ((lp & 0xFFFF) as i32, ((lp >> 16) & 0xFFFF) as i32);
                {
                    let app = &mut *ptr;
                    if w > 0 && h > 0 {
                        let scale = app.windows[i].scale;
                        app.windows[i].driver.logical_size =
                            Vec2::new(w as f32 / scale, h as f32 / scale);
                        app.windows[i].driver.configured = true;
                        if app.windows[i].driver.resumed() {
                            // Through the driver: a modal resize drag (one
                            // WM_SIZE per tick) is coalesced there instead of
                            // rebuilding the swapchain at the message rate.
                            let (pw, ph) = app.windows[i].physical();
                            if let Err(error) = app.windows[i].driver.resized(&mut app.host, pw, ph)
                                && app.pending_error.is_none()
                            {
                                app.pending_error = Some(error);
                            }
                        }
                        app.windows[i].driver.needs_redraw = true;
                        // Defensive: some style/size transitions drop the OS
                        // clip; re-freeze the cursor where it stands.
                        if app.windows[i].pointer_locked && app.windows[i].cursor_hidden {
                            clip_to_cursor();
                        }
                    } else if app.windows[i].driver.resumed() {
                        // Minimized: the drawable is gone. Report a zero extent
                        // so the renderer parks (recreating a 0×0 swapchain is
                        // invalid) while the logical size keeps the shell's
                        // layout; restoring delivers a real WM_SIZE that brings
                        // the swapchain back. Zero bypasses the resize
                        // throttle inside the driver.
                        if let Err(error) = app.windows[i].driver.resized(&mut app.host, 0, 0)
                            && app.pending_error.is_none()
                        {
                            app.pending_error = Some(error);
                        }
                    }
                }
                // A system resize drag is a modal loop: present the resized
                // frame now, since the main loop is blocked for its duration.
                render_during_modal::<H>(ptr, i);
                Some(LRESULT(0))
            }
            WM_ENTERSIZEMOVE => {
                {
                    let app = &mut *ptr;
                    app.windows[i].modal = true;
                }
                // WM_TIMER is the only steady message source inside the modal
                // loop; speed it up so animations keep pacing while the user
                // holds the drag still. (`SetTimer` dispatches nothing.)
                SetTimer(Some(hwnd), TIMER_ID, MODAL_TIMER.as_millis() as u32, None);
                Some(LRESULT(0))
            }
            WM_EXITSIZEMOVE => {
                {
                    let app = &mut *ptr;
                    app.windows[i].modal = false;
                    // One settle frame from the main loop, which resumes now.
                    app.windows[i].driver.needs_redraw = true;
                }
                SetTimer(Some(hwnd), TIMER_ID, BLINK.as_millis() as u32, None);
                Some(LRESULT(0))
            }
            WM_DPICHANGED => {
                {
                    let app = &mut *ptr;
                    let dpi = (wparam.0 as u32) & 0xFFFF;
                    app.windows[i].scale = if dpi == 0 { 1.0 } else { dpi as f32 / 96.0 };
                }
                // Applying the suggested rect delivers WM_SIZE synchronously,
                // so the borrow above is closed; the re-entered handler
                // updates the logical size at the new scale.
                let rect = *(lparam.0 as *const RECT);
                let _ = SetWindowPos(
                    hwnd,
                    None,
                    rect.left,
                    rect.top,
                    rect.right - rect.left,
                    rect.bottom - rect.top,
                    SWP_NOZORDER | SWP_NOACTIVATE,
                );
                // The font re-bake + swapchain resize are the shared driver's.
                let app = &mut *ptr;
                let scale = app.windows[i].scale;
                let physical = app.windows[i].physical();
                if let Err(error) = app.windows[i]
                    .driver
                    .rescale(&mut app.host, scale, physical)
                    && app.pending_error.is_none()
                {
                    app.pending_error = Some(error);
                }
                // A DPI change usually means another monitor — re-pace to it.
                if let Some(refresh) = monitor_refresh(hwnd) {
                    app.windows[i].driver.refresh_interval = refresh;
                }
                Some(LRESULT(0))
            }
            WM_DISPLAYCHANGE => {
                // The display mode changed (a refresh-rate switch): re-pace
                // every window to its monitor's new rate.
                let app = &mut *ptr;
                for window in &mut app.windows {
                    if let Some(refresh) = monitor_refresh(window.hwnd) {
                        window.driver.refresh_interval = refresh;
                    }
                }
                Some(LRESULT(0))
            }
            WM_PAINT => {
                let _ = ValidateRect(Some(hwnd), None);
                {
                    let app = &mut *ptr;
                    app.windows[i].driver.needs_redraw = true;
                }
                render_during_modal::<H>(ptr, i);
                Some(LRESULT(0))
            }
            WM_KEYDOWN | WM_SYSKEYDOWN => {
                let modal = {
                    let app = &mut *ptr;
                    let lp = lparam.0 as u32;
                    let scancode = (lp >> 16) & 0xFF;
                    let extended = (lp >> 24) & 1 != 0;
                    let repeat = (lp >> 30) & 1 != 0;
                    app.windows[i].driver.key(
                        keycode_from_scancode(scancode, extended, wparam.0 as u16),
                        logical_keycode(wparam.0 as u16),
                        true,
                        repeat,
                        None,
                    );
                    app.windows[i].modal
                };
                // The keystroke reset the shell's caret blink to solid; re-phase the heartbeat timer
                // to it so the caret's first flip lands exactly BLINK later instead of up to a
                // free-running period late. The modal timer keeps its faster pace.
                if !modal {
                    SetTimer(Some(hwnd), TIMER_ID, BLINK.as_millis() as u32, None);
                }
                // System keys (Alt held) still feed the UI, but must reach
                // DefWindowProc so it can synthesize WM_SYSCOMMAND — Alt+F4 →
                // SC_CLOSE, Alt+Space → the system menu. The borrow above has
                // ended, so the fall-through call is borrow-free.
                if msg == WM_SYSKEYDOWN {
                    None
                } else {
                    Some(LRESULT(0))
                }
            }
            WM_KEYUP | WM_SYSKEYUP => {
                let app = &mut *ptr;
                let lp = lparam.0 as u32;
                let scancode = (lp >> 16) & 0xFF;
                let extended = (lp >> 24) & 1 != 0;
                app.windows[i].driver.key(
                    keycode_from_scancode(scancode, extended, wparam.0 as u16),
                    logical_keycode(wparam.0 as u16),
                    false,
                    false,
                    None,
                );
                // As above: let DefWindowProc see the system-key release.
                if msg == WM_SYSKEYUP {
                    None
                } else {
                    Some(LRESULT(0))
                }
            }
            WM_CHAR => {
                let app = &mut *ptr;
                app.windows[i].driver.input.push_utf16(wparam.0 as u16);
                Some(LRESULT(0))
            }
            // Alt+letter mnemonics: eat the system char so DefWindowProc does
            // not emit the menu-not-found beep (we have no menu bar). This
            // matches winit's behavior.
            WM_SYSCHAR => Some(LRESULT(0)),
            WM_MOUSEMOVE => {
                let app = &mut *ptr;
                // Under an engaged pointer lock the cursor is frozen by a 1×1
                // clip, so this rarely fires at all — but a stray move (the
                // clip re-engaging mid-flight, a remote session) must not
                // feed the UI: the lock contract is "the cursor freezes, only
                // raw deltas flow", exactly as on Wayland.
                if app.windows[i].pointer_locked && app.windows[i].cursor_hidden {
                    return Some(LRESULT(0));
                }
                let scale = app.windows[i].scale;
                let lp = lparam.0 as u32;
                let point = client_point(lp, scale);
                app.windows[i].driver.input.motion(point.x, point.y);
                app.windows[i].driver.pointer_pos = point;
                app.windows[i].driver.note_input();
                Some(LRESULT(0))
            }
            WM_SETCURSOR if (lparam.0 as u32 & 0xFFFF) == HTCLIENT => {
                // The resize-vs-widget decision is the shared driver's; only
                // the mapping to an `IDC_*` cursor lives here. `SetCursor`/
                // `LoadCursorW` do not dispatch messages, so the borrow may
                // span them.
                let app = &mut *ptr;
                let icon = match app.windows[i].driver.cursor_target() {
                    CursorTarget::Resize(edge) => idc_for_edge(edge),
                    CursorTarget::Widget(icon) => idc_for_ui(icon),
                };
                SetCursor(LoadCursorW(None, icon).ok());
                Some(LRESULT(1))
            }
            WM_LBUTTONDOWN => {
                // Decide under a scoped borrow whether this press starts a
                // borderless resize; both outcomes dispatch messages (the
                // resize enters a modal loop, SetCapture/ReleaseCapture send
                // WM_CAPTURECHANGED), so they run after the borrow ends.
                let (resize, capture) = {
                    let app = &mut *ptr;
                    let scale = app.windows[i].scale;
                    let lp = lparam.0 as u32;
                    let point = client_point(lp, scale);
                    let ws = &mut app.windows[i];
                    ws.driver.input.motion(point.x, point.y);
                    ws.driver.pointer_pos = point;
                    // A press near a borderless edge starts a system resize
                    // instead of reaching the widget — the shared decision.
                    let edge = ws.driver.press_resize_edge(point.x, point.y);
                    let mut capture = false;
                    if edge.is_none() {
                        ws.driver.input.left(true);
                        capture = ws.button_pressed();
                    }
                    // Either path repaints: the widget press for its visual
                    // state, the resize for a settle frame after the modal
                    // drag — the same request the Wayland backend makes.
                    ws.driver.note_input();
                    (edge, capture)
                };
                if let Some(edge) = resize {
                    let _ = ReleaseCapture();
                    SendMessageW(
                        hwnd,
                        WM_NCLBUTTONDOWN,
                        Some(WPARAM(ht_for_edge(edge) as usize)),
                        Some(LPARAM(0)),
                    );
                } else {
                    if capture {
                        SetCapture(hwnd);
                    }
                    // The press touched the caret; re-phase the blink
                    // heartbeat to it (see WM_KEYDOWN). A client-area press
                    // cannot arrive mid-modal-loop (the drag holds the
                    // mouse), so no modal guard is needed.
                    SetTimer(Some(hwnd), TIMER_ID, BLINK.as_millis() as u32, None);
                }
                Some(LRESULT(0))
            }
            WM_LBUTTONUP | WM_RBUTTONDOWN | WM_RBUTTONUP | WM_MBUTTONDOWN | WM_MBUTTONUP => {
                let feed: fn(&mut InputState, bool) = match msg {
                    WM_LBUTTONUP => InputState::left,
                    WM_RBUTTONDOWN | WM_RBUTTONUP => InputState::right,
                    _ => InputState::middle,
                };
                let pressed = matches!(msg, WM_RBUTTONDOWN | WM_MBUTTONDOWN);
                mouse_button(ptr, i, hwnd, lparam, feed, pressed);
                Some(LRESULT(0))
            }
            WM_KILLFOCUS => {
                // The real releases of keys held across the focus switch go
                // to the newly focused window; the driver synthesizes them so
                // raw-stream widgets (a WASD cluster) never see one stuck. The
                // mouse-capture analog is WM_CAPTURECHANGED below.
                let app = &mut *ptr;
                app.windows[i].driver.focus_lost();
                // Suspend the OS side of a pointer lock while unfocused; the
                // *desire* persists and WM_SETFOCUS re-engages it (mirroring
                // Wayland's Persistent lock lifetime).
                if app.windows[i].pointer_locked {
                    let _ = ClipCursor(None);
                    if app.windows[i].cursor_hidden {
                        ShowCursor(true);
                        app.windows[i].cursor_hidden = false;
                    }
                }
                Some(LRESULT(0))
            }
            WM_SETFOCUS => {
                // Re-engage a wanted pointer lock when focus returns.
                let app = &mut *ptr;
                if app.windows[i].pointer_locked {
                    app.apply_pointer_lock(i, true);
                }
                Some(LRESULT(0))
            }
            WM_INPUT => {
                {
                    let app = &mut *ptr;
                    if app.windows[i].pointer_locked {
                        // Raw mouse deltas are the motion source under a lock
                        // (the clipped cursor barely moves). Unaccelerated
                        // device counts — same convention as Wayland's
                        // relative pointer.
                        let mut raw: RAWINPUT = mem::zeroed();
                        let mut size = size_of::<RAWINPUT>() as u32;
                        let got = GetRawInputData(
                            HRAWINPUT(lparam.0 as *mut core::ffi::c_void),
                            RID_INPUT,
                            Some((&raw mut raw).cast()),
                            &mut size,
                            size_of::<RAWINPUTHEADER>() as u32,
                        );
                        if got != u32::MAX && raw.header.dwType == RIM_TYPEMOUSE.0 {
                            let mouse = raw.data.mouse;
                            // Absolute coordinates (tablets, RDP) are not
                            // deltas — only relative motion feeds the camera.
                            if mouse.usFlags.0 & MOUSE_MOVE_ABSOLUTE.0 == 0
                                && (mouse.lLastX != 0 || mouse.lLastY != 0)
                            {
                                app.windows[i]
                                    .driver
                                    .input
                                    .relative_motion(mouse.lLastX as f32, mouse.lLastY as f32);
                                app.windows[i].driver.note_input();
                            }
                        }
                    }
                }
                // WM_INPUT must still reach DefWindowProc for cleanup; the
                // borrow above has ended.
                None
            }
            WM_CAPTURECHANGED => {
                // Capture moved elsewhere (another window, a modal drag loop,
                // or our own release): treat every held button as released so
                // drag state cannot get stuck without its release events.
                let app = &mut *ptr;
                let ws = &mut app.windows[i];
                ws.driver.input.left(false);
                ws.driver.input.right(false);
                ws.driver.input.middle(false);
                ws.held_buttons = 0;
                ws.driver.needs_redraw = true;
                Some(LRESULT(0))
            }
            WM_MOUSEWHEEL | WM_MOUSEHWHEEL => {
                let app = &mut *ptr;
                let pixels =
                    hiword(wparam.0 as u32) as f32 / WHEEL_DELTA as f32 * SCROLL_PIXELS_PER_NOTCH;
                let (horizontal, vertical) = if msg == WM_MOUSEHWHEEL {
                    (pixels, 0.0)
                } else {
                    (0.0, pixels)
                };
                app.windows[i].driver.input.scroll(horizontal, vertical);
                app.windows[i].driver.note_input();
                Some(LRESULT(0))
            }
            WM_APP_FRAME_SHOWN => {
                // The pacer thread reports the presented frame on screen:
                // release the driver's hold — the main loop (or the modal
                // render below) builds the next frame.
                {
                    let app = &mut *ptr;
                    app.windows[i].driver.release_frames();
                }
                render_during_modal::<H>(ptr, i);
                Some(LRESULT(0))
            }
            WM_TIMER => {
                // Outside a modal loop the timer merely wakes `WaitMessage`;
                // inside one it is what keeps animations rendering.
                render_during_modal::<H>(ptr, i);
                Some(LRESULT(0))
            }
            _ => None,
        }
    }
}
