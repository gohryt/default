//! Multiple windows from one process — opened at startup and at runtime — with
//! *reactive* shells.
//!
//! One shared Vulkan device drives every window. The run starts with two windows
//! (the multi-spec form of the backend's `run_multi`): a control window and a
//! static sibling. The control window's buttons open and close further windows
//! on the fly through the [`default_2d::WindowManager`] handed to [`default_2d::Host::render`].
//!
//! Only the *widgets* are reactive ([`Shell::reactive`]); the window-management
//! logic lives in `DemoHost` (a [`default_2d::Host`]) exactly as before — it composes
//! the reusable `GpuHost` and drives the `WindowManager`. Widgets cannot reach
//! the host, so the control buttons queue intents the host drains each frame.
//!
//! Set `MULTI_WINDOW_AUTO=1` to drive open/close from a frame counter (a
//! headless self-test, since the buttons can't be clicked).
//!
//! Run with: `cargo run --bin multi_window`

use std::{
    cell::{Cell, RefCell},
    rc::Rc,
    sync::Arc,
    time::Duration,
};

use anyhow::Result;
use default_2d::{
    DefaultFontManager, FontAtlas, FontManager, Input, ReactiveSurface, Shell, Surface,
    WindowConfig, WindowId, WindowManager,
    reactive::{AnyView, UpdateCx, Widget, background, boxed, column, label, padding},
};
#[cfg(windows)]
use default_2d::{Host, Window};
#[cfg(unix)]
use default_2d::{RenderedFrame, WaylandPresenter};
use default_components::{Theme, button};
use default_draw::{Color, DrawList};
#[cfg(unix)]
use default_gpu::DmabufGpu as Gpu;
#[cfg(unix)]
use default_wayland as backend;
#[cfg(unix)]
use default_wayland_gpu::Runtime;
#[cfg(windows)]
use default_windows as backend;
#[cfg(windows)]
use default_windows_gpu::GpuHost as Gpu;
#[cfg(windows)]
use default_windows_gpu::Runtime;

/// What the control widget asks the host to do (it cannot reach the host or the
/// window manager itself, so it queues intents the host drains each frame).
#[derive(Clone, Copy)]
enum Action {
    Open,
    CloseNewest,
}

/// The headless self-test schedule (`MULTI_WINDOW_AUTO`): open two windows, then
/// close them, on a wall-clock timeline. Driven by a timed redraw rather than a
/// `continuous` window — the loop sleeps between actions.
const AUTO_PLAN: [(f32, Action); 4] = [
    (0.30, Action::Open),
    (0.60, Action::Open),
    (1.20, Action::CloseNewest),
    (1.50, Action::CloseNewest),
];

type Actions = Rc<RefCell<Vec<Action>>>;

/// The control window's reactive widget: buttons that queue open/close actions.
struct ControlWidget {
    actions: Actions,
    open_count: Rc<Cell<usize>>,
    /// Headless self-test: drive [`AUTO_PLAN`] off a timed redraw instead of a
    /// continuous window. `elapsed` is the wall-clock since start; `stage` is the
    /// next plan entry.
    auto: bool,
    elapsed: f32,
    stage: usize,
}

impl Widget for ControlWidget {
    type View = Box<dyn AnyView<ControlWidget>>;

    fn tick(&mut self, input: &Input, cx: &mut UpdateCx) {
        if !self.auto {
            return;
        }
        self.elapsed += input.dt;
        while self.stage < AUTO_PLAN.len() && self.elapsed >= AUTO_PLAN[self.stage].0 {
            self.actions.borrow_mut().push(AUTO_PLAN[self.stage].1);
            self.stage += 1;
        }
        // Wake just in time for the next scheduled action, then idle — no
        // continuous rendering, the loop sleeps between actions.
        if self.stage < AUTO_PLAN.len() {
            let remaining = (AUTO_PLAN[self.stage].0 - self.elapsed).max(0.0);
            cx.request_redraw_after(Duration::from_secs_f32(remaining));
        }
    }

    fn view(&self) -> Self::View {
        boxed(background(
            Color::rgb(0.10, 0.12, 0.16),
            padding(
                12.0,
                column((
                    label("Multi-window control", Color::WHITE),
                    label(
                        format!("extra windows open: {}", self.open_count.get()),
                        Color::rgb(0.8, 0.8, 0.8),
                    ),
                    button(
                        Theme::default(),
                        "Open a window",
                        |w: &mut ControlWidget| w.actions.borrow_mut().push(Action::Open),
                    ),
                    button(Theme::default(), "Close newest", |w: &mut ControlWidget| {
                        w.actions.borrow_mut().push(Action::CloseNewest)
                    }),
                )),
            ),
        ))
    }
}

/// A spawned window's reactive content: a colored panel with its own click
/// counter — independent state per window.
struct Panel {
    title: String,
    bg: Color,
    clicks: i32,
}

impl Widget for Panel {
    type View = Box<dyn AnyView<Panel>>;

    fn view(&self) -> Self::View {
        boxed(background(
            self.bg,
            padding(
                12.0,
                column((
                    label(self.title.clone(), Color::WHITE),
                    button(Theme::default(), "click me", |p: &mut Panel| p.clicks += 1),
                    label(
                        format!("clicks: {}", self.clicks),
                        Color::rgb(0.85, 0.85, 0.85),
                    ),
                )),
            ),
        ))
    }
}

/// A few distinct backgrounds so spawned windows are visually different.
#[allow(dead_code)]
const PALETTE: [Color; 4] = [
    Color::rgb(0.16, 0.10, 0.12),
    Color::rgb(0.10, 0.16, 0.12),
    Color::rgb(0.12, 0.10, 0.16),
    Color::rgb(0.16, 0.15, 0.10),
];

/// A reactive one-window shell around `widget`. The single-row layout supplies
/// only the window's size; the widget is the whole content.
fn one_panel_shell(widget: impl Widget) -> Shell {
    Shell::reactive(widget)
}

/// A shell for the `index`-th spawned window.
#[allow(dead_code)]
fn spawned_shell(index: usize) -> Shell {
    one_panel_shell(Panel {
        title: format!("Window {}", index + 1),
        bg: PALETTE[index % PALETTE.len()],
        clicks: 0,
    })
}

/// The example host: GPU presentation delegated to [`Gpu`], plus the
/// control-window logic that drives the [`WindowManager`]. Unchanged by the
/// reactive port — it sees only the `default_2d::host` seam, not the widgets.
struct DemoHost {
    gpu: Gpu,
    #[allow(dead_code)]
    actions: Actions,
    /// Runtime-spawned windows in open order (so "close newest" pops the last).
    opened: Vec<WindowId>,
    open_count: Rc<Cell<usize>>,
    #[allow(dead_code)]
    spawned_total: usize,
}

#[cfg(windows)]
impl Host for DemoHost {
    fn resumed(&mut self, window: WindowId, surface: &Window, atlas: &dyn FontAtlas) -> Result<()> {
        tracing::info!(?window, "window opened");
        self.gpu.resumed(window, surface, atlas)
    }

    fn resized(&mut self, window: WindowId, width: u32, height: u32) -> Result<()> {
        self.gpu.resized(window, width, height)
    }

    fn atlas_changed(&mut self, window: WindowId, atlas: &dyn FontAtlas) -> Result<()> {
        self.gpu.atlas_changed(window, atlas)
    }

    fn render(
        &mut self,
        window: WindowId,
        windows: &mut WindowManager,
        frame: &DrawList,
        scale: f32,
        screenshot: bool,
    ) -> Result<bool> {
        // The control window (id 0) drains queued actions and drives the manager.
        if window == WindowId(0) {
            let actions: Vec<Action> = self.actions.borrow_mut().drain(..).collect();
            for action in actions {
                match action {
                    Action::Open => {
                        let shell = spawned_shell(self.spawned_total);
                        self.spawned_total += 1;
                        let fonts: Arc<dyn FontManager> = Arc::new(DefaultFontManager::default());
                        let surface =
                            Box::new(ReactiveSurface::new(shell, fonts)) as Box<dyn Surface>;
                        let id = windows.open(surface, WindowConfig::new("Spawned window"));
                        self.opened.push(id);
                    }
                    Action::CloseNewest => {
                        if let Some(id) = self.opened.pop() {
                            windows.close(id);
                        }
                    }
                }
            }
            self.open_count.set(self.opened.len());
        }
        self.gpu.render(window, windows, frame, scale, screenshot)
    }

    fn closed(&mut self, window: WindowId) -> Result<()> {
        self.opened.retain(|&id| id != window);
        self.open_count.set(self.opened.len());
        tracing::info!(?window, "window closed");
        self.gpu.closed(window)
    }
}

#[cfg(unix)]
impl WaylandPresenter for DemoHost {
    fn resumed(
        &mut self,
        window: WindowId,
        width: u32,
        height: u32,
        modifiers: &[u64],
        atlas: &dyn FontAtlas,
    ) -> Result<()> {
        tracing::info!(?window, "window opened");
        self.gpu.resumed(window, width, height, modifiers, atlas)
    }

    fn resized(
        &mut self,
        window: WindowId,
        width: u32,
        height: u32,
        modifiers: &[u64],
    ) -> Result<()> {
        self.gpu.resized(window, width, height, modifiers)
    }

    fn atlas_changed(&mut self, window: WindowId, atlas: &dyn FontAtlas) -> Result<()> {
        self.gpu.atlas_changed(window, atlas)
    }

    fn render(
        &mut self,
        window: WindowId,
        windows: &mut WindowManager,
        frame: &DrawList,
        scale: f32,
        screenshot: bool,
    ) -> Result<Option<RenderedFrame<'_>>> {
        // The control window (id 0) drains queued actions and drives the manager.
        if window == WindowId(0) {
            let actions: Vec<Action> = self.actions.borrow_mut().drain(..).collect();
            for action in actions {
                match action {
                    Action::Open => {
                        let shell = spawned_shell(self.spawned_total);
                        self.spawned_total += 1;
                        let fonts: Arc<dyn FontManager> = Arc::new(DefaultFontManager::default());
                        let surface =
                            Box::new(ReactiveSurface::new(shell, fonts)) as Box<dyn Surface>;
                        let id = windows.open(surface, WindowConfig::new("Spawned window"));
                        self.opened.push(id);
                    }
                    Action::CloseNewest => {
                        if let Some(id) = self.opened.pop() {
                            windows.close(id);
                        }
                    }
                }
            }
            self.open_count.set(self.opened.len());
        }
        self.gpu.render(window, windows, frame, scale, screenshot)
    }

    fn released(&mut self, window: WindowId, pool_id: u32, slot: usize) -> bool {
        self.gpu.released(window, pool_id, slot)
    }

    fn closed(&mut self, window: WindowId) {
        self.opened.retain(|&id| id != window);
        self.open_count.set(self.opened.len());
        tracing::info!(?window, "window closed");
        self.gpu.closed(window)
    }
}

fn main() -> Result<()> {
    default_examples::init_tracing();

    let actions: Actions = Rc::new(RefCell::new(Vec::new()));
    let open_count = Rc::new(Cell::new(0));
    let auto = std::env::var_os("MULTI_WINDOW_AUTO").is_some();

    let control = one_panel_shell(ControlWidget {
        actions: actions.clone(),
        open_count: open_count.clone(),
        auto,
        elapsed: 0.0,
        stage: 0,
    });
    let sibling = one_panel_shell(Panel {
        title: "Static sibling".to_string(),
        bg: Color::rgb(0.12, 0.14, 0.18),
        clicks: 0,
    });

    let host = DemoHost {
        gpu: Gpu::default(),
        actions,
        opened: Vec::new(),
        open_count,
        spawned_total: 0,
    };

    let fonts: Arc<dyn FontManager> = Arc::new(DefaultFontManager::default());
    let specs = vec![
        (
            Box::new(ReactiveSurface::new(control, fonts.clone())) as Box<dyn Surface>,
            WindowConfig::new("Control"),
        ),
        (
            Box::new(ReactiveSurface::new(sibling, fonts.clone())) as Box<dyn Surface>,
            WindowConfig::new("Static sibling"),
        ),
    ];

    let runtime = Runtime::new()?;

    #[cfg(windows)]
    {
        backend::run(runtime, specs, host, None, None)
    }

    #[cfg(unix)]
    {
        let mut host = host;
        backend::run(runtime, specs, &mut host, None, None)
    }
}
