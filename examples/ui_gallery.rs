//! UI Gallery: the declarative 2D UI layer — reactive composition, the
//! interactive widget set, and the placement/layout model — in one tabbed app.
//!
//! Three modes, picked from the sidebar:
//! * **Counter** — a reusable `Widget` composed with `embed`; its label declared
//!   between two increment buttons is always correct (draw-order staleness is
//!   unrepresentable).
//! * **Widgets** — `checkbox`, `slider` (pointer capture), an inline `select`,
//!   `field` text inputs with Tab focus cycling, a file dialog, runtime font
//!   loading, and an animated value driving the on-demand redraw — against a
//!   custom-painted `canvas` preview. The `App` holds its `default_components::Theme`
//!   and passes `self.theme` to every component (the explicit, no-ambient model); a
//!   live "theme padding" slider rewrites `app.theme.pad` and every control repaints
//!   with it next frame.
//! * **Layout** — a nested `LayoutView` inside a panel, draggable splitters, a
//!   floating inspector (with input occlusion), and **runtime docking** of a
//!   console panel via `dynamic_layout_view`. A `Keymap` is installed too:
//!   `Ctrl+D` toggles the dock, `g` bumps the panel under the cursor
//!   (panel-scoped), and the chord `Ctrl+K Ctrl+R` resets the counters.
//!
//! The raw-input / game-loop side lives in the `input` example; 3D and cached
//! GPU panels in `scene_gallery`.
//!
//! Run with: `cargo run --bin ui_gallery`

use anyhow::Result;
use default_2d::{
    Binding, DefaultFontManager, Edges, Face, FileDialog, FileDialogOptions, FilePicker, FontId,
    FontManager, Input, Keymap, Layout, Shell, WindowConfig,
    layout::{col, panel, row, split},
    reactive::{
        AnyView, Background, Clickable, Label, LayoutView, Padding, UpdateCx, Widget, background,
        boxed, canvas, clickable, column, dynamic_layout_view, embed, label, layout_view, padding,
        panels,
    },
};
use default_components::{Theme, button, checkbox, select, slider, text_input};
use default_draw::{Color, Rect, Vec2};
#[cfg(unix)]
use default_wayland_gpu::{NoScene, Runtime, run};
#[cfg(windows)]
use default_windows_gpu::{NoScene, Runtime, run};

// ── Colors ──
const INK: Color = Color::rgb(0.90, 0.90, 0.92);
const ACCENT: Color = Color::rgb(0.30, 0.50, 0.85);

const HEADER: Color = Color::rgb(0.12, 0.13, 0.16);
const SIDEBAR: Color = Color::rgb(0.16, 0.17, 0.20);
const FILES: Color = Color::rgb(0.13, 0.14, 0.18);
const CONTENT: Color = Color::rgb(0.10, 0.11, 0.14);
const STATUS: Color = Color::rgb(0.14, 0.15, 0.18);
const INSPECTOR: Color = Color::rgb(0.20, 0.22, 0.30);
const CONSOLE: Color = Color::rgb(0.08, 0.14, 0.10);

const PANEL_BG: Color = Color::rgb(0.12, 0.13, 0.16);
const PREVIEW_BG: Color = Color::rgb(0.10, 0.11, 0.14);

const QUALITY: [&str; 3] = ["low", "medium", "high"];

// ── Tab Enum ──
#[derive(Clone, Copy, PartialEq)]
enum GalleryTab {
    Counter,
    Widgets,
    Layout,
}

// ── Counter Component (reactive composition) ──
struct Counter {
    count: i32,
    /// The active theme, kept in sync with the app's by `App::tick` so the embedded
    /// counter repaints with live theme edits too.
    theme: Theme,
}

impl Widget for Counter {
    type View = Box<dyn AnyView<Counter>>;

    fn view(&self) -> Self::View {
        boxed(column((
            button(self.theme, "increment", |c: &mut Counter| c.count += 1),
            label(format!("count: {}", self.count), INK),
            button(self.theme, "decrement", |c: &mut Counter| c.count -= 1),
        )))
    }
}

// ── Widgets Settings State ──
struct Settings {
    vsync: bool,
    fov: f32,
    sensitivity: f32,
    quality: usize,
    player: String,
    motto: String,
    shown_fov: f32,
    open_file: bool,
    file_dialog: Option<FileDialog>,
    picked: String,
    heading: FontId,
    heading_px: f32,
    fonts: std::sync::Arc<dyn FontManager>,
}

impl Settings {
    fn new_with_fonts(fonts: std::sync::Arc<dyn FontManager>, heading: FontId) -> Self {
        Self {
            vsync: true,
            fov: 90.0,
            sensitivity: 1.05,
            quality: 1,
            player: String::new(),
            motto: String::new(),
            shown_fov: 90.0,
            open_file: false,
            file_dialog: None,
            picked: String::new(),
            heading,
            heading_px: 24.0,
            fonts,
        }
    }
}

// ── Layout Counters ──
#[derive(Default)]
struct LayoutDemoCounters {
    header: u32,
    files: u32,
    content: u32,
    status: u32,
    inspector: u32,
    console: u32,
}

// ── App State for the Gallery ──
struct App {
    tab: GalleryTab,
    docked: bool,
    layout_revision: u64,
    counter: Counter,
    settings: Settings,
    layout_counters: LayoutDemoCounters,
    /// The app holds its design-system theme and passes `self.theme` to every
    /// component — the explicit, no-ambient model. The Widgets tab edits it live.
    theme: Theme,
    debug: default_examples::ExampleDebug,
}

// ── Layout Layouts ──
fn outer_layout(docked: bool) -> Result<Layout> {
    let main_area = if docked {
        col([
            panel("main").size(620.0, 300.0),
            split(),
            panel("console").fixed_height(120.0),
        ])
    } else {
        panel("main").size(620.0, 420.0)
    };
    Layout::builder()
        .tree(col([
            panel("header").fixed_height(40.0),
            row([panel("sidebar").fixed_width(220.0), split(), main_area]),
            panel("status").fixed_height(28.0),
        ]))
        .floating(
            "inspector",
            Edges::new()
                .top(60.0)
                .right(20.0)
                .size(Vec2::new(240.0, 160.0)),
        )
        .build()
}

fn nested_layout() -> Result<Layout> {
    Layout::builder()
        .tree(row([
            panel("files").fixed_width(160.0),
            split(),
            panel("content"),
        ]))
        .build()
}

fn widgets_layout() -> Result<Layout> {
    Layout::builder()
        .tree(row([
            panel("controls").fixed_width(240.0),
            split(),
            panel("preview"),
        ]))
        .build()
}

fn cell(
    name: &str,
    color: Color,
    count: u32,
    on_click: fn(&mut App),
) -> Clickable<App, Background<Padding<Label>>> {
    let text = if count == 0 {
        name.to_string()
    } else {
        format!("{name} · count: {count}")
    };
    clickable(on_click, background(color, padding(6.0, label(text, INK))))
}

impl Widget for App {
    type View = LayoutView<App>;

    fn view(&self) -> Self::View {
        let docked = self.docked;
        let tab = self.tab;

        let main_view: Box<dyn AnyView<App>> = match tab {
            GalleryTab::Counter => boxed(background(
                self.theme.background,
                padding(24.0, embed(|app: &mut App| &mut app.counter, &self.counter)),
            )),
            GalleryTab::Widgets => {
                let mut controls: Vec<Box<dyn AnyView<App>>> = Vec::new();
                controls.push(boxed(label("settings", self.theme.muted)));
                // Live theme edit: dragging this rewrites `app.theme.pad`, and every
                // component below (which the app paints with `self.theme`) repaints
                // with the new padding next frame — the explicit theme, end to end.
                controls.push(boxed(label("theme padding (live):", self.theme.muted)));
                controls.push(boxed(slider(
                    self.theme,
                    self.theme.pad,
                    2.0,
                    24.0,
                    |app: &mut App, v| app.theme.pad = v,
                )));
                controls.push(boxed(checkbox(
                    self.theme,
                    "vsync",
                    self.settings.vsync,
                    |app: &mut App| {
                        app.settings.vsync = !app.settings.vsync;
                    },
                )));
                controls.push(boxed(label("field of view", self.theme.muted)));
                controls.push(boxed(slider(
                    self.theme,
                    self.settings.fov,
                    60.0,
                    120.0,
                    |app: &mut App, v| app.settings.fov = v,
                )));
                controls.push(boxed(label("sensitivity", self.theme.muted)));
                controls.push(boxed(slider(
                    self.theme,
                    self.settings.sensitivity,
                    0.1,
                    2.0,
                    |app: &mut App, v| app.settings.sensitivity = v,
                )));
                controls.push(boxed(label("quality", self.theme.muted)));
                controls.push(boxed(select(
                    self.theme,
                    QUALITY,
                    self.settings.quality,
                    |app: &mut App, i| app.settings.quality = i,
                )));
                controls.push(boxed(label("player (Tab cycles):", self.theme.muted)));
                controls.push(boxed(text_input(
                    self.theme,
                    self.settings.player.clone(),
                    |app: &mut App, t| app.settings.player = t,
                )));
                controls.push(boxed(label("motto:", self.theme.muted)));
                controls.push(boxed(text_input(
                    self.theme,
                    self.settings.motto.clone(),
                    |app: &mut App, t| app.settings.motto = t,
                )));
                controls.push(boxed(label("file picker:", self.theme.muted)));
                controls.push(boxed(button(
                    self.theme,
                    "pick a file…",
                    |app: &mut App| {
                        app.settings.open_file = true;
                    },
                )));
                controls.push(boxed(button(
                    self.theme,
                    "bigger heading",
                    |app: &mut App| {
                        app.settings.heading_px += 6.0;
                        let heading_px = app.settings.heading_px;
                        app.settings.heading =
                            app.settings.fonts.add(Face::system().size(heading_px));
                    },
                )));
                controls.push(boxed(button(self.theme, "reset tab", |app: &mut App| {
                    app.settings =
                        Settings::new_with_fonts(app.settings.fonts.clone(), app.settings.heading);
                })));

                let vsync = self.settings.vsync;
                let shown_fov = self.settings.shown_fov;
                let sensitivity = self.settings.sensitivity;
                let quality = QUALITY[self.settings.quality];
                let player = self.settings.player.clone();
                let motto = self.settings.motto.clone();
                let picked = if self.settings.picked.is_empty() {
                    "—".to_string()
                } else {
                    self.settings.picked.clone()
                };
                let heading = self.settings.heading;

                let preview = canvas(move |list, area, font| {
                    let x = area.x + 12.0;
                    let mut y = area.y + 12.0;
                    font.draw_text_face(
                        list,
                        heading,
                        "Preview",
                        x,
                        y + font.ascent_face(heading),
                        INK,
                    );
                    y += font.line_height_face(heading) + 6.0;

                    let line = font.line_height() + 4.0;
                    let asc = font.ascent();
                    let lines = [
                        format!("vsync: {}", if vsync { "on" } else { "off" }),
                        format!("fov: {shown_fov:.0}"),
                        format!("sensitivity: {sensitivity:.2}"),
                        format!("quality: {quality}"),
                        format!("player: {player}"),
                        format!("motto: {motto}"),
                        format!("file: {picked}"),
                    ];
                    for text in &lines {
                        font.draw_text(list, text, x, y + asc, INK);
                        y += line;
                    }
                    let t = ((shown_fov - 60.0) / 60.0).clamp(0.0, 1.0);
                    let track =
                        Rect::new(area.x + 10.0, area.bottom() - 24.0, area.size.x - 20.0, 8.0);
                    list.quad(track, PANEL_BG);
                    list.quad(
                        Rect::new(track.x, track.y, track.size.x * t, track.size.y),
                        ACCENT,
                    );
                });

                boxed(layout_view(
                    widgets_layout,
                    panels()
                        .panel(
                            "controls",
                            background(PANEL_BG, padding(12.0, column(controls))),
                        )
                        .panel("preview", background(PREVIEW_BG, preview)),
                ))
            }
            GalleryTab::Layout => boxed(layout_view(
                nested_layout,
                panels()
                    .panel(
                        "files",
                        cell("nested files", FILES, self.layout_counters.files, |app| {
                            app.layout_counters.files += 1
                        }),
                    )
                    .panel(
                        "content",
                        cell(
                            "nested content",
                            CONTENT,
                            self.layout_counters.content,
                            |app| app.layout_counters.content += 1,
                        ),
                    ),
            )),
        };

        let dock_label = if docked {
            "undock console"
        } else {
            "dock console"
        };

        let tab_desc = match tab {
            GalleryTab::Counter => "Basic Counter",
            GalleryTab::Widgets => "Interactive Widgets",
            GalleryTab::Layout => "Nested Layout",
        };
        let header_title = format!("default-2d · UI Gallery · {tab_desc}");

        let mut set = panels()
            .panel(
                "header",
                cell(&header_title, HEADER, self.layout_counters.header, |app| {
                    app.layout_counters.header += 1
                }),
            )
            .panel(
                "sidebar",
                background(
                    SIDEBAR,
                    padding(
                        12.0,
                        column((
                            label("GALLERY TABS", self.theme.muted),
                            button(self.theme, "1. Basic Counter", |app: &mut App| {
                                app.tab = GalleryTab::Counter
                            }),
                            button(self.theme, "2. Interactive Widgets", |app: &mut App| {
                                app.tab = GalleryTab::Widgets
                            }),
                            button(self.theme, "3. Nested Layout", |app: &mut App| {
                                app.tab = GalleryTab::Layout
                            }),
                            padding(6.0, label("LAYOUT", self.theme.muted)),
                            button(self.theme, dock_label, |app: &mut App| {
                                app.docked = !app.docked;
                                app.layout_revision += 1;
                            }),
                        )),
                    ),
                ),
            )
            .panel("main", main_view)
            .panel(
                "status",
                cell("status bar", STATUS, self.layout_counters.status, |app| {
                    app.layout_counters.status += 1
                }),
            )
            .panel(
                "inspector",
                cell(
                    "inspector (floating)",
                    INSPECTOR,
                    self.layout_counters.inspector,
                    |app| app.layout_counters.inspector += 1,
                ),
            );

        if docked {
            set = set.panel(
                "console",
                cell(
                    "console (docked)",
                    CONSOLE,
                    self.layout_counters.console,
                    |app| app.layout_counters.console += 1,
                ),
            );
        }

        dynamic_layout_view(self.layout_revision, move || outer_layout(docked), set)
    }

    fn tick(&mut self, input: &Input, cx: &mut UpdateCx) {
        for command in self.debug.update(cx) {
            match command {
                default_debug::DebugCommand::ClickTab(index) => {
                    let prev = self.tab;
                    match index {
                        1 => self.tab = GalleryTab::Counter,
                        2 => self.tab = GalleryTab::Widgets,
                        3 => self.tab = GalleryTab::Layout,
                        _ => {}
                    }
                    if self.tab != prev {
                        cx.request_redraw();
                    }
                }
                default_debug::DebugCommand::Reset => {
                    self.command("reset");
                    cx.request_redraw();
                }
                _ => {}
            }
        }
        // Keep the embedded counter's theme in sync with the app's, so a live
        // theme edit (below) reaches it too — the app owns the one theme and
        // threads it through its state to every sub-widget.
        self.counter.theme = self.theme;
        match self.tab {
            GalleryTab::Counter => {}
            GalleryTab::Widgets => {
                let blend = (input.dt * 8.0).min(1.0);
                self.settings.shown_fov += (self.settings.fov - self.settings.shown_fov) * blend;
                if (self.settings.shown_fov - self.settings.fov).abs() > 0.05 {
                    cx.request_redraw();
                } else {
                    self.settings.shown_fov = self.settings.fov;
                }

                if self.settings.open_file {
                    self.settings.open_file = false;
                    if self.settings.file_dialog.is_none() {
                        self.settings.file_dialog = Some(
                            cx.request_file_dialog(
                                FileDialogOptions::pick_file()
                                    .title("Pick an image")
                                    .filter("Images", ["png", "jpg", "jpeg", "webp", "gif"])
                                    .filter("All files", ["*"]),
                            ),
                        );
                    }
                }
                if let Some(dialog) = self.settings.file_dialog.take() {
                    match dialog.take_result() {
                        Some(outcome) => {
                            self.settings.picked = outcome
                                .first()
                                .map(|path| path.display().to_string())
                                .unwrap_or_else(|| "(cancelled)".to_string());
                        }
                        None => self.settings.file_dialog = Some(dialog),
                    }
                }
            }
            GalleryTab::Layout => {}
        }
    }

    fn command(&mut self, command: &str) {
        match command {
            "toggle.dock" => {
                self.docked = !self.docked;
                self.layout_revision += 1;
            }
            "bump.header" => self.layout_counters.header += 1,
            "bump.files" => self.layout_counters.files += 1,
            "bump.content" => self.layout_counters.content += 1,
            "bump.status" => self.layout_counters.status += 1,
            "bump.inspector" => self.layout_counters.inspector += 1,
            "bump.console" => self.layout_counters.console += 1,
            "reset" => match self.tab {
                GalleryTab::Counter => self.counter.count = 0,
                GalleryTab::Widgets => {
                    self.settings = Settings::new_with_fonts(
                        self.settings.fonts.clone(),
                        self.settings.heading,
                    );
                }
                GalleryTab::Layout => {
                    self.layout_counters = LayoutDemoCounters::default();
                }
            },
            _ => {}
        }
    }
}

fn build_keymap() -> Keymap {
    let mut keymap = Keymap::new();
    keymap.bind("ctrl+d", "toggle.dock").expect("valid binding");
    keymap
        .bind("ctrl+k ctrl+r", "reset")
        .expect("valid binding");

    // Add panel-scoped bindings for hover bumps in Layout mode
    for name in [
        "header",
        "files",
        "content",
        "status",
        "inspector",
        "console",
    ] {
        keymap
            .add(Binding::new("g", format!("bump.{name}")).panel(name))
            .expect("valid binding");
    }
    keymap
}

fn main() -> Result<()> {
    default_examples::init_tracing();

    let fonts: std::sync::Arc<dyn FontManager> = std::sync::Arc::new(DefaultFontManager::system());
    let heading = fonts.add(Face::system().size(24.0));
    let waker = default_2d::Waker::new();

    let app = App {
        tab: GalleryTab::Counter,
        docked: false,
        layout_revision: 0,
        counter: Counter {
            count: 0,
            theme: Theme::default(),
        },
        settings: Settings::new_with_fonts(fonts.clone(), heading),
        layout_counters: LayoutDemoCounters::default(),
        theme: Theme::default(),
        debug: default_examples::ExampleDebug::new(waker.clone()),
    };

    let mut shell = Shell::reactive(app);
    shell.set_keymap(build_keymap());

    #[cfg(unix)]
    let file_dialog =
        Some(std::sync::Arc::new(default_dbus::fulfill) as std::sync::Arc<dyn FilePicker>);
    #[cfg(windows)]
    let file_dialog = Some(
        std::sync::Arc::new(default_windows::dialog::fulfill) as std::sync::Arc<dyn FilePicker>
    );

    let runtime = Runtime::new()?;
    run(
        runtime,
        vec![(shell, WindowConfig::new("UI Gallery"))],
        Some(fonts),
        file_dialog,
        Some(waker),
        NoScene,
    )
}
