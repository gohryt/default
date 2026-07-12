//! The **7GUIs** benchmark — the seven canonical tasks (Counter, Temperature,
//! Flight Booker, Timer, CRUD, Circle Drawer, Cells) in one tabbed app, so this
//! framework can be compared head-to-head with iced / slint / egui / … which all
//! ship the same suite.
//!
//! Dog-foods the `default-components` widgets — `list_box` (the task sidebar *and*
//! CRUD's record list), `progress` (Timer), `select` (Flight), `slider`
//! (Timer/Circle resize) — and the `row` core primitive throughout. Per the
//! project rule, no widget is hand-rolled here. Circle Drawer draws real circles
//! via `DrawList::circle`/`circle_outline` (tessellated fans/rings).
//!
//! Run with: `cargo run --bin seven_guis`

use std::rc::Rc;

use anyhow::Result;
use default_2d::{
    Input, Layout, Shell, WindowConfig, layout,
    reactive::{
        AnyView, LayoutView, PreferredSized, Spacer, UpdateCx, Widget, background, boxed, canvas,
        canvas_press, column, label, layout_view, padding, panels, row, sized, spacer,
        virtual_table,
    },
};
use default_components::{
    Theme, button,
    date::{Date, date_picker},
    list_box, progress, select, slider, text_input,
};
use default_draw::{Color, Rect, Vec2};
#[cfg(unix)]
use default_wayland_gpu::{NoScene, Runtime, run};
#[cfg(windows)]
use default_windows_gpu::{NoScene, Runtime, run};

// Canvas-specific colours (the Circle Drawer board) — not general design tokens.
const CANVAS_BG: Color = Color::rgb(0.08, 0.09, 0.12);
const SHAPE: Color = Color::rgb(0.40, 0.52, 0.72);

const CELL_COLS: usize = 26; // A..Z
const CELL_ROWS: usize = 100; // 0..99
const CELL_H: f32 = 22.0; // uniform row height
const CELL_W: f32 = 54.0; // uniform cell width (scrolls horizontally)
const ROW_HEADER_W: f32 = 40.0; // the row-number gutter
const FORMULA_H: f32 = 64.0; // the formula bar (cell name + field) + spacing below
const GRID_LINE: Color = Color::rgb(0.22, 0.23, 0.27);
const CELL_HILITE: Color = Color::rgba(0.40, 0.52, 0.72, 0.35); // selected cell

#[derive(Clone, Copy, PartialEq)]
enum Tab {
    Counter,
    Temperature,
    Flight,
    Timer,
    Crud,
    Circles,
    Cells,
}

/// The tab order + sidebar labels.
const TABS: [(Tab, &str); 7] = [
    (Tab::Counter, "1 · Counter"),
    (Tab::Temperature, "2 · Temperature"),
    (Tab::Flight, "3 · Flight Booker"),
    (Tab::Timer, "4 · Timer"),
    (Tab::Crud, "5 · CRUD"),
    (Tab::Circles, "6 · Circle Drawer"),
    (Tab::Cells, "7 · Cells"),
];

#[derive(Clone, Copy)]
struct Circle {
    /// Centre, relative to the canvas origin (robust to the panel moving).
    pos: Vec2,
    radius: f32,
}

struct App {
    tab: Tab,
    theme: Theme,

    // 1 · Counter
    count: i32,

    // 2 · Temperature (kept as field text; each edit recomputes the other)
    celsius: String,
    fahrenheit: String,

    // 3 · Flight Booker (0 = one-way, 1 = return; dates as plain day numbers)
    flight_kind: usize,
    depart: Date,
    arrive: Date,
    flight_msg: String,

    // 4 · Timer
    duration: f32,
    elapsed: f32,

    // 5 · CRUD
    people: Vec<(String, String)>, // (surname, name)
    crud_selected: Option<usize>,
    crud_name: String,
    crud_surname: String,
    crud_filter: String,

    // 6 · Circle Drawer — plain state; the canvas reports presses via `canvas_press`
    circles: Vec<Circle>,
    circle_selected: Option<usize>,
    undo: Vec<Vec<Circle>>,
    redo: Vec<Vec<Circle>>,

    // 7 · Cells
    cells: Vec<String>,
    cell_selected: Option<usize>,
    debug: default_examples::ExampleDebug,
}

impl App {
    fn new(waker: default_2d::Waker) -> Self {
        Self {
            tab: Tab::Counter,
            theme: Theme::default(),
            count: 0,
            celsius: "20".into(),
            fahrenheit: "68".into(),
            flight_kind: 0,
            depart: Date::now(),
            arrive: Date::now(),
            flight_msg: String::new(),
            duration: 15.0,
            elapsed: 0.0,
            people: vec![
                ("Doe".into(), "Jane".into()),
                ("Doe".into(), "John".into()),
                ("Roe".into(), "Richard".into()),
                ("Davis".into(), "Daniel".into()),
                ("Davis".into(), "Diana".into()),
                ("Smith".into(), "Sam".into()),
                ("Jones".into(), "Julia".into()),
                ("Brown".into(), "Bob".into()),
            ],
            crud_selected: None,
            crud_name: String::new(),
            crud_surname: String::new(),
            crud_filter: String::new(),
            circles: Vec::new(),
            circle_selected: None,
            undo: Vec::new(),
            redo: Vec::new(),
            cells: vec![String::new(); CELL_COLS * CELL_ROWS],
            cell_selected: None,
            debug: default_examples::ExampleDebug::new(waker),
        }
    }

    /// Indices into `people` matching the filter as a prefix of *either* the surname
    /// or the name (case-insensitive).
    fn crud_matches(&self) -> Vec<usize> {
        let needle = self.crud_filter.to_lowercase();
        self.people
            .iter()
            .enumerate()
            .filter(|(_, (surname, name))| {
                surname.to_lowercase().starts_with(&needle)
                    || name.to_lowercase().starts_with(&needle)
            })
            .map(|(i, _)| i)
            .collect()
    }

    /// Snapshot the circles before a mutation, so it can be undone.
    fn circle_checkpoint(&mut self) {
        self.undo.push(self.circles.clone());
        self.redo.clear();
    }
}

// ── Cells: a tiny formula evaluator ──

/// A column letter + row digit (e.g. `B2`) → flat cell index.
fn parse_ref(token: &str) -> Option<usize> {
    let mut chars = token.chars();
    let col = (chars.next()?.to_ascii_uppercase() as u8).checked_sub(b'A')? as usize;
    let row: usize = chars.as_str().parse().ok()?;
    (col < CELL_COLS && row < CELL_ROWS).then_some(row * CELL_COLS + col)
}

/// A single term: a literal number or a cell reference.
fn term_value(cells: &[String], token: &str, depth: u8) -> f64 {
    let token = token.trim();
    if token.is_empty() {
        return 0.0;
    }
    if let Ok(n) = token.parse::<f64>() {
        return n;
    }
    parse_ref(token).map_or(0.0, |idx| eval_cell(cells, idx, depth + 1))
}

/// `=A0 + B1 - 3` style: terms joined left-to-right by `+`/`-` (no precedence).
fn eval_cell(cells: &[String], idx: usize, depth: u8) -> f64 {
    if depth > 16 {
        return 0.0; // cycle / runaway guard
    }
    let src = cells.get(idx).map_or("", |s| s.trim());
    let Some(expr) = src.strip_prefix('=') else {
        return src.parse().unwrap_or(0.0);
    };
    let mut total = 0.0;
    let mut sign = 1.0;
    let mut token = String::new();
    for ch in expr.chars().chain(['+']) {
        if ch == '+' || ch == '-' {
            total += sign * term_value(cells, &token, depth);
            sign = if ch == '-' { -1.0 } else { 1.0 };
            token.clear();
        } else {
            token.push(ch);
        }
    }
    total
}

/// A cell's displayed text: its computed value (blank cells stay blank).
fn cell_display(cells: &[String], idx: usize) -> String {
    if cells[idx].trim().is_empty() {
        return String::new();
    }
    let v = eval_cell(cells, idx, 0);
    if v.fract() == 0.0 {
        format!("{v:.0}")
    } else {
        format!("{v:.2}")
    }
}

/// A flat cell index as its spreadsheet name, e.g. `B12`.
fn cell_name(idx: usize) -> String {
    format!(
        "{}{}",
        (b'A' + (idx % CELL_COLS) as u8) as char,
        idx / CELL_COLS
    )
}

/// A fixed vertical gap separating one logical group of widgets from the next.
fn gap() -> PreferredSized<Spacer> {
    sized(Vec2::new(0.0, 14.0), spacer())
}

/// The formula bar on top, then the scrolling grid (header is the grid's first row).
fn cells_layout() -> Result<Layout> {
    Layout::builder()
        .tree(layout::col([
            layout::panel("formula").fixed_height(FORMULA_H),
            layout::panel("grid"),
        ]))
        .build()
}

impl App {
    // ── per-tab content ──

    fn counter_view(&self) -> Box<dyn AnyView<App>> {
        let theme = self.theme;
        boxed(column((
            label(format!("count: {}", self.count), theme.ink),
            button(theme, "increment", |app: &mut App| app.count += 1),
        )))
    }

    fn temperature_view(&self) -> Box<dyn AnyView<App>> {
        let theme = self.theme;
        // Label above each field — a field fills its column's width, so a label
        // beside it in a row would push it off the panel.
        // One logical block — the two fields are a single bidirectional converter.
        boxed(column((
            label("Celsius (°C)", theme.muted),
            text_input(theme, self.celsius.clone(), |app: &mut App, v| {
                if let Ok(c) = v.parse::<f64>() {
                    app.fahrenheit = format!("{:.1}", c * 9.0 / 5.0 + 32.0);
                }
                app.celsius = v;
            }),
            label("Fahrenheit (°F)", theme.muted),
            text_input(theme, self.fahrenheit.clone(), |app: &mut App, v| {
                if let Ok(f) = v.parse::<f64>() {
                    app.celsius = format!("{:.1}", (f - 32.0) * 5.0 / 9.0);
                }
                app.fahrenheit = v;
            }),
        )))
    }

    fn flight_view(&self) -> Box<dyn AnyView<App>> {
        let theme = self.theme;
        let one_way = self.flight_kind == 0;
        boxed(column((
            // the form — trip details + the Book action
            column((
                select(
                    theme,
                    ["one-way flight", "return flight"],
                    self.flight_kind,
                    |app: &mut App, i| {
                        app.flight_kind = i;
                        app.flight_msg.clear();
                    },
                ),
                label("depart", theme.muted),
                date_picker(theme, self.depart, |app: &mut App, d| {
                    app.depart = d;
                    app.flight_msg.clear();
                }),
                label(if one_way { "return (n/a)" } else { "return" }, theme.muted),
                // The return can't be before departure — disable earlier days.
                date_picker(theme, self.arrive, |app: &mut App, d| {
                    app.arrive = d;
                    app.flight_msg.clear();
                })
                .allowed([(self.depart, Date::new(9999, 12, 31, 23, 59, 59))]),
                button(theme, "Book", |app: &mut App| app.book_flight()),
            )),
            gap(),
            // the result
            label(self.flight_msg.clone(), theme.ink),
        )))
    }

    fn book_flight(&mut self) {
        self.flight_msg = match self.flight_kind {
            0 => format!("booked one-way: {}", self.depart),
            _ if self.arrive >= self.depart => {
                format!("booked return: {} → {}", self.depart, self.arrive)
            }
            _ => "return is before departure".into(),
        };
    }

    fn timer_view(&self) -> Box<dyn AnyView<App>> {
        let theme = self.theme;
        let fraction = if self.duration > 0.0 {
            self.elapsed / self.duration
        } else {
            1.0
        };
        boxed(column((
            // the duration control
            column((
                label("duration", theme.muted),
                slider(theme, self.duration, 1.0, 30.0, |app: &mut App, v| {
                    app.duration = v
                }),
            )),
            gap(),
            // the timer itself — progress, elapsed, and its reset
            column((
                progress(theme, fraction),
                label(
                    format!("{:.1}s / {:.1}s", self.elapsed, self.duration),
                    theme.ink,
                ),
                button(theme, "reset", |app: &mut App| app.elapsed = 0.0),
            )),
        )))
    }

    fn crud_view(&self) -> Box<dyn AnyView<App>> {
        let theme = self.theme;
        let matches = self.crud_matches();
        // Map the list-box (filtered) index back to a `people` index.
        let by_row = matches.clone();
        let names: Vec<String> = matches
            .iter()
            .map(|&i| format!("{}, {}", self.people[i].0, self.people[i].1))
            .collect();
        let selected_row = self
            .crud_selected
            .and_then(|sel| matches.iter().position(|&i| i == sel));

        boxed(column((
            // edit block — name/surname + create/update/delete
            column((
                label("name", theme.muted),
                text_input(theme, self.crud_name.clone(), |app: &mut App, v| {
                    app.crud_name = v
                }),
                label("surname", theme.muted),
                text_input(theme, self.crud_surname.clone(), |app: &mut App, v| {
                    app.crud_surname = v
                }),
                row((
                    button(theme, "create", |app: &mut App| app.crud_create()),
                    button(theme, "update", |app: &mut App| app.crud_update()),
                    button(theme, "delete", |app: &mut App| app.crud_delete()),
                )),
            )),
            gap(),
            // data block — filter + the scoped list
            column((
                label("filter (name or surname)", theme.muted),
                text_input(theme, self.crud_filter.clone(), |app: &mut App, v| {
                    app.crud_filter = v
                }),
                list_box(theme, names, selected_row, move |app: &mut App, row| {
                    app.select_person(by_row.get(row).copied());
                }),
            )),
        )))
    }

    fn select_person(&mut self, idx: Option<usize>) {
        self.crud_selected = idx;
        if let Some(i) = idx {
            self.crud_surname = self.people[i].0.clone();
            self.crud_name = self.people[i].1.clone();
        }
    }

    fn crud_create(&mut self) {
        if !self.crud_name.is_empty() || !self.crud_surname.is_empty() {
            self.people
                .push((self.crud_surname.clone(), self.crud_name.clone()));
        }
    }

    fn crud_update(&mut self) {
        if let Some(i) = self.crud_selected {
            self.people[i] = (self.crud_surname.clone(), self.crud_name.clone());
        }
    }

    fn crud_delete(&mut self) {
        if let Some(i) = self.crud_selected {
            self.people.remove(i);
            self.crud_selected = None;
        }
    }

    fn circles_view(&self) -> Box<dyn AnyView<App>> {
        let theme = self.theme;
        // A snapshot of the circles for the paint closure (state-free); presses are
        // routed to `circle_press` with the canvas-local position — no shared state.
        let circles = self.circles.clone();
        let selected = self.circle_selected;
        let board = canvas_press(
            move |list, area, _font| {
                list.quad(area, CANVAS_BG);
                for (i, c) in circles.iter().enumerate() {
                    let center = Vec2::new(area.x + c.pos.x, area.y + c.pos.y);
                    let is_selected = Some(i) == selected;
                    // The original outlines circles and fills the selected one.
                    if is_selected {
                        list.circle(center, c.radius, Color::rgba(0.40, 0.52, 0.72, 0.35));
                    }
                    list.circle_outline(
                        center,
                        c.radius,
                        2.0,
                        if is_selected { theme.accent } else { SHAPE },
                    );
                }
            },
            |app: &mut App, local, _size| app.circle_press(local),
        );

        // The resize slider appears only while a circle is selected.
        let selected_radius = self
            .circle_selected
            .and_then(|i| self.circles.get(i).map(|c| c.radius));

        boxed(column((
            row((
                button(theme, "undo", |app: &mut App| app.circle_undo()),
                button(theme, "redo", |app: &mut App| app.circle_redo()),
                label(
                    selected_radius.map_or_else(
                        || "click empty space to add · a shape to select".to_string(),
                        |r| format!("selected · diameter {:.0}", r * 2.0),
                    ),
                    theme.muted,
                ),
            )),
            gap(),
            sized(Vec2::new(520.0, 320.0), background(CANVAS_BG, board)),
            gap(),
            slider(
                theme,
                selected_radius.unwrap_or(28.0),
                8.0,
                90.0,
                |app: &mut App, v| {
                    app.resize_selected(v);
                },
            ),
        )))
    }

    /// A press in canvas-local coordinates: select the topmost shape under it, or
    /// add a new one (undoable).
    fn circle_press(&mut self, local: Vec2) {
        let hit = self
            .circles
            .iter()
            .enumerate()
            .rev()
            .find(|(_, c)| (c.pos.x - local.x).hypot(c.pos.y - local.y) <= c.radius)
            .map(|(i, _)| i);
        match hit {
            Some(i) => self.circle_selected = Some(i),
            None => {
                self.circle_checkpoint();
                self.circles.push(Circle {
                    pos: local,
                    radius: 28.0,
                });
                self.circle_selected = Some(self.circles.len() - 1);
            }
        }
    }

    // Live resize (not on the undo stack — a slider drag would flood it).
    fn resize_selected(&mut self, radius: f32) {
        if let Some(i) = self.circle_selected
            && let Some(c) = self.circles.get_mut(i)
        {
            c.radius = radius;
        }
    }

    fn circle_undo(&mut self) {
        if let Some(prev) = self.undo.pop() {
            self.redo.push(std::mem::replace(&mut self.circles, prev));
            self.circle_selected = None;
        }
    }

    fn circle_redo(&mut self) {
        if let Some(next) = self.redo.pop() {
            self.undo.push(std::mem::replace(&mut self.circles, next));
            self.circle_selected = None;
        }
    }

    fn cells_view(&self) -> Box<dyn AnyView<App>> {
        let theme = self.theme;
        let sel = self.cell_selected;

        // Formula bar (above, Excel-style): the selected cell's name + its source.
        let formula = sel.map(|i| self.cells[i].clone()).unwrap_or_default();
        let formula_bar = column((
            label(
                format!("cell {}", sel.map_or_else(|| "—".to_string(), cell_name)),
                theme.muted,
            ),
            text_input(theme, formula, |app: &mut App, v| {
                if let Some(i) = app.cell_selected {
                    app.cells[i] = v;
                }
            }),
        ));

        // The grid: a virtual list whose row 0 is the A..Z column header and rows
        // 1.. are data; each row is one fixed-width canvas, `content_width` wider
        // than the viewport so it scrolls horizontally (header scrolls with it).
        // Only visible rows are built; sources are shared (Rc) into the closures.
        let cells = Rc::new(self.cells.clone());
        let content_w = ROW_HEADER_W + CELL_COLS as f32 * CELL_W;
        let body = virtual_table(CELL_ROWS + 1, CELL_H, move |i| {
            if i == 0 {
                // Column header A..Z.
                return boxed(canvas(move |list, area, font| {
                    list.quad(area, theme.surface);
                    let baseline =
                        area.y + (area.size.y - font.line_height()) / 2.0 + font.ascent();
                    for col in 0..CELL_COLS {
                        let x = area.x + ROW_HEADER_W + col as f32 * CELL_W;
                        // letters left-aligned, numbers right-aligned
                        let letter = ((b'A' + col as u8) as char).to_string();
                        font.draw_text(list, &letter, x + 4.0, baseline, theme.muted);
                    }
                }));
            }
            let r = i - 1;
            let cells = cells.clone();
            boxed(canvas_press(
                move |list, area, font| {
                    let baseline =
                        area.y + (area.size.y - font.line_height()) / 2.0 + font.ascent();
                    // row-number gutter (number right-aligned against the cells)
                    list.quad(
                        Rect::new(area.x, area.y, ROW_HEADER_W, area.size.y),
                        theme.surface,
                    );
                    let num = r.to_string();
                    font.draw_text(
                        list,
                        &num,
                        area.x + ROW_HEADER_W - font.measure(&num) - 6.0,
                        baseline,
                        theme.muted,
                    );
                    for col in 0..CELL_COLS {
                        let x = area.x + ROW_HEADER_W + col as f32 * CELL_W;
                        let idx = r * CELL_COLS + col;
                        if Some(idx) == sel {
                            list.quad(Rect::new(x, area.y, CELL_W, area.size.y), CELL_HILITE);
                        }
                        list.quad(
                            Rect::new(x + CELL_W - 1.0, area.y, 1.0, area.size.y),
                            GRID_LINE,
                        );
                        // value, trimmed to fit the cell so it never spills into the next
                        let mut text = cell_display(cells.as_slice(), idx);
                        while !text.is_empty() && font.measure(&text) > CELL_W - 6.0 {
                            text.pop();
                        }
                        if !text.is_empty() {
                            // values right-align in the cell (spreadsheet convention)
                            let tx = x + CELL_W - font.measure(&text) - 4.0;
                            font.draw_text(list, &text, tx, baseline, theme.ink);
                        }
                    }
                    list.quad(
                        Rect::new(area.x, area.y + area.size.y - 1.0, area.size.x, 1.0),
                        GRID_LINE,
                    );
                },
                move |app: &mut App, local, _size| {
                    if local.x >= ROW_HEADER_W {
                        let col = ((local.x - ROW_HEADER_W) / CELL_W) as usize;
                        if col < CELL_COLS {
                            app.cell_selected = Some(r * CELL_COLS + col);
                        }
                    }
                },
            ))
        })
        .content_width(content_w);

        boxed(layout_view(
            cells_layout,
            panels()
                // The formula bar sits at the top of its (taller) panel; the slack
                // below it is the gap to the grid — no side/top inset.
                .panel("formula", background(theme.background, formula_bar))
                .panel("grid", body),
        ))
    }
}

/// A fixed-width task sidebar beside the example content (the `list_box` fills the
/// sidebar panel rather than greedily eating the whole row).
fn app_layout() -> Result<Layout> {
    Layout::builder()
        .tree(layout::row([
            layout::panel("sidebar").fixed_width(200.0),
            layout::split(),
            layout::panel("content"),
        ]))
        .build()
}

impl Widget for App {
    type View = LayoutView<App>;

    fn view(&self) -> Self::View {
        let theme = self.theme;
        let tab_index = TABS.iter().position(|(t, _)| *t == self.tab).unwrap_or(0);
        let sidebar = list_box(
            theme,
            TABS.iter().map(|(_, name)| *name),
            Some(tab_index),
            |app: &mut App, i| app.tab = TABS[i].0,
        );

        let content = match self.tab {
            Tab::Counter => self.counter_view(),
            Tab::Temperature => self.temperature_view(),
            Tab::Flight => self.flight_view(),
            Tab::Timer => self.timer_view(),
            Tab::Crud => self.crud_view(),
            Tab::Circles => self.circles_view(),
            Tab::Cells => self.cells_view(),
        };

        layout_view(
            app_layout,
            panels()
                .panel("sidebar", background(theme.surface, padding(8.0, sidebar)))
                .panel(
                    "content",
                    background(theme.background, padding(16.0, content)),
                ),
        )
    }

    fn tick(&mut self, input: &Input, cx: &mut UpdateCx) {
        for command in self.debug.update(cx) {
            match command {
                default_debug::DebugCommand::ClickTab(index) => {
                    let prev = self.tab;
                    if let Some(entry) = TABS.get(index.saturating_sub(1)) {
                        self.tab = entry.0;
                    }
                    if self.tab != prev {
                        cx.request_redraw();
                    }
                }
                default_debug::DebugCommand::Reset => {
                    self.tab = Tab::Counter;
                    self.count = 0;
                    self.celsius = "20".into();
                    self.fahrenheit = "68".into();
                    self.flight_kind = 0;
                    self.depart = Date::now();
                    self.arrive = Date::now();
                    self.flight_msg = String::new();
                    self.duration = 15.0;
                    self.elapsed = 0.0;
                    self.people = vec![
                        ("Doe".into(), "Jane".into()),
                        ("Doe".into(), "John".into()),
                        ("Roe".into(), "Richard".into()),
                        ("Davis".into(), "Daniel".into()),
                        ("Davis".into(), "Diana".into()),
                        ("Smith".into(), "Sam".into()),
                        ("Jones".into(), "Julia".into()),
                        ("Brown".into(), "Bob".into()),
                    ];
                    self.crud_selected = None;
                    self.crud_name.clear();
                    self.crud_surname.clear();
                    self.crud_filter.clear();
                    self.circles.clear();
                    self.circle_selected = None;
                    self.undo.clear();
                    self.redo.clear();
                    self.cells = vec![String::new(); CELL_COLS * CELL_ROWS];
                    self.cell_selected = None;
                    cx.request_redraw();
                }
                _ => {}
            }
        }
        if self.tab == Tab::Timer && self.elapsed < self.duration {
            self.elapsed = (self.elapsed + input.dt).min(self.duration);
            cx.request_redraw();
        }
    }
}

fn main() -> Result<()> {
    default_examples::init_tracing();

    let waker = default_2d::Waker::new();
    let runtime = Runtime::new()?;
    run(
        runtime,
        vec![(
            Shell::reactive(App::new(waker.clone())),
            WindowConfig::new("7GUIs"),
        )],
        None,
        None,
        Some(waker),
        NoScene,
    )
}
