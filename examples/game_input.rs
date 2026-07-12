//! Raw input & game loop: what a game reads *instead of* widgets. Two modes,
//! picked from the sidebar:
//!
//! * **Camera + keys** — a stand-in 3D camera beside a live key-stream log.
//!   Click the view to **lock the pointer** (`tick` requests it through
//!   [`UpdateCx::set_pointer_lock`]): the cursor hides and motion arrives as
//!   [`Input::raw_motion`] — unaccelerated device deltas, the convention for
//!   camera control, integrated into a yaw/pitch readout. **Escape** releases
//!   the lock, **F** toggles fullscreen — both off the raw, focus-independent
//!   key stream. **Hold T and tap N** to sweep the view 45° — a [`key`]-chord
//!   whose "modifier" is an ordinary key (the same machinery as Ctrl+S). The
//!   keys panel logs every press/release/repeat; modifiers are ordinary keys,
//!   so they appear as their own lines (`down ControlLeft`).
//! * **Snake** — a self-contained game drawn into a [`Canvas`]: fixed-cadence
//!   motion off `Input::dt` and steering off the raw key stream, both in
//!   `Widget::tick`. A timed redraw paces it (idle on game-over). Arrow keys
//!   steer; Space restarts.
//!
//! Run with: `cargo run --bin game_input`
//!
//! [`Input::raw_motion`]: default_2d::Input::raw_motion

use std::{cell::RefCell, rc::Rc, time::Duration};

use anyhow::Result;
use default_2d::{
    Input, KeyCode, KeyEvent, Layout, Phase, Shell, WindowConfig, key,
    layout::{panel, row, split},
    reactive::{
        AnyView, Background, Canvas, LayoutView, PreferredSized, UpdateCx, Widget, background,
        boxed, canvas, clickable, column, embed, label, layout_view, padding, panels, sized,
        virtual_table,
    },
};
use default_components::{Theme, button};
use default_draw::{Color, Rect, Vec2};
#[cfg(unix)]
use default_wayland_gpu::{NoScene, Runtime, run};
#[cfg(windows)]
use default_windows_gpu::{NoScene, Runtime, run};

// ── Colors ── (ink/muted now come from the theme; the rest are demo-specific)
const HINT: Color = Color::rgb(0.6, 0.7, 0.9);
const MARKER: Color = Color::rgb(0.95, 0.75, 0.25);
const SIDEBAR_BG: Color = Color::rgb(0.12, 0.13, 0.16);
const KEYS_BG: Color = Color::rgb(0.07, 0.08, 0.10);
const LOCKED_BG: Color = Color::rgb(0.08, 0.12, 0.09);
const UNLOCKED_BG: Color = Color::rgb(0.10, 0.11, 0.14);

/// Degrees of rotation per raw device count — the app-side sensitivity raw
/// motion is meant to be scaled by.
const SENSITIVITY: f32 = 0.15;
/// A generous cap on retained key-log lines — bounds memory without limiting
/// what is *shown* (the virtual list scrolls through all of them).
const LOG_CAP: usize = 10_000;
/// Fixed height of one key-log row — the virtual list places rows on this grid.
const LOG_ROW_H: f32 = 20.0;

// ── Snake game ──
const GRID: i32 = 17;
const STEP: f32 = 0.12;
const MARGIN: f32 = 16.0;

const SNAKE_BG: Color = Color::rgb(0.05, 0.06, 0.08);
const BOARD: Color = Color::rgb(0.10, 0.12, 0.16);
const HEAD: Color = Color::rgb(0.55, 0.95, 0.45);
const BODY: Color = Color::rgb(0.30, 0.75, 0.35);
const FOOD: Color = Color::rgb(0.95, 0.55, 0.25);

struct Snake {
    body: Vec<(i32, i32)>,
    dir: (i32, i32),
    next_dir: (i32, i32),
    food: (i32, i32),
    score: u32,
    timer: f32,
    game_over: bool,
    rng: u32,
}

impl Snake {
    fn new() -> Self {
        let mut snake = Self {
            body: Vec::new(),
            dir: (1, 0),
            next_dir: (1, 0),
            food: (0, 0),
            score: 0,
            timer: 0.0,
            game_over: false,
            rng: 0x9E37_79B9,
        };
        snake.reset();
        snake
    }

    fn reset(&mut self) {
        let center = GRID / 2;
        self.body = vec![(center, center), (center - 1, center), (center - 2, center)];
        self.dir = (1, 0);
        self.next_dir = (1, 0);
        self.score = 0;
        self.timer = 0.0;
        self.game_over = false;
        self.spawn_food();
    }

    fn next_rand(&mut self) -> u32 {
        self.rng = self.rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.rng
    }

    fn spawn_food(&mut self) {
        if self.body.len() as i32 >= GRID * GRID {
            self.game_over = true;
            return;
        }
        loop {
            let cell = (
                (self.next_rand() % GRID as u32) as i32,
                (self.next_rand() % GRID as u32) as i32,
            );
            if !self.body.contains(&cell) {
                self.food = cell;
                return;
            }
        }
    }

    fn turn(&mut self, dir: (i32, i32)) {
        if !self.game_over && dir != (-self.dir.0, -self.dir.1) {
            self.next_dir = dir;
        }
    }

    fn step(&mut self) {
        self.dir = self.next_dir;
        let head = (self.body[0].0 + self.dir.0, self.body[0].1 + self.dir.1);
        if head.0 < 0 || head.1 < 0 || head.0 >= GRID || head.1 >= GRID {
            self.game_over = true;
            return;
        }
        let growing = head == self.food;
        let obstacles = if growing {
            &self.body[..]
        } else {
            &self.body[..self.body.len() - 1]
        };
        if obstacles.contains(&head) {
            self.game_over = true;
            return;
        }
        self.body.insert(0, head);
        if growing {
            self.score += 1;
            self.spawn_food();
        } else {
            self.body.pop();
        }
    }
}

impl Widget for Snake {
    type View = PreferredSized<Background<Canvas>>;

    fn view(&self) -> Self::View {
        let theme = Theme::default();
        let body = self.body.clone();
        let food = self.food;
        let score = self.score;
        let game_over = self.game_over;
        sized(
            Vec2::new(440.0, 480.0),
            background(
                SNAKE_BG,
                canvas(move |list, area, font| {
                    let cell =
                        ((area.size.x.min(area.size.y) - 2.0 * MARGIN) / GRID as f32).max(1.0);
                    let board = cell * GRID as f32;
                    let origin_x = area.x + (area.size.x - board) * 0.5;
                    let origin_y = area.y + (area.size.y - board) * 0.5;
                    let cell_rect = |(cx, cy): (i32, i32)| {
                        Rect::new(
                            origin_x + cx as f32 * cell,
                            origin_y + cy as f32 * cell,
                            cell - 1.0,
                            cell - 1.0,
                        )
                    };

                    list.quad(Rect::new(origin_x, origin_y, board, board), BOARD);
                    list.quad(cell_rect(food), FOOD);
                    for (index, &cell) in body.iter().enumerate() {
                        list.quad(cell_rect(cell), if index == 0 { HEAD } else { BODY });
                    }

                    let asc = font.ascent();
                    let line = font.line_height() + 4.0;
                    font.draw_text(
                        list,
                        &format!("Score: {score}"),
                        area.x + 12.0,
                        area.y + 12.0 + asc,
                        theme.ink,
                    );
                    let hint = if game_over {
                        "Game over — Space to restart"
                    } else {
                        "Arrow keys to steer"
                    };
                    font.draw_text(list, hint, area.x + 12.0, area.y + 12.0 + line + asc, HINT);
                }),
            ),
        )
    }

    fn tick(&mut self, input: &Input, cx: &mut UpdateCx) {
        let keys = &input.keys;
        if keys.just_pressed(KeyCode::ArrowUp) {
            self.turn((0, -1));
        }
        if keys.just_pressed(KeyCode::ArrowDown) {
            self.turn((0, 1));
        }
        if keys.just_pressed(KeyCode::ArrowLeft) {
            self.turn((-1, 0));
        }
        if keys.just_pressed(KeyCode::ArrowRight) {
            self.turn((1, 0));
        }
        if self.game_over
            && (keys.just_pressed(KeyCode::Space) || keys.just_pressed(KeyCode::Enter))
        {
            self.reset();
        }

        if !self.game_over {
            self.timer += input.dt;
            while self.timer >= STEP {
                self.timer -= STEP;
                self.step();
            }
        }

        if !self.game_over {
            let remaining = (STEP - self.timer).max(0.0);
            cx.request_redraw_after(Duration::from_secs_f32(remaining));
        }
    }
}

// ── Modes ──
#[derive(Clone, Copy, PartialEq)]
enum InputTab {
    Raw,
    Snake,
}

/// The demo state: the camera mode (raw-motion-driven) plus its key log, and the
/// Snake game. The log is shared (`Rc<RefCell>`) so the per-row view closure can
/// read it without cloning the whole vec each frame — only the visible rows.
struct InputDemo {
    tab: InputTab,
    locked: bool,
    fullscreen: bool,
    yaw: f32,
    pitch: f32,
    lines: Rc<RefCell<Vec<String>>>,
    /// The pointer-lock / fullscreen state the host has been told — so `tick`
    /// requests a change only on the edge, not every frame.
    lock_synced: bool,
    fullscreen_synced: bool,
    snake: Snake,
    debug: default_examples::ExampleDebug,
}

impl Widget for InputDemo {
    type View = LayoutView<InputDemo>;

    fn view(&self) -> Self::View {
        let theme = Theme::default();
        let tab = self.tab;

        let sidebar = background(
            SIDEBAR_BG,
            padding(
                12.0,
                column((
                    label("INPUT MODES", theme.muted),
                    button(theme, "1. Camera + keys", |d: &mut InputDemo| {
                        d.tab = InputTab::Raw
                    }),
                    button(theme, "2. Snake game", |d: &mut InputDemo| {
                        d.tab = InputTab::Snake;
                        // Release any active pointer lock when leaving the camera.
                        d.locked = false;
                    }),
                )),
            ),
        );

        let main: Box<dyn AnyView<InputDemo>> = match tab {
            InputTab::Raw => {
                let (locked, yaw, pitch) = (self.locked, self.yaw, self.pitch);
                // The camera panel: a click-to-lock region over the marker canvas
                // (a press sets `locked`, which `tick` syncs to the host).
                let view = clickable(
                    |d: &mut InputDemo| d.locked = true,
                    background(
                        if locked { LOCKED_BG } else { UNLOCKED_BG },
                        canvas(move |list, area, font| {
                            let asc = font.ascent();
                            let line = font.line_height() + 4.0;
                            let hint = if locked {
                                "locked — move the mouse; Escape releases"
                            } else {
                                "click to lock the pointer; F toggles fullscreen"
                            };
                            font.draw_text(list, hint, area.x + 12.0, area.y + 12.0 + asc, HINT);
                            font.draw_text(
                                list,
                                &format!("yaw {yaw:7.2}   pitch {pitch:6.2}"),
                                area.x + 12.0,
                                area.y + 12.0 + line + asc,
                                theme.ink,
                            );
                            // The marker: yaw sweeps it horizontally, pitch vertically.
                            let size = 16.0;
                            let x = area.x + (yaw / 360.0) * (area.size.x - size);
                            let y = area.y + ((pitch + 89.0) / 178.0) * (area.size.y - size);
                            list.quad(Rect::new(x, y, size, size), MARKER);
                        }),
                    ),
                );

                // The key log: a virtual list tailing the newest line (chat
                // style); only the on-screen rows are built. `Rc::clone` hands
                // the shared log to the per-row closure.
                let log = Rc::clone(&self.lines);
                let count = log.borrow().len();
                let keys = background(
                    KEYS_BG,
                    padding(
                        12.0,
                        virtual_table(count, LOG_ROW_H, move |i| {
                            boxed(label(log.borrow()[i].clone(), theme.ink))
                        })
                        .follow_bottom(),
                    ),
                );

                boxed(layout_view(
                    raw_layout,
                    panels().panel("view", view).panel("keys", keys),
                ))
            }
            InputTab::Snake => boxed(background(
                SNAKE_BG,
                padding(12.0, embed(|d: &mut InputDemo| &mut d.snake, &self.snake)),
            )),
        };

        layout_view(
            outer_layout,
            panels().panel("sidebar", sidebar).panel("main", main),
        )
    }

    fn tick(&mut self, input: &Input, cx: &mut UpdateCx) {
        for command in self.debug.update(cx) {
            match command {
                default_debug::DebugCommand::ClickTab(index) => {
                    let prev = self.tab;
                    match index {
                        1 => self.tab = InputTab::Raw,
                        2 => self.tab = InputTab::Snake,
                        _ => {}
                    }
                    if self.tab != prev {
                        cx.request_redraw();
                    }
                }
                default_debug::DebugCommand::Reset => {
                    self.tab = InputTab::Raw;
                    self.locked = false;
                    self.fullscreen = false;
                    self.yaw = 180.0;
                    self.pitch = 0.0;
                    self.lines.borrow_mut().clear();
                    self.snake = Snake::new();
                    cx.request_redraw();
                }
                _ => {}
            }
        }
        match self.tab {
            InputTab::Raw => self.tick_camera(input),
            InputTab::Snake => self.snake.tick(input, cx),
        }

        // Request the host changes only on the edge — and crucially, leaving the
        // camera mode (which set `locked = false`) releases the lock here.
        if self.locked != self.lock_synced {
            cx.set_pointer_lock(self.locked);
            self.lock_synced = self.locked;
        }
        if self.fullscreen != self.fullscreen_synced {
            cx.set_fullscreen(self.fullscreen);
            self.fullscreen_synced = self.fullscreen;
        }
    }
}

impl InputDemo {
    /// The raw-input camera per-frame logic — keys are focus-independent.
    fn tick_camera(&mut self, input: &Input) {
        let keys = &input.keys;

        if self.locked && keys.just_pressed(KeyCode::Escape) {
            self.locked = false;
        }
        if keys.just_pressed(KeyCode::F) {
            self.fullscreen = !self.fullscreen;
        }
        // A combination whose "modifier" is an ordinary key: hold T, tap N to
        // sweep the view 45°. The same machinery as Ctrl+S, with T for Ctrl.
        if keys.chord(key(KeyCode::N).tap().holding(KeyCode::T)) {
            self.yaw = (self.yaw + 45.0).rem_euclid(360.0);
        }

        // Log the raw stream — modifiers appear as their own keys now.
        {
            let mut log = self.lines.borrow_mut();
            for event in keys.events() {
                log.push(describe(event));
            }
            if log.len() > LOG_CAP {
                let excess = log.len() - LOG_CAP;
                log.drain(0..excess);
            }
        }

        // Integrate the unaccelerated deltas with app-side sensitivity.
        let motion = input.raw_motion;
        if motion.x != 0.0 || motion.y != 0.0 {
            self.yaw = (self.yaw + motion.x * SENSITIVITY).rem_euclid(360.0);
            self.pitch = (self.pitch - motion.y * SENSITIVITY).clamp(-89.0, 89.0);
        }
    }
}

/// The outer layout: a mode sidebar beside the active mode's content.
fn outer_layout() -> Result<Layout> {
    Layout::builder()
        .tree(row([
            panel("sidebar").fixed_width(200.0),
            split(),
            panel("main"),
        ]))
        .build()
}

/// The camera view beside the key log, with a draggable boundary.
fn raw_layout() -> Result<Layout> {
    Layout::builder()
        .tree(row([
            panel("view").size(480.0, 420.0),
            split(),
            panel("keys").fixed_width(280.0),
        ]))
        .build()
}

/// Formats a key event: its edge and physical code. Modifiers are ordinary keys
/// now, so they log as their own lines (`down ControlLeft`).
fn describe(event: &KeyEvent) -> String {
    let edge = match event.phase {
        Phase::Down => "down  ",
        Phase::Up => "up    ",
        Phase::Repeat => "repeat",
    };
    format!("{edge} {:?}", event.code)
}

fn main() -> Result<()> {
    default_examples::init_tracing();

    let waker = default_2d::Waker::new();
    let shell = Shell::reactive(InputDemo {
        tab: InputTab::Raw,
        locked: false,
        fullscreen: false,
        yaw: 180.0,
        pitch: 0.0,
        lines: Rc::new(RefCell::new(Vec::new())),
        lock_synced: false,
        fullscreen_synced: false,
        snake: Snake::new(),
        debug: default_examples::ExampleDebug::new(waker.clone()),
    });

    let runtime = Runtime::new()?;
    run(
        runtime,
        vec![(shell, WindowConfig::new("Raw input & game loop"))],
        None,
        None,
        Some(waker),
        NoScene,
    )
}
