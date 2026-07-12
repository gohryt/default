//! Animated canvas — Conway's Game of Life on a tick-driven timer.
//!
//! The cellular grid evolves every [`STEP`] seconds while playing; `tick`
//! advances it and asks the host to wake again via
//! [`UpdateCx::request_redraw_after`] — the *power-saving* redraw path (the loop
//! sleeps between steps instead of rendering every frame, and idles entirely when
//! paused). The board is a paint-only [`canvas`] of axis-aligned cell quads;
//! controls are ordinary `default-components` buttons mutating the app directly.
//!
//! Run with: `cargo run --bin game_of_life`

use std::time::Duration;

use anyhow::Result;
use default_2d::{
    Input, Layout, Shell, WindowConfig,
    layout::{panel, row, split},
    reactive::{
        LayoutView, UpdateCx, Widget, background, canvas, column, label, layout_view, padding,
        panels,
    },
};
use default_components::{Theme, button};
use default_draw::{Color, Rect};
#[cfg(unix)]
use default_wayland_gpu::{NoScene, Runtime, run};
#[cfg(windows)]
use default_windows_gpu::{NoScene, Runtime, run};

const STEP: f32 = 0.10; // seconds between generations while playing
const COLS: usize = 64;
const ROWS: usize = 44;

// Board-specific colours (not general design tokens).
const BOARD_BG: Color = Color::rgb(0.08, 0.09, 0.12);
const CELL: Color = Color::rgb(0.42, 0.74, 0.52);

/// The cellular grid: a flat `cols × rows` bitmap, evolved by Conway's rules.
#[derive(Clone)]
struct Grid {
    cells: Vec<bool>,
}

impl Grid {
    fn empty() -> Self {
        Self {
            cells: vec![false; COLS * ROWS],
        }
    }

    fn get(&self, x: usize, y: usize) -> bool {
        self.cells[y * COLS + x]
    }

    fn set(&mut self, x: usize, y: usize, value: bool) {
        self.cells[y * COLS + x] = value;
    }

    fn alive(&self) -> usize {
        self.cells.iter().filter(|&&c| c).count()
    }

    /// One generation: a cell lives with 2–3 neighbours, a dead cell is born with
    /// exactly 3 (edges are dead, not wrapped).
    fn step(&mut self) {
        let mut next = vec![false; COLS * ROWS];
        for y in 0..ROWS {
            for x in 0..COLS {
                let mut n = 0;
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                        if (0..COLS as i32).contains(&nx)
                            && (0..ROWS as i32).contains(&ny)
                            && self.get(nx as usize, ny as usize)
                        {
                            n += 1;
                        }
                    }
                }
                next[y * COLS + x] = matches!((self.get(x, y), n), (true, 2 | 3) | (false, 3));
            }
        }
        self.cells = next;
    }

    /// Seeds ~1/8 of the cells from a cheap xorshift, so each run differs.
    fn randomize(&mut self, seed: u64) {
        let mut s = seed | 1;
        for c in &mut self.cells {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            *c = s & 7 == 0;
        }
    }
}

struct App {
    grid: Grid,
    playing: bool,
    /// Time accumulated toward the next generation while playing.
    accum: f32,
    generation: u64,
    debug: default_examples::ExampleDebug,
}

impl App {
    fn new(waker: default_2d::Waker) -> Self {
        let mut grid = Grid::empty();
        grid.randomize(time_seed());
        Self {
            grid,
            playing: true,
            accum: 0.0,
            generation: 0,
            debug: default_examples::ExampleDebug::new(waker),
        }
    }
}

/// A non-deterministic seed (sub-second nanos) so each launch starts differently —
/// no `rand` dependency for a demo.
fn time_seed() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(1, |d| d.subsec_nanos() as u64)
}

fn life_layout() -> Result<Layout> {
    Layout::builder()
        .tree(row([
            panel("sidebar").fixed_width(200.0),
            split(),
            panel("board"),
        ]))
        .build()
}

impl Widget for App {
    type View = LayoutView<App>;

    fn view(&self) -> Self::View {
        // A snapshot of the grid for the paint closure (called each frame); the
        // grid is small, so the per-frame clone is cheap.
        let grid = self.grid.clone();
        let theme = Theme::default();
        let sidebar = padding(
            16.0,
            column((
                label("GAME OF LIFE", theme.muted),
                button(
                    theme,
                    if self.playing { "pause" } else { "play" },
                    |app: &mut App| app.playing = !app.playing,
                ),
                button(theme, "step", |app: &mut App| {
                    app.grid.step();
                    app.generation += 1;
                }),
                button(theme, "randomize", |app: &mut App| {
                    app.grid.randomize(time_seed());
                    app.generation = 0;
                }),
                button(theme, "clear", |app: &mut App| {
                    app.grid = Grid::empty();
                    app.playing = false;
                    app.generation = 0;
                }),
                padding(
                    8.0,
                    label(format!("generation {}", self.generation), theme.ink),
                ),
                label(format!("{} alive", self.grid.alive()), theme.muted),
            )),
        );
        let board = canvas(move |list, area, _font| {
            list.quad(area, BOARD_BG);
            let cw = area.size.x / COLS as f32;
            let ch = area.size.y / ROWS as f32;
            for y in 0..ROWS {
                for x in 0..COLS {
                    if grid.get(x, y) {
                        list.quad(
                            Rect::new(
                                area.x + x as f32 * cw,
                                area.y + y as f32 * ch,
                                cw - 1.0,
                                ch - 1.0,
                            ),
                            CELL,
                        );
                    }
                }
            }
        });
        layout_view(
            life_layout,
            panels()
                .panel("sidebar", background(theme.surface, sidebar))
                .panel("board", background(BOARD_BG, board)),
        )
    }

    fn tick(&mut self, input: &Input, cx: &mut UpdateCx) {
        for command in self.debug.update(cx) {
            match command {
                default_debug::DebugCommand::Reset => {
                    self.grid.randomize(time_seed());
                    self.playing = true;
                    self.accum = 0.0;
                    self.generation = 0;
                }
                default_debug::DebugCommand::SetPlay(play) => {
                    self.playing = play;
                }
                default_debug::DebugCommand::Step => {
                    self.grid.step();
                    self.generation += 1;
                }
                default_debug::DebugCommand::ToggleCell { x, y } if x < COLS && y < ROWS => {
                    let val = self.grid.get(x, y);
                    self.grid.set(x, y, !val);
                }
                _ => {}
            }
        }
        if !self.playing {
            return; // idle: no frame requested until a control is pressed
        }
        self.accum += input.dt;
        if self.accum >= STEP {
            self.grid.step();
            self.generation += 1;
            self.accum = 0.0;
        }
        // Wake again for the next generation — paces the loop to STEP, not vsync.
        cx.request_redraw_after(Duration::from_secs_f32(STEP));
    }
}

fn main() -> Result<()> {
    default_examples::init_tracing();

    let runtime = Runtime::new()?;
    let waker = default_2d::Waker::new();
    run(
        runtime,
        vec![(
            Shell::reactive(App::new(waker.clone())),
            WindowConfig::new("Game of Life"),
        )],
        None,
        None,
        Some(waker),
        NoScene,
    )
}
