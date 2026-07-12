//! **Caller-controlled allocation**: the app injects its *own*
//! allocator into the framework and observes every allocation the renderer's
//! `DrawList` makes through it.
//!
//! Two different seams (do not mix them):
//! - **Draw list** — `default_draw::Alloc` is a PMR-style handle. `Shell::reactive_in`
//!   threads it to the retained `DrawList` (vertex/index buffers that survive
//!   frames). Here the app passes a counting [`Allocator`].
//! - **Frame scratch** — each window host owns a `FrameArena` (`default_memory::Arena`),
//!   resets it every frame, and exposes it via `UpdateCx::arena()` for temp work
//!   in `tick`. Never wrap that arena in `Alloc::Custom` for the draw list.
//!
//! Click **add row** to grow the painted UI and watch the vertex/index buffers
//! reallocate in doubling jumps — then settle, because `DrawList::clear` reuses
//! the buffers (steady state is allocation-free).
//!
//! Run with: `cargo run --bin custom_allocator`
#![feature(allocator_api)]

use std::{
    alloc::{AllocError, Allocator, Global, Layout as MemLayout},
    cell::Cell,
    ptr::NonNull,
    rc::Rc,
};

use anyhow::Result;
use default_2d::{
    Input, Layout, Shell, WindowConfig,
    layout::panel,
    reactive::{
        AnyView, LayoutView, UpdateCx, Widget, background, boxed, column, label, layout_view,
        padding, panels, scroll,
    },
};
use default_components::{Theme, button};
use default_draw::{Alloc, Color};
#[cfg(unix)]
use default_wayland_gpu::{NoScene, Runtime, run};
#[cfg(windows)]
use default_windows_gpu::{NoScene, Runtime, run};

const STAT: Color = Color::rgb(0.55, 0.85, 0.65); // allocation-count highlight

/// A tracking allocator: forwards every request to the system heap and records
/// how much was asked for. `allocate`/`deallocate` take `&self`, so the counters
/// are `Cell`s (the UI is single-threaded). The app keeps an `Rc<Tracking>` to
/// read the numbers; a clone of the same `Rc` lives inside the framework's `Alloc`.
#[derive(Default)]
struct Tracking {
    /// Bytes ever requested (cumulative).
    total: Cell<usize>,
    /// Number of `allocate` calls.
    count: Cell<usize>,
    /// Bytes currently live (allocated minus deallocated).
    live: Cell<usize>,
}

unsafe impl Allocator for Tracking {
    fn allocate(&self, layout: MemLayout) -> Result<NonNull<[u8]>, AllocError> {
        let ptr = Global.allocate(layout)?;
        self.total.set(self.total.get() + layout.size());
        self.count.set(self.count.get() + 1);
        self.live.set(self.live.get() + layout.size());
        Ok(ptr)
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: MemLayout) {
        unsafe { Global.deallocate(ptr, layout) };
        self.live.set(self.live.get().saturating_sub(layout.size()));
    }
}

struct App {
    tracker: Rc<Tracking>,
    /// Extra rows the button adds — each grows the painted UI, so the `DrawList`
    /// vertex/index buffers eventually outgrow their capacity and reallocate.
    rows: usize,
    debug: default_examples::ExampleDebug,
}

fn app_layout() -> Result<Layout> {
    Layout::builder()
        .tree(panel("main").size(560.0, 620.0))
        .build()
}

impl Widget for App {
    type View = LayoutView<App>;

    fn tick(&mut self, _input: &Input, cx: &mut UpdateCx) {
        for command in self.debug.update(cx) {
            if let default_debug::DebugCommand::Reset = command {
                self.rows = 0;
                cx.request_redraw();
            }
        }
    }

    fn view(&self) -> Self::View {
        let t = &self.tracker;
        let theme = Theme::default();

        // A dynamic-length column: the stats, a button, then `rows` extra labels.
        let mut items: Vec<Box<dyn AnyView<App>>> = vec![
            boxed(label(
                "DrawList buffers allocate through an injected Alloc:",
                theme.ink,
            )),
            boxed(label(
                format!("  {} bytes requested in total", t.total.get()),
                STAT,
            )),
            boxed(label(format!("  {} allocation calls", t.count.get()), STAT)),
            boxed(label(format!("  {} bytes live now", t.live.get()), STAT)),
            boxed(label(
                "Add rows to grow the UI — the buffers reallocate in doubling",
                theme.ink,
            )),
            boxed(label(
                "jumps (most clicks reuse, some bump the counts), then settle.",
                theme.ink,
            )),
            boxed(button(theme, "add row", |a: &mut App| a.rows += 1)),
        ];

        for i in 0..self.rows {
            items.push(boxed(label(format!("row {}", i + 1), STAT)));
        }

        layout_view(
            app_layout,
            panels().panel(
                "main",
                background(theme.background, padding(24.0, scroll(column(items)))),
            ),
        )
    }
}

fn main() -> Result<()> {
    default_examples::init_tracing();

    // The app owns the allocator; one `Rc` clone goes into the framework's `Alloc`,
    // the other stays here so the UI can read the live counts.
    let tracker = Rc::new(Tracking::default());
    let waker = default_2d::Waker::new();

    let shell = Shell::reactive_in(
        App {
            tracker: tracker.clone(),
            rows: 0,
            debug: default_examples::ExampleDebug::new(waker.clone()),
        },
        Alloc::Custom(tracker),
    );

    let runtime = Runtime::new()?;
    run(
        runtime,
        vec![(shell, WindowConfig::new("custom allocator"))],
        None,
        None,
        Some(waker),
        NoScene,
    )
}
