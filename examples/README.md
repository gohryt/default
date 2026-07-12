# Examples

Each example opens a real, GPU-rendered window (Vulkan via `default-vulkan`;
windowing selected per platform with `cfg` — `default-wayland` on Linux,
`default-windows` on Windows) and covers one layer of the framework. They are
built on the **reactive core** (`default_2d::reactive`): an app implements
`reactive::Widget` — `view(&self)` declares the UI from the current state, and
`Shell::reactive` drives that retained tree each frame.

They are binaries of the `default-examples` package, so run any of them with:

```sh
cargo run --bin <name>
```

Read them in order — each builds on the previous one:

| Example | Layer | Demonstrates |
|---|---|---|
| `ui_gallery` | **Start here** — declarative UI | The 2D UI layer in three sidebar modes. **Counter**: a reusable `Widget` composed with `embed`; its label declared *between* two increment buttons is always correct (draw-order staleness is unrepresentable). **Widgets**: `checkbox`, `slider` (pointer capture — the drag outlives the row), an inline `select` drop-down, `field` inputs with Tab/Shift+Tab focus cycling, a native file dialog, runtime font loading, and an animated value driving the on-demand redraw — against a custom-painted `canvas`. The app holds a `default_components::Theme` and passes `self.theme` to every component (the explicit, no-ambient model); a live "theme padding" slider rewrites it and every control repaints. **Layout**: a nested `LayoutView` in a panel, draggable splitters, a floating inspector (with input occlusion), and **runtime docking** via `dynamic_layout_view`. A `Keymap` is installed (`Shell::set_keymap` → `Widget::command`): `Ctrl+D` toggles the dock, `g` bumps the panel under the cursor (panel-scoped), the chord `Ctrl+K Ctrl+R` resets the counters. |
| `todomvc` | Dynamic lists | The canonical small app: add / toggle / delete / filter todos. One reactive row per todo, rebuilt from state each frame (an index captured for delete/toggle can never go stale), a `text_input`, and the `segmented` filter — `default-components` widgets, with the `row` core primitive for horizontal layout. |
| `seven_guis` | Widget suite | The **7GUIs** benchmark — Counter, Temperature, Flight Booker, Timer, CRUD, Circle Drawer, Cells — in one tabbed app, for a head-to-head with iced / slint / egui. Dog-foods the `default-components` widgets (`list_box`, `progress`, `select`, `slider`, `virtual_table`); no widget is hand-rolled. Circle Drawer paints real circles via `DrawList::circle`/`circle_outline`. |
| `game_of_life` | On-demand animation | Conway's Game of Life on a tick-driven timer. `tick` evolves the grid and asks the host to wake again via `UpdateCx::request_redraw_after` — the power-saving path (the loop sleeps between steps and idles when paused). The board is a paint-only `canvas`; controls are ordinary `default-components` buttons. |
| `game_input` | Raw input & game loop | What a game reads *instead of* widgets, in two modes. **Camera + keys**: click the view to lock the pointer and steer a stand-in camera from `Input::raw_motion` (Escape releases, F toggles fullscreen — both through `UpdateCx` from `tick`; hold T + tap N is a `key`-chord whose "modifier" is an ordinary key), beside a live log of the raw, focus-independent key stream. **Snake**: a self-contained game in a `Canvas` — fixed-cadence motion off `Input::dt`, steering off the raw key stream in `Widget::tick`, paced by a timed redraw. |
| `custom_allocator` | Caller-controlled allocation | The app injects its *own* allocator (`default_draw::Alloc`, a PMR-style handle threaded via `Shell::reactive_in`) and watches every allocation the renderer's `DrawList` makes through it — a tracking allocator counting bytes/calls/live. Add rows to grow the UI and watch the vertex/index buffers reallocate in doubling jumps, then settle (`DrawList::clear` reuses them — steady state is allocation-free). |

Two further examples — `scene_gallery` (GPU content panels) and `multi_window`
(runtime window open/close) — are temporarily disabled in `Cargo.toml`: both
drive the swapchain `run_multi` / 3-D scene paths that the Wayland wire + dmabuf
backend does not yet provide (libwayland was removed). The source is kept for
revival.

The non-UI binaries exercise the protocol/runtime stack directly:

| Example | Demonstrates |
|---|---|
| `http_server` | Allocator-parametric `Server`/HTTP/PG state, explicit connection admission/overload shedding, allocator-backed read-ahead and lazy request arenas, bounded HTTP deadlines, buffered and streaming responses, typed SSE at `/events`, and a scoped one-message WebSocket echo at `/ws`. **Worker clients** (default): one HTTP `Client` + PG `Pool` per runtime thread (`Gpa::process`). **Shared clients**: `--multi --shared-clients` builds one process-wide `SharedClient` + `SharedPool` on `ProcessHeap` before the cluster and clones them into every worker (see `docs/client-sharing.md`). |
| `http_client` | Per-origin HTTP client (Worker via `Client::worker_in(base, …)`), path targets, explicit response allocation, fixed-length request writes. Process-wide: `Client::shared_in(base, ProcessHeap::new())`. |
| `postgres_client` | Explicit connection/result allocators and PostgreSQL query/result handling on a bare `Connection`. Process-wide access is a `SharedPool` with `max_connections = 1` (see `http_server --multi --shared-clients`). |
