//! Glue between the Win32 windowing backend and the Vulkan renderer: the `run_gpu`
//! / `run_gpu_multi` one-liners driving Vulkan windows with a `default_2d::Shell`.
//! The one crate depending on *both* `default-windows` and `default-vulkan` — by
//! design neither knows the other (render-agnostic via `default_2d::host`,
//! windowing-agnostic via `raw-window-handle`), so their integration lives here
//! instead of a dependency edge. The platform-neutral `GpuHost` lives in
//! `default-gpu` (re-exported); this crate only hands it to the backend. Mirrored
//! by `default-wayland-gpu`.

#![cfg(windows)]

use std::sync::Arc;

use anyhow::{Context, Result};
use default_2d::{FilePicker, FontManager, Shell, Waker, WindowConfig, surfaces};
pub use default_gpu::{
    GpuHost, Layer, NoScene, Scene, Viewport, save_screenshot, scene_panel, scene_root_over,
    scene_root_shell, scene_root_with_hud,
};
/// The app creates the runtime, optionally pre-loads resources on it, then hands it to `run_gpu*`.
pub use default_runner_windows::Runtime;

/// Opens one Vulkan window per `(Shell, WindowConfig)` spec, all sharing one device. The single
/// entry point: `windows` (one or many), `fonts` (the run's font provider, or the default when
/// `None`), `file_dialog`/`waker` (run-wide capabilities), and `scene` (an application 3-D [`Scene`],
/// or [`NoScene`] for a plain 2-D UI). The app creates `runtime` up front (thread-per-core).
pub fn run<S: Scene + 'static>(
    runtime: Runtime,
    windows: Vec<(Shell, WindowConfig)>,
    fonts: Option<Arc<dyn FontManager>>,
    file_dialog: Option<Arc<dyn FilePicker>>,
    waker: Option<Waker>,
    scene: S,
) -> Result<()> {
    default_windows::run(
        runtime,
        surfaces(windows, fonts),
        GpuHost::with_scene(scene),
        file_dialog,
        waker,
    )
}

/// A convenient single-window GPU scene runner: creates the runtime and runs `scene`.
pub fn run_gpu_scene<S: Scene + 'static>(
    shell: Shell,
    config: WindowConfig,
    scene: S,
) -> Result<()> {
    let runtime = Runtime::new().context("failed to create runtime")?;
    run(runtime, vec![(shell, config)], None, None, None, scene)
}
