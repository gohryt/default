//! Glue between the Wayland windowing backend and the Vulkan renderer: the [`run`] one-liner
//! driving Vulkan windows with a
//! [`default_2d::Shell`]. The one crate depending on *both* `default-wayland` and
//! `default-vulkan` — by design neither knows the other, so their integration lives
//! here instead of a dependency edge. Drives the wire backend's dmabuf presenter
//! (`default_gpu::DmabufGpu`); there is no libwayland/swapchain path on
//! Wayland (3-D scenes await the dmabuf-scene port). Mirrored by `default-windows-gpu`.

#![cfg(target_os = "linux")]

use std::sync::Arc;

use anyhow::{Context, Result};
use default_2d::{FilePicker, FontManager, Shell, Waker, WindowConfig, surfaces};
/// For signature parity with the Windows backend's `run`; the wire backend is 2-D, so pass [`NoScene`].
pub use default_gpu::{
    GpuHost, Layer, NoScene, Scene, Viewport, save_screenshot, scene_panel, scene_root_over,
    scene_root_shell, scene_root_with_hud,
};
/// The app creates the runtime, optionally pre-loads resources on it, then hands it to [`run`].
pub use default_runner_linux::Runtime;

#[cfg(test)]
mod wayland_gpu_test;

/// Opens one Vulkan window per `(Shell, WindowConfig)` spec, all sharing one device, and presents
/// each over the **wire backend** (our own Wayland protocol + dmabuf via
/// [`DmabufGpu`](default_gpu::DmabufGpu)). The single entry point: `windows` (one or many), `fonts`
/// (the run's font provider, or the default when `None`), `file_dialog`/`waker` (run-wide
/// capabilities), and `scene` (kept for signature parity with the Windows backend — the wire backend
/// is 2-D, so only [`NoScene`] is meaningful until the dmabuf-scene port). The app creates `runtime`
/// up front (thread-per-core). Linux-only; the libwayland swapchain path was removed in 6.5.
pub fn run<S: Scene + 'static>(
    runtime: Runtime,
    windows: Vec<(Shell, WindowConfig)>,
    fonts: Option<Arc<dyn FontManager>>,
    file_dialog: Option<Arc<dyn FilePicker>>,
    waker: Option<Waker>,
    scene: S,
) -> Result<()> {
    let surfaces = surfaces(windows, fonts);
    let mut gpu = default_gpu::DmabufGpu::with_scene(scene);
    default_wayland::run(runtime, surfaces, &mut gpu, file_dialog, waker)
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
