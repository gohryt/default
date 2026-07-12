//! Scene Gallery: a comprehensive showcase of 3D rendering integration and viewport compositing.
//!
//! Consolidates:
//! * `viewport.rs` (3D scene viewport with orbit camera nested in a 2D layout)
//! * `multiview.rs` (CAD-style 4-viewport 3D scene grid rendering to direct regions)
//! * `layer.rs` (Offscreen 2D render-to-texture layer caching)
//!
//! Run with: `cargo run --bin scene_gallery`

use std::{cell::Cell, rc::Rc};

use anyhow::Result;
use default_2d::{
    Input, Layout, WindowConfig, WindowId,
    layout::{col, panel, row, split},
    reactive::{
        LayoutView, Widget, background, boxed, canvas, column, dynamic_layout_view, label, padding,
        panels, sized,
    },
};
use default_3d::{
    Camera, MeshGroup, Scene as RenderScene, SceneInstance, SceneMesh, SceneTexture, Vertex3d,
};
use default_components::{Theme, button};
use default_draw::{Color, Rect, Vec2};
use default_vulkan::{Direct, MemoryAllocator, RenderContext, Renderer};
// Platform GPU glue imports
#[cfg(unix)]
use default_wayland_gpu::{Layer, Runtime, Scene, Viewport, run, scene_panel, scene_root_over};
#[cfg(windows)]
use default_windows_gpu::{Layer, Runtime, Scene, Viewport, run, scene_panel, scene_root_over};

// ── Colors & Constants ──
const HINT: Color = Color::rgb(0.6, 0.7, 0.9);
const SIDEBAR_BG: Color = Color::rgb(0.12, 0.13, 0.16);
const MAIN_BG: Color = Color::rgb(0.05, 0.06, 0.08);

const ORBIT_SPEED: f32 = 0.4;

#[derive(Clone, Copy, PartialEq)]
enum SceneTab {
    Viewport,
    Multiview,
    MultiScene,
    Layer,
}

/// The base direct mode for a tab: `Layer` composites an offscreen layer (`Off`);
/// the 3D tabs render directly — `Whole` as a placeholder until the
/// Viewport/Multiview arm sets the actual panel rectangle(s).
fn direct_for(tab: SceneTab) -> Direct {
    match tab {
        // Viewport: single nested scene rendered *directly* into its swapchain
        // region. Layer (2D) and Multiview (offscreen-N scene viewports) composite.
        SceneTab::Viewport => Direct::Whole,
        // Offscreen-N scene viewports (one camera each, or one *scene* each) and the
        // 2D layer all composite.
        SceneTab::Layer | SceneTab::Multiview | SceneTab::MultiScene => Direct::Off,
    }
}

// ── Orbit State (viewport.rs) ──
struct Orbit {
    yaw: f32,
    pitch: f32,
    zoom: f32,
}

impl Default for Orbit {
    fn default() -> Self {
        Self {
            yaw: 40.0,
            pitch: 30.0,
            zoom: 1.0,
        }
    }
}

// ── 3D Geometry Generators (shared by viewport/multiview) ──
fn cube_mesh() -> SceneMesh {
    let faces: [([f32; 3], [f32; 3], [f32; 3]); 6] = [
        ([1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]),
        ([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
        ([0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]),
        ([0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
        ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        ([0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
    ];
    let mut vertices = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    for (normal, u, v) in faces {
        let base = vertices.len() as u32;
        for (du, dv, uv) in [
            (-0.5, -0.5, [0.0, 1.0]),
            (0.5, -0.5, [1.0, 1.0]),
            (0.5, 0.5, [1.0, 0.0]),
            (-0.5, 0.5, [0.0, 0.0]),
        ] {
            let position = std::array::from_fn(|i| normal[i] * 0.5 + u[i] * du + v[i] * dv);
            vertices.push(Vertex3d {
                position,
                normal,
                uv,
            });
        }
        indices.extend([base, base + 1, base + 2, base + 2, base + 3, base]);
    }
    SceneMesh {
        vertices,
        indices,
        groups: vec![MeshGroup {
            base_vertex: 0,
            base_index: 0,
            num_indices: 36,
        }],
    }
}

fn ground_mesh() -> SceneMesh {
    let normal = [0.0, 1.0, 0.0];
    let corner = |x: f32, z: f32, uv: [f32; 2]| Vertex3d {
        position: [x, 0.0, z],
        normal,
        uv,
    };
    SceneMesh {
        vertices: vec![
            corner(-0.5, -0.5, [0.0, 0.0]),
            corner(0.5, -0.5, [1.0, 0.0]),
            corner(0.5, 0.5, [1.0, 1.0]),
            corner(-0.5, 0.5, [0.0, 1.0]),
        ],
        indices: vec![0, 1, 2, 2, 3, 0],
        groups: vec![MeshGroup {
            base_vertex: 0,
            base_index: 0,
            num_indices: 6,
        }],
    }
}

fn checker_texture() -> SceneTexture {
    const N: u32 = 8;
    let mut rgba = Vec::with_capacity((N * N * 4) as usize);
    for y in 0..N {
        for x in 0..N {
            let tone = if (x + y) % 2 == 0 { 200 } else { 90 };
            rgba.extend([tone, tone, tone, 255]);
        }
    }
    SceneTexture {
        width: N,
        height: N,
        rgba,
    }
}

fn transform(scale: [f32; 3], translate: [f32; 3]) -> [f32; 16] {
    let [sx, sy, sz] = scale;
    let [tx, ty, tz] = translate;
    [
        sx, 0.0, 0.0, 0.0, 0.0, sy, 0.0, 0.0, 0.0, 0.0, sz, 0.0, tx, ty, tz, 1.0,
    ]
}

fn build_scene() -> (Vec<SceneTexture>, Vec<SceneMesh>, Vec<SceneInstance>) {
    build_scene_variant(0)
}

/// Builds one of several *distinct* scenes (the same ground + cube/ground meshes,
/// but a different cube arrangement) — the content for the **MultiScene** tab, where
/// each panel shows a different scene through its own `scene_index`. `0` is the
/// default 5×5 city used by the other tabs.
fn build_scene_variant(variant: usize) -> (Vec<SceneTexture>, Vec<SceneMesh>, Vec<SceneInstance>) {
    let ground = SceneInstance {
        mesh: 1,
        transform: transform([26.0, 1.0, 26.0], [0.0, 0.0, 0.0]),
        texture: Some(0),
        uv_scale: 13.0,
        translucent: false,
    };
    let cube = |scale: [f32; 3], pos: [f32; 3], tex: bool| SceneInstance {
        mesh: 0,
        transform: transform(scale, pos),
        texture: tex.then_some(0),
        uv_scale: 1.0,
        translucent: false,
    };
    let mut instances = vec![ground];
    match variant % 3 {
        // A 5×5 city of varied heights.
        0 => {
            for ix in 0..5 {
                for iz in 0..5 {
                    let h = 1.0 + ((ix * 3 + iz * 5) % 7) as f32 * 0.6;
                    instances.push(cube(
                        [1.6, h, 1.6],
                        [(ix as f32 - 2.0) * 4.0, h / 2.0, (iz as f32 - 2.0) * 4.0],
                        (ix + iz) % 2 == 0,
                    ));
                }
            }
        }
        // A 3×3 grid of tall thin towers.
        1 => {
            for ix in 0..3 {
                for iz in 0..3 {
                    let h = 7.0;
                    instances.push(cube(
                        [1.0, h, 1.0],
                        [(ix as f32 - 1.0) * 6.0, h / 2.0, (iz as f32 - 1.0) * 6.0],
                        true,
                    ));
                }
            }
        }
        // Four big cubes at the corners.
        _ => {
            for &(sx, sz) in &[(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
                instances.push(cube([4.0, 4.0, 4.0], [sx * 7.0, 2.0, sz * 7.0], false));
            }
        }
    }
    (
        vec![checker_texture()],
        vec![cube_mesh(), ground_mesh()],
        instances,
    )
}

// ── Cached Art Generator (layer.rs) ──
fn cached_art(width: f32, height: f32) -> default_draw::DrawList {
    const COLS: i32 = 12;
    const ROWS: i32 = 8;
    let mut list = default_draw::DrawList::new_in(default_draw::Alloc::Global);
    list.quad(
        Rect::new(0.0, 0.0, width, height),
        Color::rgb(0.10, 0.12, 0.16),
    );
    let (tile_w, tile_h) = (width / COLS as f32, height / ROWS as f32);
    for row in 0..ROWS {
        for col in 0..COLS {
            let t = (col + row) as f32 / (COLS + ROWS) as f32;
            let color = Color::rgb(0.20 + 0.60 * t, 0.35, 0.75 - 0.50 * t);
            list.quad(
                Rect::new(
                    col as f32 * tile_w + 2.0,
                    row as f32 * tile_h + 2.0,
                    tile_w - 4.0,
                    tile_h - 4.0,
                ),
                color,
            );
        }
    }
    list.finish();
    list
}

// ── Application UI ──
struct App {
    tab: Rc<Cell<SceneTab>>,
    viewport_single: Viewport<Orbit>,
    viewport_multiview: [Viewport; 4],
    /// One viewport per panel for the MultiScene tab — each bound to a *different*
    /// scene (`scene_index`), unlike Multiview (one scene, different cameras).
    viewport_multiscene: [Viewport; 3],
    layer: Layer,
    debug: default_examples::ExampleDebug,
}

fn single_viewport_layout() -> Result<Layout> {
    Layout::builder()
        .tree(row([
            panel("sidebar").fixed_width(220.0),
            split(),
            panel("viewport"),
        ]))
        .build()
}

fn multiview_grid_layout() -> Result<Layout> {
    Layout::builder()
        .tree(row([
            panel("sidebar").fixed_width(220.0),
            split(),
            col([
                row([panel("v0"), panel("v1")]),
                row([panel("v2"), panel("v3")]),
            ]),
        ]))
        .build()
}

fn multiscene_layout() -> Result<Layout> {
    Layout::builder()
        .tree(row([
            panel("sidebar").fixed_width(220.0),
            split(),
            row([panel("s0"), panel("s1"), panel("s2")]),
        ]))
        .build()
}

impl Widget for App {
    type View = LayoutView<App>;

    fn view(&self) -> Self::View {
        let theme = Theme::default();
        let tab = self.tab.get();

        // Render the sidebar
        let sidebar_controls = padding(
            16.0,
            column((
                label("SCENE MODES", theme.muted),
                button(theme, "1. Nested Viewport", |app: &mut App| {
                    app.tab.set(SceneTab::Viewport)
                }),
                button(theme, "2. CAD Multiview", |app: &mut App| {
                    app.tab.set(SceneTab::Multiview)
                }),
                button(theme, "3. Multi-Scene", |app: &mut App| {
                    app.tab.set(SceneTab::MultiScene)
                }),
                button(theme, "4. Cached 2D Layer", |app: &mut App| {
                    app.tab.set(SceneTab::Layer)
                }),
                padding(12.0, label("CONTROLS", theme.muted)),
                match tab {
                    SceneTab::Viewport => boxed(column((
                        label("drag to orbit", HINT),
                        label("wheel to zoom", HINT),
                        button(theme, "reset view", |app: &mut App| {
                            app.viewport_single.update(|o| {
                                o.yaw = 40.0;
                                o.pitch = 30.0;
                                o.zoom = 1.0;
                            });
                        }),
                    ))),
                    SceneTab::Multiview => boxed(label("one scene · four cameras", HINT)),
                    SceneTab::MultiScene => boxed(label("three different scenes", HINT)),
                    SceneTab::Layer => boxed(label("samples cached layer", HINT)),
                },
            )),
        );

        match tab {
            SceneTab::Viewport => dynamic_layout_view(
                tab as u64,
                single_viewport_layout,
                panels()
                    .panel("sidebar", background(SIDEBAR_BG, sidebar_controls))
                    .panel("viewport", scene_panel(self.viewport_single.clone())),
            ),
            SceneTab::Multiview => dynamic_layout_view(
                tab as u64,
                multiview_grid_layout,
                panels()
                    .panel("sidebar", background(SIDEBAR_BG, sidebar_controls))
                    .panel("v0", scene_panel(self.viewport_multiview[0].clone()))
                    .panel("v1", scene_panel(self.viewport_multiview[1].clone()))
                    .panel("v2", scene_panel(self.viewport_multiview[2].clone()))
                    .panel("v3", scene_panel(self.viewport_multiview[3].clone())),
            ),
            SceneTab::MultiScene => dynamic_layout_view(
                tab as u64,
                multiscene_layout,
                panels()
                    .panel("sidebar", background(SIDEBAR_BG, sidebar_controls))
                    .panel("s0", scene_panel(self.viewport_multiscene[0].clone()))
                    .panel("s1", scene_panel(self.viewport_multiscene[1].clone()))
                    .panel("s2", scene_panel(self.viewport_multiscene[2].clone())),
            ),
            SceneTab::Layer => {
                let layer = self.layer.clone();
                let cached_view = sized(
                    Vec2::new(800.0, 600.0),
                    background(
                        MAIN_BG,
                        canvas(move |list, area, font| {
                            layer.compose(area, list);
                            font.draw_text(
                                list,
                                "cached 2D layer — rendered once, composited every frame",
                                area.x + 12.0,
                                area.y + 12.0 + font.ascent(),
                                HINT,
                            );
                        }),
                    ),
                );

                dynamic_layout_view(
                    tab as u64,
                    single_viewport_layout,
                    panels()
                        .panel("sidebar", background(SIDEBAR_BG, sidebar_controls))
                        .panel("viewport", cached_view),
                )
            }
        }
    }

    fn tick(&mut self, _input: &Input, cx: &mut default_2d::reactive::UpdateCx) {
        for command in self.debug.update(cx) {
            match command {
                default_debug::DebugCommand::ClickTab(index) => {
                    let prev = self.tab.get();
                    match index {
                        1 => self.tab.set(SceneTab::Viewport),
                        2 => self.tab.set(SceneTab::Multiview),
                        3 => self.tab.set(SceneTab::MultiScene),
                        4 => self.tab.set(SceneTab::Layer),
                        _ => {}
                    }
                    if self.tab.get() != prev {
                        cx.request_redraw();
                    }
                }
                default_debug::DebugCommand::Reset => {
                    self.tab.set(SceneTab::Viewport);
                    self.viewport_single.update(|o| {
                        o.yaw = 40.0;
                        o.pitch = 30.0;
                        o.zoom = 1.0;
                    });
                    cx.request_redraw();
                }
                _ => {}
            }
        }
        let tab = self.tab.get();
        if tab == SceneTab::Layer && !self.layer.ready() {
            cx.request_redraw();
        }
        if tab == SceneTab::Viewport && self.viewport_single.needs_redraw() {
            cx.request_redraw();
        }
        if tab == SceneTab::Multiview
            && self
                .viewport_multiview
                .iter()
                .any(|v| v.needs_redraw() || v.id().is_none())
        {
            cx.request_redraw();
        }
        if tab == SceneTab::MultiScene
            && self
                .viewport_multiscene
                .iter()
                .any(|v| v.needs_redraw() || v.id().is_none())
        {
            cx.request_redraw();
        }
    }
}
// ── Unified 3D Scene Controller ──
struct ShowcaseScene {
    view: Viewport<Orbit>,
    multiview: [Viewport; 4],
    multiscene: [Viewport; 3],
    layer: Layer,
    tab: Rc<Cell<SceneTab>>,
    scene: Option<RenderScene>,
    /// The MultiScene tab's distinct scenes — one per panel, each returned from
    /// [`scenes`](Scene::scenes) at its own index and bound to a viewport via
    /// `set_scene_viewport_scene`.
    multi_scenes: Vec<RenderScene>,
    orbiting: bool,
}

impl Scene for ShowcaseScene {
    fn resumed(&mut self, _window: WindowId, r: &mut Renderer<'_>) -> Result<()> {
        let mut scene = RenderScene::new(
            &r.context().device,
            r.swapchain_format(),
            r.max_sampler_anisotropy(),
            r.max_sampled_images(),
            r.rgba8_srgb_blit_mips(),
            r.pipeline_cache(),
        )?;
        let (textures, meshes, instances) = build_scene();
        let (device, alloc, queue, qfi, frame) = r.scene_inputs();
        scene.set_scene(
            device, alloc, queue, qfi, frame, &textures, &meshes, &instances,
        )?;
        self.scene = Some(scene);

        // Build the MultiScene tab's distinct scenes — each its own content and a
        // fixed camera at a different angle, so the panels read as clearly different.
        self.multi_scenes.clear();
        for variant in 0..self.multiscene.len() {
            let mut scene = RenderScene::new(
                &r.context().device,
                r.swapchain_format(),
                r.max_sampler_anisotropy(),
                r.max_sampled_images(),
                r.rgba8_srgb_blit_mips(),
                r.pipeline_cache(),
            )?;
            let (textures, meshes, instances) = build_scene_variant(variant);
            let (device, alloc, queue, qfi, frame) = r.scene_inputs();
            scene.set_scene(
                device, alloc, queue, qfi, frame, &textures, &meshes, &instances,
            )?;
            if let Some((center, radius)) = scene.bounds() {
                let dist = radius * 2.6;
                let angle = variant as f32 * 2.2;
                scene.set_camera(Camera {
                    eye: [
                        center[0] + dist * angle.cos(),
                        center[1] + dist * 0.5,
                        center[2] + dist * angle.sin(),
                    ],
                    target: center,
                    fov_y: 52f32.to_radians(),
                    near: dist * 0.05,
                    far: dist + radius * 4.0,
                });
            }
            self.multi_scenes.push(scene);
        }

        r.set_direct(direct_for(self.tab.get()));
        Ok(())
    }

    fn render(&mut self, _window: WindowId, r: &mut Renderer<'_>, scale: f32) -> Result<()> {
        let tab = self.tab.get();
        // Base mode; the Viewport/Multiview arms refine the target to a rectangle.
        r.set_direct(direct_for(tab));

        let Some(scene) = self.scene.as_mut() else {
            return Ok(());
        };

        match tab {
            SceneTab::Viewport => {
                self.view.sync_direct(r, scale);

                let input = self.view.input();
                if input.click {
                    self.orbiting = true;
                }
                if !input.left_down {
                    self.orbiting = false;
                }
                if self.orbiting && input.drag {
                    let (dx, dy) = (input.pointer_delta.x, input.pointer_delta.y);
                    self.view.update(|o| {
                        o.yaw = (o.yaw + dx * ORBIT_SPEED).rem_euclid(360.0);
                        o.pitch = (o.pitch - dy * ORBIT_SPEED).clamp(-85.0, 85.0);
                    });
                }
                if input.scroll.y != 0.0 {
                    let sy = input.scroll.y;
                    self.view
                        .update(|o| o.zoom = (o.zoom * (1.0 - sy * 0.0015)).clamp(0.25, 4.0));
                }

                if let Some((center, radius)) = scene.bounds() {
                    let camera = self.view.read(|o| {
                        let (sin_yaw, cos_yaw) = o.yaw.to_radians().sin_cos();
                        let (sin_pitch, cos_pitch) = o.pitch.to_radians().sin_cos();
                        let dist = radius * 2.2 * o.zoom;
                        let eye = [
                            center[0] + dist * cos_pitch * cos_yaw,
                            center[1] + dist * sin_pitch,
                            center[2] + dist * cos_pitch * sin_yaw,
                        ];
                        Camera {
                            eye,
                            target: center,
                            fov_y: 55f32.to_radians(),
                            near: dist * 0.05,
                            far: dist + radius * 4.0,
                        }
                    });
                    scene.set_camera(camera);
                }
                self.view.set_streaming(scene.is_streaming());
            }
            SceneTab::Multiview => {
                // Offscreen-N: each panel gets its own scene viewport, composited as
                // a UI image and placed (rearrangeably) by the 2D layout — no direct
                // regions. Bind each viewport to its own camera index.
                for (i, vp) in self.multiview.iter().enumerate() {
                    vp.sync(r, scale)?;
                    if let Some(id) = vp.id() {
                        r.set_scene_viewport_camera(id, i);
                    }
                }
                if let Some((center, radius)) = scene.bounds() {
                    let dist = radius * 2.6;
                    let camera = |eye: [f32; 3]| Camera {
                        eye,
                        target: center,
                        fov_y: 50f32.to_radians(),
                        near: dist * 0.02,
                        far: dist + radius * 4.0,
                    };
                    scene.set_cameras(vec![
                        camera([center[0], center[1], center[2] + dist]),
                        camera([center[0] + dist, center[1], center[2]]),
                        camera([center[0], center[1] + dist, center[2] + dist * 0.35]),
                        camera([
                            center[0] + dist * 0.7,
                            center[1] + dist * 0.6,
                            center[2] + dist * 0.7,
                        ]),
                    ]);
                }
                self.multiview[0].set_streaming(scene.is_streaming());
            }
            SceneTab::MultiScene => {
                // Offscreen-N again, but each panel draws a *different* scene: bind
                // viewport i to scene_index i (camera_index stays its scene's own).
                for (i, vp) in self.multiscene.iter().enumerate() {
                    vp.sync(r, scale)?;
                    if let Some(id) = vp.id() {
                        r.set_scene_viewport_scene(id, i);
                    }
                }
                let streaming = self.multi_scenes.iter().any(RenderScene::is_streaming);
                for vp in &self.multiscene {
                    vp.set_streaming(streaming);
                }
            }
            SceneTab::Layer => {
                self.layer
                    .sync(r, scale, |w, h| cached_art(w as f32, h as f32))?;
            }
        }

        Ok(())
    }

    fn scene_pass(&mut self, _window: WindowId) -> Option<&mut dyn default_vulkan::Pass3d> {
        self.scene
            .as_mut()
            .map(|s| s as &mut dyn default_vulkan::Pass3d)
    }

    /// The MultiScene tab exposes its distinct scenes (indexed by panel); every
    /// other tab is the single scene. The renderer frames each viewport from the
    /// scene its `scene_index` selects out of this slice.
    fn with_scenes<F, R>(&mut self, _window: WindowId, mut f: F) -> R
    where
        F: FnMut(&mut [&mut dyn default_vulkan::Pass3d]) -> R,
    {
        match self.tab.get() {
            SceneTab::MultiScene => {
                let mut passes: Vec<&mut dyn default_vulkan::Pass3d> = self
                    .multi_scenes
                    .iter_mut()
                    .map(|s| s as &mut dyn default_vulkan::Pass3d)
                    .collect();
                f(&mut passes)
            }
            _ => {
                if let Some(s) = self.scene.as_mut() {
                    f(&mut [s as &mut dyn default_vulkan::Pass3d])
                } else {
                    f(&mut [])
                }
            }
        }
    }

    fn closed(&mut self, _window: WindowId) -> Result<()> {
        Ok(())
    }

    fn destroy(&mut self, ctx: &RenderContext, alloc: &mut MemoryAllocator) {
        if let Some(mut scene) = self.scene.take() {
            scene.destroy(&ctx.device, alloc);
        }
        for mut scene in self.multi_scenes.drain(..) {
            scene.destroy(&ctx.device, alloc);
        }
    }
}

fn main() -> Result<()> {
    default_examples::init_tracing();

    let view: Viewport<Orbit> = Viewport::default();
    let multiview: [Viewport; 4] = std::array::from_fn(|_| Viewport::default());
    let multiscene: [Viewport; 3] = std::array::from_fn(|_| Viewport::default());
    let layer = Layer::new();
    let tab = Rc::new(Cell::new(SceneTab::Viewport));
    let waker = default_2d::Waker::new();

    let app = App {
        tab: tab.clone(),
        viewport_single: view.clone(),
        viewport_multiview: multiview.clone(),
        viewport_multiscene: multiscene.clone(),
        layer: layer.clone(),
        debug: default_examples::ExampleDebug::new(waker.clone()),
    };

    let shell = scene_root_over(app.viewport_single.clone(), app);

    let runtime = Runtime::new()?;
    run(
        runtime,
        vec![(shell, WindowConfig::new("3D Scene Showcase"))],
        None,
        None,
        Some(waker),
        ShowcaseScene {
            view,
            multiview,
            multiscene,
            layer,
            tab,
            scene: None,
            multi_scenes: Vec::new(),
            orbiting: false,
        },
    )
}
