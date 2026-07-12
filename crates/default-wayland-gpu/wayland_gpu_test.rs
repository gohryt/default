//! Tests for the Wayland GPU glue (`wayland_gpu`).

use std::time::Duration;

use default_2d::FontAtlas;
use default_draw::{Alloc, Color, DrawList, Rect};
use default_gpu::DmabufGpu;

/// A 1×1 white coverage atlas — enough for the no-text quad UI below (quads don't sample it).
struct TestAtlas;
impl FontAtlas for TestAtlas {
    fn set_max_atlas_height(&self, _max_height: u32) {}
    fn with_atlas(&self, f: &mut dyn FnMut(&[u8], u32, u32)) {
        f(&[255u8], 1, 1);
    }
    fn atlas_version(&self) -> u64 {
        0
    }
}

/// Render a real `DrawList` through `DmabufGpu` and present it via the wire backend
/// (`default_wayland::present_demo`) to the live compositor — the first UI pixels through
/// our own stack (renderer + wire), no libwayland. A compositor and dmabuf device are required.
#[test]
fn presents_ui_through_the_wire_backend() {
    let mut ui = DrawList::new_in(Alloc::Global);
    ui.quad(
        Rect::new(40.0, 40.0, 220.0, 140.0),
        Color::rgba(0.20, 0.50, 0.90, 1.0),
    );
    ui.quad(
        Rect::new(140.0, 120.0, 220.0, 140.0),
        Color::rgba(0.90, 0.30, 0.20, 0.80),
    );

    let mut gpu = DmabufGpu::new();
    default_wayland::present_demo(
        &mut gpu,
        &TestAtlas,
        &ui,
        640,
        480,
        1.0,
        Duration::from_secs(2),
    )
    .expect("present UI through the live Wayland dmabuf backend");
}
