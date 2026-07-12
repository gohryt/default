//! Exercises the headless dmabuf path end-to-end inside the crate — a no-surface
//! [`RenderContext`] (created by `new_dmabuf`, selecting a dmabuf-export device and enabling the
//! four extensions) plus [`dmabuf::export`] producing a real dmabuf fd. Linux and a Vulkan device
//! with dmabuf export are required test infrastructure.

use std::os::fd::AsRawFd;

use crate::{DmabufRenderer, RenderContext, dmabuf, vk};

#[test]
fn exports_a_dmabuf_image_from_a_headless_context() {
    let ctx = RenderContext::new_dmabuf()
        .expect("a Vulkan device with dmabuf export is available for tests");

    // `VK_FORMAT_B8G8R8A8_UNORM` ↔ DRM XRGB8888 — the UI present format.
    let format = vk::Format::B8G8R8A8_UNORM;
    let modifiers = dmabuf::renderable_modifiers(ctx.instance(), ctx.physical_handle(), format)
        .expect("query renderable modifiers");
    assert!(
        !modifiers.is_empty(),
        "device offers renderable B8G8R8A8 dmabuf modifiers"
    );

    let candidates: Vec<u64> = modifiers.iter().map(|(modifier, _)| *modifier).collect();
    let extent = vk::Extent2D {
        width: 256,
        height: 256,
    };
    let image = dmabuf::export(
        ctx.instance(),
        ctx.physical_handle(),
        &ctx.device,
        &modifiers,
        &candidates,
        extent,
        format,
    )
    .expect("export a dmabuf image");

    assert!(image.fd.as_raw_fd() >= 0, "got a real dmabuf fd");
    assert!(
        !image.planes.is_empty(),
        "the exported image has at least one memory plane"
    );
    assert_eq!((image.width, image.height), (256, 256));
    eprintln!(
        "headless dmabuf export ok: modifier={:#x}, {} plane(s), stride={}",
        image.modifier,
        image.planes.len(),
        image.planes[0].stride
    );

    unsafe { image.destroy(&ctx.device) };
}

#[test]
fn builds_and_cycles_a_dmabuf_presenter_pool() {
    let ctx = RenderContext::new_dmabuf()
        .expect("a Vulkan device with dmabuf export is available for tests");

    let extent = vk::Extent2D {
        width: 320,
        height: 200,
    };
    let format = vk::Format::B8G8R8A8_UNORM;
    // Empty compositor set = accept any renderable modifier (there is no compositor in the test).
    let mut pool = dmabuf::DmabufPresenter::new(
        ctx.instance(),
        ctx.physical_handle(),
        &ctx.device,
        extent,
        format,
        &[],
        3,
    )
    .expect("build a 3-slot dmabuf presenter");

    assert_eq!(pool.slot_count(), 3);
    assert_eq!(
        (pool.extent().width, pool.extent().height),
        (extent.width, extent.height)
    );
    assert!(
        !pool.dmabuf(0).planes.is_empty(),
        "each slot exports a real dmabuf"
    );

    // Acquire all three; the fourth acquire fails until a slot is released, then succeeds.
    let a = pool.acquire().expect("slot 0");
    let b = pool.acquire().expect("slot 1");
    let _c = pool.acquire().expect("slot 2");
    assert_ne!(a, b);
    assert!(
        pool.acquire().is_none(),
        "pool exhausted while all slots are in flight"
    );
    pool.release(a);
    assert_eq!(pool.acquire(), Some(a), "the released slot is reused");

    eprintln!(
        "dmabuf presenter: {} slots at {}x{}, modifier {:#x}",
        pool.slot_count(),
        extent.width,
        extent.height,
        pool.dmabuf(0).modifier
    );
    unsafe { pool.destroy(&ctx.device) };
}

#[test]
fn renders_ui_into_a_dmabuf_slot() {
    use default_draw::{Alloc, Color, DrawList, Rect};

    let ctx = RenderContext::new_dmabuf()
        .expect("a Vulkan device with dmabuf export is available for tests");
    let mut alloc = ctx.create_allocator();
    let mut renderer = DmabufRenderer::new(&ctx, &mut alloc, 320, 200, &[], 2)
        .expect("build a 2-slot DmabufRenderer");
    renderer
        .bind(&ctx, &mut alloc)
        .set_ui_atlas(&[255], 1, 1)
        .expect("upload the white coverage texel used by solid quads");

    // A bit of real UI geometry (a couple of coloured quads).
    let mut ui = DrawList::new_in(Alloc::Global);
    ui.quad(
        Rect::new(20.0, 20.0, 120.0, 80.0),
        Color::rgba(0.2, 0.5, 0.9, 1.0),
    );
    ui.quad(
        Rect::new(60.0, 60.0, 120.0, 80.0),
        Color::rgba(0.9, 0.3, 0.2, 0.7),
    );
    ui.finish();

    // Capture this frame so the test verifies pixels, not merely successful
    // command submission and dmabuf allocation.
    renderer.request_screenshot();
    let slot = renderer
        .render(&ctx, &mut alloc, &ui, 1.0, &mut [])
        .expect("render")
        .expect("a free slot");
    let (pixels, width, height) = renderer
        .take_screenshot()
        .expect("the requested frame was copied to host-visible memory");
    assert_eq!((width, height), (320, 200));
    let first_quad = &pixels[((30 * width + 30) * 4) as usize..][..4];
    let expected = [51u8, 128, 230, 255];
    assert!(
        first_quad
            .iter()
            .zip(expected)
            .all(|(&actual, expected)| actual.abs_diff(expected) <= 2),
        "opaque first quad rendered with its requested colour: {first_quad:?}"
    );

    let frame = renderer.frame(slot);
    assert!(
        frame.fd.as_raw_fd() >= 0,
        "the rendered slot has a dmabuf fd"
    );
    assert!(!frame.planes.is_empty());
    assert_eq!((frame.width, frame.height), (320, 200));

    // Cycle: a second slot, then exhausted, then reusable after release.
    let slot2 = renderer
        .render(&ctx, &mut alloc, &ui, 1.0, &mut [])
        .expect("render2")
        .expect("slot2");
    assert_ne!(slot, slot2);
    assert!(
        renderer
            .render(&ctx, &mut alloc, &ui, 1.0, &mut [])
            .expect("render3")
            .is_none(),
        "pool exhausted"
    );
    let pool_id = renderer.frame(slot).pool_id;
    renderer.release(pool_id, slot);
    assert!(
        renderer
            .render(&ctx, &mut alloc, &ui, 1.0, &mut [])
            .expect("render4")
            .is_some(),
        "slot reusable"
    );

    eprintln!(
        "DmabufRenderer rendered UI into dmabuf: {} slots, modifier {:#x}",
        renderer.pool_size(),
        renderer.frame(slot).modifier
    );
    renderer.destroy(&ctx, &mut alloc);
}
