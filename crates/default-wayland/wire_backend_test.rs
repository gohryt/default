//! Tests for the Wayland wire backend (`wire_backend`).

use default_runner_linux::Runtime;

use crate::wire_backend::WireBackend;

#[test]
fn connects_and_binds_globals_over_our_wire() {
    let backend = WireBackend::connect(Runtime::new().expect("create the Linux runtime"))
        .expect("connect to a live Wayland compositor with dmabuf support");
    // wl_compositor / xdg_wm_base / zwp_linux_dmabuf_v1 are present by construction (connect
    // errors without them); the compositor should also offer XRGB8888 dmabuf modifiers.
    assert!(
        !backend.globals.xrgb_modifiers.is_empty(),
        "compositor offers XRGB8888 dmabuf modifiers for the present format"
    );
    eprintln!(
        "wire backend bound globals: seat={}, output={}, {} XRGB8888 modifiers",
        backend.globals.seat.is_some(),
        backend.globals.output.is_some(),
        backend.globals.xrgb_modifiers.len()
    );
}
