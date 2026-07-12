use std::{cell::Cell, rc::Rc};

use default_runner_linux::Runtime;

/// Reads the OS appearance over the new runtime — exercising Unix connect, the SASL
/// handshake and `Settings.Read` end-to-end on io_uring.
#[test]
fn read_appearance_runs_over_the_runtime() {
    crate::Address::session().expect("a session D-Bus address is available for tests");
    let runtime = Runtime::new().expect("runtime");
    let ok = Rc::new(Cell::new(false));
    let flag = ok.clone();
    runtime.block_on(256 * 1024, move |system: &dyn default_system::System| {
        flag.set(crate::read_appearance(system).is_ok());
    });
    assert!(ok.get(), "read_appearance completed over the runtime");
}
