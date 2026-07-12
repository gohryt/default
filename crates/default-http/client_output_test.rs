use std::io::ErrorKind;

use default_contract::{DeliveryState, TerminalState};
use default_test_support::{ScriptedNetwork, ScriptedSocket, ScriptedTransport, WriteStep};

use super::write_parts_plain;

#[test]
fn request_batch_tracks_partial_delivery_and_never_sends_a_second_prefix() {
    let transport = ScriptedTransport::new(
        std::iter::empty(),
        [
            WriteStep::Accept(7),
            WriteStep::Error(ErrorKind::BrokenPipe),
        ],
    );
    let network = ScriptedNetwork::new(transport.clone());
    let socket = ScriptedSocket::new(transport.clone());

    let failure =
        write_parts_plain(&network, &socket, &[b"POST / HTTP/1.1\r\n", b"body"]).unwrap_err();

    assert_eq!(failure.error.kind(), ErrorKind::BrokenPipe);
    assert_eq!(failure.progress.delivery(), DeliveryState::Started);
    assert_eq!(failure.progress.terminal_state(), TerminalState::Failed);
    assert_eq!(transport.written(), b"POST / ");
    assert_eq!(transport.write_calls(), 2);
}

#[test]
fn request_batch_preserves_part_order_across_short_writes() {
    let transport = ScriptedTransport::new(
        std::iter::empty(),
        [
            WriteStep::Accept(3),
            WriteStep::Accept(2),
            WriteStep::Accept(usize::MAX),
        ],
    );
    let network = ScriptedNetwork::new(transport.clone());
    let socket = ScriptedSocket::new(transport.clone());

    let progress = write_parts_plain(&network, &socket, &[b"head", b"-", b"payload"]).unwrap();

    assert_eq!(progress.delivery(), DeliveryState::Complete);
    assert_eq!(progress.terminal_state(), TerminalState::Complete);
    assert_eq!(transport.written(), b"head-payload");
}
