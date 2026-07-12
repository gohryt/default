use super::*;

#[test]
fn role_enforces_masking_direction() {
    let mut server = WebSocketMachine::new(WebSocketRole::Server);
    assert_eq!(
        server.begin_incoming(true, 0, 1, false, 1),
        Err(WebSocketError::InvalidMask)
    );

    let mut client = WebSocketMachine::new(WebSocketRole::Client);
    assert_eq!(
        client.begin_incoming(true, 0, 1, true, 1),
        Err(WebSocketError::InvalidMask)
    );
}

#[test]
fn fragmented_text_keeps_utf8_state_across_frames() {
    let mut machine = WebSocketMachine::new(WebSocketRole::Client);
    let first = machine.begin_incoming(false, 0, 1, false, 2).unwrap();
    machine.consume_payload(first, &[0xe2, 0x82]).unwrap();
    machine.finish_incoming(first).unwrap();

    let last = machine.begin_incoming(true, 0, 0, false, 1).unwrap();
    machine.consume_payload(last, &[0xac]).unwrap();
    machine.finish_incoming(last).unwrap();
}

#[test]
fn invalid_fragmentation_and_control_frames_are_terminal() {
    let mut continuation = WebSocketMachine::new(WebSocketRole::Client);
    assert_eq!(continuation.terminal_state(), TerminalState::Active);
    assert_eq!(
        continuation.begin_incoming(true, 0, 0, false, 0),
        Err(WebSocketError::InvalidFrame)
    );
    assert_eq!(continuation.terminal_state(), TerminalState::Failed);

    let mut ping = WebSocketMachine::new(WebSocketRole::Client);
    assert_eq!(
        ping.begin_incoming(false, 0, 9, false, 0),
        Err(WebSocketError::InvalidFrame)
    );
}

#[test]
fn close_handshake_has_explicit_two_sided_edges() {
    let mut machine = WebSocketMachine::new(WebSocketRole::Server);
    machine
        .validate_send(WebSocketMessageKind::Close, 2)
        .unwrap();
    machine.finish_send(WebSocketMessageKind::Close);
    assert_eq!(machine.phase(), WebSocketPhase::CloseSent);
    assert_eq!(machine.terminal_state(), TerminalState::Active);

    let close = machine.begin_incoming(true, 0, 8, true, 2).unwrap();
    machine.finish_incoming(close).unwrap();
    assert_eq!(machine.phase(), WebSocketPhase::Closed);
    assert_eq!(machine.terminal_state(), TerminalState::Complete);
}

#[test]
fn no_traffic_other_than_peer_close_is_accepted_after_local_close() {
    let mut machine = WebSocketMachine::new(WebSocketRole::Client);
    machine
        .validate_send(WebSocketMessageKind::Close, 2)
        .unwrap();
    machine.finish_send(WebSocketMessageKind::Close);
    assert_eq!(
        machine.begin_incoming(true, 0, 9, false, 0),
        Err(WebSocketError::Closed)
    );
    assert_eq!(machine.phase(), WebSocketPhase::Failed);
}
