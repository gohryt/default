use super::*;

#[test]
fn fixed_body_completes_only_after_the_declared_bytes() {
    let mut body = InboundBodyMachine::fixed(5);
    assert_eq!(body.size_hint(), Some(5));
    assert_eq!(body.readable(3).unwrap(), 3);
    body.commit_read(3).unwrap();
    assert_eq!(body.size_hint(), Some(2));
    assert!(!body.is_complete());
    body.commit_read(2).unwrap();
    assert!(body.is_complete());
}

#[test]
fn chunked_body_requires_every_framing_transition() {
    let mut body = InboundBodyMachine::chunked(16);
    body.begin_chunk(5).unwrap();
    assert_eq!(body.readable(8).unwrap(), 5);
    body.commit_read(5).unwrap();
    assert!(matches!(
        body.phase(),
        InboundBodyPhase::Chunked {
            phase: ChunkPhase::DataEnd,
            ..
        }
    ));
    body.finish_data_end().unwrap();
    body.begin_chunk(0).unwrap();
    body.finish_trailers().unwrap();
    assert!(body.is_complete());
}

#[test]
fn chunk_declarations_consume_the_decoded_body_budget() {
    let mut body = InboundBodyMachine::chunked(5);
    assert_eq!(body.begin_chunk(6), Err(ParseError::BodyTooLarge));
    body.fail();
    assert!(body.is_failed());
}

#[test]
fn failure_is_terminal_and_empty_is_already_synchronized() {
    assert!(InboundBodyMachine::empty().is_complete());

    let mut body = InboundBodyMachine::fixed(1);
    body.fail();
    assert!(body.is_failed());
    assert!(body.readable(1).is_err());
    body.fail();
    assert!(body.is_failed());
}

#[test]
fn until_close_completes_only_on_an_explicit_eof_transition() {
    let mut body = InboundBodyMachine::until_close();
    assert_eq!(body.size_hint(), None);
    assert_eq!(body.readable(64).unwrap(), 64);
    body.commit_read(32).unwrap();
    assert!(!body.is_complete());
    body.finish_until_close().unwrap();
    assert!(body.is_complete());
}
