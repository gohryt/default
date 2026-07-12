use super::*;

fn completed_write() -> WriteProgress {
    let mut progress = WriteProgress::new();
    assert!(progress.begin_io());
    assert!(progress.complete());
    progress
}

fn partial_failure() -> WriteProgress {
    let mut progress = WriteProgress::new();
    assert!(progress.begin_io());
    assert!(progress.fail());
    progress
}

#[test]
fn buffered_idempotent_request_can_retry_after_ambiguous_delivery() {
    let mut exchange = ClientExchangeMachine::buffered();
    exchange.begin_request().unwrap();
    exchange.fail(Some(partial_failure()));

    assert_eq!(exchange.delivery(), DeliveryState::Started);
    assert!(exchange.retry_allowed(true, false, true));
    assert!(!exchange.retry_allowed(true, false, false));
    assert!(!exchange.retry_allowed(false, false, true));
    assert!(!exchange.retry_allowed(true, true, true));
}

#[test]
fn non_replayable_stream_never_retries_after_its_head_started() {
    let mut exchange = ClientExchangeMachine::streaming();
    exchange.begin_request().unwrap();
    exchange
        .start_stream(RequestWriterKind::Chunked, completed_write())
        .unwrap();
    exchange.fail(None);

    assert!(!exchange.retry_allowed(true, false, true));
    assert!(exchange.disposition().must_close());
}

#[test]
fn response_reuse_is_earned_only_at_completion() {
    let mut exchange = ClientExchangeMachine::buffered();
    exchange.begin_request().unwrap();
    exchange.finish_buffered_request(completed_write()).unwrap();
    assert!(exchange.disposition().must_close());

    exchange.receive_final_head(false, false);
    assert_eq!(exchange.phase(), ClientExchangePhase::ReadingBody);
    exchange.finish_response(true);
    assert_eq!(exchange.phase(), ClientExchangePhase::Complete);
    assert!(exchange.disposition().is_reusable());
}

#[test]
fn response_failure_does_not_erase_complete_request_delivery() {
    let mut exchange = ClientExchangeMachine::buffered();
    exchange.begin_request().unwrap();
    exchange.finish_buffered_request(completed_write()).unwrap();
    exchange.fail(None);

    assert_eq!(exchange.delivery(), DeliveryState::Complete);
    assert!(exchange.retry_allowed(true, false, true));
    assert!(!exchange.retry_allowed(true, false, false));
}

#[test]
fn protocol_takeover_is_explicit_and_terminal() {
    let mut exchange = ClientExchangeMachine::buffered();
    exchange.begin_request().unwrap();
    exchange.finish_buffered_request(completed_write()).unwrap();
    exchange.take_over_response().unwrap();

    assert_eq!(exchange.phase(), ClientExchangePhase::TakenOver);
    assert!(exchange.disposition().is_taken_over());
    assert_eq!(
        exchange.take_over_response(),
        Err(RequestError::AlreadyCommitted)
    );
}

#[test]
fn response_head_machine_bounds_interim_chains_and_treats_upgrade_as_final() {
    let mut head = ResponseHeadMachine::new();
    assert!(!head.observe(103).unwrap());
    assert!(!head.observe(100).unwrap());
    assert!(head.observe(200).unwrap());

    let mut upgrade = ResponseHeadMachine::new();
    assert!(upgrade.observe(101).unwrap());

    let mut excessive = ResponseHeadMachine::new();
    for _ in 0..MAX_INFORMATIONAL_RESPONSES {
        assert!(!excessive.observe(100).unwrap());
    }
    assert_eq!(
        excessive.observe(100),
        Err(ParseError::TooManyInformational)
    );
}
