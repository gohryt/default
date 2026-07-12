use super::*;

fn completed_write() -> WriteProgress {
    let mut progress = WriteProgress::new();
    assert!(progress.begin_io());
    assert!(progress.complete());
    progress
}

#[test]
fn informational_responses_return_to_open_without_erasing_delivery() {
    let mut machine = ResponseMachine::new(true);
    machine.begin_informational().unwrap();
    machine.finish_informational(completed_write());

    assert_eq!(machine.phase(), ResponsePhase::Open);
    assert_eq!(machine.delivery(), DeliveryState::Started);
    assert!(machine.fallback_allowed());

    machine.begin_final().unwrap();
    machine.finish_final(completed_write());
    assert_eq!(machine.phase(), ResponsePhase::Complete);
    assert!(machine.disposition().is_reusable());
}

#[test]
fn streaming_requires_explicit_finish_to_earn_reuse() {
    for kind in [BodyKind::Fixed, BodyKind::Chunked] {
        let mut machine = ResponseMachine::new(true);
        machine.begin_final().unwrap();
        machine.start_stream(kind, completed_write());
        assert!(machine.disposition().must_close());
        assert!(!machine.fallback_allowed());

        machine.finish_stream(kind).unwrap();
        assert_eq!(machine.phase(), ResponsePhase::Complete);
        assert!(machine.disposition().is_reusable());
    }
}

#[test]
fn partial_failure_is_terminal_and_never_allows_fallback() {
    let mut progress = WriteProgress::new();
    assert!(progress.begin_io());
    assert!(progress.fail());

    let mut machine = ResponseMachine::new(true);
    machine.begin_final().unwrap();
    machine.fail(Some(progress));

    assert_eq!(machine.phase(), ResponsePhase::Failed);
    assert_eq!(machine.delivery(), DeliveryState::Started);
    assert!(machine.disposition().must_close());
    assert!(!machine.fallback_allowed());
    assert_eq!(machine.begin_final(), Err(ResponseError::AlreadyCommitted));
}

#[test]
fn takeover_is_terminal_for_http_connection_management() {
    let mut machine = ResponseMachine::new(true);
    machine.begin_upgrade().unwrap();
    assert_eq!(machine.phase(), ResponsePhase::WritingUpgrade);
    assert!(machine.disposition().must_close());
    machine.finish_upgrade(completed_write());
    assert_eq!(machine.phase(), ResponsePhase::TakenOver);
    assert!(machine.disposition().is_taken_over());
    assert!(!machine.fallback_allowed());
}

#[test]
fn partial_upgrade_head_never_completes_takeover() {
    let mut progress = WriteProgress::new();
    assert!(progress.begin_io());
    assert!(progress.fail());

    let mut machine = ResponseMachine::new(true);
    machine.begin_upgrade().unwrap();
    machine.fail(Some(progress));

    assert_eq!(machine.phase(), ResponsePhase::Failed);
    assert!(machine.disposition().must_close());
}
