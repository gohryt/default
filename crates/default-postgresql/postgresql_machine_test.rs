use super::*;

#[test]
fn connection_reuse_is_earned_at_ready_for_query() {
    let mut machine = ConnectionMachine::ready(TransactionStatus::Idle);
    assert_eq!(machine.transaction_status(), Some(TransactionStatus::Idle));
    assert!(machine.is_reusable());
    machine.begin(OperationKind::RowStream).unwrap();
    assert!(!machine.is_reusable());
    assert_eq!(machine.transaction_status(), None);
    machine
        .observe_ready(
            OperationKind::RowStream,
            TransactionStatus::InTransaction,
            false,
        )
        .unwrap();
    assert_eq!(
        machine.transaction_status(),
        Some(TransactionStatus::InTransaction)
    );
    assert!(!machine.is_reusable());
}

#[test]
fn a_dropped_active_operation_poisons_instead_of_claiming_ready() {
    let mut connection = ConnectionMachine::ready(TransactionStatus::Idle);
    connection.begin(OperationKind::CopyOut).unwrap();
    let mut stream = CopyOutMachine::new();
    stream.fail();
    connection.poison();
    assert!(!stream.is_complete());
    assert_eq!(connection.transaction_status(), None);
}

#[test]
fn pipeline_counts_only_fully_written_batches() {
    let mut pipeline = PipelineMachine::new();
    let after = pipeline.checked_pending_after(3).unwrap();
    assert_eq!(pipeline.pending(), 0);
    pipeline.begin_send(after);
    assert_eq!(pipeline.pending(), 0);
    assert!(!pipeline.is_open());
    pipeline.commit_send().unwrap();
    assert_eq!(pipeline.pending(), 3);
    assert_eq!(pipeline.finish_response().unwrap(), 2);
    pipeline.fail();
    assert_eq!(pipeline.pending(), 0);
    assert!(!pipeline.is_open());
}

#[test]
fn pipeline_failed_flush_never_guesses_a_response_count() {
    let mut pipeline = PipelineMachine::new();
    let after = pipeline.checked_pending_after(3).unwrap();
    pipeline.begin_send(after);
    pipeline.fail();
    assert_eq!(pipeline.pending(), 0);
    assert!(!pipeline.is_open());
}

#[test]
fn transaction_status_is_strict() {
    assert_eq!(TransactionStatus::parse(b'I'), Ok(TransactionStatus::Idle));
    assert_eq!(
        TransactionStatus::parse(b'T'),
        Ok(TransactionStatus::InTransaction)
    );
    assert_eq!(
        TransactionStatus::parse(b'E'),
        Ok(TransactionStatus::FailedTransaction)
    );
    assert_eq!(
        TransactionStatus::parse(b'X'),
        Err(ProtocolError::InvalidTransactionStatus(b'X'))
    );
}

#[test]
fn transaction_owner_has_one_terminal_transition() {
    let mut committed = TransactionMachine::new();
    committed.require_active().unwrap();
    committed.complete().unwrap();
    assert!(!committed.is_active());
    assert!(committed.require_active().is_err());
    assert!(committed.complete().is_err());

    let mut failed = TransactionMachine::new();
    failed.fail();
    assert!(!failed.is_active());
    assert!(failed.require_active().is_err());
}
