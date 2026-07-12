//! Pure PostgreSQL connection, query-stream, COPY, and pipeline transitions.

use default_contract::TerminalState;

use crate::ProtocolError;

/// Transaction state reported by the backend's `ReadyForQuery` synchronization message.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum TransactionStatus {
    /// No transaction block is active.
    Idle,
    /// A transaction block is active and accepts commands.
    InTransaction,
    /// A transaction block is active but failed; only rollback-class commands may recover it.
    FailedTransaction,
}

impl TransactionStatus {
    pub(crate) fn parse(byte: u8) -> Result<Self, ProtocolError> {
        match byte {
            b'I' => Ok(Self::Idle),
            b'T' => Ok(Self::InTransaction),
            b'E' => Ok(Self::FailedTransaction),
            _ => Err(ProtocolError::InvalidTransactionStatus(byte)),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OperationKind {
    BufferedQuery,
    ExtendedQuery,
    RowStream,
    CopyIn,
    CopyOut,
    Pipeline,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ConnectionPhase {
    Ready,
    Busy(OperationKind),
    Poisoned,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ConnectionMachine {
    phase: ConnectionPhase,
    transaction: TransactionStatus,
}

impl ConnectionMachine {
    pub(crate) const fn ready(transaction: TransactionStatus) -> Self {
        Self {
            phase: ConnectionPhase::Ready,
            transaction,
        }
    }

    pub(crate) const fn is_reusable(self) -> bool {
        matches!(self.phase, ConnectionPhase::Ready)
            && matches!(self.transaction, TransactionStatus::Idle)
    }

    pub(crate) const fn transaction_status(self) -> Option<TransactionStatus> {
        if matches!(self.phase, ConnectionPhase::Ready) {
            Some(self.transaction)
        } else {
            None
        }
    }

    pub(crate) fn begin(&mut self, operation: OperationKind) -> Result<(), ProtocolError> {
        if !matches!(self.phase, ConnectionPhase::Ready) {
            return Err(ProtocolError::Message(
                "connection is not ready for a PostgreSQL operation",
            ));
        }
        self.phase = ConnectionPhase::Busy(operation);
        Ok(())
    }

    pub(crate) fn require(&self, operation: OperationKind) -> Result<(), ProtocolError> {
        if self.phase == ConnectionPhase::Busy(operation) {
            Ok(())
        } else {
            Err(ProtocolError::Message(
                "PostgreSQL operation is not active on this connection",
            ))
        }
    }

    pub(crate) fn observe_ready(
        &mut self,
        operation: OperationKind,
        transaction: TransactionStatus,
        remain_busy: bool,
    ) -> Result<(), ProtocolError> {
        self.require(operation)?;
        self.transaction = transaction;
        self.phase = if remain_busy {
            ConnectionPhase::Busy(operation)
        } else {
            ConnectionPhase::Ready
        };
        Ok(())
    }

    pub(crate) fn poison(&mut self) {
        self.phase = ConnectionPhase::Poisoned;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StreamPhase {
    Active,
    Complete,
    Failed,
}

macro_rules! stream_machine {
    ($name:ident) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub(crate) struct $name {
            phase: StreamPhase,
        }

        impl $name {
            pub(crate) const fn new() -> Self {
                Self {
                    phase: StreamPhase::Active,
                }
            }

            pub(crate) const fn is_active(self) -> bool {
                matches!(self.phase, StreamPhase::Active)
            }

            pub(crate) const fn is_complete(self) -> bool {
                matches!(self.phase, StreamPhase::Complete)
            }

            pub(crate) const fn terminal_state(self) -> TerminalState {
                match self.phase {
                    StreamPhase::Active => TerminalState::Active,
                    StreamPhase::Complete => TerminalState::Complete,
                    StreamPhase::Failed => TerminalState::Failed,
                }
            }

            pub(crate) fn require_active(self) -> Result<(), ProtocolError> {
                if self.is_active() {
                    Ok(())
                } else {
                    Err(ProtocolError::Message(
                        "PostgreSQL stream is no longer active",
                    ))
                }
            }

            pub(crate) fn complete(&mut self) -> Result<(), ProtocolError> {
                self.require_active()?;
                self.phase = StreamPhase::Complete;
                Ok(())
            }

            pub(crate) fn fail(&mut self) {
                if self.is_active() {
                    self.phase = StreamPhase::Failed;
                }
            }
        }
    };
}

stream_machine!(QueryStreamMachine);
stream_machine!(CopyOutMachine);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TransactionPhase {
    Active,
    Complete,
    Failed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TransactionMachine {
    phase: TransactionPhase,
}

impl TransactionMachine {
    pub(crate) const fn new() -> Self {
        Self {
            phase: TransactionPhase::Active,
        }
    }

    pub(crate) const fn is_active(self) -> bool {
        matches!(self.phase, TransactionPhase::Active)
    }

    pub(crate) fn require_active(self) -> Result<(), ProtocolError> {
        if self.is_active() {
            Ok(())
        } else {
            Err(ProtocolError::Message(
                "PostgreSQL transaction is no longer active",
            ))
        }
    }

    pub(crate) fn complete(&mut self) -> Result<(), ProtocolError> {
        self.require_active()?;
        self.phase = TransactionPhase::Complete;
        Ok(())
    }

    pub(crate) fn fail(&mut self) {
        if self.is_active() {
            self.phase = TransactionPhase::Failed;
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CopyInPhase {
    Writing,
    AwaitingReady,
    Complete,
    Failed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CopyInMachine {
    phase: CopyInPhase,
}

impl CopyInMachine {
    pub(crate) const fn new() -> Self {
        Self {
            phase: CopyInPhase::Writing,
        }
    }

    pub(crate) const fn phase(self) -> CopyInPhase {
        self.phase
    }

    pub(crate) fn require_writing(self) -> Result<(), ProtocolError> {
        if matches!(self.phase, CopyInPhase::Writing) {
            Ok(())
        } else {
            Err(ProtocolError::Message("COPY IN is already finishing"))
        }
    }

    pub(crate) fn await_ready(&mut self) -> Result<(), ProtocolError> {
        self.require_writing()?;
        self.phase = CopyInPhase::AwaitingReady;
        Ok(())
    }

    pub(crate) fn complete(&mut self) -> Result<(), ProtocolError> {
        if !matches!(self.phase, CopyInPhase::AwaitingReady) {
            return Err(ProtocolError::Message(
                "COPY IN did not reach ReadyForQuery",
            ));
        }
        self.phase = CopyInPhase::Complete;
        Ok(())
    }

    pub(crate) fn fail(&mut self) {
        if !matches!(self.phase, CopyInPhase::Complete) {
            self.phase = CopyInPhase::Failed;
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PipelinePhase {
    Open,
    Flushing(usize),
    Failed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PipelineMachine {
    phase: PipelinePhase,
    pending: usize,
}

impl PipelineMachine {
    pub(crate) const fn new() -> Self {
        Self {
            phase: PipelinePhase::Open,
            pending: 0,
        }
    }

    pub(crate) const fn pending(self) -> usize {
        self.pending
    }

    pub(crate) const fn is_open(self) -> bool {
        matches!(self.phase, PipelinePhase::Open)
    }

    pub(crate) const fn has_unfinished_work(self) -> bool {
        matches!(self.phase, PipelinePhase::Flushing(_))
            || matches!(self.phase, PipelinePhase::Open) && self.pending != 0
    }

    pub(crate) fn checked_pending_after(self, additional: usize) -> Result<usize, ProtocolError> {
        if !self.is_open() {
            return Err(ProtocolError::Message("PostgreSQL pipeline has failed"));
        }
        self.pending
            .checked_add(additional)
            .ok_or(ProtocolError::Message("too many pending pipeline queries"))
    }

    pub(crate) fn begin_send(&mut self, pending: usize) {
        debug_assert!(self.is_open());
        debug_assert!(pending >= self.pending);
        self.phase = PipelinePhase::Flushing(pending);
    }

    pub(crate) fn commit_send(&mut self) -> Result<(), ProtocolError> {
        let PipelinePhase::Flushing(pending) = self.phase else {
            return Err(ProtocolError::Message(
                "PostgreSQL pipeline has no flushing batch",
            ));
        };
        self.pending = pending;
        self.phase = PipelinePhase::Open;
        Ok(())
    }

    pub(crate) fn finish_response(&mut self) -> Result<usize, ProtocolError> {
        if !self.is_open() || self.pending == 0 {
            return Err(ProtocolError::Message(
                "PostgreSQL pipeline has no pending response",
            ));
        }
        self.pending -= 1;
        Ok(self.pending)
    }

    pub(crate) fn fail(&mut self) {
        self.phase = PipelinePhase::Failed;
        self.pending = 0;
    }
}

#[cfg(test)]
#[path = "postgresql_machine_test.rs"]
mod postgresql_machine_test;
