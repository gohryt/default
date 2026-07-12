//! Pure server-response state transitions.

use default_contract::{DeliveryState, SessionDisposition, TerminalState, WriteProgress};

use crate::ResponseError;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BodyKind {
    Fixed,
    Chunked,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ResponsePhase {
    Open,
    WritingInformational,
    WritingFinal,
    WritingUpgrade,
    Streaming(BodyKind),
    Complete,
    TakenOver,
    Failed,
}

/// State for one request's server response.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ResponseMachine {
    phase: ResponsePhase,
    delivery: DeliveryState,
    disposition: SessionDisposition,
    request_keep_alive: bool,
}

impl ResponseMachine {
    pub(crate) const fn new(request_keep_alive: bool) -> Self {
        Self {
            phase: ResponsePhase::Open,
            delivery: DeliveryState::NotStarted,
            disposition: SessionDisposition::Close,
            request_keep_alive,
        }
    }

    pub(crate) const fn phase(self) -> ResponsePhase {
        self.phase
    }

    #[cfg(test)]
    pub(crate) const fn delivery(self) -> DeliveryState {
        self.delivery
    }

    pub(crate) const fn disposition(self) -> SessionDisposition {
        self.disposition
    }

    pub(crate) const fn terminal_state(self) -> TerminalState {
        match self.phase {
            ResponsePhase::Complete | ResponsePhase::TakenOver => TerminalState::Complete,
            ResponsePhase::Failed => TerminalState::Failed,
            _ => TerminalState::Active,
        }
    }

    pub(crate) const fn request_keep_alive(self) -> bool {
        self.request_keep_alive
    }

    pub(crate) fn force_close(&mut self) {
        self.request_keep_alive = false;
        self.disposition = SessionDisposition::Close;
    }

    pub(crate) const fn fallback_allowed(self) -> bool {
        matches!(self.phase, ResponsePhase::Open)
    }

    fn require_open(&self) -> Result<(), ResponseError> {
        if self.fallback_allowed() {
            Ok(())
        } else {
            Err(ResponseError::AlreadyCommitted)
        }
    }

    pub(crate) fn begin_informational(&mut self) -> Result<(), ResponseError> {
        self.require_open()?;
        self.phase = ResponsePhase::WritingInformational;
        Ok(())
    }

    pub(crate) fn finish_informational(&mut self, progress: WriteProgress) {
        debug_assert_eq!(self.phase, ResponsePhase::WritingInformational);
        debug_assert!(progress.terminal_state().is_complete());
        self.delivery = DeliveryState::Started;
        self.phase = ResponsePhase::Open;
    }

    pub(crate) fn begin_final(&mut self) -> Result<(), ResponseError> {
        self.require_open()?;
        self.phase = ResponsePhase::WritingFinal;
        Ok(())
    }

    pub(crate) fn finish_final(&mut self, progress: WriteProgress) {
        debug_assert_eq!(self.phase, ResponsePhase::WritingFinal);
        debug_assert!(progress.terminal_state().is_complete());
        self.delivery = DeliveryState::Complete;
        self.phase = ResponsePhase::Complete;
        self.disposition = if self.request_keep_alive {
            SessionDisposition::Reusable
        } else {
            SessionDisposition::Close
        };
    }

    pub(crate) fn start_stream(&mut self, kind: BodyKind, progress: WriteProgress) {
        debug_assert_eq!(self.phase, ResponsePhase::WritingFinal);
        debug_assert!(progress.terminal_state().is_complete());
        self.delivery = DeliveryState::Started;
        self.phase = ResponsePhase::Streaming(kind);
    }

    pub(crate) fn require_stream(&self, kind: BodyKind) -> Result<(), ResponseError> {
        if self.phase == ResponsePhase::Streaming(kind) {
            Ok(())
        } else {
            Err(ResponseError::AlreadyCommitted)
        }
    }

    pub(crate) fn finish_stream(&mut self, kind: BodyKind) -> Result<(), ResponseError> {
        self.require_stream(kind)?;
        self.delivery = DeliveryState::Complete;
        self.phase = ResponsePhase::Complete;
        self.disposition = if self.request_keep_alive {
            SessionDisposition::Reusable
        } else {
            SessionDisposition::Close
        };
        Ok(())
    }

    pub(crate) fn fail(&mut self, progress: Option<WriteProgress>) {
        if matches!(
            self.phase,
            ResponsePhase::Complete | ResponsePhase::TakenOver
        ) {
            return;
        }
        if self.delivery.may_have_reached_peer()
            || progress.is_some_and(|progress| progress.delivery().may_have_reached_peer())
        {
            self.delivery = DeliveryState::Started;
        }
        self.phase = ResponsePhase::Failed;
        self.disposition = SessionDisposition::Close;
    }

    pub(crate) fn begin_upgrade(&mut self) -> Result<(), ResponseError> {
        self.require_open()?;
        self.phase = ResponsePhase::WritingUpgrade;
        Ok(())
    }

    pub(crate) fn finish_upgrade(&mut self, progress: WriteProgress) {
        debug_assert_eq!(self.phase, ResponsePhase::WritingUpgrade);
        debug_assert!(progress.terminal_state().is_complete());
        self.delivery = DeliveryState::Complete;
        self.phase = ResponsePhase::TakenOver;
        self.disposition = SessionDisposition::TakenOver;
    }
}

#[cfg(test)]
#[path = "server_machine_test.rs"]
mod server_machine_test;
