//! Pure HTTP client exchange transitions and retry policy.

use default_contract::{DeliveryState, SessionDisposition, WriteProgress};

use crate::{ParseError, RequestError};

const MAX_INFORMATIONAL_RESPONSES: usize = 16;

/// Wire framing selected for a streaming client request body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum RequestWriterKind {
    /// A declared `Content-Length` delimits the request body.
    Fixed,
    /// HTTP/1.1 chunk framing delimits the request body.
    Chunked,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ClientExchangePhase {
    Open,
    WritingRequest,
    Streaming(RequestWriterKind),
    ReadingFinalHead,
    ReadingBody,
    Complete,
    TakenOver,
    Failed,
}

/// State for one request/final-response exchange.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ClientExchangeMachine {
    phase: ClientExchangePhase,
    delivery: DeliveryState,
    disposition: SessionDisposition,
    replayable: bool,
}

impl ClientExchangeMachine {
    pub(crate) const fn buffered() -> Self {
        Self::new(true)
    }

    pub(crate) const fn streaming() -> Self {
        Self::new(false)
    }

    const fn new(replayable: bool) -> Self {
        Self {
            phase: ClientExchangePhase::Open,
            delivery: DeliveryState::NotStarted,
            disposition: SessionDisposition::Close,
            replayable,
        }
    }

    pub(crate) const fn phase(self) -> ClientExchangePhase {
        self.phase
    }

    #[cfg(test)]
    pub(crate) const fn delivery(self) -> DeliveryState {
        self.delivery
    }

    pub(crate) const fn disposition(self) -> SessionDisposition {
        self.disposition
    }

    pub(crate) fn begin_request(&mut self) -> Result<(), RequestError> {
        if self.phase != ClientExchangePhase::Open {
            return Err(RequestError::AlreadyCommitted);
        }
        self.phase = ClientExchangePhase::WritingRequest;
        Ok(())
    }

    pub(crate) fn finish_buffered_request(
        &mut self,
        progress: WriteProgress,
    ) -> Result<(), RequestError> {
        if self.phase != ClientExchangePhase::WritingRequest {
            return Err(RequestError::AlreadyCommitted);
        }
        debug_assert!(progress.terminal_state().is_complete());
        self.delivery = DeliveryState::Complete;
        self.phase = ClientExchangePhase::ReadingFinalHead;
        Ok(())
    }

    pub(crate) fn start_stream(
        &mut self,
        kind: RequestWriterKind,
        progress: WriteProgress,
    ) -> Result<(), RequestError> {
        if self.phase != ClientExchangePhase::WritingRequest {
            return Err(RequestError::AlreadyCommitted);
        }
        debug_assert!(progress.terminal_state().is_complete());
        self.delivery = DeliveryState::Started;
        self.phase = ClientExchangePhase::Streaming(kind);
        Ok(())
    }

    pub(crate) fn require_stream(&self, kind: RequestWriterKind) -> Result<(), RequestError> {
        if self.phase == ClientExchangePhase::Streaming(kind) {
            Ok(())
        } else {
            Err(RequestError::AlreadyCommitted)
        }
    }

    pub(crate) fn finish_stream(&mut self, kind: RequestWriterKind) -> Result<(), RequestError> {
        self.require_stream(kind)?;
        self.delivery = DeliveryState::Complete;
        self.phase = ClientExchangePhase::ReadingFinalHead;
        Ok(())
    }

    pub(crate) fn receive_final_head(&mut self, body_complete: bool, reusable: bool) {
        debug_assert_eq!(self.phase, ClientExchangePhase::ReadingFinalHead);
        if body_complete {
            self.phase = ClientExchangePhase::Complete;
            self.disposition = if reusable {
                SessionDisposition::Reusable
            } else {
                SessionDisposition::Close
            };
        } else {
            self.phase = ClientExchangePhase::ReadingBody;
        }
    }

    pub(crate) fn finish_response(&mut self, reusable: bool) {
        debug_assert_eq!(self.phase, ClientExchangePhase::ReadingBody);
        self.phase = ClientExchangePhase::Complete;
        self.disposition = if reusable {
            SessionDisposition::Reusable
        } else {
            SessionDisposition::Close
        };
    }

    pub(crate) fn take_over_response(&mut self) -> Result<(), RequestError> {
        if self.phase != ClientExchangePhase::ReadingFinalHead {
            return Err(RequestError::AlreadyCommitted);
        }
        self.phase = ClientExchangePhase::TakenOver;
        self.disposition = SessionDisposition::TakenOver;
        Ok(())
    }

    pub(crate) fn fail(&mut self, progress: Option<WriteProgress>) {
        if matches!(
            self.phase,
            ClientExchangePhase::Complete
                | ClientExchangePhase::TakenOver
                | ClientExchangePhase::Failed
        ) {
            return;
        }
        if self.delivery != DeliveryState::Complete
            && (self.delivery.may_have_reached_peer()
                || progress.is_some_and(|progress| progress.delivery().may_have_reached_peer()))
        {
            self.delivery = DeliveryState::Started;
        }
        self.phase = ClientExchangePhase::Failed;
        self.disposition = SessionDisposition::Close;
    }

    /// A pooled exchange may be attempted once more only when peer-visible work is safe to
    /// repeat. Before any I/O, replayability is irrelevant; after it starts, both an owned body
    /// and an idempotent method are required.
    pub(crate) const fn retry_allowed(
        self,
        from_pool: bool,
        already_retried: bool,
        method_idempotent: bool,
    ) -> bool {
        from_pool
            && !already_retried
            && (!self.delivery.may_have_reached_peer() || (self.replayable && method_idempotent))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResponseHeadPhase {
    Reading,
    Informational,
    Final,
    Failed,
}

/// State for a bounded informational-response chain followed by one final head.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ResponseHeadMachine {
    phase: ResponseHeadPhase,
    informational: usize,
}

impl ResponseHeadMachine {
    pub(crate) const fn new() -> Self {
        Self {
            phase: ResponseHeadPhase::Reading,
            informational: 0,
        }
    }

    /// Returns `true` for the final head. Status 101 is final because it switches protocols.
    pub(crate) fn observe(&mut self, status: u16) -> Result<bool, ParseError> {
        if !matches!(
            self.phase,
            ResponseHeadPhase::Reading | ResponseHeadPhase::Informational
        ) {
            self.phase = ResponseHeadPhase::Failed;
            return Err(ParseError::Malformed);
        }
        if (100..200).contains(&status) && status != 101 {
            if self.informational == MAX_INFORMATIONAL_RESPONSES {
                self.phase = ResponseHeadPhase::Failed;
                return Err(ParseError::TooManyInformational);
            }
            self.informational += 1;
            self.phase = ResponseHeadPhase::Informational;
            return Ok(false);
        }
        self.phase = ResponseHeadPhase::Final;
        Ok(true)
    }
}

#[cfg(test)]
#[path = "client_machine_test.rs"]
mod client_machine_test;
