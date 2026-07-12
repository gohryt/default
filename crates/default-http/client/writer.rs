//! Streaming request body writer.

use std::alloc::Allocator;

use default_contract::TerminalState;
use default_system::{Deadline, System};

use crate::{
    client_machine::{ClientExchangeMachine, ClientExchangePhase, RequestWriterKind},
    conn::{Connection, WriteFailure},
    deadline::DeadlineNetwork,
    error::{HttpError, Result},
    message::Method,
    outbound_body_machine::OutboundBodyMachine,
};

use super::{
    head::request_body_error,
    response::Response,
    share::{Client, Share, Worker},
};

/// A non-replayable streaming HTTP request body.
///
/// `write` lends caller bytes directly to the transport. Fixed writers enforce their declared
/// length before I/O; chunked writers add framing around every non-empty write. Dropping an
/// unfinished writer closes the owned connection without sending a terminator or draining input.
/// Every write and `finish` uses the absolute deadline selected by `start_fixed`/`start_chunked`;
/// application pauses and partial transport progress cannot restart it.
#[must_use = "a streaming HTTP request must be explicitly finished or aborted"]
pub struct RequestWriter<A: Allocator + Clone, S: Share = Worker> {
    pub(crate) deadline: Deadline,
    pub(crate) client: Client<A, S>,
    pub(crate) conn: Option<Connection<A>>,
    pub(crate) method: Method,
    pub(crate) kind: RequestWriterKind,
    pub(crate) body: OutboundBodyMachine,
    pub(crate) exchange: ClientExchangeMachine,
}

impl<A: Allocator + Clone, S: Share> RequestWriter<A, S>
{
    /// The selected request-body framing.
    pub const fn kind(&self) -> RequestWriterKind {
        self.kind
    }

    /// Bytes still required for fixed framing, or `None` for chunked framing.
    pub const fn remaining(&self) -> Option<u64> {
        self.body.remaining()
    }

    /// Whether this live writer can still make progress or a prior write failed terminally.
    pub const fn terminal_state(&self) -> TerminalState {
        match self.exchange.phase() {
            ClientExchangePhase::Complete | ClientExchangePhase::TakenOver => {
                TerminalState::Complete
            }
            ClientExchangePhase::Failed => TerminalState::Failed,
            _ => TerminalState::Active,
        }
    }

    /// Writes body bytes. An empty chunk is a no-op; only [`finish`](Self::finish) writes the
    /// terminating chunk.
    pub fn write(&mut self, system: &dyn System, bytes: &[u8]) -> Result<()> {
        self.exchange
            .require_stream(self.kind)
            .map_err(HttpError::from)?;
        let length = self
            .body
            .validate_write(bytes.len())
            .map_err(request_body_error)?;
        if bytes.is_empty() {
            return Ok(());
        }

        let network =
            DeadlineNetwork::new(system, self.deadline, crate::TimeoutPhase::RequestWrite);
        let attempt = match self.kind {
            RequestWriterKind::Fixed => self
                .conn
                .as_mut()
                .expect("a live request writer owns its connection")
                .write_parts(&network, &[bytes]),
            RequestWriterKind::Chunked => {
                let mut hex = [0u8; 32];
                let mut cursor = std::io::Cursor::new(&mut hex[..]);
                use std::io::Write;
                write!(&mut cursor, "{:X}\r\n", bytes.len())
                    .expect("a usize hexadecimal value fits the stack framing buffer");
                let prefix = cursor.position() as usize;
                self.conn
                    .as_mut()
                    .expect("a live request writer owns its connection")
                    .write_parts(&network, &[&hex[..prefix], bytes, b"\r\n"])
            }
        };
        match attempt {
            Ok(_) => {
                self.body.commit_write(length);
                Ok(())
            }
            Err(failure) => Err(self.fail_write(failure)),
        }
    }

    /// Completes request framing, reads through any informational responses, and returns the
    /// final streaming response.
    pub fn finish(mut self, system: &dyn System) -> Result<Response<A, S>> {
        self.exchange
            .require_stream(self.kind)
            .map_err(HttpError::from)?;
        if self.kind == RequestWriterKind::Chunked {
            let network =
                DeadlineNetwork::new(system, self.deadline, crate::TimeoutPhase::RequestWrite);
            let attempt = self
                .conn
                .as_mut()
                .expect("a live request writer owns its connection")
                .write_parts(&network, &[b"0\r\n\r\n"]);
            if let Err(failure) = attempt {
                return Err(self.fail_write(failure));
            }
        }
        if let Err(error) = self.body.finish() {
            self.body.fail();
            self.exchange.fail(None);
            self.conn.take();
            return Err(request_body_error(error));
        }
        self.exchange
            .finish_stream(self.kind)
            .map_err(HttpError::from)?;

        let mut conn = self
            .conn
            .take()
            .expect("a live request writer owns its connection");
        let network =
            DeadlineNetwork::new(system, self.deadline, crate::TimeoutPhase::ResponseHead);
        let (status, reason, headers) = match conn.read_head(&network, self.method) {
            Ok(response) => response,
            Err(error) => {
                self.exchange.fail(None);
                return Err(error);
            }
        };
        Ok(self
            .client
            .response(self.deadline, conn, self.exchange, status, reason, headers))
    }

    /// Aborts locally and closes the connection. No bytes are written by this call or by `Drop`.
    pub fn abort(mut self) {
        self.body.fail();
        self.exchange.fail(None);
        self.conn.take();
    }

    fn fail_write(&mut self, failure: WriteFailure) -> HttpError {
        self.body.fail();
        self.exchange.fail(Some(failure.progress));
        self.conn.take();
        failure.error.into()
    }
}

impl<A: Allocator + Clone, S: Share> Drop for RequestWriter<A, S> {
    fn drop(&mut self) {
        if self.conn.is_some() {
            self.body.fail();
            self.exchange.fail(None);
            self.conn.take();
        }
    }
}
