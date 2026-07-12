//! Streaming HTTP response and body.

use std::alloc::Allocator;

use default_contract::TerminalState;
use default_system::{Deadline, System};

use crate::{
    client_machine::{ClientExchangeMachine, ClientExchangePhase},
    conn::Connection,
    deadline::DeadlineNetwork,
    error::{HttpError, Result},
    message::Headers,
};

use super::{
    head::BODY_READ_CHUNK,
    share::{Client, ClientHandle, Share, Worker},
};

/// A response: status, headers, and a streaming body.
///
/// Read it to completion, explicitly [`discard`](Self::discard) it to regain synchronization, or
/// [`abort`](Self::abort) it locally. Dropping an incomplete response performs no I/O and closes
/// its connection. Ordinary body operations retain the request's one absolute exchange deadline;
/// conversion to typed SSE is the explicit long-lived-stream exception.
#[must_use = "an HTTP response must be read, discarded, or aborted"]
pub struct Response<A: Allocator + Clone, S: Share = Worker> {
    pub(crate) status: u16,
    pub(crate) reason: default_contract::String<A>,
    pub(crate) headers: Headers<A>,
    pub(crate) body: Body<A, S>,
}

impl<A: Allocator + Clone, S: Share> Response<A, S>
{
    /// The status code.
    pub fn status(&self) -> u16 {
        self.status
    }

    /// The reason phrase.
    pub fn reason(&self) -> &str {
        self.reason.as_str()
    }

    /// Whether the status is 2xx.
    pub fn is_success(&self) -> bool {
        (200..300).contains(&self.status)
    }

    /// The response headers.
    pub fn headers(&self) -> &Headers<A> {
        &self.headers
    }

    /// Whether the response body reached its normal HTTP framing boundary.
    ///
    /// This is distinct from a zero-length destination passed to [`read`](Self::read), which
    /// performs no I/O and does not advance the response.
    pub fn is_complete(&self) -> bool {
        self.body.is_complete()
    }

    /// Whether response processing is active, normally complete, or failed.
    pub fn terminal_state(&self) -> TerminalState {
        self.body.terminal_state()
    }

    /// Exact unread body bytes when the framing makes that value known.
    ///
    /// Fixed-length bodies return `Some(remaining)`, and a normally completed or empty body
    /// returns `Some(0)`. Chunked, close-delimited, and failed bodies return `None`.
    pub fn remaining(&self) -> Option<u64> {
        self.body.remaining()
    }

    /// Reads up to `out.len()` decoded body bytes (`0` = end).
    pub fn read(&mut self, system: &dyn System, out: &mut [u8]) -> Result<usize> {
        self.body.read(system, out)
    }

    pub(crate) fn read_with_deadline(
        &mut self,
        system: &dyn System,
        deadline: Deadline,
        phase: crate::TimeoutPhase,
        out: &mut [u8],
    ) -> Result<usize> {
        self.body.read_with_deadline(system, deadline, phase, out)
    }

    pub(crate) fn check_deadline(
        &self,
        system: &dyn System,
        deadline: Deadline,
        phase: crate::TimeoutPhase,
    ) -> Result<()> {
        crate::deadline::remaining(system, deadline, phase)
            .map(|_| ())
            .map_err(HttpError::from)
    }

    /// Explicitly drains the unread body through its HTTP framing boundary.
    ///
    /// This call performs body I/O. On success, a keep-alive connection is returned to the
    /// client pool when it is otherwise reusable.
    pub fn discard(mut self, system: &dyn System) -> Result<()> {
        self.body.discard(system)
    }

    pub(crate) fn discard_with_deadline(
        mut self,
        system: &dyn System,
        deadline: Deadline,
        phase: crate::TimeoutPhase,
    ) -> Result<()> {
        self.body.discard_with_deadline(system, deadline, phase)
    }

    /// Abandons an unread body locally and closes its connection without performing I/O.
    pub fn abort(mut self) {
        self.body.abort();
    }

    /// Reads the whole body into a `Vec` allocated with `allocator`.
    pub fn bytes_in<A2: Allocator>(
        &mut self,
        system: &dyn System,
        allocator: A2,
    ) -> Result<Vec<u8, A2>> {
        self.body.read_to_end_in(system, allocator)
    }

    /// Reads the whole body into `allocator` while enforcing an explicit byte limit.
    pub fn bytes_with_limit_in<A2: Allocator>(
        &mut self,
        system: &dyn System,
        limit: usize,
        allocator: A2,
    ) -> Result<Vec<u8, A2>> {
        self.body
            .read_to_end_with_limit_in(system, limit, allocator)
    }

    /// Reads the whole body as UTF-8 into `allocator`.
    pub fn text_in<A2: Allocator + Clone>(
        &mut self,
        system: &dyn System,
        allocator: A2,
    ) -> Result<default_contract::String<A2>> {
        let bytes = self.body.read_to_end_in(system, allocator.clone())?;
        match std::str::from_utf8(&bytes) {
            Ok(_) => Ok(default_contract::String::from_utf8_in(bytes).expect("validated UTF-8")),
            Err(_) => default_contract::String::try_from_utf8_lossy_in(&bytes, allocator)
                .map_err(|_| HttpError::AllocationFailed),
        }
    }

    /// Reads the body via `allocator`, then deserializes JSON.
    pub fn json_in<T: serde::de::DeserializeOwned, A2: Allocator>(
        &mut self,
        system: &dyn System,
        allocator: A2,
    ) -> Result<T> {
        let bytes = self.body.read_to_end_in(system, allocator)?;
        serde_json::from_slice(&bytes).map_err(|_| HttpError::Json)
    }
}

/// A streamed response body. [`read`](Self::read) pulls the next bytes; on end of body a
/// keep-alive connection is returned to the client's pool. Dropping a partially-read body
/// closes its connection (it cannot be safely reused).
pub(crate) struct Body<A: Allocator + Clone, S: Share> {
    pub(crate) deadline: Deadline,
    pub(crate) conn: Option<Connection<A>>,
    pub(crate) client: Client<A, S>,
    pub(crate) exchange: ClientExchangeMachine,
}

impl<A: Allocator + Clone, S: Share> Body<A, S>
{
    fn is_complete(&self) -> bool {
        self.terminal_state().is_complete()
    }

    fn terminal_state(&self) -> TerminalState {
        match self.exchange.phase() {
            ClientExchangePhase::Complete => TerminalState::Complete,
            ClientExchangePhase::Failed => TerminalState::Failed,
            _ => TerminalState::Active,
        }
    }

    fn remaining(&self) -> Option<u64> {
        match self.exchange.phase() {
            ClientExchangePhase::Complete => Some(0),
            ClientExchangePhase::ReadingBody => self
                .conn
                .as_ref()
                .and_then(Connection::response_body_size_hint),
            _ => None,
        }
    }

    /// Commits a framing boundary as soon as the inbound machine observes it. In particular, a
    /// fixed body completes on the final non-empty read; requiring a subsequent EOF probe would
    /// make an otherwise synchronized connection look incomplete to `Drop`.
    pub(crate) fn release_if_complete(&mut self) {
        let body_complete = self
            .conn
            .as_ref()
            .is_some_and(Connection::response_body_complete);
        if !body_complete {
            return;
        }

        if self.exchange.phase() == ClientExchangePhase::ReadingBody {
            let reusable = self.conn.as_ref().is_some_and(Connection::reusable);
            self.exchange.finish_response(reusable);
        }
        if self.exchange.phase() != ClientExchangePhase::Complete {
            return;
        }

        if let Some(conn) = self.conn.take()
            && self.exchange.disposition().is_reusable()
            && conn.reusable()
        {
            self.client.release(conn);
        }
    }

    /// Reads up to `out.len()` decoded body bytes; `0` = end of body.
    fn read(&mut self, system: &dyn System, out: &mut [u8]) -> Result<usize> {
        self.read_with_deadline(
            system,
            self.deadline,
            crate::TimeoutPhase::ResponseBody,
            out,
        )
    }

    fn read_with_deadline(
        &mut self,
        system: &dyn System,
        deadline: Deadline,
        phase: crate::TimeoutPhase,
        out: &mut [u8],
    ) -> Result<usize> {
        if out.is_empty() {
            return Ok(0);
        }
        if self.conn.is_none() {
            // A normally completed response has no transport operation left to time out. This
            // also preserves the conventional final EOF probe after the last non-empty read.
            return Ok(0);
        }
        if let Err(error) = crate::deadline::remaining(system, deadline, phase) {
            self.exchange.fail(None);
            self.conn.take();
            return Err(error.into());
        }
        let conn = self
            .conn
            .as_mut()
            .expect("an incomplete response owns its connection");
        let network = DeadlineNetwork::new(system, deadline, phase);
        let n = match conn.read_body(&network, out) {
            Ok(n) => n,
            Err(error) => {
                self.exchange.fail(None);
                self.conn.take();
                return Err(error);
            }
        };
        self.release_if_complete();
        Ok(n)
    }

    fn discard(&mut self, system: &dyn System) -> Result<()> {
        self.discard_with_deadline(system, self.deadline, crate::TimeoutPhase::ResponseBody)
    }

    fn discard_with_deadline(
        &mut self,
        system: &dyn System,
        deadline: Deadline,
        phase: crate::TimeoutPhase,
    ) -> Result<()> {
        let mut chunk = [0u8; BODY_READ_CHUNK];
        while !self.is_complete() {
            if self.read_with_deadline(system, deadline, phase, &mut chunk)? == 0 {
                return if self.is_complete() {
                    Ok(())
                } else {
                    Err(HttpError::UnexpectedEof)
                };
            }
        }
        Ok(())
    }

    fn abort(&mut self) {
        if self.exchange.phase() == ClientExchangePhase::ReadingBody {
            self.exchange.fail(None);
        }
        self.conn.take();
    }

    /// Reads the remaining body into a `Vec` using `allocator`.
    ///
    /// For a fixed body, the declared remainder is checked against the configured limit and
    /// reserved before body I/O. Unknown-length bodies reserve each output span before reading it.
    fn read_to_end_in<A2: Allocator>(
        &mut self,
        system: &dyn System,
        allocator: A2,
    ) -> Result<Vec<u8, A2>> {
        let limit = self.client.handle.max_response_body();
        self.read_to_end_with_limit_in(system, limit, allocator)
    }

    /// Reads the remaining body with an explicit byte budget. Allocation failure is reported
    /// before the next body read, leaving the response available for streaming or explicit retry
    /// with another allocator.
    fn read_to_end_with_limit_in<A2: Allocator>(
        &mut self,
        system: &dyn System,
        limit: usize,
        allocator: A2,
    ) -> Result<Vec<u8, A2>> {
        let mut out = Vec::new_in(allocator);
        if let Some(remaining) = self
            .conn
            .as_ref()
            .and_then(Connection::response_body_size_hint)
        {
            let remaining = usize::try_from(remaining).map_err(|_| HttpError::BodyTooLarge)?;
            if remaining > limit {
                return Err(HttpError::BodyTooLarge);
            }
            out.try_reserve_exact(remaining)
                .map_err(|_| HttpError::AllocationFailed)?;
        }
        let mut chunk = [0u8; BODY_READ_CHUNK];
        loop {
            let available = limit - out.len();
            if available == 0 {
                return if self.read(system, &mut chunk[..1])? == 0 {
                    Ok(out)
                } else {
                    Err(HttpError::BodyTooLarge)
                };
            }
            let read_length = available.min(chunk.len());
            if out.capacity() - out.len() < read_length {
                out.try_reserve(read_length)
                    .map_err(|_| HttpError::AllocationFailed)?;
            }
            let n = self.read(system, &mut chunk[..read_length])?;
            if n == 0 {
                return Ok(out);
            }
            out.extend_from_slice(&chunk[..n]);
        }
    }
}

impl<A: Allocator + Clone, S: Share> Drop for Body<A, S> {
    fn drop(&mut self) {
        if self.exchange.phase() == ClientExchangePhase::ReadingBody {
            self.exchange.fail(None);
        }
        if let Some(conn) = self.conn.take()
            && self.exchange.disposition().is_reusable()
            && conn.reusable()
        {
            self.client.release(conn);
        }
    }
}
