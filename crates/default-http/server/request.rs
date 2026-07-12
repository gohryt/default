//! Internal server module — see parent [`crate::server`] docs.

use std::{
    alloc::Allocator,
    cell::Cell,
};

use default_contract::{
    TerminalState,
};

use crate::{
    error::{HttpError, ParseError, Result, TimeoutPhase},
    inbound_body_machine::{
        ChunkPhase, InboundBodyMachine, InboundBodyPhase, RequestBodyKind, parse_chunk_size,
        validate_trailer,
    },
    message::Method,
};

use crate::server::constants::*;
use crate::server::write::has_token;

use crate::server::io::{RequestBodySource, timeout_or_system};

/// Fixed-length and chunked framing share the same API. Reads consume at most the current
/// body's bytes and preserve pipelined bytes for the next request. Reading to completion or
/// calling [`discard`](Self::discard) earns request-side synchronization; dropping an incomplete
/// body performs no I/O and forces the connection closed.
#[must_use = "an unread request body prevents keep-alive reuse"]
/// A decoded, lending reader for one inbound request body.
pub struct RequestBody<'a> {
    pub(crate) source: &'a mut dyn RequestBodySource,
    pub(crate) machine: &'a Cell<InboundBodyMachine>,
    pub(crate) kind: RequestBodyKind,
    pub(crate) content_length: Option<u64>,
    pub(crate) timeout_phase: TimeoutPhase,
    pub(crate) trailer_bytes: usize,
    pub(crate) trailer_fields: usize,
}

impl RequestBody<'_> {
    /// Framing selected from the validated request head.
    pub const fn kind(&self) -> RequestBodyKind {
        self.kind
    }

    /// Declared `Content-Length`, or `None` for a chunked body.
    pub const fn content_length(&self) -> Option<u64> {
        self.content_length
    }

    /// Whether framing declares no body at all.
    pub const fn is_empty(&self) -> bool {
        matches!(self.kind, RequestBodyKind::Empty)
    }

    /// Remaining decoded bytes when known exactly.
    pub fn remaining(&self) -> Option<u64> {
        self.machine.get().size_hint()
    }

    /// Whether the body reached its framing synchronization boundary.
    pub fn is_complete(&self) -> bool {
        self.machine.get().is_complete()
    }

    /// Whether request-body processing is active, normally complete, or failed.
    pub fn terminal_state(&self) -> TerminalState {
        let machine = self.machine.get();
        if machine.is_complete() {
            TerminalState::Complete
        } else if machine.is_failed() {
            TerminalState::Failed
        } else {
            TerminalState::Active
        }
    }

    /// Reads decoded body bytes without crossing into the next pipelined request.
    pub fn read(&mut self, output: &mut [u8]) -> Result<usize> {
        if output.is_empty() {
            return Ok(0);
        }
        loop {
            let state = self.machine.get();
            if state.is_complete() {
                return Ok(0);
            }
            if state.is_failed() {
                return Err(HttpError::Parse(ParseError::Malformed));
            }

            match state.phase() {
                InboundBodyPhase::Empty | InboundBodyPhase::Complete => return Ok(0),
                InboundBodyPhase::Fixed { .. }
                | InboundBodyPhase::Chunked {
                    phase: ChunkPhase::Data,
                    ..
                } => {
                    let limit = state.readable(output.len()).map_err(HttpError::Parse)?;
                    debug_assert!(limit > 0);
                    let count = match self.source.read(&mut output[..limit]) {
                        Ok(0) => return self.fail(HttpError::UnexpectedEof),
                        Ok(count) if count <= limit => count,
                        Ok(_) => {
                            return self.fail(HttpError::System(std::io::Error::from(
                                std::io::ErrorKind::InvalidData,
                            )));
                        }
                        Err(error) => {
                            let phase = self.timeout_phase;
                            return self.fail(timeout_or_system(error, phase));
                        }
                    };
                    let mut state = self.machine.get();
                    if let Err(error) = state.commit_read(count) {
                        return self.fail(HttpError::Parse(error));
                    }
                    self.machine.set(state);
                    return Ok(count);
                }
                InboundBodyPhase::Chunked {
                    phase: ChunkPhase::Size,
                    ..
                } => {
                    let mut line = [0u8; CHUNK_LINE_MAX];
                    let length = self.read_crlf_line(&mut line)?;
                    let size = match parse_chunk_size(&line[..length]).map_err(HttpError::Parse) {
                        Ok(size) => size,
                        Err(error) => return self.fail(error),
                    };
                    let mut state = self.machine.get();
                    if let Err(error) = state.begin_chunk(size) {
                        return self.fail(HttpError::Parse(error));
                    }
                    self.machine.set(state);
                }
                InboundBodyPhase::Chunked {
                    phase: ChunkPhase::DataEnd,
                    ..
                } => {
                    let mut line_end = [0u8; 2];
                    if self.read_crlf_line(&mut line_end)? != 0 {
                        return self.fail(HttpError::Parse(ParseError::InvalidChunk));
                    }
                    let mut state = self.machine.get();
                    if let Err(error) = state.finish_data_end() {
                        return self.fail(HttpError::Parse(error));
                    }
                    self.machine.set(state);
                }
                InboundBodyPhase::Chunked {
                    phase: ChunkPhase::Trailers,
                    ..
                } => {
                    if self.read_chunked_trailer()? {
                        return Ok(0);
                    }
                }
                InboundBodyPhase::Failed => {
                    return Err(HttpError::Parse(ParseError::Malformed));
                }
                InboundBodyPhase::UntilClose => {
                    return self.fail(HttpError::Parse(ParseError::Malformed));
                }
            }
        }
    }

    /// Advances one chunked trailer field. Keeping the maximum-size trailer buffer in a separate
    /// frame prevents every fixed-length `read` from reserving another 8 KiB of coroutine stack.
    #[inline(never)]
    fn read_chunked_trailer(&mut self) -> Result<bool> {
        let mut line = [0u8; TRAILER_LINE_MAX];
        let length = self.read_crlf_line(&mut line)?;
        self.trailer_bytes = match self.trailer_bytes.checked_add(length + 2) {
            Some(total) => total,
            None => return self.fail(HttpError::Parse(ParseError::HeadTooLarge)),
        };
        if self.trailer_bytes > TRAILERS_MAX {
            return self.fail(HttpError::Parse(ParseError::HeadTooLarge));
        }
        if length == 0 {
            let mut state = self.machine.get();
            if let Err(error) = state.finish_trailers() {
                return self.fail(HttpError::Parse(error));
            }
            self.machine.set(state);
            return Ok(true);
        }
        self.trailer_fields = match self.trailer_fields.checked_add(1) {
            Some(total) => total,
            None => return self.fail(HttpError::Parse(ParseError::TooManyHeaders)),
        };
        if self.trailer_fields > MAX_HEADERS {
            return self.fail(HttpError::Parse(ParseError::TooManyHeaders));
        }
        if let Err(error) = validate_trailer(&line[..length]) {
            return self.fail(HttpError::Parse(error));
        }
        Ok(false)
    }

    /// Fills `output` with decoded body bytes or reports a truncated/short body.
    pub fn read_exact(&mut self, mut output: &mut [u8]) -> Result<()> {
        while !output.is_empty() {
            let count = self.read(output)?;
            if count == 0 {
                return Err(HttpError::UnexpectedEof);
            }
            output = &mut output[count..];
        }
        Ok(())
    }

    /// Reads and discards every remaining decoded byte. This is explicit network I/O.
    pub fn discard(&mut self) -> Result<()> {
        let mut scratch = [0u8; 8 * 1024];
        while self.read(&mut scratch)? != 0 {}
        Ok(())
    }

    /// Abandons the request body locally without reading from the transport.
    pub fn abort(&mut self) {
        let mut state = self.machine.get();
        state.fail();
        self.machine.set(state);
    }

    /// Buffers the complete decoded body in the caller-selected allocator.
    ///
    /// The returned vector owns its storage. Allocation failure is reported before the next
    /// body read, so callers may still explicitly [`discard`](Self::discard) the remainder.
    pub fn read_to_end_in<A: Allocator + Clone>(&mut self, allocator: A) -> Result<Vec<u8, A>> {
        let mut output = Vec::new_in(allocator);
        if let Some(remaining) = self.remaining() {
            let remaining = usize::try_from(remaining).map_err(|_| HttpError::BodyTooLarge)?;
            output
                .try_reserve_exact(remaining)
                .map_err(|_| HttpError::AllocationFailed)?;
        }
        let mut scratch = [0u8; 8 * 1024];
        loop {
            if self.is_complete() {
                return Ok(output);
            }
            let reserve = match self.remaining() {
                Some(remaining) => usize::try_from(remaining)
                    .unwrap_or(usize::MAX)
                    .min(scratch.len()),
                None => scratch.len(),
            };
            if output.capacity() - output.len() < reserve {
                output
                    .try_reserve(reserve)
                    .map_err(|_| HttpError::AllocationFailed)?;
            }
            let count = self.read(&mut scratch)?;
            if count == 0 {
                return Ok(output);
            }
            output.extend_from_slice(&scratch[..count]);
        }
    }

    fn read_crlf_line(&mut self, output: &mut [u8]) -> Result<usize> {
        let mut used = 0usize;
        loop {
            if self.source.buffered().is_empty() {
                match self.source.fill() {
                    Ok(0) => return self.fail(HttpError::UnexpectedEof),
                    Ok(_) => {}
                    Err(error) => {
                        let phase = self.timeout_phase;
                        return self.fail(timeout_or_system(error, phase));
                    }
                }
            }

            let buffered = self.source.buffered();
            let take = buffered
                .iter()
                .position(|&byte| byte == b'\n')
                .map_or(buffered.len(), |index| index + 1);
            let end = used
                .checked_add(take)
                .ok_or(HttpError::Parse(ParseError::LineTooLarge))?;
            if end > output.len() {
                return self.fail(HttpError::Parse(ParseError::LineTooLarge));
            }
            output[used..end].copy_from_slice(&buffered[..take]);
            self.source.consume(take);
            used = end;

            if output[used - 1] == b'\n' {
                if used < 2 || output[used - 2] != b'\r' {
                    return self.fail(HttpError::Parse(ParseError::InvalidChunk));
                }
                return Ok(used - 2);
            }
        }
    }

    fn fail<T>(&mut self, error: HttpError) -> Result<T> {
        let mut state = self.machine.get();
        state.fail();
        self.machine.set(state);
        Err(error)
    }
}

impl Drop for RequestBody<'_> {
    fn drop(&mut self) {
        let mut state = self.machine.get();
        state.fail();
        self.machine.set(state);
    }
}

pub(crate) fn trim_ows(mut value: &[u8]) -> &[u8] {
    while value
        .first()
        .is_some_and(|byte| matches!(byte, b' ' | b'\t'))
    {
        value = &value[1..];
    }
    while value
        .last()
        .is_some_and(|byte| matches!(byte, b' ' | b'\t'))
    {
        value = &value[..value.len() - 1];
    }
    value
}

pub(crate) fn parse_content_length(value: &[u8]) -> Option<u64> {
    let value = trim_ows(value);
    if value.is_empty() || !value.iter().all(u8::is_ascii_digit) {
        return None;
    }
    value.iter().try_fold(0u64, |length, byte| {
        length
            .checked_mul(10)
            .and_then(|length| length.checked_add(u64::from(*byte - b'0')))
    })
}

/// One parsed inbound request. Its head borrows immutable request-scoped storage while its body
/// is a separate mutable reader over connection read-ahead and the socket.
pub struct Request<'a> {
    /// The request method.
    pub(crate) method: Method,
    pub(crate) version: u8,
    pub(crate) target: &'a str,
    pub(crate) headers: RequestHeaders<'a>,
    pub(crate) body: RequestBody<'a>,
}

impl<'a> Request<'a> {
    /// The parsed request method.
    pub const fn method(&self) -> Method {
        self.method
    }

    /// HTTP minor version (`0` for HTTP/1.0, `1` for HTTP/1.1).
    pub const fn version(&self) -> u8 {
        self.version
    }

    /// The raw request target (path + optional `?query`), exactly as sent on the request line.
    pub fn target(&self) -> &'a str {
        self.target
    }

    /// The request target's path, without any `?query`.
    pub fn path(&self) -> &'a str {
        match self.target.split_once('?') {
            Some((path, _)) => path,
            None => self.target,
        }
    }

    /// The raw `?query` substring (without the `?`), if any.
    pub fn query(&self) -> Option<&'a str> {
        self.target.split_once('?').map(|(_, query)| query)
    }

    /// The request headers (case-insensitive lookup), borrowed from the read buffer.
    pub fn headers(&self) -> &RequestHeaders<'a> {
        &self.headers
    }

    /// Whether the peer requested `100-continue` before sending the body.
    ///
    /// The handler may reject the request immediately, or call
    /// [`crate::ResponseWriter::send_informational`] with status `100` before reading/discarding it.
    pub fn expects_continue(&self) -> bool {
        self.headers.0.iter().any(|field| {
            field.name.eq_ignore_ascii_case("expect") && has_token(field.value, b"100-continue")
        })
    }

    /// Mutable decoded body reader.
    pub fn body(&mut self) -> &mut RequestBody<'a> {
        &mut self.body
    }
}

/// A borrowed, read-only view of a request's header fields, parsed in place from the read
/// buffer (no owned strings). Names match case-insensitively (per RFC 9110); a field may repeat
/// (e.g. `Cookie`). Values are raw bytes: [`get`](Self::get) returns them as UTF-8 (the common
/// case), [`get_bytes`](Self::get_bytes) as the raw slice.
pub struct RequestHeaders<'a>(pub(crate) &'a [httparse::Header<'a>]);

impl<'a> RequestHeaders<'a> {
    /// The first value for `name` (case-insensitive) that is valid UTF-8, if present.
    pub fn get(&self, name: &str) -> Option<&'a str> {
        self.get_bytes(name)
            .and_then(|value| std::str::from_utf8(value).ok())
    }

    /// The first raw value for `name` (case-insensitive), if present.
    pub fn get_bytes(&self, name: &str) -> Option<&'a [u8]> {
        self.0
            .iter()
            .find(|field| field.name.eq_ignore_ascii_case(name))
            .map(|field| field.value)
    }

    /// Whether any field named `name` (case-insensitive) is present.
    pub fn contains(&self, name: &str) -> bool {
        self.0
            .iter()
            .any(|field| field.name.eq_ignore_ascii_case(name))
    }

    /// Every field as `(name, raw value)`, in wire order.
    pub fn iter(&self) -> impl Iterator<Item = (&'a str, &'a [u8])> {
        let headers: &'a [httparse::Header<'a>] = self.0;
        headers.iter().map(|field| (field.name, field.value))
    }

    /// Whether there are no header fields.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}
