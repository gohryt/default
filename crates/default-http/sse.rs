//! Server-Sent Events (`text/event-stream`) framing — an HTTP-level concern, so it lives
//! here rather than in each consumer. [`SseDecoder`] is a pure push/pull framer (feed
//! received bytes, pull complete events); [`SseStream`] drives it over a streamed response body.

use std::alloc::Allocator;

use default_system::Deadline;

use crate::{HttpError, Response, Result, SseError, server::ChunkedWriter};

/// Default maximum bytes retained by an SSE decoder between pull operations.
pub const DEFAULT_MAX_SSE_EVENT: usize = 1024 * 1024;
const SSE_STACK_EVENT: usize = 4096;
const SSE_HTTP_READ_CHUNK: usize = 8 * 1024;

/// Borrowed fields for one outbound Server-Sent Event.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
#[must_use = "an SSE message must be passed to SseWriter::send"]
pub struct SseMessage<'a> {
    data: Option<&'a str>,
    event: Option<&'a str>,
    id: Option<&'a str>,
    retry_millis: Option<u64>,
    comment: Option<&'a str>,
}

impl<'a> SseMessage<'a> {
    /// Creates a non-dispatching field block. Add `id`, `retry`, or a comment with the builders;
    /// sending it with no fields is a valid SSE no-op.
    pub const fn control() -> Self {
        Self {
            data: None,
            event: None,
            id: None,
            retry_millis: None,
            comment: None,
        }
    }

    /// Creates a `data:` event. Embedded CR/LF boundaries become repeated `data:` fields.
    pub const fn new(data: &'a str) -> Self {
        Self {
            data: Some(data),
            event: None,
            id: None,
            retry_millis: None,
            comment: None,
        }
    }

    /// Creates a comment-only heartbeat that does not dispatch a browser event.
    pub const fn comment(comment: &'a str) -> Self {
        Self {
            data: None,
            event: None,
            id: None,
            retry_millis: None,
            comment: Some(comment),
        }
    }

    /// Sets the dispatched `event:` name.
    pub const fn with_event(mut self, event: &'a str) -> Self {
        self.event = Some(event);
        self
    }

    /// Sets the reconnect cursor carried by `id:`.
    pub const fn with_id(mut self, id: &'a str) -> Self {
        self.id = Some(id);
        self
    }

    /// Sets the browser reconnect delay carried by `retry:`.
    pub const fn with_retry_millis(mut self, retry_millis: u64) -> Self {
        self.retry_millis = Some(retry_millis);
        self
    }

    /// Adds comment/heartbeat lines before the event fields.
    pub const fn with_comment(mut self, comment: &'a str) -> Self {
        self.comment = Some(comment);
        self
    }

    /// Borrowed `data:` value, if this message dispatches data.
    pub const fn data(&self) -> Option<&'a str> {
        self.data
    }

    /// Borrowed `event:` value.
    pub const fn event(&self) -> Option<&'a str> {
        self.event
    }

    /// Borrowed `id:` value.
    pub const fn id(&self) -> Option<&'a str> {
        self.id
    }

    /// Requested reconnect delay in milliseconds.
    pub const fn retry_millis(&self) -> Option<u64> {
        self.retry_millis
    }

    /// Borrowed comment/heartbeat value.
    pub const fn comment_value(&self) -> Option<&'a str> {
        self.comment
    }
}

/// A typed SSE response writer layered over HTTP chunked framing.
///
/// Dropping it delegates to [`ChunkedWriter`]: no terminator is written and the HTTP connection
/// cannot be reused. [`finish`](Self::finish) is the only normal completion edge.
#[must_use = "an SSE response stream must be explicitly finished or aborted"]
pub struct SseWriter<'a> {
    chunked: Option<ChunkedWriter<'a>>,
}

impl<'a> SseWriter<'a> {
    pub(crate) const fn new(chunked: ChunkedWriter<'a>) -> Self {
        Self {
            chunked: Some(chunked),
        }
    }

    /// Encodes and sends one event without framework-owned allocation.
    pub fn send(&mut self, message: SseMessage<'_>) -> Result<()> {
        validate_message(message)?;
        let mut encoded = [0u8; SSE_STACK_EVENT];
        if let Some(length) = encode_message(message, &mut encoded) {
            return self.writer()?.write_chunk(&encoded[..length]);
        }

        if let Some(comment) = message.comment {
            self.write_lines(b": ", comment)?;
        }
        if let Some(id) = message.id {
            self.write_line(b"id: ", id)?;
        }
        if let Some(event) = message.event {
            self.write_line(b"event: ", event)?;
        }
        if let Some(retry) = message.retry_millis {
            let mut digits = [0u8; 20];
            let digits = decimal(retry, &mut digits);
            self.write_line_bytes(b"retry: ", digits)?;
        }
        if let Some(data) = message.data {
            self.write_lines(b"data: ", data)?;
        }
        self.writer()?.write_chunk(b"\n")
    }

    /// Sends the terminating HTTP chunk and completes the response.
    pub fn finish(mut self) -> Result<()> {
        self.chunked
            .take()
            .expect("a live SSE writer owns its chunked writer")
            .finish()
    }

    /// Abandons the response locally without writing an SSE marker or terminal HTTP chunk.
    pub fn abort(mut self) {
        self.chunked
            .take()
            .expect("a live SSE writer owns its chunked writer")
            .abort();
    }

    fn writer(&mut self) -> Result<&mut ChunkedWriter<'a>> {
        self.chunked
            .as_mut()
            .ok_or(HttpError::Response(crate::ResponseError::AlreadyCommitted))
    }

    fn write_line(&mut self, prefix: &[u8], value: &str) -> Result<()> {
        self.write_line_bytes(prefix, value.as_bytes())
    }

    fn write_lines(&mut self, prefix: &[u8], value: &str) -> Result<()> {
        let mut result = Ok(());
        for_each_sse_line(value, |line| match self.write_line(prefix, line) {
            Ok(()) => true,
            Err(error) => {
                result = Err(error);
                false
            }
        });
        result
    }

    fn write_line_bytes(&mut self, prefix: &[u8], value: &[u8]) -> Result<()> {
        let mut line = [0u8; SSE_STACK_EVENT];
        let length = prefix
            .len()
            .checked_add(value.len())
            .and_then(|length| length.checked_add(1));
        if let Some(length) = length
            && length <= line.len()
        {
            line[..prefix.len()].copy_from_slice(prefix);
            line[prefix.len()..prefix.len() + value.len()].copy_from_slice(value);
            line[length - 1] = b'\n';
            return self.writer()?.write_chunk(&line[..length]);
        }
        self.writer()?.write_chunk(prefix)?;
        self.writer()?.write_chunk(value)?;
        self.writer()?.write_chunk(b"\n")
    }
}

/// Typed client-side SSE transition. It owns the HTTP response and decoder.
#[must_use = "dropping an active SSE stream closes its HTTP response body"]
pub struct SseStream<A: Allocator + Clone, Events: Allocator + Clone> {
    response: Response<A>,
    decoder: SseDecoder<Events>,
}

impl<A: Allocator + Clone, Events: Allocator + Clone> SseStream<A, Events> {
    /// Reads the next event under a fresh absolute `deadline`, automatically delegating HTTP body
    /// framing to [`Response`]. A long-lived stream therefore is not capped by the request
    /// handshake deadline; callers select an idle/next-event budget for every operation.
    pub fn read_event(
        &mut self,
        system: &dyn default_system::System,
        deadline: Deadline,
    ) -> Result<Option<SseEvent<Events>>> {
        self.response
            .check_deadline(system, deadline, crate::TimeoutPhase::SseRead)?;
        let mut buffer = [0u8; SSE_HTTP_READ_CHUNK];
        loop {
            if let Some(event) = self.decoder.next_event()? {
                return Ok(Some(event));
            }
            let remaining = self.decoder.remaining_capacity();
            if remaining == 0 {
                let count = self.response.read_with_deadline(
                    system,
                    deadline,
                    crate::TimeoutPhase::SseRead,
                    &mut buffer[..1],
                )?;
                return if count == 0 {
                    Ok(None)
                } else {
                    Err(HttpError::BodyTooLarge)
                };
            }
            let read_length = remaining.min(buffer.len());
            let count = self.response.read_with_deadline(
                system,
                deadline,
                crate::TimeoutPhase::SseRead,
                &mut buffer[..read_length],
            )?;
            if count == 0 {
                return Ok(None);
            }
            self.decoder.push(&buffer[..count])?;
        }
    }

    /// Whether the underlying HTTP body reached its framing boundary.
    ///
    /// A complete event may still be retained in the decoder; this diagnostic describes the
    /// transport response, not whether every decoded event was observed by the application.
    pub fn is_complete(&self) -> bool {
        self.response.is_complete()
    }

    /// Whether the underlying HTTP response is active, normally complete, or failed.
    pub fn terminal_state(&self) -> default_contract::TerminalState {
        self.response.terminal_state()
    }

    /// Exact unread HTTP body bytes when the response framing makes that value known.
    pub fn remaining(&self) -> Option<u64> {
        self.response.remaining()
    }

    /// Immutable access to persistent decoder state (`id`/`retry`) and its budget.
    pub fn decoder(&self) -> &SseDecoder<Events> {
        &self.decoder
    }

    /// Discards retained event state and drains the underlying HTTP response to its framing
    /// boundary under one explicit absolute `deadline`. An intentionally long-lived SSE response
    /// may never end; use [`abort`](Self::abort) for local abandonment.
    pub fn discard(self, system: &dyn default_system::System, deadline: Deadline) -> Result<()> {
        self.response
            .discard_with_deadline(system, deadline, crate::TimeoutPhase::SseRead)
    }

    /// Explicitly abandons the stream. This performs no I/O; the incomplete response closes.
    pub fn abort(self) {
        self.response.abort();
    }
}

impl<A: Allocator + Clone> Response<A> {
    /// Validates `Content-Type: text/event-stream` and transitions this response into a typed SSE
    /// stream whose decoder/event strings use `allocator`.
    pub fn into_sse_in<Events: Allocator + Clone>(
        self,
        allocator: Events,
    ) -> Result<SseStream<A, Events>> {
        self.into_sse_with_max_event_size_in(DEFAULT_MAX_SSE_EVENT, allocator)
    }

    /// Validates `Content-Type: text/event-stream` and uses an explicit decoded-event budget.
    pub fn into_sse_with_max_event_size_in<Events: Allocator + Clone>(
        self,
        max_event_size: usize,
        allocator: Events,
    ) -> Result<SseStream<A, Events>> {
        let valid = {
            let mut content_types = self.headers().get_all("content-type");
            content_types.next().is_some_and(|value| {
                value
                    .split(';')
                    .next()
                    .is_some_and(|media| media.trim().eq_ignore_ascii_case("text/event-stream"))
            }) && content_types.next().is_none()
        };
        if !valid {
            return Err(HttpError::Sse(SseError::InvalidContentType));
        }
        Ok(SseStream {
            response: self,
            decoder: SseDecoder::with_max_event_size_in(max_event_size, allocator),
        })
    }
}

fn validate_message(message: SseMessage<'_>) -> Result<()> {
    if message
        .event
        .is_some_and(|value| value.contains(['\r', '\n']))
        || message
            .id
            .is_some_and(|value| value.contains(['\r', '\n', '\0']))
    {
        return Err(HttpError::Sse(SseError::InvalidField));
    }
    Ok(())
}

fn encode_message(message: SseMessage<'_>, output: &mut [u8]) -> Option<usize> {
    let mut used = 0usize;
    if let Some(comment) = message.comment
        && !for_each_sse_line(comment, |line| push_line(output, &mut used, b": ", line))
    {
        return None;
    }
    if let Some(id) = message.id
        && !push_line(output, &mut used, b"id: ", id)
    {
        return None;
    }
    if let Some(event) = message.event
        && !push_line(output, &mut used, b"event: ", event)
    {
        return None;
    }
    if let Some(retry) = message.retry_millis {
        let mut digits = [0u8; 20];
        let digits = decimal(retry, &mut digits);
        if !push_bytes(output, &mut used, b"retry: ")
            || !push_bytes(output, &mut used, digits)
            || !push_bytes(output, &mut used, b"\n")
        {
            return None;
        }
    }
    if let Some(data) = message.data
        && !for_each_sse_line(data, |line| push_line(output, &mut used, b"data: ", line))
    {
        return None;
    }
    push_bytes(output, &mut used, b"\n").then_some(used)
}

fn push_line(output: &mut [u8], used: &mut usize, prefix: &[u8], value: &str) -> bool {
    push_bytes(output, used, prefix)
        && push_bytes(output, used, value.as_bytes())
        && push_bytes(output, used, b"\n")
}

fn push_bytes(output: &mut [u8], used: &mut usize, bytes: &[u8]) -> bool {
    let Some(end) = used.checked_add(bytes.len()) else {
        return false;
    };
    if end > output.len() {
        return false;
    }
    output[*used..end].copy_from_slice(bytes);
    *used = end;
    true
}

/// Calls `visit` once for an empty input and once per CR/LF/CRLF-delimited line.
fn for_each_sse_line(input: &str, mut visit: impl FnMut(&str) -> bool) -> bool {
    let bytes = input.as_bytes();
    let mut start = 0usize;
    let mut index = 0usize;
    loop {
        if index == bytes.len() {
            if !visit(&input[start..index]) {
                return false;
            }
            return true;
        }
        if matches!(bytes[index], b'\r' | b'\n') {
            if !visit(&input[start..index]) {
                return false;
            }
            if bytes[index] == b'\r' && bytes.get(index + 1) == Some(&b'\n') {
                index += 1;
            }
            index += 1;
            start = index;
        } else {
            index += 1;
        }
    }
}

fn decimal(mut value: u64, output: &mut [u8; 20]) -> &[u8] {
    let mut cursor = output.len();
    loop {
        cursor -= 1;
        output[cursor] = b'0' + (value % 10) as u8;
        value /= 10;
        if value == 0 {
            return &output[cursor..];
        }
    }
}

/// One Server-Sent Event: its `event:` name (defaulting to `message`) and the joined
/// `data:` payload. Strings use the decoder's allocator.
pub struct SseEvent<A: Allocator + Clone> {
    event: default_contract::String<A>,
    data: default_contract::String<A>,
}

impl<A: Allocator + Clone> SseEvent<A> {
    /// Event type, defaulting to `message` when the stream omitted `event:`.
    pub fn event(&self) -> &str {
        self.event.as_str()
    }

    /// Joined payload from this event's `data:` fields.
    pub fn data(&self) -> &str {
        self.data.as_str()
    }
}

/// Incremental SSE framer over raw response bytes. Feed bytes with [`push`](Self::push);
/// pull complete events with [`next_event`](Self::next_event). Pure — the reader owns the
/// IO. Bytes accumulate until a blank-line boundary, then the block's `event:`/`data:`
/// lines are parsed.
pub struct SseDecoder<A: Allocator + Clone> {
    acc: Vec<u8, A>,
    allocator: A,
    max_event_size: usize,
    last_event_id: default_contract::String<A>,
    retry_millis: Option<u64>,
    at_stream_start: bool,
}

impl<A: Allocator + Clone> SseDecoder<A> {
    /// Decoder whose event strings and internal buffer use `allocator`.
    pub fn new_in(allocator: A) -> Self {
        Self::with_max_event_size_in(DEFAULT_MAX_SSE_EVENT, allocator)
    }

    /// Creates a decoder with an explicit hard cap on retained input bytes. Pull complete
    /// events with [`next_event`](Self::next_event) to make room before pushing more input.
    pub fn with_max_event_size_in(max_event_size: usize, allocator: A) -> Self {
        Self {
            acc: Vec::new_in(allocator.clone()),
            last_event_id: default_contract::String::new_in(allocator.clone()),
            allocator,
            max_event_size,
            retry_millis: None,
            at_stream_start: true,
        }
    }

    /// Appends received bytes to the framer's buffer within its hard memory budget.
    pub fn push(&mut self, bytes: &[u8]) -> Result<()> {
        let new_len = self
            .acc
            .len()
            .checked_add(bytes.len())
            .ok_or(HttpError::BodyTooLarge)?;
        if new_len > self.max_event_size {
            return Err(HttpError::BodyTooLarge);
        }
        self.acc
            .try_reserve(bytes.len())
            .map_err(|_| HttpError::AllocationFailed)?;
        self.acc.extend_from_slice(bytes);
        self.normalize_initial_bom();
        Ok(())
    }

    /// Last valid `id:` value observed by the stream, including blocks that dispatch no event.
    pub fn last_event_id(&self) -> &str {
        self.last_event_id.as_str()
    }

    /// Last valid non-negative decimal `retry:` value, in milliseconds.
    pub const fn retry_millis(&self) -> Option<u64> {
        self.retry_millis
    }

    pub(crate) fn remaining_capacity(&self) -> usize {
        self.max_event_size.saturating_sub(self.acc.len())
    }

    /// Returns `(block_end, consumed_end)` for the first empty line. All CR, LF, CRLF and mixed
    /// line-ending combinations are accepted by the SSE grammar.
    fn find_event_boundary(acc: &[u8]) -> Option<(usize, usize)> {
        let mut line_start = 0usize;
        let mut index = 0usize;
        while index < acc.len() {
            if !matches!(acc[index], b'\r' | b'\n') {
                index += 1;
                continue;
            }
            let terminator = index;
            if acc[index] == b'\r' && acc.get(index + 1) == Some(&b'\n') {
                index += 2;
            } else {
                index += 1;
            }
            if terminator == line_start {
                return Some((terminator, index));
            }
            line_start = index;
        }
        None
    }

    /// The next complete buffered event, or `None` until a full one is buffered.
    pub fn next_event(&mut self) -> Result<Option<SseEvent<A>>> {
        self.normalize_initial_bom();
        loop {
            let Some((block_end, consumed_end)) = Self::find_event_boundary(&self.acc) else {
                return Ok(None);
            };
            let mut event = default_contract::String::new_in(self.allocator.clone());
            let mut data = default_contract::String::new_in(self.allocator.clone());
            let mut next_id = None;
            let mut next_retry = None;
            let mut saw_data = false;

            for_raw_sse_line(&self.acc[..block_end], |line| {
                if line.first() == Some(&b':') {
                    return Ok(());
                }
                let (name, mut value) = match line.iter().position(|byte| *byte == b':') {
                    Some(colon) => (&line[..colon], &line[colon + 1..]),
                    None => (line, &[][..]),
                };
                if value.first() == Some(&b' ') {
                    value = &value[1..];
                }
                match name {
                    b"data" => {
                        if saw_data {
                            data.try_push('\n')
                                .map_err(|_| HttpError::AllocationFailed)?;
                        }
                        data.try_push_utf8_lossy(value)
                            .map_err(|_| HttpError::AllocationFailed)?;
                        saw_data = true;
                    }
                    b"event" => {
                        event.clear();
                        event
                            .try_push_utf8_lossy(value)
                            .map_err(|_| HttpError::AllocationFailed)?;
                    }
                    b"id" if !value.contains(&0) => {
                        let mut id = default_contract::String::new_in(self.allocator.clone());
                        id.try_push_utf8_lossy(value)
                            .map_err(|_| HttpError::AllocationFailed)?;
                        next_id = Some(id);
                    }
                    b"retry" if !value.is_empty() && value.iter().all(u8::is_ascii_digit) => {
                        if let Some(retry) = parse_decimal(value) {
                            next_retry = Some(retry);
                        }
                    }
                    _ => {}
                }
                Ok(())
            })?;

            if saw_data && event.is_empty() {
                event
                    .try_push_str("message")
                    .map_err(|_| HttpError::AllocationFailed)?;
            }

            if let Some(id) = next_id {
                self.last_event_id = id;
            }
            if let Some(retry) = next_retry {
                self.retry_millis = Some(retry);
            }
            self.acc.drain(..consumed_end);

            if !saw_data {
                continue;
            }
            return Ok(Some(SseEvent { event, data }));
        }
    }

    fn normalize_initial_bom(&mut self) {
        if !self.at_stream_start || self.acc.is_empty() {
            return;
        }
        const BOM: &[u8] = b"\xEF\xBB\xBF";
        let prefix = self.acc.len().min(BOM.len());
        if self.acc[..prefix] != BOM[..prefix] {
            self.at_stream_start = false;
        } else if self.acc.len() >= BOM.len() {
            self.acc.drain(..BOM.len());
            self.at_stream_start = false;
        }
    }
}

fn for_raw_sse_line(block: &[u8], mut visit: impl FnMut(&[u8]) -> Result<()>) -> Result<()> {
    let mut start = 0usize;
    let mut index = 0usize;
    while index < block.len() {
        if !matches!(block[index], b'\r' | b'\n') {
            index += 1;
            continue;
        }
        visit(&block[start..index])?;
        if block[index] == b'\r' && block.get(index + 1) == Some(&b'\n') {
            index += 2;
        } else {
            index += 1;
        }
        start = index;
    }
    if start < block.len() {
        visit(&block[start..])?;
    }
    Ok(())
}

fn parse_decimal(bytes: &[u8]) -> Option<u64> {
    bytes.iter().try_fold(0u64, |value, byte| {
        value
            .checked_mul(10)
            .and_then(|value| value.checked_add(u64::from(*byte - b'0')))
    })
}
