//! Internal server module — see parent [`crate::server`] docs.

use std::{
    alloc::Allocator,
    cell::Cell,
    time::Duration,
};

use default_contract::{
    Deadline, Network as GenericNetwork, TerminalState, WriteProgress,
};
use default_system::{Socket, System};

use crate::{
    WebSocketError,
    error::{HttpError, ResponseError, Result, TimeoutPhase},
    inbound_body_machine::InboundBodyMachine,
    message::{Headers, Method, validate_header},
    outbound_body_machine::OutboundBodyMachine,
    server_machine::{BodyKind, ResponseMachine, ResponsePhase},
    sse::SseWriter,
    websocket::{
        ServerWebSocket, WebSocketAccept, accept_value, has_header_token, protocol_offered,
        trim_header_ows, valid_protocol, validate_client_key,
    },
};

use crate::server::constants::*;
use crate::server::write::{
    Framing, HeadSpec, WriteFailure, build_informational_head, build_response_head,
    build_sse_head, build_static_head, build_websocket_head, fail_machine, response_body_error,
    write_buffered, write_direct, write_failure_error,
};

use crate::server::request::Request;

/// A response the handler returns: status, headers, and a body.
#[must_use = "a server response must be sent with ResponseWriter::send"]
pub struct Response<'a> {
    pub(crate) status: u16,
    pub(crate) headers: Headers<&'a dyn Allocator>,
    pub(crate) body: Vec<u8, &'a dyn Allocator>,
}

pub(crate) fn ensure_handler_budget(
    system: &dyn System,
    machine: &Cell<ResponseMachine>,
    handler_deadline: Deadline,
) -> Result<()> {
    if handler_deadline.instant().is_none() {
        return Ok(());
    }
    ensure_handler_budget_at(machine, handler_deadline, system.now())
}

pub(crate) fn ensure_handler_budget_at(
    machine: &Cell<ResponseMachine>,
    handler_deadline: Deadline,
    now: std::time::Instant,
) -> Result<()> {
    if !handler_deadline.is_expired(now) {
        return Ok(());
    }
    let mut state = machine.get();
    state.force_close();
    state.fail(None);
    machine.set(state);
    Err(HttpError::Timeout(TimeoutPhase::Handler))
}

pub(crate) fn begin_response_write(
    system: &dyn System,
    machine: &Cell<ResponseMachine>,
    handler_deadline: Deadline,
    write_deadline: &Cell<Deadline>,
    write_timeout_phase: &Cell<TimeoutPhase>,
    write_timeout: Option<Duration>,
) -> Result<()> {
    if handler_deadline.instant().is_none() && write_timeout.is_none() {
        write_deadline.set(Deadline::NEVER);
        write_timeout_phase.set(TimeoutPhase::ResponseWrite);
        return Ok(());
    }
    let now = system.now();
    ensure_handler_budget_at(machine, handler_deadline, now)?;
    let operation_deadline = Deadline::from_timeout(now, write_timeout);
    let (selected, phase) = match (handler_deadline.instant(), operation_deadline.instant()) {
        (Some(handler), Some(operation)) if handler <= operation => {
            (handler_deadline, TimeoutPhase::Handler)
        }
        (Some(_), None) => (handler_deadline, TimeoutPhase::Handler),
        _ => (operation_deadline, TimeoutPhase::ResponseWrite),
    };
    write_deadline.set(selected);
    write_timeout_phase.set(phase);
    Ok(())
}

/// A fixed-length response body writer.
///
/// The declared number of bytes must be written and [`finish`](Self::finish)
/// must be called. Dropping an unfinished writer performs no I/O and forces the
/// connection closed.
#[must_use = "a fixed response body must be explicitly finished or aborted"]
pub struct FixedBodyWriter<'a> {
    pub(crate) system: &'a dyn System,
    pub(crate) network: &'a dyn GenericNetwork<Socket>,
    pub(crate) write_deadline: &'a Cell<Deadline>,
    pub(crate) write_timeout_phase: &'a Cell<TimeoutPhase>,
    pub(crate) write_timeout: Option<Duration>,
    pub(crate) handler_deadline: Deadline,
    pub(crate) socket: &'a Socket,
    pub(crate) machine: &'a Cell<ResponseMachine>,
    pub(crate) body: OutboundBodyMachine,
}

impl FixedBodyWriter<'_> {
    /// Bytes still required by the declared `Content-Length`.
    #[inline]
    pub fn remaining(&self) -> u64 {
        self.body
            .remaining()
            .expect("a live fixed writer always has fixed framing")
    }

    /// Writes body bytes without allocating or copying them into owned storage.
    pub fn write(&mut self, bytes: &[u8]) -> Result<()> {
        self.machine
            .get()
            .require_stream(BodyKind::Fixed)
            .map_err(HttpError::from)?;
        let len = self
            .body
            .validate_write(bytes.len())
            .map_err(response_body_error)?;
        begin_response_write(
            self.system,
            self.machine,
            self.handler_deadline,
            self.write_deadline,
            self.write_timeout_phase,
            self.write_timeout,
        )?;
        if bytes.is_empty() {
            return Ok(());
        }
        match write_direct(self.network, self.socket, bytes) {
            Ok(_) => {
                self.body.commit_write(len);
                Ok(())
            }
            Err(failure) => {
                fail_machine(self.machine, failure.progress);
                Err(write_failure_error(failure, self.write_timeout_phase.get()))
            }
        }
    }

    /// Completes the response after exactly the declared number of bytes.
    pub fn finish(mut self) -> Result<()> {
        ensure_handler_budget(self.system, self.machine, self.handler_deadline)?;
        self.machine
            .get()
            .require_stream(BodyKind::Fixed)
            .map_err(HttpError::from)?;
        if let Err(error) = self.body.finish() {
            fail_machine(self.machine, None);
            return Err(response_body_error(error));
        }
        let mut machine = self.machine.get();
        machine
            .finish_stream(BodyKind::Fixed)
            .map_err(HttpError::from)?;
        self.machine.set(machine);
        Ok(())
    }

    /// Abandons the response locally without writing missing body bytes.
    pub fn abort(self) {
        if self.machine.get().phase() == ResponsePhase::Streaming(BodyKind::Fixed) {
            fail_machine(self.machine, None);
        }
    }
}

impl Drop for FixedBodyWriter<'_> {
    fn drop(&mut self) {
        if self.machine.get().phase() == ResponsePhase::Streaming(BodyKind::Fixed) {
            fail_machine(self.machine, None);
        }
    }
}

/// A writer for an HTTP/1.1 chunked response body.
///
/// Every payload is framed by the machine. Raw writes outside HTTP framing are
/// intentionally unavailable; SSE builds on this writer in a later stage.
#[must_use = "a chunked response body must be explicitly finished or aborted"]
pub struct ChunkedWriter<'a> {
    pub(crate) system: &'a dyn System,
    pub(crate) network: &'a dyn GenericNetwork<Socket>,
    pub(crate) write_deadline: &'a Cell<Deadline>,
    pub(crate) write_timeout_phase: &'a Cell<TimeoutPhase>,
    pub(crate) write_timeout: Option<Duration>,
    pub(crate) handler_deadline: Deadline,
    pub(crate) socket: &'a Socket,
    pub(crate) machine: &'a Cell<ResponseMachine>,
    pub(crate) body: OutboundBodyMachine,
}

impl ChunkedWriter<'_> {
    /// Writes a chunk of data using HTTP chunked transfer encoding formatting.
    pub fn write_chunk(&mut self, chunk: &[u8]) -> Result<()> {
        self.machine
            .get()
            .require_stream(BodyKind::Chunked)
            .map_err(HttpError::from)?;
        begin_response_write(
            self.system,
            self.machine,
            self.handler_deadline,
            self.write_deadline,
            self.write_timeout_phase,
            self.write_timeout,
        )?;
        if chunk.is_empty() {
            return Ok(());
        }
        let length = self
            .body
            .validate_write(chunk.len())
            .map_err(response_body_error)?;
        let mut hex_buf = [0u8; 32];
        let mut cursor = std::io::Cursor::new(&mut hex_buf[..]);
        use std::io::Write;
        write!(&mut cursor, "{:X}\r\n", chunk.len()).unwrap();
        let len = cursor.position() as usize;
        match write_buffered(
            self.network,
            self.socket,
            &[&hex_buf[..len], chunk, b"\r\n"],
        ) {
            Ok(_) => {
                self.body.commit_write(length);
                Ok(())
            }
            Err(failure) => {
                fail_machine(self.machine, failure.progress);
                Err(write_failure_error(failure, self.write_timeout_phase.get()))
            }
        }
    }

    /// Finishes the chunked response by sending the terminating empty chunk.
    pub fn finish(mut self) -> Result<()> {
        self.machine
            .get()
            .require_stream(BodyKind::Chunked)
            .map_err(HttpError::from)?;
        begin_response_write(
            self.system,
            self.machine,
            self.handler_deadline,
            self.write_deadline,
            self.write_timeout_phase,
            self.write_timeout,
        )?;
        match write_direct(self.network, self.socket, b"0\r\n\r\n") {
            Ok(_) => {}
            Err(failure) => {
                fail_machine(self.machine, failure.progress);
                return Err(write_failure_error(failure, self.write_timeout_phase.get()));
            }
        }
        self.body.finish().map_err(response_body_error)?;
        let mut machine = self.machine.get();
        machine
            .finish_stream(BodyKind::Chunked)
            .map_err(HttpError::from)?;
        self.machine.set(machine);
        Ok(())
    }

    /// Abandons the response locally without writing a terminating chunk.
    pub fn abort(self) {
        if self.machine.get().phase() == ResponsePhase::Streaming(BodyKind::Chunked) {
            fail_machine(self.machine, None);
        }
    }
}

impl Drop for ChunkedWriter<'_> {
    fn drop(&mut self) {
        if self.machine.get().phase() == ResponsePhase::Streaming(BodyKind::Chunked) {
            fail_machine(self.machine, None);
        }
    }
}

/// Allows handlers to write responses explicitly, stream data, or upgrade the connection.
///
/// Also exposes an allocator view of the connection request arena for dynamic
/// allocations that die at the end of the request (headers, formatted body, JSON scratch).
pub struct ResponseWriter<'a> {
    pub(crate) system: &'a dyn System,
    pub(crate) network: &'a dyn GenericNetwork<Socket>,
    pub(crate) write_deadline: &'a Cell<Deadline>,
    pub(crate) write_timeout_phase: &'a Cell<TimeoutPhase>,
    pub(crate) write_timeout: Option<Duration>,
    pub(crate) handler_deadline: Deadline,
    pub(crate) socket: &'a Socket,
    pub(crate) machine: Cell<ResponseMachine>,
    pub(crate) request_body: &'a Cell<InboundBodyMachine>,
    pub(crate) head_only: bool,
    /// Bytes already read after a validated upgrade-shaped request head. They must move to the
    /// upgraded protocol rather than being discarded by HTTP connection management.
    pub(crate) upgrade_read_ahead: &'a [u8],
    /// Connection-scoped bump arena exposed through its allocator capability. Erasing the
    /// backing allocator type keeps the handler shape independent from `Server<A>`.
    pub(crate) arena: &'a dyn Allocator,
}

impl<'a> ResponseWriter<'a> {
    /// Absolute application-handler deadline, or [`Deadline::NEVER`] when disabled.
    /// Handlers can pass it to their own downstream operations instead of restarting a duration.
    pub const fn handler_deadline(&self) -> Deadline {
        self.handler_deadline
    }

    /// Whether the response is still active, normally complete/taken over, or failed.
    pub fn terminal_state(&self) -> TerminalState {
        self.machine.get().terminal_state()
    }

    /// Abandons the response locally without performing network I/O.
    pub fn abort(&mut self) {
        let mut machine = self.machine.get();
        machine.fail(None);
        self.machine.set(machine);
    }

    /// Allocator view of the connection request arena (reset after the handler returns).
    #[inline]
    pub fn arena(&self) -> &'a dyn Allocator {
        self.arena
    }

    /// `200 OK` + `text/plain` body allocated on the request arena.
    #[inline]
    pub fn text(&self, body: &str) -> Result<Response<'a>> {
        Response::text_in(body, self.arena)
    }

    /// `200 OK` + `application/json` body allocated on the request arena.
    #[inline]
    pub fn json(&self, body: &str) -> Result<Response<'a>> {
        Response::json_in(body, self.arena)
    }

    /// Empty response with `status` on the request arena.
    #[inline]
    pub fn status_response(&self, status: u16) -> Response<'a> {
        Response::new_in(status, self.arena)
    }

    /// Sends a standard single-shot response.
    pub fn send(&mut self, response: Response<'_>) -> Result<()> {
        let mut head = [0u8; RESPONSE_HEAD_MAX];
        let (head_len, send_body) = build_response_head(
            &mut head,
            &response.headers,
            HeadSpec {
                status: response.status,
                framing: Framing::ContentLength(response.body.len()),
                keep_alive: self.request_keep_alive(),
                head_only: self.head_only,
                body_present: !response.body.is_empty(),
                streaming: false,
            },
        )?;
        self.begin_final()?;
        let body = if send_body {
            response.body.as_slice()
        } else {
            &[]
        };
        self.finish_final(write_buffered(
            self.network,
            self.socket,
            &[&head[..head_len], body],
        ))
    }

    /// Zero-alloc hot path: status + one `Content-Type` + body, framed on the stack.
    /// Prefer this for small static replies (hello-world, health checks) instead of
    /// building a [`Response`] with heap/arena `Vec`s.
    pub fn send_bytes(&mut self, status: u16, content_type: &str, body: &[u8]) -> Result<()> {
        validate_header(b"content-type", content_type.as_bytes()).map_err(HttpError::from)?;
        let mut packet = [0u8; 4096];
        let (mut packet_len, send_body) = build_static_head(
            &mut packet,
            status,
            content_type,
            body.len(),
            self.request_keep_alive(),
            self.head_only,
            !body.is_empty(),
        )?;
        self.begin_final()?;
        let attempt = if send_body
            && packet_len
                .checked_add(body.len())
                .is_some_and(|end| end <= packet.len())
        {
            let end = packet_len + body.len();
            packet[packet_len..end].copy_from_slice(body);
            packet_len = end;
            write_direct(self.network, self.socket, &packet[..packet_len])
        } else if send_body {
            write_buffered(self.network, self.socket, &[&packet[..packet_len], body])
        } else {
            write_direct(self.network, self.socket, &packet[..packet_len])
        };
        self.finish_final(attempt)
    }

    /// [`Self::send_bytes`] with `200` and `text/plain; charset=utf-8`.
    pub fn send_text(&mut self, body: &str) -> Result<()> {
        self.send_bytes(200, "text/plain; charset=utf-8", body.as_bytes())
    }

    /// Sends an informational response and returns the machine to `Open` for
    /// the eventual final response. Status `101` is reserved for validated upgrade.
    pub fn send_informational<A: Allocator + Clone>(
        &mut self,
        status: u16,
        headers: &Headers<A>,
    ) -> Result<()> {
        let mut head = [0u8; RESPONSE_HEAD_MAX];
        let head_len = build_informational_head(&mut head, status, headers)?;
        self.begin_write()?;
        let mut machine = self.machine.get();
        machine.begin_informational().map_err(HttpError::from)?;
        self.machine.set(machine);
        match write_buffered(self.network, self.socket, &[&head[..head_len]]) {
            Ok(progress) => {
                let mut machine = self.machine.get();
                machine.finish_informational(progress);
                self.machine.set(machine);
                Ok(())
            }
            Err(failure) => {
                fail_machine(&self.machine, failure.progress);
                Err(write_failure_error(failure, self.write_timeout_phase.get()))
            }
        }
    }

    /// Starts a chunked body. Framing headers are generated by the machine.
    pub fn start_chunked<'writer, A: Allocator + Clone>(
        &'writer mut self,
        status: u16,
        headers: &Headers<A>,
    ) -> Result<ChunkedWriter<'writer>> {
        let mut head = [0u8; RESPONSE_HEAD_MAX];
        let (head_len, _) = build_response_head(
            &mut head,
            headers,
            HeadSpec {
                status,
                framing: Framing::Chunked,
                keep_alive: self.request_keep_alive(),
                head_only: self.head_only,
                body_present: true,
                streaming: true,
            },
        )?;
        self.begin_final()?;
        let progress = match write_buffered(self.network, self.socket, &[&head[..head_len]]) {
            Ok(progress) => progress,
            Err(failure) => {
                fail_machine(&self.machine, failure.progress);
                return Err(write_failure_error(failure, self.write_timeout_phase.get()));
            }
        };
        let mut machine = self.machine.get();
        machine.start_stream(BodyKind::Chunked, progress);
        self.machine.set(machine);
        Ok(ChunkedWriter {
            system: self.system,
            network: self.network,
            write_deadline: self.write_deadline,
            write_timeout_phase: self.write_timeout_phase,
            write_timeout: self.write_timeout,
            handler_deadline: self.handler_deadline,
            socket: self.socket,
            machine: &self.machine,
            body: OutboundBodyMachine::chunked(),
        })
    }

    /// Starts a typed `text/event-stream` response over the common chunked-body machine.
    /// `Content-Type` and all HTTP framing fields are generated here.
    pub fn start_sse<'writer, A: Allocator + Clone>(
        &'writer mut self,
        headers: &Headers<A>,
    ) -> Result<SseWriter<'writer>> {
        let mut head = [0u8; RESPONSE_HEAD_MAX];
        let head_len = build_sse_head(
            &mut head,
            headers,
            self.request_keep_alive(),
            self.head_only,
        )?;
        self.begin_final()?;
        let progress = match write_buffered(self.network, self.socket, &[&head[..head_len]]) {
            Ok(progress) => progress,
            Err(failure) => {
                fail_machine(&self.machine, failure.progress);
                return Err(write_failure_error(failure, self.write_timeout_phase.get()));
            }
        };
        let mut machine = self.machine.get();
        machine.start_stream(BodyKind::Chunked, progress);
        self.machine.set(machine);
        Ok(SseWriter::new(ChunkedWriter {
            system: self.system,
            network: self.network,
            write_deadline: self.write_deadline,
            write_timeout_phase: self.write_timeout_phase,
            write_timeout: self.write_timeout,
            handler_deadline: self.handler_deadline,
            socket: self.socket,
            machine: &self.machine,
            body: OutboundBodyMachine::chunked(),
        }))
    }

    /// Starts a fixed-length streaming body.
    pub fn start_fixed<'writer, A: Allocator + Clone>(
        &'writer mut self,
        status: u16,
        headers: &Headers<A>,
        content_length: u64,
    ) -> Result<FixedBodyWriter<'writer>> {
        let content_length_usize = usize::try_from(content_length)
            .map_err(|_| HttpError::Response(ResponseError::ContentLengthMismatch))?;
        let mut head = [0u8; RESPONSE_HEAD_MAX];
        let (head_len, _) = build_response_head(
            &mut head,
            headers,
            HeadSpec {
                status,
                framing: Framing::ContentLength(content_length_usize),
                keep_alive: self.request_keep_alive(),
                head_only: self.head_only,
                body_present: true,
                streaming: true,
            },
        )?;
        self.begin_final()?;
        let progress = match write_buffered(self.network, self.socket, &[&head[..head_len]]) {
            Ok(progress) => progress,
            Err(failure) => {
                fail_machine(&self.machine, failure.progress);
                return Err(write_failure_error(failure, self.write_timeout_phase.get()));
            }
        };
        let mut machine = self.machine.get();
        machine.start_stream(BodyKind::Fixed, progress);
        self.machine.set(machine);
        Ok(FixedBodyWriter {
            system: self.system,
            network: self.network,
            write_deadline: self.write_deadline,
            write_timeout_phase: self.write_timeout_phase,
            write_timeout: self.write_timeout,
            handler_deadline: self.handler_deadline,
            socket: self.socket,
            machine: &self.machine,
            body: OutboundBodyMachine::fixed(content_length),
        })
    }

    /// Validates an RFC 6455 request, sends `101 Switching Protocols`, and lends the taken-over
    /// socket plus all HTTP read-ahead to a scoped WebSocket session.
    ///
    /// Extensions are rejected until a negotiated codec exists. If a subprotocol is selected it
    /// must be one of the client's offered tokens. A partially written handshake is terminal and
    /// can never produce a session.
    pub fn accept_websocket<'session>(
        &'session mut self,
        request: &Request<'_>,
        options: WebSocketAccept<'session>,
    ) -> Result<ServerWebSocket<'session>> {
        if !self.request_body.get().is_complete() {
            return Err(HttpError::Response(ResponseError::RequestBodyIncomplete));
        }
        if request.method() != Method::Get || request.version != 1 || !request.body.is_empty() {
            return Err(HttpError::WebSocket(WebSocketError::Handshake));
        }
        if request.headers.contains("sec-websocket-extensions") {
            return Err(HttpError::WebSocket(WebSocketError::UnsupportedExtension));
        }
        let upgrade = request.headers.iter().any(|(name, value)| {
            name.eq_ignore_ascii_case("upgrade")
                && std::str::from_utf8(value)
                    .is_ok_and(|value| has_header_token(value, "websocket"))
        });
        let connection = request.headers.iter().any(|(name, value)| {
            name.eq_ignore_ascii_case("connection")
                && std::str::from_utf8(value).is_ok_and(|value| has_header_token(value, "upgrade"))
        });
        if !upgrade || !connection {
            return Err(HttpError::WebSocket(WebSocketError::Handshake));
        }

        let mut versions = request
            .headers
            .iter()
            .filter(|(name, _)| name.eq_ignore_ascii_case("sec-websocket-version"));
        let version = versions
            .next()
            .and_then(|(_, value)| std::str::from_utf8(value).ok())
            .map(trim_header_ows);
        if version != Some("13") || versions.next().is_some() {
            return Err(HttpError::WebSocket(WebSocketError::UnsupportedVersion));
        }

        let mut keys = request
            .headers
            .iter()
            .filter(|(name, _)| name.eq_ignore_ascii_case("sec-websocket-key"));
        let key = keys
            .next()
            .and_then(|(_, value)| std::str::from_utf8(value).ok())
            .map(trim_header_ows)
            .ok_or(HttpError::WebSocket(WebSocketError::Handshake))?;
        if keys.next().is_some() {
            return Err(HttpError::WebSocket(WebSocketError::Handshake));
        }
        validate_client_key(key)?;

        for (_, value) in request
            .headers
            .iter()
            .filter(|(name, _)| name.eq_ignore_ascii_case("sec-websocket-protocol"))
        {
            let protocols = std::str::from_utf8(value)
                .map_err(|_| HttpError::WebSocket(WebSocketError::Handshake))?;
            if protocols
                .split(',')
                .map(trim_header_ows)
                .any(|protocol| !valid_protocol(protocol))
            {
                return Err(HttpError::WebSocket(WebSocketError::Handshake));
            }
        }

        if let Some(protocol) = options.protocol()
            && (!valid_protocol(protocol)
                || !request.headers.iter().any(|(name, value)| {
                    name.eq_ignore_ascii_case("sec-websocket-protocol")
                        && std::str::from_utf8(value)
                            .is_ok_and(|value| protocol_offered(Some(value), protocol))
                }))
        {
            return Err(HttpError::WebSocket(WebSocketError::Handshake));
        }

        let (accept, accept_len) = accept_value(key)?;
        let mut head = [0u8; RESPONSE_HEAD_MAX];
        let head_len = build_websocket_head(&mut head, &accept[..accept_len], options.protocol())?;
        self.begin_write()?;
        let mut machine = self.machine.get();
        machine.begin_upgrade().map_err(HttpError::from)?;
        self.machine.set(machine);
        match write_buffered(self.network, self.socket, &[&head[..head_len]]) {
            Ok(progress) => {
                let mut machine = self.machine.get();
                machine.finish_upgrade(progress);
                self.machine.set(machine);
            }
            Err(failure) => {
                fail_machine(&self.machine, failure.progress);
                return Err(write_failure_error(failure, self.write_timeout_phase.get()));
            }
        }
        Ok(ServerWebSocket::new(
            self.socket,
            self.upgrade_read_ahead,
            options.protocol(),
        ))
    }

    #[inline]
    fn request_keep_alive(&self) -> bool {
        self.machine.get().request_keep_alive() && self.request_body.get().is_complete()
    }

    fn begin_final(&self) -> Result<()> {
        self.begin_write()?;
        let mut machine = self.machine.get();
        if !self.request_body.get().is_complete() {
            machine.force_close();
        }
        machine.begin_final().map_err(HttpError::from)?;
        self.machine.set(machine);
        Ok(())
    }

    fn begin_write(&self) -> Result<()> {
        begin_response_write(
            self.system,
            &self.machine,
            self.handler_deadline,
            self.write_deadline,
            self.write_timeout_phase,
            self.write_timeout,
        )
    }

    fn finish_final(
        &self,
        attempt: std::result::Result<WriteProgress, WriteFailure>,
    ) -> Result<()> {
        match attempt {
            Ok(progress) => {
                let mut machine = self.machine.get();
                machine.finish_final(progress);
                self.machine.set(machine);
                Ok(())
            }
            Err(failure) => {
                fail_machine(&self.machine, failure.progress);
                Err(write_failure_error(failure, self.write_timeout_phase.get()))
            }
        }
    }
}

impl<'a> Response<'a> {
    /// An empty response with `status` and a custom allocator.
    pub fn new_in(status: u16, allocator: &'a dyn Allocator) -> Self {
        Self {
            status,
            headers: Headers::new_in(allocator),
            body: Vec::new_in(allocator),
        }
    }

    /// `200 OK` with a `text/plain; charset=utf-8` body and a custom allocator.
    pub fn text_in(body: &str, allocator: &'a dyn Allocator) -> Result<Self> {
        let mut response = Self::new_in(200, allocator);
        response
            .headers
            .set("content-type", "text/plain; charset=utf-8")
            .map_err(HttpError::from)?;
        response
            .body
            .try_reserve_exact(body.len())
            .map_err(|_| HttpError::AllocationFailed)?;
        response.body.extend_from_slice(body.as_bytes());
        Ok(response)
    }

    /// `200 OK` with an `application/json` body and a custom allocator.
    pub fn json_in(body: &str, allocator: &'a dyn Allocator) -> Result<Self> {
        let mut response = Self::new_in(200, allocator);
        response
            .headers
            .set("content-type", "application/json")
            .map_err(HttpError::from)?;
        response
            .body
            .try_reserve_exact(body.len())
            .map_err(|_| HttpError::AllocationFailed)?;
        response.body.extend_from_slice(body.as_bytes());
        Ok(response)
    }

    /// Response status code.
    pub const fn status(&self) -> u16 {
        self.status
    }

    /// Response headers.
    pub const fn headers(&self) -> &Headers<&'a dyn Allocator> {
        &self.headers
    }

    /// Mutable response headers.
    pub fn headers_mut(&mut self) -> &mut Headers<&'a dyn Allocator> {
        &mut self.headers
    }

    /// Response body bytes.
    pub fn body(&self) -> &[u8] {
        &self.body
    }

    /// Mutable response body storage.
    pub fn body_mut(&mut self) -> &mut Vec<u8, &'a dyn Allocator> {
        &mut self.body
    }

    /// Replaces the response status code.
    pub const fn with_status(mut self, status: u16) -> Self {
        self.status = status;
        self
    }

    /// Sets a header (chainable).
    pub fn with_header(mut self, name: impl AsRef<str>, value: impl AsRef<str>) -> Result<Self> {
        self.headers.set(name, value).map_err(HttpError::from)?;
        Ok(self)
    }
}
