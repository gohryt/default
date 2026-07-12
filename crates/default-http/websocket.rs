//! RFC 6455 handshake and taken-over duplex sessions.

use std::alloc::Allocator;

use base64::{Engine, prelude::BASE64_STANDARD};
use default_system::{Deadline, System};
use sha1::{Digest, Sha1};

use crate::{
    HttpError, Result, WebSocketError,
    conn::{Connection, write_parts_plain},
    deadline::DeadlineNetwork,
    websocket_machine::{IncomingFrame, WebSocketMachine, WebSocketMessageKind, WebSocketRole},
};

const WEBSOCKET_GUID: &[u8] = b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
const MESSAGE_READ_CHUNK: usize = 8 * 1024;

/// Explicit entropy capability used by a client handshake and every client-to-server mask.
/// Implementations must provide cryptographically unpredictable, non-repeating bytes.
pub trait WebSocketEntropy {
    /// Fills the entire slice with cryptographically secure bytes or reports failure.
    fn fill(&mut self, output: &mut [u8]) -> std::io::Result<()>;
}

/// Server handshake options. Extensions are intentionally unsupported until their codecs exist.
#[derive(Clone, Copy, Debug, Default)]
#[non_exhaustive]
#[must_use = "WebSocket acceptance options must be passed to ResponseWriter::accept_websocket"]
pub struct WebSocketAccept<'a> {
    protocol: Option<&'a str>,
}

impl<'a> WebSocketAccept<'a> {
    /// Accepts without negotiating a subprotocol.
    pub const fn new() -> Self {
        Self { protocol: None }
    }

    /// Selects exactly one protocol token previously offered by the client.
    pub const fn with_protocol(mut self, protocol: &'a str) -> Self {
        self.protocol = Some(protocol);
        self
    }

    /// Selected subprotocol, if any.
    pub const fn protocol(self) -> Option<&'a str> {
        self.protocol
    }
}

/// One lending frame/message chunk. `payload` borrows the caller's output slice.
pub struct WebSocketChunk<'a> {
    kind: WebSocketMessageKind,
    payload: &'a [u8],
    end_of_frame: bool,
    end_of_message: bool,
}

impl<'a> WebSocketChunk<'a> {
    /// Semantic kind of this frame/message chunk.
    pub const fn kind(&self) -> WebSocketMessageKind {
        self.kind
    }

    /// Decoded, unmasked payload borrowed from the caller's output slice.
    pub const fn payload(&self) -> &'a [u8] {
        self.payload
    }

    /// Whether this chunk consumed the final byte of its current wire frame.
    pub const fn end_of_frame(&self) -> bool {
        self.end_of_frame
    }

    /// Whether this chunk completes a data message or contains one complete control frame.
    pub const fn end_of_message(&self) -> bool {
        self.end_of_message
    }

    /// Peer close status, when a close payload contains one.
    pub fn close_code(&self) -> Option<u16> {
        (self.kind == WebSocketMessageKind::Close && self.payload.len() >= 2)
            .then(|| u16::from_be_bytes([self.payload[0], self.payload[1]]))
    }

    /// Validated peer close reason, when present.
    pub fn close_reason(&self) -> Option<&str> {
        if self.kind != WebSocketMessageKind::Close || self.payload.len() < 2 {
            return None;
        }
        std::str::from_utf8(&self.payload[2..]).ok()
    }
}

/// One complete owned message allocated in the caller-selected domain.
pub struct WebSocketMessage<A: Allocator> {
    kind: WebSocketMessageKind,
    payload: Vec<u8, A>,
}

impl<A: Allocator> WebSocketMessage<A> {
    /// Semantic message/control kind.
    pub const fn kind(&self) -> WebSocketMessageKind {
        self.kind
    }

    /// Complete decoded payload in the allocator supplied to `read_message_in`.
    pub fn payload(&self) -> &[u8] {
        &self.payload
    }

    /// Validated text for a text message; `None` for every other kind.
    pub fn text(&self) -> Option<&str> {
        if self.kind != WebSocketMessageKind::Text {
            return None;
        }
        // The incremental machine validates the complete text message before construction. Keep
        // this safe check as a local invariant guard because the owned type is public.
        std::str::from_utf8(&self.payload).ok()
    }

    /// Peer close status, when a close payload contains one.
    pub fn close_code(&self) -> Option<u16> {
        (self.kind == WebSocketMessageKind::Close && self.payload.len() >= 2)
            .then(|| u16::from_be_bytes([self.payload[0], self.payload[1]]))
    }

    /// Validated peer close reason, when present.
    pub fn close_reason(&self) -> Option<&str> {
        if self.kind != WebSocketMessageKind::Close || self.payload.len() < 2 {
            return None;
        }
        std::str::from_utf8(&self.payload[2..]).ok()
    }
}

#[derive(Clone, Copy)]
struct ActiveFrame {
    frame: IncomingFrame,
    remaining: u64,
    mask: Option<[u8; 4]>,
    mask_offset: usize,
}

#[derive(Default)]
struct WebSocketReader {
    active: Option<ActiveFrame>,
}

impl WebSocketReader {
    fn at_message_boundary(&self, machine: WebSocketMachine) -> bool {
        self.active.is_none() && machine.at_message_boundary()
    }
}

/// Client-side owned WebSocket transport. TLS state and HTTP read-ahead move into this value, while
/// each read/write receives the current frame's `System` capability and a fresh absolute operation
/// deadline. The transport can therefore be handed to another coroutine without retaining a
/// capability borrowed from its handshake frame.
#[must_use = "a WebSocket session should complete its close handshake or be explicitly aborted"]
pub struct ClientWebSocket<A: Allocator + Clone, Entropy> {
    connection: Option<Connection<A>>,
    entropy: Entropy,
    machine: WebSocketMachine,
    reader: WebSocketReader,
    protocol: Option<default_contract::String<A>>,
}

impl<A: Allocator + Clone, Entropy: WebSocketEntropy> ClientWebSocket<A, Entropy> {
    pub(crate) fn new(
        connection: Connection<A>,
        entropy: Entropy,
        protocol: Option<default_contract::String<A>>,
    ) -> Self {
        Self {
            connection: Some(connection),
            entropy,
            machine: WebSocketMachine::new(WebSocketRole::Client),
            reader: WebSocketReader::default(),
            protocol,
        }
    }

    /// Negotiated subprotocol, if the server selected one of the offered tokens.
    pub fn protocol(&self) -> Option<&str> {
        self.protocol.as_ref().map(default_contract::String::as_str)
    }

    /// Whether the close handshake is active, normally complete, or terminally failed.
    pub const fn terminal_state(&self) -> default_contract::TerminalState {
        self.machine.terminal_state()
    }

    /// Reads one lending payload chunk. Control frames must fit atomically in `output`; data
    /// frames may span calls. The returned payload borrows `output` and allocates nothing.
    pub fn read<'output>(
        &mut self,
        system: &dyn System,
        deadline: Deadline,
        output: &'output mut [u8],
    ) -> Result<WebSocketChunk<'output>> {
        if let Err(error) =
            crate::deadline::remaining(system, deadline, crate::TimeoutPhase::WebSocketRead)
        {
            return Err(error.into());
        }
        let network = DeadlineNetwork::new(system, deadline, crate::TimeoutPhase::WebSocketRead);
        let result = {
            let connection = self
                .connection
                .as_mut()
                .ok_or(HttpError::WebSocket(WebSocketError::Closed))?;
            read_chunk(&mut self.machine, &mut self.reader, output, |buffer| {
                connection.read_websocket(&network, buffer)
            })
        };
        if result.is_err() && self.machine.is_closed() {
            self.connection.take();
        }
        result
    }

    /// Aggregates one complete text/binary/close message in `allocator`, with `limit` applying to
    /// data payload bytes. Ping is answered and pong ignored without consuming that budget.
    pub fn read_message_in<Output: Allocator>(
        &mut self,
        system: &dyn System,
        deadline: Deadline,
        limit: usize,
        allocator: Output,
    ) -> Result<WebSocketMessage<Output>> {
        if !self.reader.at_message_boundary(self.machine) {
            return Err(HttpError::WebSocket(WebSocketError::InvalidFrame));
        }
        crate::deadline::remaining(system, deadline, crate::TimeoutPhase::WebSocketRead)
            .map_err(HttpError::from)?;
        let mut payload = Vec::new_in(allocator);
        let mut kind = None;
        let mut scratch = [0u8; MESSAGE_READ_CHUNK];
        loop {
            let available = limit.saturating_sub(payload.len());
            let reserve = available.min(scratch.len());
            if reserve != 0
                && payload.capacity() - payload.len() < reserve
                && payload.try_reserve(reserve).is_err()
            {
                if !payload.is_empty() || !self.reader.at_message_boundary(self.machine) {
                    self.poison();
                }
                return Err(HttpError::AllocationFailed);
            }
            let chunk = match self.read(system, deadline, &mut scratch) {
                Ok(chunk) => chunk,
                Err(error) => {
                    // A pre-expired aggregate operation is retryable only before it has consumed
                    // any message state. Once payload/header/fragment state was accepted, losing
                    // the aggregate result makes resumption ambiguous, so close terminally.
                    if !payload.is_empty() || !self.reader.at_message_boundary(self.machine) {
                        self.poison();
                    }
                    return Err(error);
                }
            };
            match chunk.kind() {
                WebSocketMessageKind::Text | WebSocketMessageKind::Binary => {
                    if chunk.payload().len() > available {
                        self.poison();
                        return Err(HttpError::WebSocket(WebSocketError::MessageTooLarge));
                    }
                    kind.get_or_insert(chunk.kind());
                    payload.extend_from_slice(chunk.payload());
                    if chunk.end_of_message() {
                        return Ok(WebSocketMessage {
                            kind: kind.expect("a data chunk establishes its message kind"),
                            payload,
                        });
                    }
                }
                WebSocketMessageKind::Ping => {
                    if let Err(error) = self.send_pong(system, deadline, chunk.payload()) {
                        self.poison();
                        return Err(error);
                    }
                }
                WebSocketMessageKind::Pong => {}
                WebSocketMessageKind::Close => {
                    let reply = self.machine.should_reply_close();
                    let mut close = [0u8; 125];
                    let close_len = chunk.payload().len();
                    close[..close_len].copy_from_slice(chunk.payload());
                    if reply
                        && let Err(error) = self.send_control(
                            system,
                            deadline,
                            WebSocketMessageKind::Close,
                            &close[..close_len],
                        )
                    {
                        self.poison();
                        return Err(error);
                    }
                    payload.clear();
                    if payload.try_reserve(close_len).is_err() {
                        self.poison();
                        return Err(HttpError::AllocationFailed);
                    }
                    payload.extend_from_slice(&close[..close_len]);
                    return Ok(WebSocketMessage {
                        kind: WebSocketMessageKind::Close,
                        payload,
                    });
                }
            }
        }
    }

    /// Sends one final, valid UTF-8 text frame.
    pub fn send_text(&mut self, system: &dyn System, deadline: Deadline, text: &str) -> Result<()> {
        self.send_frame(
            system,
            deadline,
            WebSocketMessageKind::Text,
            text.as_bytes(),
        )
    }

    /// Sends one final binary frame.
    pub fn send_binary(
        &mut self,
        system: &dyn System,
        deadline: Deadline,
        payload: &[u8],
    ) -> Result<()> {
        self.send_frame(system, deadline, WebSocketMessageKind::Binary, payload)
    }

    /// Sends a ping control frame (at most 125 bytes).
    pub fn send_ping(
        &mut self,
        system: &dyn System,
        deadline: Deadline,
        payload: &[u8],
    ) -> Result<()> {
        self.send_control(system, deadline, WebSocketMessageKind::Ping, payload)
    }

    /// Sends a pong control frame (at most 125 bytes).
    pub fn send_pong(
        &mut self,
        system: &dyn System,
        deadline: Deadline,
        payload: &[u8],
    ) -> Result<()> {
        self.send_control(system, deadline, WebSocketMessageKind::Pong, payload)
    }

    /// Starts or answers the close handshake with a validated code/reason.
    pub fn send_close(
        &mut self,
        system: &dyn System,
        deadline: Deadline,
        code: u16,
        reason: &str,
    ) -> Result<()> {
        let mut payload = [0u8; 125];
        let length = encode_close(code, reason, &mut payload)?;
        self.send_control(
            system,
            deadline,
            WebSocketMessageKind::Close,
            &payload[..length],
        )
    }

    /// Abandons the owned transport locally without writing a close frame.
    pub fn abort(mut self) {
        self.poison();
        self.connection.take();
    }

    fn send_control(
        &mut self,
        system: &dyn System,
        deadline: Deadline,
        kind: WebSocketMessageKind,
        payload: &[u8],
    ) -> Result<()> {
        self.send_frame(system, deadline, kind, payload)
    }

    fn send_frame(
        &mut self,
        system: &dyn System,
        deadline: Deadline,
        kind: WebSocketMessageKind,
        payload: &[u8],
    ) -> Result<()> {
        crate::deadline::remaining(system, deadline, crate::TimeoutPhase::WebSocketWrite)
            .map_err(HttpError::from)?;
        self.machine
            .validate_send(kind, payload.len())
            .map_err(HttpError::from)?;
        let mut mask = [0u8; 4];
        self.entropy
            .fill(&mut mask)
            .map_err(|_| HttpError::WebSocket(WebSocketError::Entropy))?;
        let mut header = [0u8; 14];
        let header_len = encode_frame_header(kind, payload.len(), Some(mask), &mut header);
        let network = DeadlineNetwork::new(system, deadline, crate::TimeoutPhase::WebSocketWrite);
        let attempt = self
            .connection
            .as_mut()
            .ok_or(HttpError::WebSocket(WebSocketError::Closed))?
            .write_websocket_masked(&network, &header[..header_len], payload, mask);
        if let Err(failure) = attempt {
            self.poison();
            return Err(failure.error.into());
        }
        self.machine.finish_send(kind);
        Ok(())
    }

    fn poison(&mut self) {
        let _ = self.machine.fail::<()>(WebSocketError::InvalidFrame);
        self.connection.take();
    }
}

impl<A: Allocator + Clone, Entropy> Drop for ClientWebSocket<A, Entropy> {
    fn drop(&mut self) {
        self.connection.take();
    }
}

/// Scoped server-side takeover. It exclusively owns HTTP read-ahead for the remainder of the
/// handler call and borrows the socket; every I/O edge takes the current frame's [`System`].
/// Returning from the handler ends HTTP connection management.
#[must_use = "a WebSocket session should complete its close handshake or be explicitly aborted"]
pub struct ServerWebSocket<'a> {
    socket: &'a default_system::Socket,
    read_ahead: &'a [u8],
    read_position: usize,
    machine: WebSocketMachine,
    reader: WebSocketReader,
    protocol: Option<&'a str>,
}

impl<'a> ServerWebSocket<'a> {
    pub(crate) const fn new(
        socket: &'a default_system::Socket,
        read_ahead: &'a [u8],
        protocol: Option<&'a str>,
    ) -> Self {
        Self {
            socket,
            read_ahead,
            read_position: 0,
            machine: WebSocketMachine::new(WebSocketRole::Server),
            reader: WebSocketReader { active: None },
            protocol,
        }
    }

    /// Negotiated subprotocol, if one was selected during acceptance.
    pub const fn protocol(&self) -> Option<&'a str> {
        self.protocol
    }

    /// Whether the close handshake is active, normally complete, or terminally failed.
    pub const fn terminal_state(&self) -> default_contract::TerminalState {
        self.machine.terminal_state()
    }

    /// Reads one lending decoded payload chunk, consuming HTTP read-ahead before socket I/O.
    pub fn read<'output>(
        &mut self,
        system: &dyn System,
        output: &'output mut [u8],
    ) -> Result<WebSocketChunk<'output>> {
        let socket = self.socket;
        let read_ahead = self.read_ahead;
        let read_position = &mut self.read_position;
        read_chunk(&mut self.machine, &mut self.reader, output, |buffer| {
            if *read_position < read_ahead.len() {
                let count = buffer.len().min(read_ahead.len() - *read_position);
                buffer[..count]
                    .copy_from_slice(&read_ahead[*read_position..*read_position + count]);
                *read_position += count;
                Ok(count)
            } else {
                system.recv(socket, buffer).map_err(HttpError::System)
            }
        })
    }

    /// Aggregates one complete message in `allocator` within `limit`, automatically handling
    /// ping/pong and the peer close reply.
    pub fn read_message_in<Output: Allocator>(
        &mut self,
        system: &dyn System,
        limit: usize,
        allocator: Output,
    ) -> Result<WebSocketMessage<Output>> {
        if !self.reader.at_message_boundary(self.machine) {
            return Err(HttpError::WebSocket(WebSocketError::InvalidFrame));
        }
        let mut payload = Vec::new_in(allocator);
        let mut kind = None;
        let mut scratch = [0u8; MESSAGE_READ_CHUNK];
        loop {
            let available = limit.saturating_sub(payload.len());
            let reserve = available.min(scratch.len());
            if reserve != 0
                && payload.capacity() - payload.len() < reserve
                && payload.try_reserve(reserve).is_err()
            {
                if !payload.is_empty() || !self.reader.at_message_boundary(self.machine) {
                    self.poison();
                }
                return Err(HttpError::AllocationFailed);
            }
            let chunk = self.read(system, &mut scratch)?;
            match chunk.kind() {
                WebSocketMessageKind::Text | WebSocketMessageKind::Binary => {
                    if chunk.payload().len() > available {
                        self.poison();
                        return Err(HttpError::WebSocket(WebSocketError::MessageTooLarge));
                    }
                    kind.get_or_insert(chunk.kind());
                    payload.extend_from_slice(chunk.payload());
                    if chunk.end_of_message() {
                        return Ok(WebSocketMessage {
                            kind: kind.expect("a data chunk establishes its message kind"),
                            payload,
                        });
                    }
                }
                WebSocketMessageKind::Ping => {
                    if let Err(error) = self.send_pong(system, chunk.payload()) {
                        self.poison();
                        return Err(error);
                    }
                }
                WebSocketMessageKind::Pong => {}
                WebSocketMessageKind::Close => {
                    let reply = self.machine.should_reply_close();
                    let mut close = [0u8; 125];
                    let close_len = chunk.payload().len();
                    close[..close_len].copy_from_slice(chunk.payload());
                    if reply
                        && let Err(error) = self.send_control(
                            system,
                            WebSocketMessageKind::Close,
                            &close[..close_len],
                        )
                    {
                        self.poison();
                        return Err(error);
                    }
                    payload.clear();
                    if payload.try_reserve(close_len).is_err() {
                        self.poison();
                        return Err(HttpError::AllocationFailed);
                    }
                    payload.extend_from_slice(&close[..close_len]);
                    return Ok(WebSocketMessage {
                        kind: WebSocketMessageKind::Close,
                        payload,
                    });
                }
            }
        }
    }

    /// Sends one final UTF-8 text frame.
    pub fn send_text(&mut self, system: &dyn System, text: &str) -> Result<()> {
        self.send_frame(system, WebSocketMessageKind::Text, text.as_bytes())
    }

    /// Sends one final binary frame.
    pub fn send_binary(&mut self, system: &dyn System, payload: &[u8]) -> Result<()> {
        self.send_frame(system, WebSocketMessageKind::Binary, payload)
    }

    /// Sends a ping control frame (at most 125 bytes).
    pub fn send_ping(&mut self, system: &dyn System, payload: &[u8]) -> Result<()> {
        self.send_control(system, WebSocketMessageKind::Ping, payload)
    }

    /// Sends a pong control frame (at most 125 bytes).
    pub fn send_pong(&mut self, system: &dyn System, payload: &[u8]) -> Result<()> {
        self.send_control(system, WebSocketMessageKind::Pong, payload)
    }

    /// Starts or answers the close handshake with a validated code/reason.
    pub fn send_close(&mut self, system: &dyn System, code: u16, reason: &str) -> Result<()> {
        let mut payload = [0u8; 125];
        let length = encode_close(code, reason, &mut payload)?;
        self.send_control(system, WebSocketMessageKind::Close, &payload[..length])
    }

    /// Poisons the scoped session locally without writing a close frame.
    pub fn abort(mut self) {
        self.poison();
    }

    fn send_control(
        &mut self,
        system: &dyn System,
        kind: WebSocketMessageKind,
        payload: &[u8],
    ) -> Result<()> {
        self.send_frame(system, kind, payload)
    }

    fn send_frame(
        &mut self,
        system: &dyn System,
        kind: WebSocketMessageKind,
        payload: &[u8],
    ) -> Result<()> {
        self.machine
            .validate_send(kind, payload.len())
            .map_err(HttpError::from)?;
        let mut header = [0u8; 14];
        let header_len = encode_frame_header(kind, payload.len(), None, &mut header);
        if let Err(failure) =
            write_parts_plain(system, self.socket, &[&header[..header_len], payload])
        {
            self.poison();
            return Err(HttpError::System(failure.error));
        }
        self.machine.finish_send(kind);
        Ok(())
    }

    fn poison(&mut self) {
        let _ = self.machine.fail::<()>(WebSocketError::InvalidFrame);
    }
}

fn read_chunk<'output>(
    machine: &mut WebSocketMachine,
    reader: &mut WebSocketReader,
    output: &'output mut [u8],
    mut read: impl FnMut(&mut [u8]) -> Result<usize>,
) -> Result<WebSocketChunk<'output>> {
    if reader.active.is_none() {
        let mut base = [0u8; 2];
        read_exact(&mut read, &mut base).map_err(|error| poison_io(machine, error))?;
        let fin = base[0] & 0x80 != 0;
        let rsv = (base[0] >> 4) & 0x07;
        let opcode = base[0] & 0x0f;
        let masked = base[1] & 0x80 != 0;
        let short = base[1] & 0x7f;
        let length = match short {
            126 => {
                let mut extended = [0u8; 2];
                read_exact(&mut read, &mut extended).map_err(|error| poison_io(machine, error))?;
                let length = u64::from(u16::from_be_bytes(extended));
                if length < 126 {
                    return machine
                        .fail(WebSocketError::InvalidFrame)
                        .map_err(HttpError::from);
                }
                length
            }
            127 => {
                let mut extended = [0u8; 8];
                read_exact(&mut read, &mut extended).map_err(|error| poison_io(machine, error))?;
                let length = u64::from_be_bytes(extended);
                if length <= u64::from(u16::MAX) || length & (1 << 63) != 0 {
                    return machine
                        .fail(WebSocketError::InvalidFrame)
                        .map_err(HttpError::from);
                }
                length
            }
            length => u64::from(length),
        };
        let mask = if masked {
            let mut mask = [0u8; 4];
            read_exact(&mut read, &mut mask).map_err(|error| poison_io(machine, error))?;
            Some(mask)
        } else {
            None
        };
        let frame = machine
            .begin_incoming(fin, rsv, opcode, masked, length)
            .map_err(HttpError::from)?;
        reader.active = Some(ActiveFrame {
            frame,
            remaining: length,
            mask,
            mask_offset: 0,
        });
    }

    let active = reader.active.as_mut().expect("frame initialized above");
    if active.remaining != 0
        && (output.is_empty()
            || active.frame.control
                && active.remaining > u64::try_from(output.len()).unwrap_or(u64::MAX))
    {
        return Err(HttpError::WebSocket(WebSocketError::OutputTooSmall));
    }
    let count = usize::try_from(active.remaining)
        .unwrap_or(usize::MAX)
        .min(output.len());
    if count != 0 {
        read_exact(&mut read, &mut output[..count]).map_err(|error| poison_io(machine, error))?;
        if let Some(mask) = active.mask {
            for (index, byte) in output[..count].iter_mut().enumerate() {
                *byte ^= mask[(active.mask_offset + index) % mask.len()];
            }
        }
        active.mask_offset = (active.mask_offset + count % 4) % 4;
        active.remaining -= count as u64;
        machine
            .consume_payload(active.frame, &output[..count])
            .map_err(HttpError::from)?;
    }
    let end_of_frame = active.remaining == 0;
    let frame = active.frame;
    if end_of_frame {
        if frame.kind == WebSocketMessageKind::Close {
            validate_close_payload(&output[..count]).map_err(|error| {
                let _ = machine.fail::<()>(error);
                HttpError::WebSocket(error)
            })?;
        }
        machine.finish_incoming(frame).map_err(HttpError::from)?;
        reader.active = None;
    }
    Ok(WebSocketChunk {
        kind: frame.kind,
        payload: &output[..count],
        end_of_frame,
        end_of_message: end_of_frame && (frame.control || frame.message_end()),
    })
}

fn read_exact(
    read: &mut impl FnMut(&mut [u8]) -> Result<usize>,
    mut output: &mut [u8],
) -> Result<()> {
    while !output.is_empty() {
        let count = read(output)?;
        if count == 0 {
            return Err(HttpError::UnexpectedEof);
        }
        if count > output.len() {
            return Err(HttpError::System(std::io::Error::from(
                std::io::ErrorKind::InvalidData,
            )));
        }
        output = &mut output[count..];
    }
    Ok(())
}

fn poison_io(machine: &mut WebSocketMachine, error: HttpError) -> HttpError {
    let _ = machine.fail::<()>(WebSocketError::InvalidFrame);
    error
}

fn encode_frame_header(
    kind: WebSocketMessageKind,
    payload_length: usize,
    mask: Option<[u8; 4]>,
    output: &mut [u8; 14],
) -> usize {
    let opcode = match kind {
        WebSocketMessageKind::Text => 0x1,
        WebSocketMessageKind::Binary => 0x2,
        WebSocketMessageKind::Close => 0x8,
        WebSocketMessageKind::Ping => 0x9,
        WebSocketMessageKind::Pong => 0xa,
    };
    output[0] = 0x80 | opcode;
    let mask_bit = if mask.is_some() { 0x80 } else { 0 };
    let mut cursor = 2usize;
    match payload_length {
        0..=125 => output[1] = mask_bit | payload_length as u8,
        126..=65535 => {
            output[1] = mask_bit | 126;
            output[2..4].copy_from_slice(&(payload_length as u16).to_be_bytes());
            cursor = 4;
        }
        _ => {
            output[1] = mask_bit | 127;
            output[2..10].copy_from_slice(&(payload_length as u64).to_be_bytes());
            cursor = 10;
        }
    }
    if let Some(mask) = mask {
        output[cursor..cursor + mask.len()].copy_from_slice(&mask);
        cursor += mask.len();
    }
    cursor
}

fn encode_close(code: u16, reason: &str, output: &mut [u8; 125]) -> Result<usize> {
    if !valid_close_code(code) || reason.len() > 123 {
        return Err(HttpError::WebSocket(WebSocketError::InvalidClose));
    }
    output[..2].copy_from_slice(&code.to_be_bytes());
    output[2..2 + reason.len()].copy_from_slice(reason.as_bytes());
    Ok(reason.len() + 2)
}

fn validate_close_payload(payload: &[u8]) -> std::result::Result<(), WebSocketError> {
    if payload.is_empty() {
        return Ok(());
    }
    if payload.len() == 1 {
        return Err(WebSocketError::InvalidClose);
    }
    let code = u16::from_be_bytes([payload[0], payload[1]]);
    if !valid_close_code(code) || std::str::from_utf8(&payload[2..]).is_err() {
        return Err(WebSocketError::InvalidClose);
    }
    Ok(())
}

fn valid_close_code(code: u16) -> bool {
    matches!(code, 1000..=1014 if !matches!(code, 1004..=1006)) || (3000..=4999).contains(&code)
}

pub(crate) fn make_client_key<Entropy: WebSocketEntropy>(
    entropy: &mut Entropy,
) -> Result<([u8; 24], usize)> {
    let mut nonce = [0u8; 16];
    entropy
        .fill(&mut nonce)
        .map_err(|_| HttpError::WebSocket(WebSocketError::Entropy))?;
    let mut encoded = [0u8; 24];
    let length = BASE64_STANDARD
        .encode_slice(nonce, &mut encoded)
        .map_err(|_| HttpError::WebSocket(WebSocketError::Handshake))?;
    Ok((encoded, length))
}

pub(crate) fn validate_client_key(key: &str) -> Result<()> {
    let mut decoded = [0u8; 16];
    let length = BASE64_STANDARD
        .decode_slice(key.as_bytes(), &mut decoded)
        .map_err(|_| HttpError::WebSocket(WebSocketError::Handshake))?;
    if length != decoded.len() {
        return Err(HttpError::WebSocket(WebSocketError::Handshake));
    }
    Ok(())
}

pub(crate) fn accept_value(key: &str) -> Result<([u8; 28], usize)> {
    let mut hasher = Sha1::new();
    hasher.update(key.as_bytes());
    hasher.update(WEBSOCKET_GUID);
    let digest = hasher.finalize();
    let mut encoded = [0u8; 28];
    let length = BASE64_STANDARD
        .encode_slice(digest, &mut encoded)
        .map_err(|_| HttpError::WebSocket(WebSocketError::Handshake))?;
    Ok((encoded, length))
}

pub(crate) fn has_header_token(value: &str, token: &str) -> bool {
    value
        .split(',')
        .any(|value| trim_header_ows(value).eq_ignore_ascii_case(token))
}

pub(crate) fn protocol_offered(value: Option<&str>, protocol: &str) -> bool {
    value.is_some_and(|value| {
        value
            .split(',')
            .any(|offered| trim_header_ows(offered) == protocol)
    })
}

pub(crate) fn trim_header_ows(value: &str) -> &str {
    value.trim_matches([' ', '\t'])
}

pub(crate) fn valid_protocol(protocol: &str) -> bool {
    !protocol.is_empty()
        && protocol.as_bytes().iter().all(|byte| {
            byte.is_ascii_alphanumeric()
                || matches!(
                    byte,
                    b'!' | b'#'
                        | b'$'
                        | b'%'
                        | b'&'
                        | b'\''
                        | b'*'
                        | b'+'
                        | b'-'
                        | b'.'
                        | b'^'
                        | b'_'
                        | b'`'
                        | b'|'
                        | b'~'
                )
        })
}

#[cfg(test)]
#[path = "websocket_test.rs"]
mod websocket_test;
