//! Pure RFC 6455 connection, fragmentation, masking, and UTF-8 transitions.

use default_contract::TerminalState;

use crate::WebSocketError;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WebSocketRole {
    Client,
    Server,
}

/// Semantic payload carried by a WebSocket frame/message.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum WebSocketMessageKind {
    /// A UTF-8 text message (possibly assembled from continuation frames).
    Text,
    /// An opaque binary message.
    Binary,
    /// A ping control frame.
    Ping,
    /// A pong control frame.
    Pong,
    /// A close control frame.
    Close,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WebSocketPhase {
    Open,
    CloseSent,
    CloseReceived,
    Closed,
    Failed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct IncomingFrame {
    pub(crate) opcode: u8,
    pub(crate) kind: WebSocketMessageKind,
    pub(crate) fin: bool,
    pub(crate) control: bool,
}

impl IncomingFrame {
    pub(crate) const fn message_end(self) -> bool {
        !self.control && self.fin
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Utf8State {
    remaining: u8,
    next_min: u8,
    next_max: u8,
}

impl Utf8State {
    fn reset(&mut self) {
        *self = Self::default();
    }

    fn consume(&mut self, bytes: &[u8]) -> Result<(), WebSocketError> {
        for &byte in bytes {
            if self.remaining != 0 {
                if !(self.next_min..=self.next_max).contains(&byte) {
                    return Err(WebSocketError::InvalidUtf8);
                }
                self.remaining -= 1;
                self.next_min = 0x80;
                self.next_max = 0xbf;
                continue;
            }
            match byte {
                0x00..=0x7f => {}
                0xc2..=0xdf => self.start(1, 0x80, 0xbf),
                0xe0 => self.start(2, 0xa0, 0xbf),
                0xe1..=0xec | 0xee..=0xef => self.start(2, 0x80, 0xbf),
                0xed => self.start(2, 0x80, 0x9f),
                0xf0 => self.start(3, 0x90, 0xbf),
                0xf1..=0xf3 => self.start(3, 0x80, 0xbf),
                0xf4 => self.start(3, 0x80, 0x8f),
                _ => return Err(WebSocketError::InvalidUtf8),
            }
        }
        Ok(())
    }

    fn start(&mut self, remaining: u8, next_min: u8, next_max: u8) {
        self.remaining = remaining;
        self.next_min = next_min;
        self.next_max = next_max;
    }

    const fn is_complete(self) -> bool {
        self.remaining == 0
    }
}

/// State for one taken-over WebSocket connection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WebSocketMachine {
    role: WebSocketRole,
    phase: WebSocketPhase,
    fragmented: Option<WebSocketMessageKind>,
    utf8: Utf8State,
}

impl WebSocketMachine {
    pub(crate) const fn new(role: WebSocketRole) -> Self {
        Self {
            role,
            phase: WebSocketPhase::Open,
            fragmented: None,
            utf8: Utf8State {
                remaining: 0,
                next_min: 0,
                next_max: 0,
            },
        }
    }

    #[cfg(test)]
    pub(crate) const fn phase(self) -> WebSocketPhase {
        self.phase
    }

    pub(crate) const fn should_reply_close(self) -> bool {
        matches!(self.phase, WebSocketPhase::CloseReceived)
    }

    pub(crate) const fn is_closed(self) -> bool {
        matches!(self.phase, WebSocketPhase::Closed | WebSocketPhase::Failed)
    }

    pub(crate) const fn terminal_state(self) -> TerminalState {
        match self.phase {
            WebSocketPhase::Closed => TerminalState::Complete,
            WebSocketPhase::Failed => TerminalState::Failed,
            WebSocketPhase::Open | WebSocketPhase::CloseSent | WebSocketPhase::CloseReceived => {
                TerminalState::Active
            }
        }
    }

    pub(crate) const fn at_message_boundary(self) -> bool {
        self.fragmented.is_none()
    }

    pub(crate) fn begin_incoming(
        &mut self,
        fin: bool,
        rsv: u8,
        opcode: u8,
        masked: bool,
        length: u64,
    ) -> Result<IncomingFrame, WebSocketError> {
        if self.is_closed() {
            return Err(WebSocketError::Closed);
        }
        if rsv != 0 {
            return self.fail(WebSocketError::InvalidFrame);
        }
        let expected_mask = matches!(self.role, WebSocketRole::Server);
        if masked != expected_mask {
            return self.fail(WebSocketError::InvalidMask);
        }

        let (kind, control) = match opcode {
            0x0 => {
                let Some(kind) = self.fragmented else {
                    return self.fail(WebSocketError::InvalidFrame);
                };
                (kind, false)
            }
            0x1 => (WebSocketMessageKind::Text, false),
            0x2 => (WebSocketMessageKind::Binary, false),
            0x8 => (WebSocketMessageKind::Close, true),
            0x9 => (WebSocketMessageKind::Ping, true),
            0xa => (WebSocketMessageKind::Pong, true),
            _ => return self.fail(WebSocketError::InvalidFrame),
        };
        if matches!(self.phase, WebSocketPhase::CloseReceived)
            || matches!(self.phase, WebSocketPhase::CloseSent)
                && kind != WebSocketMessageKind::Close
        {
            return self.fail(WebSocketError::Closed);
        }
        if control && (!fin || length > 125) {
            return self.fail(WebSocketError::InvalidFrame);
        }
        if !control {
            if matches!(opcode, 0x1 | 0x2) && self.fragmented.is_some() {
                return self.fail(WebSocketError::InvalidFrame);
            }
            if kind == WebSocketMessageKind::Text && opcode == 0x1 {
                self.utf8.reset();
            }
        }
        Ok(IncomingFrame {
            opcode,
            kind,
            fin,
            control,
        })
    }

    pub(crate) fn consume_payload(
        &mut self,
        frame: IncomingFrame,
        bytes: &[u8],
    ) -> Result<(), WebSocketError> {
        if !frame.control
            && frame.kind == WebSocketMessageKind::Text
            && let Err(error) = self.utf8.consume(bytes)
        {
            return self.fail(error);
        }
        Ok(())
    }

    pub(crate) fn finish_incoming(&mut self, frame: IncomingFrame) -> Result<(), WebSocketError> {
        if frame.control {
            if frame.kind == WebSocketMessageKind::Close {
                self.phase = match self.phase {
                    WebSocketPhase::Open => WebSocketPhase::CloseReceived,
                    WebSocketPhase::CloseSent => WebSocketPhase::Closed,
                    phase => phase,
                };
            }
            return Ok(());
        }

        if frame.kind == WebSocketMessageKind::Text
            && frame.message_end()
            && !self.utf8.is_complete()
        {
            return self.fail(WebSocketError::InvalidUtf8);
        }
        match frame.opcode {
            0x1 | 0x2 if !frame.fin => self.fragmented = Some(frame.kind),
            0x0 if frame.fin => self.fragmented = None,
            _ => {}
        }
        Ok(())
    }

    pub(crate) fn validate_send(
        self,
        kind: WebSocketMessageKind,
        length: usize,
    ) -> Result<(), WebSocketError> {
        let control = matches!(
            kind,
            WebSocketMessageKind::Ping | WebSocketMessageKind::Pong | WebSocketMessageKind::Close
        );
        if control && length > 125 {
            return Err(WebSocketError::InvalidFrame);
        }
        let Ok(wire_length) = u64::try_from(length) else {
            return Err(WebSocketError::MessageTooLarge);
        };
        if wire_length > 0x7fff_ffff_ffff_ffff {
            return Err(WebSocketError::MessageTooLarge);
        }
        match (self.phase, kind) {
            (WebSocketPhase::Open, _) => Ok(()),
            (WebSocketPhase::CloseReceived, WebSocketMessageKind::Close) => Ok(()),
            _ => Err(WebSocketError::Closed),
        }
    }

    pub(crate) fn finish_send(&mut self, kind: WebSocketMessageKind) {
        if kind == WebSocketMessageKind::Close {
            self.phase = match self.phase {
                WebSocketPhase::Open => WebSocketPhase::CloseSent,
                WebSocketPhase::CloseReceived => WebSocketPhase::Closed,
                phase => phase,
            };
        }
    }

    pub(crate) fn fail<T>(&mut self, error: WebSocketError) -> Result<T, WebSocketError> {
        self.phase = WebSocketPhase::Failed;
        Err(error)
    }
}

#[cfg(test)]
#[path = "websocket_machine_test.rs"]
mod websocket_machine_test;
