//! Pure inbound HTTP body state transitions shared by server requests and client responses.

use crate::{HeaderError, ParseError, message::validate_header};

pub(crate) fn parse_chunk_size(line: &[u8]) -> Result<u64, ParseError> {
    let mut parts = line.splitn(2, |&byte| byte == b';');
    let size = parts.next().unwrap_or_default();
    if size.is_empty() || !size.iter().all(u8::is_ascii_hexdigit) {
        return Err(ParseError::InvalidChunk);
    }
    if let Some(extensions) = parts.next() {
        for extension in extensions.split(|&byte| byte == b';') {
            let extension = trim_ows(extension);
            let name = extension
                .split(|&byte| byte == b'=')
                .next()
                .unwrap_or_default();
            if name.is_empty()
                || validate_header(name, b"").is_err()
                || extension
                    .iter()
                    .any(|&byte| byte < b' ' && byte != b'\t' || byte == 0x7f)
            {
                return Err(ParseError::InvalidChunk);
            }
        }
    }
    size.iter().try_fold(0u64, |value, byte| {
        value
            .checked_mul(16)
            .and_then(|value| value.checked_add(u64::from(hex_value(*byte))))
            .ok_or(ParseError::BodyTooLarge)
    })
}

pub(crate) fn validate_trailer(line: &[u8]) -> Result<(), ParseError> {
    let Some(colon) = line.iter().position(|&byte| byte == b':') else {
        return Err(ParseError::InvalidChunk);
    };
    let name = &line[..colon];
    let value = trim_ows(&line[colon + 1..]);
    if name.eq_ignore_ascii_case(b"content-length")
        || name.eq_ignore_ascii_case(b"transfer-encoding")
        || name.eq_ignore_ascii_case(b"connection")
    {
        return Err(ParseError::InvalidChunk);
    }
    validate_header(name, value).map_err(|error| match error {
        HeaderError::InvalidName => ParseError::Token,
        HeaderError::InvalidValue | HeaderError::AllocationFailed => ParseError::Malformed,
    })
}

fn trim_ows(mut value: &[u8]) -> &[u8] {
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

fn hex_value(byte: u8) -> u8 {
    match byte {
        b'0'..=b'9' => byte - b'0',
        b'a'..=b'f' => byte - b'a' + 10,
        b'A'..=b'F' => byte - b'A' + 10,
        _ => 0,
    }
}

/// Wire framing selected for an inbound server request body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum RequestBodyKind {
    /// No request body is present.
    Empty,
    /// A `Content-Length` delimits the body.
    Fixed,
    /// HTTP/1.1 chunk framing delimits the body.
    Chunked,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ChunkPhase {
    Size,
    Data,
    DataEnd,
    Trailers,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum InboundBodyPhase {
    Empty,
    Fixed {
        remaining: u64,
    },
    Chunked {
        phase: ChunkPhase,
        chunk_remaining: u64,
        budget_remaining: u64,
    },
    /// Response-only framing: decoded bytes continue until transport EOF.
    UntilClose,
    Complete,
    Failed,
}

/// State for one decoded inbound HTTP body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct InboundBodyMachine {
    phase: InboundBodyPhase,
}

impl InboundBodyMachine {
    pub(crate) const fn empty() -> Self {
        Self {
            phase: InboundBodyPhase::Empty,
        }
    }

    pub(crate) const fn fixed(content_length: u64) -> Self {
        if content_length == 0 {
            Self::empty()
        } else {
            Self {
                phase: InboundBodyPhase::Fixed {
                    remaining: content_length,
                },
            }
        }
    }

    pub(crate) const fn chunked(max_decoded_body: u64) -> Self {
        Self {
            phase: InboundBodyPhase::Chunked {
                phase: ChunkPhase::Size,
                chunk_remaining: 0,
                budget_remaining: max_decoded_body,
            },
        }
    }

    pub(crate) const fn until_close() -> Self {
        Self {
            phase: InboundBodyPhase::UntilClose,
        }
    }

    pub(crate) const fn phase(self) -> InboundBodyPhase {
        self.phase
    }

    pub(crate) const fn is_complete(self) -> bool {
        matches!(
            self.phase,
            InboundBodyPhase::Empty | InboundBodyPhase::Complete
        )
    }

    pub(crate) const fn is_failed(self) -> bool {
        matches!(self.phase, InboundBodyPhase::Failed)
    }

    pub(crate) const fn size_hint(self) -> Option<u64> {
        match self.phase {
            InboundBodyPhase::Empty | InboundBodyPhase::Complete => Some(0),
            InboundBodyPhase::Fixed { remaining } => Some(remaining),
            InboundBodyPhase::Chunked { .. }
            | InboundBodyPhase::UntilClose
            | InboundBodyPhase::Failed => None,
        }
    }

    pub(crate) fn readable(self, capacity: usize) -> Result<usize, ParseError> {
        if self.is_failed() {
            return Err(ParseError::Malformed);
        }
        let remaining = match self.phase {
            InboundBodyPhase::Fixed { remaining } => remaining,
            InboundBodyPhase::Chunked {
                phase: ChunkPhase::Data,
                chunk_remaining,
                ..
            } => chunk_remaining,
            InboundBodyPhase::UntilClose => return Ok(capacity),
            _ => 0,
        };
        Ok(capacity.min(usize::try_from(remaining).unwrap_or(usize::MAX)))
    }

    pub(crate) fn commit_read(&mut self, count: usize) -> Result<(), ParseError> {
        let count = u64::try_from(count).map_err(|_| ParseError::BodyTooLarge)?;
        match &mut self.phase {
            InboundBodyPhase::Fixed { remaining } if count <= *remaining => {
                *remaining -= count;
                if *remaining == 0 {
                    self.phase = InboundBodyPhase::Complete;
                }
                Ok(())
            }
            InboundBodyPhase::Chunked {
                phase,
                chunk_remaining,
                ..
            } if *phase == ChunkPhase::Data && count <= *chunk_remaining => {
                *chunk_remaining -= count;
                if *chunk_remaining == 0 {
                    *phase = ChunkPhase::DataEnd;
                }
                Ok(())
            }
            InboundBodyPhase::UntilClose => Ok(()),
            _ => Err(ParseError::Malformed),
        }
    }

    pub(crate) fn begin_chunk(&mut self, size: u64) -> Result<(), ParseError> {
        let InboundBodyPhase::Chunked {
            phase,
            chunk_remaining,
            budget_remaining,
        } = &mut self.phase
        else {
            return Err(ParseError::Malformed);
        };
        if *phase != ChunkPhase::Size {
            return Err(ParseError::Malformed);
        }
        if size == 0 {
            *phase = ChunkPhase::Trailers;
            return Ok(());
        }
        if size > *budget_remaining {
            return Err(ParseError::BodyTooLarge);
        }
        *budget_remaining -= size;
        *chunk_remaining = size;
        *phase = ChunkPhase::Data;
        Ok(())
    }

    pub(crate) fn finish_data_end(&mut self) -> Result<(), ParseError> {
        let InboundBodyPhase::Chunked {
            phase,
            chunk_remaining,
            ..
        } = &mut self.phase
        else {
            return Err(ParseError::Malformed);
        };
        if *phase != ChunkPhase::DataEnd || *chunk_remaining != 0 {
            return Err(ParseError::Malformed);
        }
        *phase = ChunkPhase::Size;
        Ok(())
    }

    pub(crate) fn finish_trailers(&mut self) -> Result<(), ParseError> {
        match self.phase {
            InboundBodyPhase::Chunked {
                phase: ChunkPhase::Trailers,
                ..
            } => {
                self.phase = InboundBodyPhase::Complete;
                Ok(())
            }
            _ => Err(ParseError::Malformed),
        }
    }

    pub(crate) fn finish_until_close(&mut self) -> Result<(), ParseError> {
        if self.phase != InboundBodyPhase::UntilClose {
            return Err(ParseError::Malformed);
        }
        self.phase = InboundBodyPhase::Complete;
        Ok(())
    }

    pub(crate) fn fail(&mut self) {
        if !self.is_complete() {
            self.phase = InboundBodyPhase::Failed;
        }
    }
}

#[cfg(test)]
#[path = "inbound_body_machine_test.rs"]
mod inbound_body_machine_test;
