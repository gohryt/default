//! Response head framing and socket write helpers for the HTTP server.

use std::{
    alloc::Allocator,
    cell::Cell,
};

use default_contract::{
    Network as GenericNetwork, SocketWriter as GenericSocketWriter,
    WriteProgress,
};

use crate::{
    WebSocketError,
    error::{HttpError, ResponseError, Result, TimeoutPhase},
    message::Headers,
    outbound_body_machine::OutboundBodyError,
    server_machine::ResponseMachine,
    websocket::valid_protocol,
};

use crate::server::io::timeout_or_system;


#[derive(Clone, Copy)]
pub(crate) enum Framing {
    ContentLength(usize),
    Chunked,
}

#[derive(Clone, Copy)]
pub(crate) struct HeadSpec {
    pub(crate) status: u16,
    pub(crate) framing: Framing,
    pub(crate) keep_alive: bool,
    pub(crate) head_only: bool,
    pub(crate) body_present: bool,
    pub(crate) streaming: bool,
}

#[derive(Debug)]
pub(crate) struct WriteFailure {
    pub(crate) error: std::io::Error,
    pub(crate) progress: Option<WriteProgress>,
}

pub(crate) fn write_failure_error(failure: WriteFailure, timeout_phase: TimeoutPhase) -> HttpError {
    timeout_or_system(failure.error, timeout_phase)
}

pub(crate) fn response_body_error(error: OutboundBodyError) -> HttpError {
    HttpError::Response(match error {
        OutboundBodyError::AlreadyComplete => ResponseError::AlreadyCommitted,
        OutboundBodyError::ContentLengthMismatch => ResponseError::ContentLengthMismatch,
    })
}

pub(crate) fn fail_machine(machine: &Cell<ResponseMachine>, progress: Option<WriteProgress>) {
    let mut state = machine.get();
    state.fail(progress);
    machine.set(state);
}

pub(crate) fn write_direct<SocketType>(
    network: &dyn GenericNetwork<SocketType>,
    socket: &SocketType,
    bytes: &[u8],
) -> std::result::Result<WriteProgress, WriteFailure> {
    let mut progress = WriteProgress::new();
    if bytes.is_empty() {
        let transitioned = progress.complete();
        debug_assert!(transitioned);
        return Ok(progress);
    }
    let transitioned = progress.begin_io();
    debug_assert!(transitioned);
    let mut written = 0;
    while written < bytes.len() {
        let remaining = bytes.len() - written;
        match network.send(socket, &bytes[written..]) {
            Ok(0) => {
                let transitioned = progress.fail();
                debug_assert!(transitioned);
                return Err(WriteFailure {
                    error: std::io::Error::from(std::io::ErrorKind::WriteZero),
                    progress: Some(progress),
                });
            }
            Ok(count) if count <= remaining => written += count,
            Ok(_) => {
                let transitioned = progress.fail();
                debug_assert!(transitioned);
                return Err(WriteFailure {
                    error: std::io::Error::from(std::io::ErrorKind::InvalidData),
                    progress: Some(progress),
                });
            }
            Err(error) => {
                let transitioned = progress.fail();
                debug_assert!(transitioned);
                return Err(WriteFailure {
                    error,
                    progress: Some(progress),
                });
            }
        }
    }
    let transitioned = progress.complete();
    debug_assert!(transitioned);
    Ok(progress)
}

pub(crate) fn write_buffered<SocketType>(
    network: &dyn GenericNetwork<SocketType>,
    socket: &SocketType,
    parts: &[&[u8]],
) -> std::result::Result<WriteProgress, WriteFailure> {
    let mut storage = [0; 4096];
    let mut writer = GenericSocketWriter::new(network, socket, &mut storage);
    for part in parts {
        if let Err(error) = writer.write(part) {
            return Err(WriteFailure {
                error,
                progress: Some(writer.progress()),
            });
        }
    }
    if let Err(error) = writer.flush() {
        return Err(WriteFailure {
            error,
            progress: Some(writer.progress()),
        });
    }
    Ok(writer.progress())
}

/// Append `bytes` into a stack head buffer.
#[inline]
pub(crate) fn head_push(buf: &mut [u8], n: &mut usize, bytes: &[u8]) -> Result<()> {
    let end = n.saturating_add(bytes.len());
    if end > buf.len() {
        return Err(HttpError::System(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "response head larger than stack framing buffer",
        )));
    }
    buf[*n..end].copy_from_slice(bytes);
    *n = end;
    Ok(())
}

/// Decimal-encode `value` into `buf` starting at `*n` (no heap, no `fmt::Write` to Vec).
#[inline]
pub(crate) fn head_push_usize(buf: &mut [u8], n: &mut usize, value: usize) -> Result<()> {
    let mut tmp = [0u8; 20];
    let mut v = value;
    let mut i = tmp.len();
    loop {
        i -= 1;
        tmp[i] = b'0' + (v % 10) as u8;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    head_push(buf, n, &tmp[i..])
}

#[inline]
pub(crate) fn head_push_u16(buf: &mut [u8], n: &mut usize, value: u16) -> Result<()> {
    head_push_usize(buf, n, value as usize)
}

#[inline]
pub(crate) fn framing_header(name: &str) -> bool {
    name.eq_ignore_ascii_case("content-length")
        || name.eq_ignore_ascii_case("transfer-encoding")
        || name.eq_ignore_ascii_case("connection")
}

pub(crate) fn validate_final_status(status: u16) -> Result<()> {
    if (200..=999).contains(&status) {
        Ok(())
    } else {
        Err(HttpError::Response(ResponseError::InvalidStatus))
    }
}

pub(crate) fn no_body_status(status: u16) -> bool {
    matches!(status, 204 | 205 | 304)
}

pub(crate) fn write_status_line(buf: &mut [u8], n: &mut usize, status: u16) -> Result<()> {
    let reason = reason_phrase(status);
    head_push(buf, n, b"HTTP/1.1 ")?;
    head_push_u16(buf, n, status)?;
    head_push(buf, n, b" ")?;
    head_push(buf, n, reason.as_bytes())?;
    head_push(buf, n, b"\r\n")
}

pub(crate) fn write_final_framing(
    buf: &mut [u8],
    n: &mut usize,
    framing: Framing,
    keep_alive: bool,
) -> Result<()> {
    match framing {
        Framing::ContentLength(length) => {
            head_push(buf, n, b"Content-Length: ")?;
            head_push_usize(buf, n, length)?;
            head_push(buf, n, b"\r\n")?;
        }
        Framing::Chunked => head_push(buf, n, b"Transfer-Encoding: chunked\r\n")?,
    }
    if keep_alive {
        head_push(buf, n, b"Connection: keep-alive\r\n")?;
    } else {
        head_push(buf, n, b"Connection: close\r\n")?;
    }
    Ok(())
}

pub(crate) fn build_response_head<A: Allocator + Clone>(
    head: &mut [u8],
    headers: &Headers<A>,
    spec: HeadSpec,
) -> Result<(usize, bool)> {
    validate_final_status(spec.status)?;
    let body_forbidden = no_body_status(spec.status);
    // HEAD and no-body statuses may never enter a streaming state. A one-shot
    // HEAD response may carry representation bytes solely to calculate Content-Length.
    if spec.streaming && (spec.head_only || body_forbidden) {
        return Err(HttpError::Response(ResponseError::BodyNotAllowed));
    }
    if body_forbidden && spec.body_present {
        return Err(HttpError::Response(ResponseError::BodyNotAllowed));
    }
    for (name, _) in headers.iter() {
        if framing_header(name) {
            return Err(HttpError::Response(ResponseError::FramingHeader));
        }
    }

    let mut n = 0;
    write_status_line(head, &mut n, spec.status)?;
    if body_forbidden {
        if spec.keep_alive {
            head_push(head, &mut n, b"Connection: keep-alive\r\n")?;
        } else {
            head_push(head, &mut n, b"Connection: close\r\n")?;
        }
    } else {
        write_final_framing(head, &mut n, spec.framing, spec.keep_alive)?;
    }
    for (name, value) in headers.iter() {
        head_push(head, &mut n, name.as_bytes())?;
        head_push(head, &mut n, b": ")?;
        head_push(head, &mut n, value.as_bytes())?;
        head_push(head, &mut n, b"\r\n")?;
    }
    head_push(head, &mut n, b"\r\n")?;
    Ok((n, !spec.head_only && !body_forbidden && spec.body_present))
}

pub(crate) fn build_static_head(
    head: &mut [u8],
    status: u16,
    content_type: &str,
    body_len: usize,
    keep_alive: bool,
    head_only: bool,
    body_present: bool,
) -> Result<(usize, bool)> {
    validate_final_status(status)?;
    let body_forbidden = no_body_status(status);
    if body_forbidden && body_present {
        return Err(HttpError::Response(ResponseError::BodyNotAllowed));
    }
    let mut n = 0;
    write_status_line(head, &mut n, status)?;
    if body_forbidden {
        if keep_alive {
            head_push(head, &mut n, b"Connection: keep-alive\r\n")?;
        } else {
            head_push(head, &mut n, b"Connection: close\r\n")?;
        }
    } else {
        write_final_framing(head, &mut n, Framing::ContentLength(body_len), keep_alive)?;
    }
    head_push(head, &mut n, b"content-type: ")?;
    head_push(head, &mut n, content_type.as_bytes())?;
    head_push(head, &mut n, b"\r\n\r\n")?;
    Ok((n, !head_only && !body_forbidden && body_present))
}

pub(crate) fn build_informational_head<A: Allocator + Clone>(
    head: &mut [u8],
    status: u16,
    headers: &Headers<A>,
) -> Result<usize> {
    if !(100..200).contains(&status) || status == 101 {
        return Err(HttpError::Response(ResponseError::InvalidStatus));
    }
    for (name, _) in headers.iter() {
        if framing_header(name) {
            return Err(HttpError::Response(ResponseError::FramingHeader));
        }
    }
    let mut n = 0;
    write_status_line(head, &mut n, status)?;
    for (name, value) in headers.iter() {
        head_push(head, &mut n, name.as_bytes())?;
        head_push(head, &mut n, b": ")?;
        head_push(head, &mut n, value.as_bytes())?;
        head_push(head, &mut n, b"\r\n")?;
    }
    head_push(head, &mut n, b"\r\n")?;
    Ok(n)
}

pub(crate) fn build_websocket_head(head: &mut [u8], accept: &[u8], protocol: Option<&str>) -> Result<usize> {
    if protocol.is_some_and(|protocol| !valid_protocol(protocol)) {
        return Err(HttpError::WebSocket(WebSocketError::Handshake));
    }
    let mut n = 0;
    head_push(head, &mut n, b"HTTP/1.1 101 Switching Protocols\r\n")?;
    head_push(head, &mut n, b"Upgrade: websocket\r\n")?;
    head_push(head, &mut n, b"Connection: Upgrade\r\n")?;
    head_push(head, &mut n, b"Sec-WebSocket-Accept: ")?;
    head_push(head, &mut n, accept)?;
    head_push(head, &mut n, b"\r\n")?;
    if let Some(protocol) = protocol {
        head_push(head, &mut n, b"Sec-WebSocket-Protocol: ")?;
        head_push(head, &mut n, protocol.as_bytes())?;
        head_push(head, &mut n, b"\r\n")?;
    }
    head_push(head, &mut n, b"\r\n")?;
    Ok(n)
}

pub(crate) fn build_sse_head<A: Allocator + Clone>(
    head: &mut [u8],
    headers: &Headers<A>,
    keep_alive: bool,
    head_only: bool,
) -> Result<usize> {
    if head_only {
        return Err(HttpError::Response(ResponseError::BodyNotAllowed));
    }
    for (name, _) in headers.iter() {
        if framing_header(name) || name.eq_ignore_ascii_case("content-type") {
            return Err(HttpError::Response(ResponseError::FramingHeader));
        }
    }
    let mut n = 0;
    write_status_line(head, &mut n, 200)?;
    write_final_framing(head, &mut n, Framing::Chunked, keep_alive)?;
    head_push(head, &mut n, b"Content-Type: text/event-stream\r\n")?;
    for (name, value) in headers.iter() {
        head_push(head, &mut n, name.as_bytes())?;
        head_push(head, &mut n, b": ")?;
        head_push(head, &mut n, value.as_bytes())?;
        head_push(head, &mut n, b"\r\n")?;
    }
    head_push(head, &mut n, b"\r\n")?;
    Ok(n)
}

/// The reason phrase for a status code — the common ones spelled out, else a generic
/// per-class phrase (the reason phrase is advisory in HTTP/1.1).
pub(crate) fn reason_phrase(status: u16) -> &'static str {
    match status {
        200 => "OK",
        201 => "Created",
        204 => "No Content",
        301 => "Moved Permanently",
        302 => "Found",
        304 => "Not Modified",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        409 => "Conflict",
        413 => "Payload Too Large",
        429 => "Too Many Requests",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        _ => match status / 100 {
            1 => "Informational",
            2 => "Success",
            3 => "Redirection",
            4 => "Client Error",
            _ => "Server Error",
        },
    }
}
pub(crate) fn trim_ascii_whitespace(mut val: &[u8]) -> &[u8] {
    while let Some((&first, rest)) = val.split_first() {
        if first.is_ascii_whitespace() {
            val = rest;
        } else {
            break;
        }
    }
    while let Some((&last, rest)) = val.split_last() {
        if last.is_ascii_whitespace() {
            val = rest;
        } else {
            break;
        }
    }
    val
}

pub(crate) fn has_token(value: &[u8], token: &[u8]) -> bool {
    value.split(|&b| b == b',').any(|part| {
        let part = trim_ascii_whitespace(part);
        part.eq_ignore_ascii_case(token)
    })
}
