//! Request-line and framing-header helpers (no I/O).

use std::{alloc::Allocator, io::Write};

use default_url::Url;

use crate::{
    conn::Origin,
    error::{HttpError, RequestError, Result},
    message::{Headers, Method},
    outbound_body_machine::OutboundBodyError,
    websocket::{has_header_token, protocol_offered, trim_header_ows, valid_protocol},
    WebSocketError,
};

/// Default cap on idle keep-alive connections for one origin.
pub(crate) const DEFAULT_MAX_IDLE: usize = 8;
/// Default cap for helpers that buffer an entire response body.
pub const DEFAULT_MAX_RESPONSE_BODY: usize = 8 * 1024 * 1024;
/// Chunk size for buffered and streaming response reads.
pub(crate) const BODY_READ_CHUNK: usize = 16 * 1024;

#[derive(Clone, Copy)]
pub(crate) enum RequestFraming {
    None,
    Fixed(u64),
    Chunked,
}

#[inline]
pub(crate) fn request_framing_header(name: &str) -> bool {
    name.eq_ignore_ascii_case("host")
        || name.eq_ignore_ascii_case("content-length")
        || name.eq_ignore_ascii_case("transfer-encoding")
        || name.eq_ignore_ascii_case("connection")
}

fn decimal_digits(mut value: u64) -> usize {
    let mut digits = 1;
    while value >= 10 {
        value /= 10;
        digits += 1;
    }
    digits
}

fn push_decimal<A: Allocator>(out: &mut Vec<u8, A>, mut value: u64) {
    let mut digits = [0u8; 20];
    let mut cursor = digits.len();
    loop {
        cursor -= 1;
        digits[cursor] = b'0' + (value % 10) as u8;
        value /= 10;
        if value == 0 {
            break;
        }
    }
    out.extend_from_slice(&digits[cursor..]);
}

pub(crate) fn build_request_head<A: Allocator + Clone>(
    method: Method,
    path: &[u8],
    host: &[u8],
    headers: &Headers<A>,
    framing: RequestFraming,
    allocator: A,
) -> Result<Vec<u8, A>> {
    build_request_head_with(method, path, host, headers, framing, &[], allocator)
}

pub(crate) fn build_request_head_with<A: Allocator + Clone>(
    method: Method,
    path: &[u8],
    host: &[u8],
    headers: &Headers<A>,
    framing: RequestFraming,
    generated: &[(&[u8], &[u8])],
    allocator: A,
) -> Result<Vec<u8, A>> {
    for (name, _) in headers.iter() {
        if request_framing_header(name) {
            return Err(HttpError::Request(RequestError::FramingHeader));
        }
    }

    let mut length = method
        .as_str()
        .len()
        .checked_add(1)
        .and_then(|length| length.checked_add(path.len()))
        .and_then(|length| length.checked_add(" HTTP/1.1\r\n".len()))
        .and_then(|length| length.checked_add("Host: \r\n".len()))
        .and_then(|length| length.checked_add(host.len()))
        .ok_or(HttpError::AllocationFailed)?;
    length = match framing {
        RequestFraming::None => length,
        RequestFraming::Fixed(content_length) => length
            .checked_add("Content-Length: \r\n".len())
            .and_then(|length| length.checked_add(decimal_digits(content_length)))
            .ok_or(HttpError::AllocationFailed)?,
        RequestFraming::Chunked => length
            .checked_add("Transfer-Encoding: chunked\r\n".len())
            .ok_or(HttpError::AllocationFailed)?,
    };
    for (name, value) in headers.iter() {
        length = length
            .checked_add(name.len())
            .and_then(|length| length.checked_add(value.len()))
            .and_then(|length| length.checked_add(4))
            .ok_or(HttpError::AllocationFailed)?;
    }
    for (name, value) in generated {
        length = length
            .checked_add(name.len())
            .and_then(|length| length.checked_add(value.len()))
            .and_then(|length| length.checked_add(4))
            .ok_or(HttpError::AllocationFailed)?;
    }
    length = length.checked_add(2).ok_or(HttpError::AllocationFailed)?;

    let mut head = Vec::new_in(allocator);
    head.try_reserve_exact(length)
        .map_err(|_| HttpError::AllocationFailed)?;
    head.extend_from_slice(method.as_str().as_bytes());
    head.push(b' ');
    head.extend_from_slice(path);
    head.extend_from_slice(b" HTTP/1.1\r\nHost: ");
    head.extend_from_slice(host);
    head.extend_from_slice(b"\r\n");
    match framing {
        RequestFraming::None => {}
        RequestFraming::Fixed(content_length) => {
            head.extend_from_slice(b"Content-Length: ");
            push_decimal(&mut head, content_length);
            head.extend_from_slice(b"\r\n");
        }
        RequestFraming::Chunked => {
            head.extend_from_slice(b"Transfer-Encoding: chunked\r\n");
        }
    }
    for (name, value) in headers.iter() {
        head.extend_from_slice(name.as_bytes());
        head.extend_from_slice(b": ");
        head.extend_from_slice(value.as_bytes());
        head.extend_from_slice(b"\r\n");
    }
    for (name, value) in generated {
        head.extend_from_slice(name);
        head.extend_from_slice(b": ");
        head.extend_from_slice(value);
        head.extend_from_slice(b"\r\n");
    }
    head.extend_from_slice(b"\r\n");
    debug_assert_eq!(head.len(), length);
    Ok(head)
}

pub(crate) fn validate_websocket_response<A: Allocator + Clone>(
    status: u16,
    headers: &Headers<A>,
    expected_accept: &[u8],
    offered_protocols: Option<&str>,
    allocator: A,
) -> Result<Option<default_contract::String<A>>> {
    if status != 101
        || !headers
            .get_all("upgrade")
            .any(|value| has_header_token(value, "websocket"))
        || !headers
            .get_all("connection")
            .any(|value| has_header_token(value, "upgrade"))
    {
        return Err(HttpError::WebSocket(WebSocketError::Handshake));
    }
    if headers.contains("sec-websocket-extensions") {
        return Err(HttpError::WebSocket(WebSocketError::UnsupportedExtension));
    }

    let mut accepts = headers.get_all("sec-websocket-accept");
    let accept = accepts
        .next()
        .ok_or(HttpError::WebSocket(WebSocketError::InvalidAccept))?;
    if accepts.next().is_some() || trim_header_ows(accept).as_bytes() != expected_accept {
        return Err(HttpError::WebSocket(WebSocketError::InvalidAccept));
    }

    let mut selected_values = headers.get_all("sec-websocket-protocol");
    let Some(selected) = selected_values.next() else {
        return Ok(None);
    };
    let selected = trim_header_ows(selected);
    if selected.contains(',')
        || selected.is_empty()
        || selected_values.next().is_some()
        || !valid_protocol(selected)
        || !protocol_offered(offered_protocols, selected)
    {
        return Err(HttpError::WebSocket(WebSocketError::Handshake));
    }
    default_contract::String::try_from_str_in(selected, allocator)
        .map(Some)
        .map_err(|_| HttpError::AllocationFailed)
}

pub(crate) fn request_body_error(error: OutboundBodyError) -> HttpError {
    HttpError::Request(match error {
        OutboundBodyError::AlreadyComplete => RequestError::AlreadyCommitted,
        OutboundBodyError::ContentLengthMismatch => RequestError::ContentLengthMismatch,
    })
}

pub(crate) struct FallibleVecWriter<'a, A: Allocator>(pub(crate) &'a mut Vec<u8, A>);

impl<A: Allocator> std::io::Write for FallibleVecWriter<'_, A> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.try_reserve(bytes.len()).map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::OutOfMemory, "JSON allocation failed")
        })?;
        self.0.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}


/// Parse a base origin URL (`http(s)://host[:port]` or `ws(s)://…`). Path must be empty or `/`.
pub(crate) fn origin_from_base_in<A: Allocator + Clone>(
    base: &str,
    allocator: A,
) -> Result<(Origin<A>, Vec<u8, A>)> {
    let url = Url::parse(base).map_err(|_| HttpError::InvalidUrl)?;
    let (secure, scheme_port) = match url.scheme() {
        "http" | "ws" => (false, 80),
        "https" | "wss" => (true, 443),
        _ => return Err(HttpError::UnsupportedScheme),
    };
    let path = url.path();
    if path != "/" && !path.is_empty() {
        return Err(HttpError::InvalidUrl);
    }
    if url.query().is_some() || url.fragment().is_some() {
        return Err(HttpError::InvalidUrl);
    }
    let host_str = url.host_str().ok_or(HttpError::InvalidUrl)?;
    if host_str
        .as_bytes()
        .iter()
        .any(|byte| *byte <= b' ' || *byte == 0x7f)
    {
        return Err(HttpError::InvalidUrl);
    }
    let mut host = Vec::new_in(allocator.clone());
    host.try_reserve_exact(host_str.len())
        .map_err(|_| HttpError::AllocationFailed)?;
    host.extend_from_slice(host_str.as_bytes());
    let port = url.port().unwrap_or(scheme_port);
    let host_header = host_header_bytes_in(&host, port, secure, allocator)?;
    Ok((Origin { secure, host, port }, host_header))
}

pub(crate) fn host_header_bytes_in<A: Allocator + Clone>(
    host: &[u8],
    port: u16,
    secure: bool,
    allocator: A,
) -> Result<Vec<u8, A>> {
    let default_port = (secure && port == 443) || (!secure && port == 80);
    let mut host_header = Vec::new_in(allocator);
    host_header
        .try_reserve_exact(host.len().saturating_add(6))
        .map_err(|_| HttpError::AllocationFailed)?;
    if default_port {
        host_header.extend_from_slice(host);
    } else {
        write!(
            &mut host_header,
            "{}:{}",
            std::str::from_utf8(host).map_err(|_| HttpError::InvalidUrl)?,
            port
        )
        .map_err(|_| HttpError::AllocationFailed)?;
    }
    Ok(host_header)
}

/// Resolve a request target against a fixed client origin.
/// Returns path (with query) bytes allocated in `allocator`.
pub(crate) fn request_target_path_in<A: Allocator + Clone>(
    target: &str,
    origin: &Origin<A>,
    allocator: A,
) -> Result<Vec<u8, A>> {
    if target.is_empty() {
        return Err(HttpError::InvalidUrl);
    }
    if target.starts_with('/') {
        let mut path = Vec::new_in(allocator);
        path.try_reserve_exact(target.len())
            .map_err(|_| HttpError::AllocationFailed)?;
        path.extend_from_slice(target.as_bytes());
        if path.iter().any(|byte| *byte <= b' ' || *byte == 0x7f) {
            return Err(HttpError::InvalidUrl);
        }
        return Ok(path);
    }

    let url = Url::parse(target).map_err(|_| HttpError::InvalidUrl)?;
    let (secure, scheme_port) = match url.scheme() {
        "http" | "ws" => (false, 80),
        "https" | "wss" => (true, 443),
        _ => return Err(HttpError::UnsupportedScheme),
    };
    let host_str = url.host_str().ok_or(HttpError::InvalidUrl)?;
    let port = url.port().unwrap_or(scheme_port);
    let origin_host = std::str::from_utf8(&origin.host).map_err(|_| HttpError::InvalidUrl)?;
    if secure != origin.secure || host_str != origin_host || port != origin.port {
        return Err(HttpError::InvalidUrl);
    }

    let mut path = Vec::new_in(allocator);
    let url_path = url.path();
    let path_capacity = url_path
        .len()
        .checked_add(url.query().map_or(0, |query| query.len().saturating_add(1)))
        .ok_or(HttpError::AllocationFailed)?
        .max(1);
    path.try_reserve_exact(path_capacity)
        .map_err(|_| HttpError::AllocationFailed)?;
    path.extend_from_slice(url_path.as_bytes());
    if path.is_empty() {
        path.push(b'/');
    }
    if let Some(query) = url.query() {
        path.push(b'?');
        path.extend_from_slice(query.as_bytes());
    }
    if path.iter().any(|byte| *byte <= b' ' || *byte == 0x7f) {
        return Err(HttpError::InvalidUrl);
    }
    Ok(path)
}
