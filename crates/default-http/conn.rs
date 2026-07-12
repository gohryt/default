//! One keep-alive connection: owns the socket and a read buffer, sends a request, parses
//! the response head with `httparse`, and decodes the body (content-length / chunked /
//! until-close). All IO goes through a `&dyn Network` passed per call — the connection
//! holds no runtime. TLS is layered on later; this file is the plaintext transport.

use std::{
    alloc::Allocator,
    io::{Read, Write},
    time::Instant,
};

use default_contract::{
    Network as GenericNetwork, SocketWriter as GenericSocketWriter, WriteProgress,
};
use default_system::{Network, Socket};
use rustls::ClientConnection;

use crate::{
    client_machine::ResponseHeadMachine,
    error::{HttpError, ParseError, Result},
    inbound_body_machine::{ChunkPhase, InboundBodyMachine, InboundBodyPhase},
    message::{Headers, Method},
    tls::SocketStream,
};

#[cfg(test)]
#[path = "client_output_test.rs"]
mod client_output_test;

/// Bytes pulled per socket read while parsing.
const READ_CHUNK: usize = 16 * 1024;
/// Cap on response header fields (httparse needs a fixed array).
const MAX_HEADERS: usize = 96;
/// A chunk-size line is tiny in valid traffic, even with extensions.
const CHUNK_LINE_MAX: usize = 128;
/// Bound a single response trailer and the complete trailer section.
const TRAILER_LINE_MAX: usize = 8 * 1024;
const TRAILERS_MAX: usize = 16 * 1024;

/// The wire identity of a server — the connection-pool key.
#[derive(Debug)]
pub struct Origin<A: Allocator> {
    pub secure: bool,
    pub host: Vec<u8, A>,
    pub port: u16,
}

impl<A: Allocator + Clone> Origin<A> {
    /// Fallibly clones this pool key without invoking `Vec`'s infallible `Clone` path.
    pub(crate) fn try_clone(&self) -> Result<Self> {
        let mut host = Vec::new_in(self.host.allocator().clone());
        host.try_reserve_exact(self.host.len())
            .map_err(|_| HttpError::AllocationFailed)?;
        host.extend_from_slice(&self.host);
        Ok(Self {
            secure: self.secure,
            host,
            port: self.port,
        })
    }
}

impl<A: Allocator> PartialEq for Origin<A> {
    fn eq(&self, other: &Self) -> bool {
        self.secure == other.secure && self.host == other.host && self.port == other.port
    }
}

impl<A: Allocator> Eq for Origin<A> {}

impl<A: Allocator> std::hash::Hash for Origin<A> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.secure.hash(state);
        self.host.hash(state);
        self.port.hash(state);
    }
}

#[derive(Debug)]
pub(crate) struct WriteFailure {
    pub(crate) error: std::io::Error,
    pub(crate) progress: WriteProgress,
}

/// Sends one logical request/chunk batch over a generic plaintext transport.
pub(crate) fn write_parts_plain<SocketType>(
    network: &dyn GenericNetwork<SocketType>,
    socket: &SocketType,
    parts: &[&[u8]],
) -> std::result::Result<WriteProgress, WriteFailure> {
    let mut storage = [0u8; 4096];
    let mut writer = GenericSocketWriter::new(network, socket, &mut storage);
    for part in parts {
        if let Err(error) = writer.write(part) {
            return Err(WriteFailure {
                error,
                progress: writer.progress(),
            });
        }
    }
    if let Err(error) = writer.flush() {
        return Err(WriteFailure {
            error,
            progress: writer.progress(),
        });
    }
    Ok(writer.progress())
}

pub(crate) fn write_masked_plain<SocketType>(
    network: &dyn GenericNetwork<SocketType>,
    socket: &SocketType,
    header: &[u8],
    payload: &[u8],
    mask: [u8; 4],
) -> std::result::Result<WriteProgress, WriteFailure> {
    let mut storage = [0u8; 4096];
    let mut masked = [0u8; 4096];
    let mut writer = GenericSocketWriter::new(network, socket, &mut storage);
    if let Err(error) = writer.write(header) {
        return Err(WriteFailure {
            error,
            progress: writer.progress(),
        });
    }
    for (block, chunk) in payload.chunks(masked.len()).enumerate() {
        let offset = block * masked.len();
        for (index, byte) in chunk.iter().enumerate() {
            masked[index] = *byte ^ mask[(offset + index) % mask.len()];
        }
        if let Err(error) = writer.write(&masked[..chunk.len()]) {
            return Err(WriteFailure {
                error,
                progress: writer.progress(),
            });
        }
    }
    if let Err(error) = writer.flush() {
        return Err(WriteFailure {
            error,
            progress: writer.progress(),
        });
    }
    Ok(writer.progress())
}

/// A pooled HTTP/1.1 connection.
pub struct Connection<A: Allocator> {
    socket: Socket,
    /// The TLS session for an https connection (`None` for plaintext http). Persists
    /// across keep-alive requests; the handshake runs lazily on the first record.
    tls: Option<Box<ClientConnection, A>>,
    origin: Origin<A>,
    /// Received bytes; `buf[pos..]` are unconsumed (response head not yet parsed past, or
    /// body bytes already read ahead of the parser).
    buf: Vec<u8, A>,
    pos: usize,
    body: InboundBodyMachine,
    /// Whether the server allows reusing this connection after the body is drained.
    keep_alive: bool,
    last_used: Instant,
    created: Instant,
    allocator: A,
}

impl<A: Allocator + Clone> Connection<A> {
    pub(crate) fn allocate_read_buffer_in(allocator: A) -> Result<Vec<u8, A>> {
        let mut buffer = Vec::new_in(allocator);
        buffer
            .try_reserve_exact(READ_CHUNK)
            .map_err(|_| HttpError::AllocationFailed)?;
        Ok(buffer)
    }

    /// Wraps a freshly connected plaintext (http) socket with allocator.
    pub fn new_in(socket: Socket, origin: Origin<A>, buffer: Vec<u8, A>, allocator: A) -> Self {
        Self::build(socket, None, origin, buffer, allocator)
    }

    /// Wraps a freshly connected https socket with its TLS session and allocator.
    pub fn with_tls_in(
        socket: Socket,
        origin: Origin<A>,
        tls: Box<ClientConnection, A>,
        buffer: Vec<u8, A>,
        allocator: A,
    ) -> Self {
        Self::build(socket, Some(tls), origin, buffer, allocator)
    }

    fn build(
        socket: Socket,
        tls: Option<Box<ClientConnection, A>>,
        origin: Origin<A>,
        buffer: Vec<u8, A>,
        allocator: A,
    ) -> Self {
        debug_assert!(buffer.capacity() >= READ_CHUNK);
        Self {
            socket,
            tls,
            origin,
            buf: buffer,
            pos: 0,
            body: InboundBodyMachine::empty(),
            keep_alive: false,
            last_used: Instant::now(),
            created: Instant::now(),
            allocator,
        }
    }

    pub fn last_used(&self) -> Instant {
        self.last_used
    }

    pub fn created(&self) -> Instant {
        self.created
    }

    pub fn set_last_used(&mut self, instant: Instant) {
        self.last_used = instant;
    }

    pub fn origin(&self) -> &Origin<A> {
        &self.origin
    }

    /// Checks if the underlying socket is still alive and healthy.
    pub fn is_alive(&self) -> bool {
        #[cfg(target_os = "linux")]
        {
            let fd = self.socket.as_raw_fd();
            use std::os::fd::FromRawFd;
            unsafe {
                let stream = std::mem::ManuallyDrop::new(std::net::TcpStream::from_raw_fd(fd));
                let ok = stream.set_nonblocking(true).is_ok() && {
                    let mut buf = [0u8; 1];
                    match stream.peek(&mut buf) {
                        Ok(0) => false,
                        Ok(_) => false,
                        Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => true,
                        Err(_) => false,
                    }
                };
                let _ = stream.set_nonblocking(false);
                ok
            }
        }
        #[cfg(windows)]
        {
            let socket = self.socket.as_raw_socket();
            use std::os::windows::io::FromRawSocket;
            unsafe {
                let stream =
                    std::mem::ManuallyDrop::new(std::net::TcpStream::from_raw_socket(socket));
                let ok = stream.set_nonblocking(true).is_ok() && {
                    let mut buf = [0u8; 1];
                    match stream.peek(&mut buf) {
                        Ok(0) => false,
                        Ok(_) => false,
                        Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => true,
                        Err(_) => false,
                    }
                };
                let _ = stream.set_nonblocking(false);
                ok
            }
        }
    }

    /// Whether the connection may be returned to the pool: the server kept it alive and
    /// the body has been fully drained. A client never pipelines requests, so unsolicited
    /// read-ahead after the synchronization boundary makes the connection unsafe to reuse.
    pub fn reusable(&self) -> bool {
        self.keep_alive && self.body_done() && self.pos == self.buf.len()
    }

    fn body_done(&self) -> bool {
        self.body.is_complete()
    }

    pub(crate) fn response_body_complete(&self) -> bool {
        self.body_done()
    }

    pub(crate) fn response_body_size_hint(&self) -> Option<u64> {
        self.body.size_hint()
    }

    // ── transport (plaintext) ────────────────────────────────────────────────

    /// Sends one logical request/chunk batch and preserves ambiguous delivery on failure.
    pub(crate) fn write_parts(
        &mut self,
        system: &dyn Network,
        parts: &[&[u8]],
    ) -> std::result::Result<WriteProgress, WriteFailure> {
        let Some(tls) = self.tls.as_mut() else {
            return write_parts_plain(system, &self.socket, parts);
        };

        let mut progress = WriteProgress::new();
        let mut socket = SocketStream::new(system, &self.socket);
        let mut stream = rustls::Stream::new(tls.as_mut(), &mut socket);
        for part in parts.iter().copied().filter(|part| !part.is_empty()) {
            let transitioned = progress.begin_io();
            debug_assert!(transitioned);
            if let Err(error) = stream.write_all(part) {
                let transitioned = progress.fail();
                debug_assert!(transitioned);
                return Err(WriteFailure { error, progress });
            }
        }
        if progress.delivery().may_have_reached_peer()
            && let Err(error) = stream.flush()
        {
            let transitioned = progress.fail();
            debug_assert!(transitioned);
            return Err(WriteFailure { error, progress });
        }
        let transitioned = progress.complete();
        debug_assert!(transitioned);
        Ok(progress)
    }

    pub(crate) fn write_websocket_masked(
        &mut self,
        system: &dyn Network,
        header: &[u8],
        payload: &[u8],
        mask: [u8; 4],
    ) -> std::result::Result<WriteProgress, WriteFailure> {
        let Some(tls) = self.tls.as_mut() else {
            return write_masked_plain(system, &self.socket, header, payload, mask);
        };

        let mut progress = WriteProgress::new();
        let mut socket = SocketStream::new(system, &self.socket);
        let mut stream = rustls::Stream::new(tls.as_mut(), &mut socket);
        let transitioned = progress.begin_io();
        debug_assert!(transitioned);
        if let Err(error) = stream.write_all(header) {
            let transitioned = progress.fail();
            debug_assert!(transitioned);
            return Err(WriteFailure { error, progress });
        }
        let mut masked = [0u8; 4096];
        for (block, chunk) in payload.chunks(masked.len()).enumerate() {
            let offset = block * masked.len();
            for (index, byte) in chunk.iter().enumerate() {
                masked[index] = *byte ^ mask[(offset + index) % mask.len()];
            }
            if let Err(error) = stream.write_all(&masked[..chunk.len()]) {
                let transitioned = progress.fail();
                debug_assert!(transitioned);
                return Err(WriteFailure { error, progress });
            }
        }
        if let Err(error) = stream.flush() {
            let transitioned = progress.fail();
            debug_assert!(transitioned);
            return Err(WriteFailure { error, progress });
        }
        let transitioned = progress.complete();
        debug_assert!(transitioned);
        Ok(progress)
    }

    pub(crate) fn read_websocket(
        &mut self,
        system: &dyn Network,
        output: &mut [u8],
    ) -> Result<usize> {
        self.read_data(system, output)
    }

    /// Receives one chunk onto the buffer (dropping consumed bytes first); `0` = peer closed.
    fn fill(&mut self, system: &dyn Network) -> Result<usize> {
        if self.pos > 0 {
            self.buf.drain(..self.pos);
            self.pos = 0;
        }
        let start = self.buf.len();
        let end = start
            .checked_add(READ_CHUNK)
            .ok_or(HttpError::AllocationFailed)?;
        self.buf
            .try_reserve_exact(READ_CHUNK)
            .map_err(|_| HttpError::AllocationFailed)?;
        self.buf.resize(end, 0);
        // Disjoint field borrows: `&mut self.tls`, `&self.socket`, `&mut self.buf`.
        let n = if let Some(tls) = self.tls.as_mut() {
            let mut socket = SocketStream::new(system, &self.socket);
            rustls::Stream::new(tls.as_mut(), &mut socket).read(&mut self.buf[start..])?
        } else {
            system.recv(&self.socket, &mut self.buf[start..])?
        };
        self.buf.truncate(start + n);
        Ok(n)
    }

    /// Reads body bytes into `out`: buffered bytes first, else one transport read straight
    /// into `out`. `0` = peer closed.
    fn read_data(&mut self, system: &dyn Network, out: &mut [u8]) -> Result<usize> {
        let available = self.buf.len() - self.pos;
        if available > 0 {
            let n = available.min(out.len());
            out[..n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        } else {
            self.buf.clear();
            self.pos = 0;
            if let Some(tls) = self.tls.as_mut() {
                let mut socket = SocketStream::new(system, &self.socket);
                Ok(rustls::Stream::new(tls.as_mut(), &mut socket).read(out)?)
            } else {
                Ok(system.recv(&self.socket, out)?)
            }
        }
    }

    // ── request / response head ──────────────────────────────────────────────

    pub(crate) fn begin_response(&mut self) {
        self.body = InboundBodyMachine::empty();
        self.keep_alive = false;
    }

    /// Reads informational heads until the final response, then initializes the shared inbound
    /// body machine for that final response.
    pub(crate) fn read_head(
        &mut self,
        system: &dyn Network,
        method: Method,
    ) -> Result<(u16, default_contract::String<A>, Headers<A>)> {
        let mut head_machine = ResponseHeadMachine::new();
        loop {
            // Parse against the buffered bytes; copy out what we need so the borrow ends
            // before any `fill` (which needs `&mut self`).
            let parsed = {
                let buffered = &self.buf[self.pos..];
                let mut storage = [httparse::EMPTY_HEADER; MAX_HEADERS];
                let mut response = httparse::Response::new(&mut storage);
                match response.parse(buffered)? {
                    httparse::Status::Partial => None,
                    httparse::Status::Complete(consumed) => {
                        let status = response
                            .code
                            .ok_or(HttpError::Parse(ParseError::MissingStatus))?;
                        let reason = default_contract::String::try_from_str_in(
                            response.reason.unwrap_or(""),
                            self.allocator.clone(),
                        )
                        .map_err(|_| HttpError::AllocationFailed)?;
                        let version = response.version.unwrap_or(1);
                        let mut headers = Headers::new_in(self.allocator.clone());
                        for header in response.headers.iter() {
                            headers
                                .append_bytes(header.name.as_bytes(), header.value)
                                .map_err(HttpError::from)?;
                        }
                        Some((status, reason, version, headers, consumed))
                    }
                }
            };
            match parsed {
                Some((status, reason, version, headers, consumed)) => {
                    self.pos += consumed;
                    let final_head = head_machine.observe(status).map_err(HttpError::Parse)?;
                    if !final_head {
                        if headers.contains("content-length") {
                            return Err(HttpError::Parse(ParseError::InvalidContentLength));
                        }
                        if headers.contains("transfer-encoding") {
                            return Err(HttpError::Parse(ParseError::TransferEncoding));
                        }
                        continue;
                    }
                    self.set_body(status, version, method, &headers)?;
                    return Ok((status, reason, headers));
                }
                None => {
                    if self.buf.len() - self.pos >= 16 * 1024 {
                        return Err(HttpError::Parse(ParseError::HeadTooLarge));
                    }
                    if self.fill(system)? == 0 {
                        return Err(HttpError::UnexpectedEof);
                    }
                }
            }
        }
    }

    /// Decides the body framing + keep-alive from the response head.
    fn set_body(
        &mut self,
        status: u16,
        version: u8,
        method: Method,
        headers: &Headers<A>,
    ) -> Result<()> {
        let token_set = |needle: &str| {
            headers.get_all("connection").any(|val| {
                val.split(',')
                    .any(|token| token.trim().eq_ignore_ascii_case(needle))
            })
        };
        // HTTP/1.1 keeps alive unless told to close; HTTP/1.0 closes unless told to keep.
        self.keep_alive = if version >= 1 {
            !token_set("close")
        } else {
            token_set("keep-alive")
        };

        // Responses that never carry a body, regardless of headers.
        let no_body =
            method.is_head() || matches!(status, 204 | 205 | 304) || (100..200).contains(&status);
        if no_body {
            if matches!(status, 101 | 204) && headers.contains("content-length") {
                return Err(HttpError::Parse(ParseError::InvalidContentLength));
            }
            if matches!(status, 101 | 204 | 205) && headers.contains("transfer-encoding") {
                return Err(HttpError::Parse(ParseError::TransferEncoding));
            }
            if status == 205 {
                for value in headers.get_all("content-length") {
                    if value.trim() != "0" {
                        return Err(HttpError::Parse(ParseError::InvalidContentLength));
                    }
                }
            }
            self.body = InboundBodyMachine::empty();
            // 101 transfers the wire protocol. A validated upgrade moves this entire connection
            // into its new codec; every other 101 path drops it rather than pooling it as HTTP/1.
            if status == 101 {
                self.keep_alive = false;
            }
            return Ok(());
        }

        let mut transfer_encoding_count = 0usize;
        let mut transfer_encoding_valid = true;
        for val in headers.get_all("transfer-encoding") {
            for token in val.split(',') {
                let token = token.trim();
                transfer_encoding_count = transfer_encoding_count
                    .checked_add(1)
                    .ok_or(HttpError::Parse(ParseError::TransferEncoding))?;
                transfer_encoding_valid &= token.eq_ignore_ascii_case("chunked");
            }
        }

        let mut content_length: Option<u64> = None;
        let mut has_cl = false;
        for val in headers.get_all("content-length") {
            has_cl = true;
            for token in val.split(',') {
                let token = token.trim();
                if token.is_empty() {
                    return Err(HttpError::Parse(ParseError::InvalidContentLength));
                }
                let parsed = token
                    .parse::<u64>()
                    .map_err(|_| HttpError::Parse(ParseError::InvalidContentLength))?;
                if let Some(existing) = content_length {
                    if existing != parsed {
                        return Err(HttpError::Parse(ParseError::MultipleContentLength));
                    }
                } else {
                    content_length = Some(parsed);
                }
            }
        }

        if transfer_encoding_count != 0 {
            if has_cl {
                // Treat as malformed framing (same family as transfer-encoding issues).
                return Err(HttpError::Parse(ParseError::TransferEncoding));
            }
            // This client currently decodes HTTP chunking, not arbitrary transfer codings.
            if transfer_encoding_count != 1 || !transfer_encoding_valid {
                return Err(HttpError::Parse(ParseError::TransferEncoding));
            }
            self.body = InboundBodyMachine::chunked(u64::MAX);
            return Ok(());
        }

        if let Some(length) = content_length {
            self.body = InboundBodyMachine::fixed(length);
            return Ok(());
        }

        // No framing: read until the peer closes — and never reuse such a connection.
        self.body = InboundBodyMachine::until_close();
        self.keep_alive = false;
        Ok(())
    }

    // ── body ─────────────────────────────────────────────────────────────────

    /// Reads up to `out.len()` body bytes; `0` = end of body. Decodes content-length,
    /// chunked, or until-close framing. On end of a keep-alive body the connection becomes
    /// [`reusable`](Self::reusable).
    pub fn read_body(&mut self, system: &dyn Network, out: &mut [u8]) -> Result<usize> {
        if out.is_empty() {
            return Ok(0);
        }
        loop {
            match self.body.phase() {
                InboundBodyPhase::Empty | InboundBodyPhase::Complete => return Ok(0),
                InboundBodyPhase::Fixed { .. }
                | InboundBodyPhase::Chunked {
                    phase: ChunkPhase::Data,
                    ..
                } => {
                    let limit = match self.body.readable(out.len()) {
                        Ok(limit) => limit,
                        Err(error) => return self.fail_body(HttpError::Parse(error)),
                    };
                    debug_assert!(limit > 0);
                    let count = match self.read_data(system, &mut out[..limit]) {
                        Ok(0) => return self.fail_body(HttpError::UnexpectedEof),
                        Ok(count) if count <= limit => count,
                        Ok(_) => {
                            return self.fail_body(HttpError::System(std::io::Error::from(
                                std::io::ErrorKind::InvalidData,
                            )));
                        }
                        Err(error) => return self.fail_body(error),
                    };
                    if let Err(error) = self.body.commit_read(count) {
                        return self.fail_body(HttpError::Parse(error));
                    }
                    return Ok(count);
                }
                InboundBodyPhase::UntilClose => match self.read_data(system, out) {
                    Ok(0) => {
                        self.body.finish_until_close().map_err(HttpError::Parse)?;
                        return Ok(0);
                    }
                    Ok(count) if count <= out.len() => {
                        self.body.commit_read(count).map_err(HttpError::Parse)?;
                        return Ok(count);
                    }
                    Ok(_) => {
                        return self.fail_body(HttpError::System(std::io::Error::from(
                            std::io::ErrorKind::InvalidData,
                        )));
                    }
                    Err(HttpError::System(ref error))
                        if error.kind() == std::io::ErrorKind::UnexpectedEof =>
                    {
                        self.body.finish_until_close().map_err(HttpError::Parse)?;
                        return Ok(0);
                    }
                    Err(error) => return self.fail_body(error),
                },
                InboundBodyPhase::Chunked {
                    phase: ChunkPhase::Size,
                    ..
                } => {
                    let size = match self.read_chunk_size(system) {
                        Ok(size) => size,
                        Err(error) => return self.fail_body(error),
                    };
                    if let Err(error) = self.body.begin_chunk(size) {
                        return self.fail_body(HttpError::Parse(error));
                    }
                }
                InboundBodyPhase::Chunked {
                    phase: ChunkPhase::DataEnd,
                    ..
                } => {
                    if let Err(error) = self.consume_crlf(system) {
                        return self.fail_body(error);
                    }
                    if let Err(error) = self.body.finish_data_end() {
                        return self.fail_body(HttpError::Parse(error));
                    }
                }
                InboundBodyPhase::Chunked {
                    phase: ChunkPhase::Trailers,
                    ..
                } => {
                    if let Err(error) = self.consume_trailers(system) {
                        return self.fail_body(error);
                    }
                    if let Err(error) = self.body.finish_trailers() {
                        return self.fail_body(HttpError::Parse(error));
                    }
                    return Ok(0);
                }
                InboundBodyPhase::Failed => {
                    return Err(HttpError::Parse(ParseError::Malformed));
                }
            }
        }
    }

    /// Finds the absolute end of a CRLF-terminated line without allocating or consuming it.
    fn line_end(&mut self, system: &dyn Network, max: usize) -> Result<usize> {
        loop {
            if let Some(index) = self.buf[self.pos..]
                .windows(2)
                .position(|window| window == b"\r\n")
            {
                if index > max {
                    return Err(HttpError::Parse(ParseError::LineTooLarge));
                }
                return Ok(self.pos + index);
            }
            if self.buf.len() - self.pos >= max {
                return Err(HttpError::Parse(ParseError::LineTooLarge));
            }
            if self.fill(system)? == 0 {
                return Err(HttpError::UnexpectedEof);
            }
        }
    }

    /// Reads a chunk-size line and returns the size (chunk extensions after `;` ignored).
    fn read_chunk_size(&mut self, system: &dyn Network) -> Result<u64> {
        let end = self.line_end(system, CHUNK_LINE_MAX)?;
        let size = crate::inbound_body_machine::parse_chunk_size(&self.buf[self.pos..end])
            .map_err(HttpError::Parse)?;
        self.pos = end + 2;
        Ok(size)
    }

    /// Consumes the CRLF following a chunk's data.
    fn consume_crlf(&mut self, system: &dyn Network) -> Result<()> {
        while self.buf.len() - self.pos < 2 {
            if self.fill(system)? == 0 {
                return Err(HttpError::UnexpectedEof);
            }
        }
        if &self.buf[self.pos..self.pos + 2] != b"\r\n" {
            return Err(HttpError::Parse(ParseError::InvalidChunk));
        }
        self.pos += 2;
        Ok(())
    }

    /// Consumes the (possibly empty) trailer header block after the last chunk.
    fn consume_trailers(&mut self, system: &dyn Network) -> Result<()> {
        let mut total = 0usize;
        let mut fields = 0usize;
        loop {
            let end = self.line_end(system, TRAILER_LINE_MAX)?;
            let length = end - self.pos;
            total = total
                .checked_add(length + 2)
                .ok_or(HttpError::Parse(ParseError::HeadTooLarge))?;
            if total > TRAILERS_MAX {
                return Err(HttpError::Parse(ParseError::HeadTooLarge));
            }
            if length == 0 {
                self.pos = end + 2;
                return Ok(());
            }
            fields = fields
                .checked_add(1)
                .ok_or(HttpError::Parse(ParseError::TooManyHeaders))?;
            if fields > MAX_HEADERS {
                return Err(HttpError::Parse(ParseError::TooManyHeaders));
            }
            crate::inbound_body_machine::validate_trailer(&self.buf[self.pos..end])
                .map_err(HttpError::Parse)?;
            self.pos = end + 2;
        }
    }

    fn fail_body<T>(&mut self, error: HttpError) -> Result<T> {
        self.body.fail();
        Err(error)
    }
}
