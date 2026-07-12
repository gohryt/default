//! Internal server module — see parent [`crate::server`] docs.

use std::{
    alloc::Allocator,
    cell::Cell,
};

use default_contract::Deadline;
use default_memory::{Arena, ArenaConfig, FixedBufferAllocator};
use default_system::{Socket, System};

use crate::{
    error::{HttpError, ParseError, ResponseError, Result, TimeoutPhase},
    inbound_body_machine::{
        InboundBodyMachine, RequestBodyKind,
    },
    message::Method,
    server_machine::{ResponseMachine, ResponsePhase},
};

use crate::server::constants::*;
use crate::server::write::has_token;

use crate::server::io::{AdaptiveSocketReader, EmptyBodySource, RequestBodySource, ServerIo, timeout_or_system};
use crate::server::request::{Request, RequestBody, RequestHeaders, trim_ows, parse_content_length};
use crate::server::response::{
    Response, ResponseWriter,
};
use crate::server::config::ServerConfig;





/// Allocator-parametric HTTP/1 server policy owned by one worker.
///
/// `Server` itself performs no allocation. Each [`serve_connection`](Self::serve_connection) call
/// allocates its common-case read-ahead from a clone of `A` and constructs an allocation-free
/// request arena with a lazy retained first block, then releases that connection storage before
/// returning.
#[must_use = "constructing a Server does not accept or serve connections"]
pub struct Server<A: Allocator + Clone> {
    config: ServerConfig,
    allocator: A,
}

impl<A: Allocator + Clone> Clone for Server<A> {
    fn clone(&self) -> Self {
        Self {
            config: self.config,
            allocator: self.allocator.clone(),
        }
    }
}

impl<A: Allocator + Clone> Server<A> {
    /// Constructs a server with [`ServerConfig::default`] and caller-selected connection storage.
    /// This stores `allocator` without allocating.
    pub fn new_in(allocator: A) -> Self {
        Self::with_config_in(ServerConfig::default(), allocator)
    }

    /// Constructs a server with explicit policy and connection allocator. This stores both values
    /// without allocating; failure to reserve initial read-ahead is reported by
    /// [`serve_connection`](Self::serve_connection) before socket I/O. The request arena remains
    /// lazy and can report allocation failure later at its first use.
    pub fn with_config_in(config: ServerConfig, allocator: A) -> Self {
        Self { config, allocator }
    }

    /// Connection policy used by this worker-local server.
    pub const fn config(&self) -> &ServerConfig {
        &self.config
    }

    /// Allocator cloned for each connection's HTTP-owned storage.
    pub const fn allocator(&self) -> &A {
        &self.allocator
    }

    /// Serves one accepted socket until close, protocol takeover, or a terminal error.
    ///
    /// Initial 4 KiB read-ahead reservation completes before the first socket read. Read-ahead may
    /// grow to its 16 KiB cap after a partial large head. The request arena maps its configured
    /// first block only when streaming/takeover head storage or handler scratch first allocates;
    /// failure while preparing a streaming/takeover head closes without a fallback allocator or
    /// response. Handler-requested allocation failures retain the ordinary handler-error policy.
    /// The handler sees the arena through [`ResponseWriter::arena`]; the serve loop resets it after
    /// every exchange and releases it when this call returns.
    pub fn serve_connection<H>(
        &self,
        system: &dyn System,
        socket: &Socket,
        handler: H,
    ) -> Result<()>
    where
        H: for<'exchange, 'request, 'writer> FnMut(
            &'exchange dyn System,
            &'request mut Request<'exchange>,
            &'writer mut ResponseWriter<'exchange>,
        ) -> Result<()>,
    {
        if self.config.max_requests_per_connection == 0 {
            return Ok(());
        }
        let mut storage = self.allocate_connection_storage()?;
        serve_connection_from_storage(system, socket, self.config, &mut storage, handler)
    }

    pub(crate) fn allocate_connection_storage(&self) -> Result<ConnectionStorage<A>> {
        ConnectionStorage::new_in(self.config, self.allocator.clone())
    }
}

pub(crate) struct ConnectionStorage<A: Allocator + Clone> {
    pub(crate) read_ahead: Vec<u8, A>,
    pub(crate) request_arena: Arena<A>,
}

impl<A: Allocator + Clone> ConnectionStorage<A> {
    fn new_in(config: ServerConfig, allocator: A) -> Result<Self> {
        let mut read_ahead = Vec::new_in(allocator.clone());
        read_ahead
            .try_reserve_exact(INITIAL_HEAD_BUFFER)
            .map_err(|_| HttpError::AllocationFailed)?;
        read_ahead.resize(INITIAL_HEAD_BUFFER, 0);

        let request_retain = config.request_arena_retain.max(1);
        let arena_config = ArenaConfig::default().with_initial_block_size(request_retain);
        let request_arena = Arena::with_config_in(arena_config, allocator);
        Ok(Self {
            read_ahead,
            request_arena,
        })
    }
}



fn serve_connection_from_storage<A, H>(
    system: &dyn System,
    socket: &Socket,
    config: ServerConfig,
    storage: &mut ConnectionStorage<A>,
    mut handler: H,
) -> Result<()>
where
    A: Allocator + Clone,
    H: for<'exchange, 'request, 'writer> FnMut(
        &'exchange dyn System,
        &'request mut Request<'exchange>,
        &'writer mut ResponseWriter<'exchange>,
    ) -> Result<()>,
{
    debug_assert_ne!(config.max_requests_per_connection, 0);
    let io = ServerIo::new(system);
    let ConnectionStorage {
        read_ahead,
        request_arena: arena,
    } = storage;
    let mut reader = AdaptiveSocketReader::new(&io, socket, read_ahead);
    let request_retain = config.request_arena_retain.max(1);
    let mut requests_served = 0usize;
    loop {
        // Fill the read-ahead buffer until one complete request head is present. Delimiter
        // discovery does not parse; the common bodyless path below parses exactly once.
        let idle_keep_alive = requests_served != 0 && reader.buffered().is_empty();
        let head_len = match fill_head(&mut reader, &io, &config, idle_keep_alive) {
            Ok(Some(head_len)) => head_len,
            // Clean close between requests: the peer hung up with no partial request.
            Ok(None) => return Ok(()),
            // Idle keep-alive expiry is a normal local close, not a failed request.
            Err(HttpError::Timeout(TimeoutPhase::KeepAlive)) => return Ok(()),
            Err(error) => return Err(error),
        };
        let mut header_storage = [httparse::EMPTY_HEADER; MAX_HEADERS];
        let parsed = parse_request(&mut header_storage, &reader.buffered()[..head_len])?;
        let classification = classify_request(&parsed, &config)?;
        let framing = classification.framing;
        requests_served += 1;
        let allow_keep_alive = requests_served < config.max_requests_per_connection;
        let result = if framing == RequestFraming::Empty && !classification.upgrade_candidate {
            // A bodyless request never mutates the reader during the handler, so its head keeps
            // the original zero-copy, single-parse hot path. The no-I/O source makes that
            // separation explicit.
            let mut source = EmptyBodySource;
            let result = dispatch(
                system,
                socket,
                DispatchInput {
                    parsed,
                    framing,
                    upgrade_read_ahead: &[],
                    keep_alive: allow_keep_alive && classification.request_keep_alive,
                },
                &mut source,
                &*arena,
                DispatchPolicy {
                    io: &io,
                    config: &config,
                },
                &mut handler,
            );
            reader.consume(head_len);
            result
        } else if framing == RequestFraming::Empty {
            // Upgrade-capable requests consume and copy their HTTP head before dispatch. Any
            // bytes already read after it then belong exclusively to the upgraded protocol.
            let mut head = Vec::new_in(&*arena);
            head.try_reserve_exact(head_len)
                .map_err(|_| HttpError::AllocationFailed)?;
            head.extend_from_slice(&reader.buffered()[..head_len]);
            reader.consume(head_len);
            let mut copied_storage = [httparse::EMPTY_HEADER; MAX_HEADERS];
            let parsed = parse_request(&mut copied_storage, &head)?;
            let mut source = EmptyBodySource;
            let result = dispatch(
                system,
                socket,
                DispatchInput {
                    parsed,
                    framing,
                    upgrade_read_ahead: reader.buffered(),
                    keep_alive: allow_keep_alive && classification.request_keep_alive,
                },
                &mut source,
                &*arena,
                DispatchPolicy {
                    io: &io,
                    config: &config,
                },
                &mut handler,
            );
            drop(head);
            result
        } else {
            // A streaming body mutably consumes the reader, so its immutable head is copied into
            // the request arena first. First use lazily maps the retained block; later keep-alive
            // requests normally reuse it as one bump + memcpy with no backing allocation.
            let mut head = Vec::new_in(&*arena);
            head.try_reserve_exact(head_len)
                .map_err(|_| HttpError::AllocationFailed)?;
            head.extend_from_slice(&reader.buffered()[..head_len]);
            reader.consume(head_len);
            let mut copied_storage = [httparse::EMPTY_HEADER; MAX_HEADERS];
            let parsed = parse_request(&mut copied_storage, &head)?;
            let result = dispatch(
                system,
                socket,
                DispatchInput {
                    parsed,
                    framing,
                    upgrade_read_ahead: &[],
                    keep_alive: allow_keep_alive && classification.request_keep_alive,
                },
                &mut reader,
                &*arena,
                DispatchPolicy {
                    io: &io,
                    config: &config,
                },
                &mut handler,
            );
            drop(head);
            result
        };
        arena.reset_retain(request_retain);
        let keep_alive = result?;
        if !keep_alive {
            return Ok(());
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RequestFraming {
    Empty,
    Fixed(u64),
    Chunked(u64),
}

impl RequestFraming {
    const fn body_kind(self) -> RequestBodyKind {
        match self {
            Self::Empty => RequestBodyKind::Empty,
            Self::Fixed(_) => RequestBodyKind::Fixed,
            Self::Chunked(_) => RequestBodyKind::Chunked,
        }
    }

    const fn content_length(self) -> Option<u64> {
        match self {
            Self::Empty => Some(0),
            Self::Fixed(length) => Some(length),
            Self::Chunked(_) => None,
        }
    }

    const fn machine(self) -> InboundBodyMachine {
        match self {
            Self::Empty => InboundBodyMachine::empty(),
            Self::Fixed(length) => InboundBodyMachine::fixed(length),
            Self::Chunked(max_body) => InboundBodyMachine::chunked(max_body),
        }
    }
}

pub(crate) struct DispatchInput<'headers, 'head, 'read_ahead> {
    pub(crate) parsed: httparse::Request<'headers, 'head>,
    pub(crate) framing: RequestFraming,
    pub(crate) upgrade_read_ahead: &'read_ahead [u8],
    pub(crate) keep_alive: bool,
}

#[derive(Clone, Copy)]
pub(crate) struct RequestClassification {
    pub(crate) framing: RequestFraming,
    pub(crate) upgrade_candidate: bool,
    pub(crate) request_keep_alive: bool,
}

#[derive(Clone, Copy)]
pub(crate) struct DispatchPolicy<'policy, 'system> {
    pub(crate) io: &'policy ServerIo<'system>,
    pub(crate) config: &'policy ServerConfig,
}

pub(crate) fn request_head_end(bytes: &[u8], search_from: usize) -> Option<usize> {
    bytes
        .get(search_from..)?
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .map(|offset| search_from + offset + 4)
}

/// Fills `reader` until the request-head delimiter (`\r\n\r\n`) is whole and returns its
/// length. `Ok(None)` means the peer closed cleanly with nothing buffered. Only the at-most-three
/// byte overlap is searched again after each fill, avoiding both a throwaway `httparse` pass on
/// the hot path and quadratic rescanning under byte-at-a-time slow-loris traffic.
pub(crate) fn fill_head<A: Allocator>(
    reader: &mut AdaptiveSocketReader<'_, '_, Socket, A>,
    io: &ServerIo<'_>,
    config: &ServerConfig,
    idle_keep_alive: bool,
) -> Result<Option<usize>> {
    let initially_buffered = reader.buffered().len();
    if let Some(head_len) = request_head_end(reader.buffered(), 0) {
        // A pipelined request was already read with the preceding one. It has no socket wait and
        // therefore needs neither a new clock read nor a timer arm before parsing.
        return Ok(Some(head_len));
    }
    if reader.is_full() && !reader.grow_head_buffer()? {
        return Err(HttpError::Parse(ParseError::HeadTooLarge));
    }

    let mut timeout_phase = if idle_keep_alive {
        TimeoutPhase::KeepAlive
    } else {
        TimeoutPhase::RequestHead
    };
    io.set_read_timeout(if idle_keep_alive {
        config.keep_alive_timeout
    } else {
        config.request_head_timeout
    });
    let mut received_any = initially_buffered != 0;
    let mut search_from = initially_buffered.saturating_sub(3);
    loop {
        // `ServerIo::recv` computes the remaining absolute budget immediately before the
        // cancellable socket operation. A separate preflight `now()` here only duplicated the
        // clock syscall and could not make that operation more bounded.
        match reader.fill() {
            Ok(0) if received_any => return Err(HttpError::UnexpectedEof),
            Ok(0) => return Ok(None),
            Ok(_) => received_any = true,
            Err(error) => return Err(timeout_or_system(error, timeout_phase)),
        }

        let buffered = reader.buffered();
        if let Some(head_len) = request_head_end(buffered, search_from) {
            return Ok(Some(head_len));
        }
        let buffered_len = buffered.len();
        if reader.is_full() && !reader.grow_head_buffer()? {
            return Err(HttpError::Parse(ParseError::HeadTooLarge));
        }
        search_from = buffered_len.saturating_sub(3);

        if timeout_phase == TimeoutPhase::KeepAlive {
            // The idle budget governs only the first byte. Once a partial request has started,
            // one absolute head budget governs every subsequent fill.
            timeout_phase = TimeoutPhase::RequestHead;
            io.set_read_timeout(config.request_head_timeout);
        }
    }
}

pub(crate) fn parse_request<'headers, 'head>(
    storage: &'headers mut [httparse::Header<'head>],
    head: &'head [u8],
) -> Result<httparse::Request<'headers, 'head>> {
    let mut request = httparse::Request::new(storage);
    match request.parse(head)? {
        httparse::Status::Complete(consumed) if consumed == head.len() => Ok(request),
        // `fill_head` passes exactly the bytes through the first CRLFCRLF. Any other parser
        // boundary is malformed rather than an invitation to read past that protocol boundary.
        httparse::Status::Complete(_) | httparse::Status::Partial => {
            Err(HttpError::Parse(ParseError::Malformed))
        }
    }
}

pub(crate) fn classify_request(
    request: &httparse::Request<'_, '_>,
    config: &ServerConfig,
) -> Result<RequestClassification> {
    let mut content_length: Option<u64> = None;
    let mut transfer_encoding = None;
    let mut host_count = 0usize;
    let mut connection_close = false;
    let mut connection_keep_alive = false;
    let mut upgrade_candidate = false;
    for field in request.headers.iter() {
        if field.name.eq_ignore_ascii_case("content-length") {
            if content_length.is_some() {
                return Err(HttpError::Parse(ParseError::MultipleContentLength));
            }
            let value = parse_content_length(field.value)
                .ok_or(HttpError::Parse(ParseError::InvalidContentLength))?;
            content_length = Some(value);
        } else if field.name.eq_ignore_ascii_case("transfer-encoding") {
            if transfer_encoding.is_some() {
                return Err(HttpError::Parse(ParseError::TransferEncoding));
            }
            transfer_encoding = Some(trim_ows(field.value));
        } else if field.name.eq_ignore_ascii_case("host") {
            host_count += 1;
            if host_count > 1 {
                return Err(HttpError::Parse(ParseError::MultipleHost));
            }
            if trim_ows(field.value).is_empty() {
                return Err(HttpError::Parse(ParseError::MissingHost));
            }
        } else if field.name.eq_ignore_ascii_case("connection") {
            connection_close |= has_token(field.value, b"close");
            connection_keep_alive |= has_token(field.value, b"keep-alive");
        } else if field.name.eq_ignore_ascii_case("upgrade") {
            upgrade_candidate |= has_token(field.value, b"websocket");
        }
    }
    if request.version == Some(1) && host_count == 0 {
        return Err(HttpError::Parse(ParseError::MissingHost));
    }
    if content_length.is_some() && transfer_encoding.is_some() {
        return Err(HttpError::Parse(ParseError::TransferEncoding));
    }
    let framing = if let Some(encoding) = transfer_encoding {
        if request.version != Some(1) || !encoding.eq_ignore_ascii_case(b"chunked") {
            return Err(HttpError::Parse(ParseError::TransferEncoding));
        }
        RequestFraming::Chunked(u64::try_from(config.max_body).unwrap_or(u64::MAX))
    } else if let Some(content_length) = content_length {
        if content_length == 0 {
            RequestFraming::Empty
        } else {
            RequestFraming::Fixed(content_length)
        }
    } else {
        RequestFraming::Empty
    };
    if content_length.is_some_and(|length| length > config.max_body as u64) {
        return Err(HttpError::Parse(ParseError::BodyTooLarge));
    }
    Ok(RequestClassification {
        framing,
        upgrade_candidate,
        request_keep_alive: !connection_close
            && (request.version == Some(1) || connection_keep_alive),
    })
}

/// Lends one parsed immutable head and the separate body reader to [`Request`], runs the handler
/// in scope, and returns whether both request and response reached synchronization.
pub(crate) fn dispatch<H>(
    system: &dyn System,
    socket: &Socket,
    input: DispatchInput<'_, '_, '_>,
    source: &mut dyn RequestBodySource,
    arena: &dyn Allocator,
    policy: DispatchPolicy<'_, '_>,
    handler: &mut H,
) -> Result<bool>
where
    H: for<'exchange, 'request, 'writer> FnMut(
        &'exchange dyn System,
        &'request mut Request<'exchange>,
        &'writer mut ResponseWriter<'exchange>,
    ) -> Result<()>,
{
    let io = policy.io;
    let config = policy.config;
    let parsed = input.parsed;
    let method = parsed
        .method
        .and_then(Method::from_token)
        .ok_or(HttpError::Parse(ParseError::UnknownMethod))?;
    let target = parsed
        .path
        .ok_or(HttpError::Parse(ParseError::MissingTarget))?;
    let keep_alive = input.keep_alive;
    // Both budgets start at the same exchange boundary. Besides making that boundary explicit,
    // this removes one monotonic-clock read from every request.
    let budget_start = system.now();
    let handler_deadline = Deadline::from_timeout(budget_start, config.handler_timeout);
    let body_deadline = Deadline::from_timeout(budget_start, config.request_body_timeout);
    let (read_deadline, body_timeout_phase) =
        match (body_deadline.instant(), handler_deadline.instant()) {
            // Equal budgets report the more specific body phase; only a strictly earlier
            // handler deadline should hide request-body stall diagnostics.
            (Some(body), Some(handler)) if handler < body => {
                (handler_deadline, TimeoutPhase::Handler)
            }
            _ => (
                body_deadline.earliest(handler_deadline),
                TimeoutPhase::RequestBody,
            ),
        };
    io.set_read_deadline(read_deadline);
    let body_machine = Cell::new(input.framing.machine());
    let mut request = Request {
        method,
        version: parsed.version.unwrap_or(1),
        target,
        headers: RequestHeaders(parsed.headers),
        body: RequestBody {
            source,
            machine: &body_machine,
            kind: input.framing.body_kind(),
            content_length: input.framing.content_length(),
            timeout_phase: body_timeout_phase,
            trailer_bytes: 0,
            trailer_fields: 0,
        },
    };
    let (handler_result, fallback_result, disposition) = {
        let mut writer = ResponseWriter {
            system,
            network: io,
            write_deadline: &io.write_deadline,
            write_timeout_phase: &io.write_timeout_phase,
            write_timeout: config.response_write_timeout,
            handler_deadline,
            socket,
            machine: Cell::new(ResponseMachine::new(keep_alive)),
            request_body: &body_machine,
            head_only: method.is_head(),
            upgrade_read_ahead: input.upgrade_read_ahead,
            arena,
        };
        let mut handler_result = handler(system, &mut request, &mut writer);
        drop(request);

        if writer.machine.get().phase() != ResponsePhase::TakenOver
            && handler_deadline.is_expired(system.now())
        {
            let mut machine = writer.machine.get();
            machine.force_close();
            machine.fail(None);
            writer.machine.set(machine);
            handler_result = Err(HttpError::Timeout(TimeoutPhase::Handler));
        }

        if handler_result.is_ok() && writer.machine.get().fallback_allowed() {
            handler_result = Err(HttpError::Response(ResponseError::NotCommitted));
        }

        // A fallback is legal only while the machine is still Open. In particular,
        // a partial response write or an unfinished streaming writer is Failed and
        // must close without appending a second HTTP status line.
        let fallback_result = if writer.machine.get().fallback_allowed() {
            // Stack bump only — never `Heap::from_pages` here: that would mmap per
            // unsent handler response and tank RPS if the path is hit in a loop.
            let mut scratch = [0u8; 512];
            let fixed = FixedBufferAllocator::new(&mut scratch);
            let mut machine = writer.machine.get();
            machine.force_close();
            writer.machine.set(machine);
            let (status, message) = match handler_result.as_ref().err() {
                Some(HttpError::Timeout(TimeoutPhase::RequestBody)) => (408, "408 Request Timeout"),
                _ => (500, "500 Internal Server Error"),
            };
            Response::text_in(message, &fixed)
                .and_then(|response| writer.send(response.with_status(status)))
        } else {
            Ok(())
        };

        let disposition = writer.machine.get().disposition();
        (handler_result, fallback_result, disposition)
    };
    handler_result?;
    fallback_result?;
    Ok(body_machine.get().is_complete() && disposition.is_reusable())
}
