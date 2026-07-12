//! Request construction: headers, body, send / stream / WebSocket upgrade.

use std::alloc::Allocator;

use default_system::{Deadline, System};

use crate::{
    WebSocketError,
    client_machine::{ClientExchangeMachine, RequestWriterKind},
    deadline::DeadlineNetwork,
    error::{HttpError, RequestError, Result},
    message::{Headers, Method},
    outbound_body_machine::OutboundBodyMachine,
    websocket::{
        ClientWebSocket, WebSocketEntropy, accept_value, make_client_key, trim_header_ows,
        valid_protocol,
    },
};

use super::{
    head::{
        FallibleVecWriter, RequestFraming, build_request_head, build_request_head_with,
        request_framing_header, request_target_path_in, validate_websocket_response,
    },
    response::Response,
    share::{Client, ClientHandle, Share, Worker},
    writer::RequestWriter,
};

/// A request under construction. Set headers/body, then [`send`](Self::send).
#[must_use = "an HTTP request builder must be sent, streamed, or upgraded"]
pub struct RequestBuilder<A: Allocator + Clone, S: Share = Worker> {
    pub(crate) client: Client<A, S>,
    pub(crate) method: Method,
    /// Request-target: `path` plus `?query`.
    pub(crate) path: Vec<u8, A>,
    pub(crate) headers: Headers<A>,
    pub(crate) body: Option<Vec<u8, A>>,
}

impl<A: Allocator + Clone, S: Share> RequestBuilder<A, S> {
    pub(crate) fn new_in(client: Client<A, S>, method: Method, target: &str) -> Result<Self> {
        let allocator = client.handle.allocator();
        let path = request_target_path_in(target, client.handle.origin(), allocator.clone())?;
        Ok(Self {
            client,
            method,
            path,
            headers: Headers::new_in(allocator),
            body: None,
        })
    }

    /// Sets a header (replacing any existing field of the same name) in the client allocator.
    /// Validation and reservation are fallible and precede mutation.
    pub fn header(mut self, name: impl AsRef<str>, value: impl AsRef<str>) -> Result<Self> {
        let name = name.as_ref();
        if request_framing_header(name) {
            return Err(HttpError::Request(RequestError::FramingHeader));
        }
        self.headers.set(name, value).map_err(HttpError::from)?;
        Ok(self)
    }

    /// Copies request body bytes into the client allocator. The generated request uses exactly
    /// that length; allocation failure leaves the consumed builder to be dropped without I/O.
    pub fn body(mut self, body: impl AsRef<[u8]>) -> Result<Self> {
        let mut vec = Vec::new_in(self.client.handle.allocator());
        let body = body.as_ref();
        vec.try_reserve_exact(body.len())
            .map_err(|_| HttpError::AllocationFailed)?;
        vec.extend_from_slice(body);
        self.body = Some(vec);
        Ok(self)
    }

    /// Serializes `payload` into client-allocator storage, sets `Content-Type: application/json`,
    /// and uses the encoded bytes as a replayable body. Allocations owned by `payload` itself
    /// remain in that type's allocation domain.
    pub fn json<T: serde::Serialize>(mut self, payload: &T) -> Result<Self> {
        let mut vec = Vec::new_in(self.client.handle.allocator());
        serde_json::to_writer(FallibleVecWriter(&mut vec), payload).map_err(|error| {
            if error.io_error_kind() == Some(std::io::ErrorKind::OutOfMemory) {
                HttpError::AllocationFailed
            } else {
                HttpError::Json
            }
        })?;
        self.headers
            .set("Content-Type", "application/json")
            .map_err(HttpError::from)?;
        self.body = Some(vec);
        Ok(self)
    }

    /// Sends the request under one absolute `deadline` covering resolution, every TCP attempt,
    /// TLS, request delivery, the final response head, and the returned ordinary response body.
    /// The serialized head is fully reserved before connection acquisition or request I/O.
    pub fn send(self, system: &dyn System, deadline: Deadline) -> Result<Response<A, S>> {
        let client = self.client.clone();
        client.send(system, deadline, self)
    }

    /// Performs an RFC 6455 client handshake and transfers the entire transport into an owned
    /// WebSocket session. TLS state and bytes read beyond the `101` head are preserved.
    ///
    /// `entropy` is explicit protocol state: it supplies the handshake nonce and a fresh mask
    /// for every client frame. Upgrade requests are never retried after I/O begins.
    pub fn upgrade_websocket<Entropy: WebSocketEntropy>(
        self,
        system: &dyn System,
        deadline: Deadline,
        mut entropy: Entropy,
    ) -> Result<ClientWebSocket<A, Entropy>> {
        if self.method != Method::Get || self.body.is_some() {
            return Err(HttpError::WebSocket(WebSocketError::Handshake));
        }
        for name in [
            "upgrade",
            "connection",
            "sec-websocket-key",
            "sec-websocket-version",
        ] {
            if self.headers.contains(name) {
                return Err(HttpError::WebSocket(WebSocketError::Handshake));
            }
        }
        if self.headers.contains("sec-websocket-extensions") {
            return Err(HttpError::WebSocket(WebSocketError::UnsupportedExtension));
        }
        let offered_protocols = self.headers.get("sec-websocket-protocol");
        if offered_protocols.is_some_and(|protocols| {
            protocols
                .split(',')
                .map(trim_header_ows)
                .any(|protocol| !valid_protocol(protocol))
        }) {
            return Err(HttpError::WebSocket(WebSocketError::Handshake));
        }

        let (key, key_len) = make_client_key(&mut entropy)?;
        let (expected_accept, expected_accept_len) = accept_value(
            std::str::from_utf8(&key[..key_len]).expect("base64 output is always valid ASCII"),
        )?;
        let generated: [(&[u8], &[u8]); 4] = [
            (b"Upgrade", b"websocket"),
            (b"Connection", b"Upgrade"),
            (b"Sec-WebSocket-Version", b"13"),
            (b"Sec-WebSocket-Key", &key[..key_len]),
        ];
        let head = build_request_head_with(
            self.method,
            &self.path,
            self.client.handle.host_header(),
            &self.headers,
            RequestFraming::None,
            &generated,
            self.client.handle.allocator(),
        )?;

        let mut exchange = ClientExchangeMachine::buffered();
        exchange.begin_request().map_err(HttpError::from)?;
        let (mut conn, _) = self.client.acquire(system, deadline)?;
        conn.begin_response();
        let request_network =
            DeadlineNetwork::new(system, deadline, crate::TimeoutPhase::RequestWrite);
        let progress = match conn.write_parts(&request_network, &[&head]) {
            Ok(progress) => progress,
            Err(failure) => {
                exchange.fail(Some(failure.progress));
                return Err(failure.error.into());
            }
        };
        exchange
            .finish_buffered_request(progress)
            .map_err(HttpError::from)?;
        let response_network =
            DeadlineNetwork::new(system, deadline, crate::TimeoutPhase::ResponseHead);
        let (status, _, response_headers) = match conn.read_head(&response_network, Method::Get) {
            Ok(response) => response,
            Err(error) => {
                exchange.fail(None);
                return Err(error);
            }
        };
        let protocol = match validate_websocket_response(
            status,
            &response_headers,
            &expected_accept[..expected_accept_len],
            offered_protocols,
            self.client.handle.allocator(),
        ) {
            Ok(protocol) => protocol,
            Err(error) => {
                exchange.fail(None);
                return Err(error);
            }
        };
        exchange.take_over_response().map_err(HttpError::from)?;
        Ok(ClientWebSocket::new(conn, entropy, protocol))
    }

    /// Starts a non-replayable fixed-length request body.
    ///
    /// The request head is completely allocated and validated before socket I/O. The returned
    /// writer owns the connection, never performs I/O from `Drop`, and must be explicitly
    /// [`finish`](RequestWriter::finish)ed or [`abort`](RequestWriter::abort)ed.
    pub fn start_fixed(
        self,
        system: &dyn System,
        content_length: u64,
        deadline: Deadline,
    ) -> Result<RequestWriter<A, S>> {
        self.start_stream(system, deadline, RequestWriterKind::Fixed, content_length)
    }

    /// Starts a non-replayable HTTP/1.1 chunked request body. Head storage uses the client
    /// allocator and is completely prepared before connection acquisition or request I/O.
    pub fn start_chunked(
        self,
        system: &dyn System,
        deadline: Deadline,
    ) -> Result<RequestWriter<A, S>> {
        self.start_stream(system, deadline, RequestWriterKind::Chunked, 0)
    }

    fn start_stream(
        self,
        system: &dyn System,
        deadline: Deadline,
        kind: RequestWriterKind,
        content_length: u64,
    ) -> Result<RequestWriter<A, S>> {
        if self.body.is_some() {
            return Err(HttpError::Request(RequestError::BodyAlreadySet));
        }
        let framing = match kind {
            RequestWriterKind::Fixed => RequestFraming::Fixed(content_length),
            RequestWriterKind::Chunked => RequestFraming::Chunked,
        };
        let head = build_request_head(
            self.method,
            &self.path,
            self.client.handle.host_header(),
            &self.headers,
            framing,
            self.client.handle.allocator(),
        )?;

        let mut exchange = ClientExchangeMachine::streaming();
        exchange.begin_request().map_err(HttpError::from)?;
        let (mut conn, _) = self.client.acquire(system, deadline)?;
        conn.begin_response();
        let request_network =
            DeadlineNetwork::new(system, deadline, crate::TimeoutPhase::RequestWrite);
        let progress = match conn.write_parts(&request_network, &[&head]) {
            Ok(progress) => progress,
            Err(failure) => {
                exchange.fail(Some(failure.progress));
                return Err(failure.error.into());
            }
        };
        exchange
            .start_stream(kind, progress)
            .map_err(HttpError::from)?;
        let body = match kind {
            RequestWriterKind::Fixed => OutboundBodyMachine::fixed(content_length),
            RequestWriterKind::Chunked => OutboundBodyMachine::chunked(),
        };
        Ok(RequestWriter {
            deadline,
            client: self.client,
            conn: Some(conn),
            method: self.method,
            kind,
            body,
            exchange,
        })
    }
}
