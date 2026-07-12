#![feature(allocator_api)]
//! `default-http` — a small HTTP/1.x client **and** server over the [`default_system`]
//! capability traits.
//!
//! Written in the framework's blocking-*looking* style: every client I/O entry point and every
//! server handler receives the full [`System`](default_system::System) capability. Client
//! exchanges also require an absolute [`Deadline`](default_system::Deadline). The same code runs
//! under any runtime (`default-runner`'s io_uring / IOCP coroutines) with no function coloring. No
//! HTTP/2 or HTTP/3.
//!
//! - **Client**: one keep-alive pool bound to a single origin (`Client::worker_in(base, …)` /
//!   [`shared_in`](Client::shared_in)). Default sharing is [`Worker`]. Replayable bodies use
//!   [`RequestBuilder::send`]; streaming uses [`RequestBuilder::start_fixed`] /
//!   [`start_chunked`](RequestBuilder::start_chunked). SSE and WebSocket use fresh per-operation
//!   deadlines; upgrades go through [`RequestBuilder::upgrade_websocket`].
//! - **Server**: worker-owned [`Server`]; [`Server::serve_connection`] parses, runs a handler, and
//!   keeps alive only after synchronization.

mod client;
#[cfg(test)]
mod client_deadline_test;
mod client_machine;
mod conn;
mod deadline;
mod error;
mod inbound_body_machine;
mod message;
mod outbound_body_machine;
pub mod resolver;
pub mod router;
pub mod server;
mod server_machine;
mod sse;
mod tls;
mod websocket;
mod websocket_machine;

#[cfg(test)]
mod http_test;
// The server tests drive an `accept` loop over a bound listener; gated to the native
// Linux target (where CI runs them). The path itself is cross-platform — `Socket::bind`
// and `accept` (AcceptEx) both exist on the Windows backend too.
#[cfg(all(test, target_os = "linux"))]
mod server_test;

pub use client::{
    Client, Config, DEFAULT_MAX_RESPONSE_BODY, RequestBuilder, RequestWriter, Response, Share,
    Shared, SharedClient, Worker, WorkerClient,
};
pub use client_machine::RequestWriterKind;
pub use error::{
    HeaderError, HttpError, ParseError, RequestError, ResponseError, Result, SseError,
    TimeoutPhase, TlsError, WebSocketError,
};
pub use inbound_body_machine::RequestBodyKind;
pub use message::{Headers, Method};
pub use resolver::{DohResolver, GaiResolver, Resolve};
pub use router::{Handler, Params, Router, RouterError};
pub use server::{
    ChunkedWriter, ConnectionAdmission, ConnectionPermit, FixedBodyWriter, RequestBody,
    ResponseWriter, Server, ServerConfig,
};
pub use sse::{DEFAULT_MAX_SSE_EVENT, SseDecoder, SseEvent, SseMessage, SseStream, SseWriter};
pub use tls::default_client_config as default_tls_config;
pub use websocket::{
    ClientWebSocket, ServerWebSocket, WebSocketAccept, WebSocketChunk, WebSocketEntropy,
    WebSocketMessage,
};
pub use websocket_machine::WebSocketMessageKind;
