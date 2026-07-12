//! Server-side HTTP/1.x: construct a [`Server`], accept a socket, call [`Server::serve_connection`].

pub(crate) mod constants;
pub(crate) mod io;
pub(crate) mod request;
pub(crate) mod response;
pub(crate) mod config;
pub(crate) mod admission;
pub(crate) mod write;
pub(crate) mod serve;

#[cfg(test)]
#[path = "../server_output_test.rs"]
mod server_output_test;
#[cfg(test)]
#[path = "../server_request_test.rs"]
mod server_request_test;

pub use admission::{ConnectionAdmission, ConnectionPermit};
pub use config::ServerConfig;
pub use request::{Request, RequestBody, RequestHeaders};
pub use response::{ChunkedWriter, FixedBodyWriter, Response, ResponseWriter};
pub use serve::Server;

// Path tests use `use super::*` against the former single file; re-export their surface.
#[cfg(test)]
pub(crate) use crate::{
    Headers, HttpError, ParseError, ResponseError,
    error::TimeoutPhase,
    inbound_body_machine::{
        InboundBodyMachine, RequestBodyKind, parse_chunk_size, validate_trailer,
    },
    server_machine::{ResponseMachine, ResponsePhase},
};
#[cfg(test)]
pub(crate) use default_contract::WriteProgress;
#[cfg(test)]
pub(crate) use constants::{
    DEFAULT_REQUEST_ARENA_RETAIN, HEAD_BUFFER, INITIAL_HEAD_BUFFER, MAX_HEADERS, RESPONSE_HEAD_MAX,
};
#[cfg(test)]
pub(crate) use io::AdaptiveSocketReader;
#[cfg(test)]
pub(crate) use request::parse_content_length;
#[cfg(test)]
pub(crate) use serve::{RequestFraming, classify_request, parse_request, request_head_end};
#[cfg(test)]
pub(crate) use write::{
    Framing, HeadSpec, WriteFailure, build_informational_head, build_response_head, fail_machine,
    write_buffered, write_direct, write_failure_error,
};
