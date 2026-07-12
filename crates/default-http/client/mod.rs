//! Reusable HTTP [`Client`], keep-alive pool, [`RequestBuilder`], and streaming [`Response`].
//!
//! Each exchange takes an absolute [`Deadline`] and every blocking call takes
//! [`System`](default_system::System) so owners can move across frames without storing a capability.

mod builder;
mod config;
mod handle;
mod head;
mod response;
mod share;
mod writer;

pub use builder::RequestBuilder;
pub use config::Config;
pub use head::DEFAULT_MAX_RESPONSE_BODY;
pub use response::Response;
pub use share::{Client, Share, Shared, SharedClient, Worker, WorkerClient};
pub use writer::RequestWriter;

// Path tests use `use super::*` against the former single file.
#[cfg(test)]
pub(crate) use crate::{Headers, HttpError, Method, RequestError};
#[cfg(test)]
pub(crate) use head::{RequestFraming, build_request_head};

#[cfg(test)]
#[path = "../client_test.rs"]
mod client_test;
