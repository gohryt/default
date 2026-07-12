//! Internal server module — see parent [`crate::server`] docs.

use std::time::Duration;

use crate::server::constants::*;

/// Server-side knobs. Defaults are sane for an auth/stats endpoint.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
#[must_use = "an HTTP server configuration must be passed to Server::with_config_in"]
pub struct ServerConfig {
    /// Largest decoded fixed or chunked request body (larger → `413`). The request head is
    /// capped structurally by adaptive 4–16 KiB allocator-backed read-ahead, not a runtime knob.
    pub(crate) max_body: usize,
    /// Retained capacity of the connection request arena after each request
    /// ([`Arena::reset_retain`]). Growth above this is released; the lazy first block uses this
    /// size when request/handler scratch first needs it.
    pub(crate) request_arena_retain: usize,
    /// Absolute budget for a complete request head. It starts immediately on a new connection and
    /// after the first new byte on a reused connection.
    pub(crate) request_head_timeout: Option<Duration>,
    /// Idle budget before the first byte of another keep-alive request.
    pub(crate) keep_alive_timeout: Option<Duration>,
    /// Absolute budget for consuming one request body.
    pub(crate) request_body_timeout: Option<Duration>,
    /// Absolute budget for one public response write operation.
    pub(crate) response_write_timeout: Option<Duration>,
    /// Cooperative handler budget, checked at response writes and handler return.
    pub(crate) handler_timeout: Option<Duration>,
    /// Maximum requests dispatched on one connection.
    pub(crate) max_requests_per_connection: usize,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            max_body: DEFAULT_MAX_BODY,
            request_arena_retain: DEFAULT_REQUEST_ARENA_RETAIN,
            request_head_timeout: Some(DEFAULT_REQUEST_HEAD_TIMEOUT),
            keep_alive_timeout: Some(DEFAULT_KEEP_ALIVE_TIMEOUT),
            request_body_timeout: Some(DEFAULT_REQUEST_BODY_TIMEOUT),
            response_write_timeout: Some(DEFAULT_RESPONSE_WRITE_TIMEOUT),
            handler_timeout: Some(DEFAULT_HANDLER_TIMEOUT),
            max_requests_per_connection: DEFAULT_MAX_REQUESTS_PER_CONNECTION,
        }
    }
}

impl ServerConfig {
    /// Largest decoded request body accepted from the peer.
    pub fn max_body(&self) -> usize {
        self.max_body
    }

    /// Request-arena capacity retained between requests.
    pub fn request_arena_retain(&self) -> usize {
        self.request_arena_retain
    }

    /// Absolute request-head budget, or `None` when disabled.
    pub const fn request_head_timeout(&self) -> Option<Duration> {
        self.request_head_timeout
    }

    /// Idle keep-alive budget, or `None` when disabled.
    pub const fn keep_alive_timeout(&self) -> Option<Duration> {
        self.keep_alive_timeout
    }

    /// Absolute request-body budget, or `None` when disabled.
    pub const fn request_body_timeout(&self) -> Option<Duration> {
        self.request_body_timeout
    }

    /// Budget for one public response write operation, or `None` when disabled.
    pub const fn response_write_timeout(&self) -> Option<Duration> {
        self.response_write_timeout
    }

    /// Cooperative application-handler budget, or `None` when disabled.
    pub const fn handler_timeout(&self) -> Option<Duration> {
        self.handler_timeout
    }

    /// Maximum number of requests dispatched on one connection.
    pub const fn max_requests_per_connection(&self) -> usize {
        self.max_requests_per_connection
    }

    /// Replaces the decoded request-body limit.
    pub fn with_max_body(mut self, max: usize) -> Self {
        self.max_body = max;
        self
    }

    /// Replaces the request-arena retention limit.
    pub fn with_request_arena_retain(mut self, retain: usize) -> Self {
        self.request_arena_retain = retain;
        self
    }

    /// Replaces the absolute request-head budget. `None` disables it.
    pub fn with_request_head_timeout(mut self, timeout: Option<Duration>) -> Self {
        self.request_head_timeout = timeout;
        self
    }

    /// Replaces the idle keep-alive budget. `None` disables it.
    pub fn with_keep_alive_timeout(mut self, timeout: Option<Duration>) -> Self {
        self.keep_alive_timeout = timeout;
        self
    }

    /// Replaces the absolute request-body budget. `None` disables it.
    pub fn with_request_body_timeout(mut self, timeout: Option<Duration>) -> Self {
        self.request_body_timeout = timeout;
        self
    }

    /// Replaces the budget for one public response write operation. `None` disables it.
    pub fn with_response_write_timeout(mut self, timeout: Option<Duration>) -> Self {
        self.response_write_timeout = timeout;
        self
    }

    /// Replaces the cooperative application-handler budget. `None` disables it.
    ///
    /// The budget is checked before and during every framework response write and when the handler
    /// returns. It cannot preempt arbitrary CPU code; handlers performing long work should also
    /// pass the exposed absolute deadline to their own I/O operations.
    pub fn with_handler_timeout(mut self, timeout: Option<Duration>) -> Self {
        self.handler_timeout = timeout;
        self
    }

    /// Replaces the per-connection request cap. Zero accepts no requests.
    pub fn with_max_requests_per_connection(mut self, maximum: usize) -> Self {
        self.max_requests_per_connection = maximum;
        self
    }
}
