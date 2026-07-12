//! Construction-time limits for [`Client`](crate::Client).

use std::time::Duration;

use super::head::{DEFAULT_MAX_IDLE, DEFAULT_MAX_RESPONSE_BODY};

/// Limits, TLS policy, socket options, and pool behavior for a [`Client`](crate::Client).
#[derive(Clone, Debug)]
#[non_exhaustive]
#[must_use = "an HTTP client configuration must be passed to Client::with_config_in"]
pub struct Config {
    pub(crate) max_idle: usize,
    pub(crate) max_idle_duration: Duration,
    pub(crate) max_conn_lifetime: Duration,
    /// Cap for `bytes_in` / `text_in` / `json_in`.
    pub(crate) max_response_body: usize,
    /// `None` keeps the client HTTP-only.
    pub(crate) tls_config: Option<std::sync::Arc<rustls::ClientConfig>>,
    pub(crate) tcp_nodelay: bool,
    pub(crate) tcp_sndbuf: Option<usize>,
    pub(crate) tcp_rcvbuf: Option<usize>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            max_idle: DEFAULT_MAX_IDLE,
            max_idle_duration: Duration::from_secs(10),
            max_conn_lifetime: Duration::from_secs(30),
            max_response_body: DEFAULT_MAX_RESPONSE_BODY,
            tls_config: None,
            tcp_nodelay: false,
            tcp_sndbuf: None,
            tcp_rcvbuf: None,
        }
    }
}

impl Config {
    /// Maximum idle connections retained for this client's origin.
    pub fn max_idle(&self) -> usize {
        self.max_idle
    }

    /// Maximum time an idle connection may remain in the pool.
    pub fn max_idle_duration(&self) -> Duration {
        self.max_idle_duration
    }

    /// Maximum lifetime of a pooled connection.
    pub fn max_conn_lifetime(&self) -> Duration {
        self.max_conn_lifetime
    }

    /// Maximum body size accepted by buffered response helpers.
    pub fn max_response_body(&self) -> usize {
        self.max_response_body
    }

    /// Explicit TLS configuration, or `None` for an HTTP-only client.
    pub fn tls_config(&self) -> Option<&std::sync::Arc<rustls::ClientConfig>> {
        self.tls_config.as_ref()
    }

    /// Whether new sockets enable `TCP_NODELAY`.
    pub fn tcp_nodelay(&self) -> bool {
        self.tcp_nodelay
    }

    /// Requested TCP send-buffer size for new sockets.
    pub fn tcp_sndbuf(&self) -> Option<usize> {
        self.tcp_sndbuf
    }

    /// Requested TCP receive-buffer size for new sockets.
    pub fn tcp_rcvbuf(&self) -> Option<usize> {
        self.tcp_rcvbuf
    }

    /// Replaces the idle connection limit.
    pub fn with_max_idle(mut self, max: usize) -> Self {
        self.max_idle = max;
        self
    }

    /// Replaces the idle connection timeout.
    pub fn with_max_idle_duration(mut self, duration: Duration) -> Self {
        self.max_idle_duration = duration;
        self
    }

    /// Replaces the pooled connection lifetime limit.
    pub fn with_max_conn_lifetime(mut self, duration: Duration) -> Self {
        self.max_conn_lifetime = duration;
        self
    }

    /// Replaces the buffered response-body byte limit.
    pub fn with_max_response_body(mut self, max: usize) -> Self {
        self.max_response_body = max;
        self
    }

    /// Replaces the explicit TLS configuration.
    pub fn with_tls_config(
        mut self,
        tls_config: Option<std::sync::Arc<rustls::ClientConfig>>,
    ) -> Self {
        self.tls_config = tls_config;
        self
    }

    /// Enables or disables `TCP_NODELAY` on new sockets.
    pub fn with_tcp_nodelay(mut self, nodelay: bool) -> Self {
        self.tcp_nodelay = nodelay;
        self
    }

    /// Replaces the requested TCP send-buffer size.
    pub fn with_tcp_sndbuf(mut self, size: Option<usize>) -> Self {
        self.tcp_sndbuf = size;
        self
    }

    /// Replaces the requested TCP receive-buffer size.
    pub fn with_tcp_rcvbuf(mut self, size: Option<usize>) -> Self {
        self.tcp_rcvbuf = size;
        self
    }
}
