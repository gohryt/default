//! [`Client`] constructors and connection-pool I/O.

use std::{
    alloc::Allocator,
    cell::RefCell,
    collections::VecDeque,
    rc::Rc,
    sync::Arc,
    time::Instant,
};

use default_system::{Deadline, System, sync::Mutex};

use crate::{
    client_machine::ClientExchangeMachine,
    conn::Connection,
    deadline::DeadlineNetwork,
    error::{HttpError, Result, TlsError},
    message::{Headers, Method},
    resolver::{GaiResolver, Resolve},
};

use super::{
    builder::RequestBuilder,
    config::Config,
    head::{RequestFraming, build_request_head, origin_from_base_in},
    response::{Body, Response},
    share::{Client, ClientHandle, Share, Shared, SharedInner, Worker, WorkerInner},
};

impl<A: Allocator + Clone> Client<A, Worker> {
    /// Worker-local client bound to `base` (`http(s)://host[:port]` or `ws(s)://…`).
    pub fn worker_in(base: &str, allocator: A) -> Result<Self> {
        Self::with_config_in(base, Config::default(), allocator)
    }

    /// Same as [`worker_in`](Self::worker_in).
    pub fn new_in(base: &str, allocator: A) -> Result<Self> {
        Self::worker_in(base, allocator)
    }

    pub fn with_config_in(base: &str, config: Config, allocator: A) -> Result<Self> {
        let resolver: Rc<dyn Resolve<A>, A> = Rc::try_new_in(GaiResolver, allocator.clone())
            .map_err(|_| HttpError::AllocationFailed)?;
        Self::with_resolver_and_config_in(base, resolver, config, allocator)
    }

    /// Worker-local client; `resolver` may be `!Send`.
    pub fn with_resolver_and_config_in(
        base: &str,
        resolver: Rc<dyn Resolve<A>, A>,
        config: Config,
        allocator: A,
    ) -> Result<Self> {
        let (origin, host_header) = origin_from_base_in(base, allocator.clone())?;
        let idle = VecDeque::new_in(allocator.clone());
        let handle = Rc::try_new_in(
            WorkerInner {
                origin,
                host_header,
                idle: RefCell::new(idle),
                max_idle: config.max_idle,
                max_idle_duration: config.max_idle_duration,
                max_conn_lifetime: config.max_conn_lifetime,
                max_response_body: config.max_response_body,
                tls_config: config.tls_config,
                tcp_nodelay: config.tcp_nodelay,
                tcp_sndbuf: config.tcp_sndbuf,
                tcp_rcvbuf: config.tcp_rcvbuf,
                resolver,
                allocator: allocator.clone(),
            },
            allocator,
        )
        .map_err(|_| HttpError::AllocationFailed)?;
        Ok(Self { handle })
    }
}

impl<A: Allocator + Clone + Send + Sync> Client<A, Shared> {
    /// Process-shared client bound to `base`.
    /// `allocator` must be `Send + Sync` (e.g. [`ProcessHeap`](default_memory::ProcessHeap)).
    pub fn shared_in(base: &str, allocator: A) -> Result<Self> {
        Self::with_config_shared_in(base, Config::default(), allocator)
    }

    pub fn with_config_shared_in(base: &str, config: Config, allocator: A) -> Result<Self> {
        let resolver: Arc<dyn Resolve<A> + Send + Sync, A> =
            Arc::try_new_in(GaiResolver, allocator.clone())
                .map_err(|_| HttpError::AllocationFailed)?;
        Self::with_resolver_shared_in(base, resolver, config, allocator)
    }

    pub fn with_resolver_shared_in(
        base: &str,
        resolver: Arc<dyn Resolve<A> + Send + Sync, A>,
        config: Config,
        allocator: A,
    ) -> Result<Self> {
        let (origin, host_header) = origin_from_base_in(base, allocator.clone())?;
        let idle = VecDeque::new_in(allocator.clone());
        let handle = Arc::try_new_in(
            SharedInner {
                origin,
                host_header,
                idle: Mutex::new(idle),
                max_idle: config.max_idle,
                max_idle_duration: config.max_idle_duration,
                max_conn_lifetime: config.max_conn_lifetime,
                max_response_body: config.max_response_body,
                tls_config: config.tls_config,
                tcp_nodelay: config.tcp_nodelay,
                tcp_sndbuf: config.tcp_sndbuf,
                tcp_rcvbuf: config.tcp_rcvbuf,
                resolver,
                allocator: allocator.clone(),
            },
            allocator,
        )
        .map_err(|_| HttpError::AllocationFailed)?;
        Ok(Self { handle })
    }
}

impl<A: Allocator + Clone, S: Share> Client<A, S> {
    /// Origin this client is bound to.
    pub fn origin(&self) -> &crate::conn::Origin<A> {
        self.handle.origin()
    }

    /// Begins a request with `method` against `target`.
    ///
    /// `target` is either a path (`/v1/me?x=1`) or an absolute URL whose origin matches this
    /// client. Host and scheme come from construction, not from the target.
    pub fn request(&self, method: Method, target: &str) -> Result<RequestBuilder<A, S>> {
        RequestBuilder::new_in(self.clone(), method, target)
    }

    /// `GET target`.
    pub fn get(&self, target: &str) -> Result<RequestBuilder<A, S>> {
        self.request(Method::Get, target)
    }

    /// `QUERY target` (RFC 10008).
    pub fn query(&self, target: &str) -> Result<RequestBuilder<A, S>> {
        self.request(Method::Query, target)
    }

    /// `POST target`.
    pub fn post(&self, target: &str) -> Result<RequestBuilder<A, S>> {
        self.request(Method::Post, target)
    }

    /// Begins a WebSocket `GET`. Both path and absolute `ws`/`wss`/`http`/`https` targets are
    /// accepted when the origin matches; call [`RequestBuilder::upgrade_websocket`] to handshake.
    pub fn websocket(&self, target: &str) -> Result<RequestBuilder<A, S>> {
        self.request(Method::Get, target)
    }

    /// Sends an owned/buffered request and returns its streaming response.
    ///
    /// A failed pooled exchange is attempted once on a fresh connection only when no I/O
    /// started, or when this replayable request also uses an idempotent method.
    pub(crate) fn send(
        &self,
        system: &dyn System,
        deadline: Deadline,
        request: RequestBuilder<A, S>,
    ) -> Result<Response<A, S>> {
        let framing = match request.body.as_ref() {
            Some(body) => RequestFraming::Fixed(
                u64::try_from(body.len()).map_err(|_| HttpError::AllocationFailed)?,
            ),
            None => RequestFraming::None,
        };
        let head = build_request_head(
            request.method,
            &request.path,
            self.handle.host_header(),
            &request.headers,
            framing,
            self.handle.allocator(),
        )?;
        let mut retried = false;
        loop {
            let mut exchange = ClientExchangeMachine::buffered();
            exchange.begin_request().map_err(HttpError::from)?;
            let (mut conn, from_pool) = self.acquire(system, deadline)?;
            conn.begin_response();
            let parts = [head.as_slice(), request.body.as_deref().unwrap_or(&[])];
            let request_network =
                DeadlineNetwork::new(system, deadline, crate::TimeoutPhase::RequestWrite);
            match conn.write_parts(&request_network, &parts) {
                Ok(progress) => exchange
                    .finish_buffered_request(progress)
                    .map_err(HttpError::from)?,
                Err(failure) => {
                    exchange.fail(Some(failure.progress));
                    if crate::deadline::timeout_phase(&failure.error).is_none()
                        && exchange.retry_allowed(
                            from_pool,
                            retried,
                            request.method.is_idempotent(),
                        )
                    {
                        retried = true;
                        continue;
                    }
                    return Err(failure.error.into());
                }
            }

            let response_network =
                DeadlineNetwork::new(system, deadline, crate::TimeoutPhase::ResponseHead);
            match conn.read_head(&response_network, request.method) {
                Ok((status, reason, headers)) => {
                    return Ok(self.response(deadline, conn, exchange, status, reason, headers));
                }
                Err(error)
                    if !matches!(error, HttpError::Timeout(_))
                        && exchange.retry_allowed(
                            from_pool,
                            retried,
                            request.method.is_idempotent(),
                        ) =>
                {
                    exchange.fail(None);
                    retried = true;
                }
                Err(error) => {
                    exchange.fail(None);
                    return Err(error);
                }
            }
        }
    }

    pub(crate) fn response(
        &self,
        deadline: Deadline,
        conn: Connection<A>,
        mut exchange: ClientExchangeMachine,
        status: u16,
        reason: default_contract::String<A>,
        headers: Headers<A>,
    ) -> Response<A, S> {
        exchange.receive_final_head(conn.response_body_complete(), conn.reusable());
        let mut response = Response {
            status,
            reason,
            headers,
            body: Body {
                deadline,
                conn: Some(conn),
                client: self.clone(),
                exchange,
            },
        };
        // Empty and body-forbidden responses reach their synchronization boundary while the
        // final head is classified. Do not make callers issue a synthetic body read merely to
        // return that connection to the pool.
        response.body.release_if_complete();
        response
    }

    /// Takes an idle pooled connection, or connects a fresh one. Returns whether it came from
    /// the pool (so [`send`](Self::send) only retries pooled ones).
    pub(crate) fn acquire(
        &self,
        system: &dyn System,
        deadline: Deadline,
    ) -> Result<(Connection<A>, bool)> {
        let origin = self.handle.origin();
        if origin.secure && self.handle.tls_config().is_none() {
            return Err(HttpError::Tls(TlsError::Disabled));
        }
        let now = Instant::now();
        let max_idle = self.handle.max_idle_duration();
        let max_lifetime = self.handle.max_conn_lifetime();

        let pooled = self.handle.with_idle_mut(|idle| {
            idle.retain(|conn| {
                let idle_ok = now.duration_since(conn.last_used()) <= max_idle;
                let lifetime_ok = now.duration_since(conn.created()) <= max_lifetime;
                idle_ok && lifetime_ok
            });
            loop {
                let Some(conn) = idle.back() else {
                    break;
                };
                if conn.is_alive() {
                    return Some(idle.pop_back().expect("the pooled connection exists"));
                }
                idle.pop_back();
            }
            None
        });
        if let Some(conn) = pooled {
            // Reject an already-expired exchange before taking ownership of a healthy
            // synchronized connection. The next operation on a pooled connection is the
            // request write; leaving it in the pool makes the rejection side-effect free.
            if let Err(error) =
                crate::deadline::remaining(system, deadline, crate::TimeoutPhase::RequestWrite)
            {
                self.release(conn);
                return Err(HttpError::from(error));
            }
            return Ok((conn, true));
        }

        let connection_origin = origin.try_clone()?;
        let read_buffer = Connection::allocate_read_buffer_in(self.handle.allocator())?;

        let host_str = std::str::from_utf8(&origin.host).unwrap();
        let transport_host = host_str
            .strip_prefix('[')
            .and_then(|host| host.strip_suffix(']'))
            .unwrap_or(host_str);
        let prepared_tls = if origin.secure {
            let tls_config = self
                .handle
                .tls_config()
                .cloned()
                .expect("secure origins were rejected above when TLS is disabled");
            let tls = crate::tls::new_connection(transport_host, tls_config)?;
            Some(
                Box::try_new_in(tls, self.handle.allocator())
                    .map_err(|_| HttpError::AllocationFailed)?,
            )
        } else {
            None
        };
        let addresses = self.handle.resolve(
            system,
            transport_host,
            origin.port,
            deadline,
            self.handle.allocator(),
        )?;
        if addresses.is_empty() {
            return Err(HttpError::InvalidUrl);
        }
        let mut last_error = None;
        let mut socket = None;
        let connect_network = DeadlineNetwork::new(system, deadline, crate::TimeoutPhase::Connect);
        for address in addresses {
            match default_contract::Network::connect(&connect_network, address) {
                Ok(s) => {
                    socket = Some(s);
                    break;
                }
                Err(e) => {
                    last_error = Some(e);
                }
            }
        }
        let socket = match socket {
            Some(s) => s,
            None => {
                let err = last_error.unwrap_or_else(|| {
                    std::io::Error::new(std::io::ErrorKind::AddrNotAvailable, "no addresses")
                });
                return Err(err.into());
            }
        };
        system.set_tcp_options(
            &socket,
            self.handle.tcp_nodelay(),
            self.handle.tcp_sndbuf(),
            self.handle.tcp_rcvbuf(),
        )?;
        let conn = if let Some(mut tls) = prepared_tls {
            let tls_network =
                DeadlineNetwork::new(system, deadline, crate::TimeoutPhase::TlsHandshake);
            let mut socket_stream = crate::tls::SocketStream::new(&tls_network, &socket);
            while tls.is_handshaking() {
                if let Err(error) = tls.complete_io(&mut socket_stream) {
                    let error = HttpError::from(error);
                    return Err(match error {
                        HttpError::Timeout(_) => error,
                        HttpError::System(ref source)
                            if source.kind() == std::io::ErrorKind::TimedOut =>
                        {
                            error
                        }
                        _ => HttpError::Tls(TlsError::Handshake),
                    });
                }
            }
            Connection::with_tls_in(
                socket,
                connection_origin,
                tls,
                read_buffer,
                self.handle.allocator(),
            )
        } else {
            Connection::new_in(
                socket,
                connection_origin,
                read_buffer,
                self.handle.allocator(),
            )
        };
        Ok((conn, false))
    }

    /// Returns a drained, keep-alive connection to the pool (else lets it close).
    pub(crate) fn release(&self, mut conn: Connection<A>) {
        if !conn.reusable() {
            return;
        }
        debug_assert!(
            conn.origin() == self.handle.origin(),
            "pooled connection origin must match the client"
        );
        let now = Instant::now();
        conn.set_last_used(now);

        let max_idle_duration = self.handle.max_idle_duration();
        let max_lifetime = self.handle.max_conn_lifetime();
        let max_idle = self.handle.max_idle();
        self.handle.with_idle_mut(|idle| {
            idle.retain(|c| {
                let idle_ok = now.duration_since(c.last_used()) <= max_idle_duration;
                let lifetime_ok = now.duration_since(c.created()) <= max_lifetime;
                idle_ok && lifetime_ok
            });

            if max_idle == 0 {
                return;
            }
            // Pooling is an optimization: on reservation failure drop the drained connection.
            if idle.len() < max_idle && idle.try_reserve(1).is_ok() {
                idle.push_back(conn);
            }
        });
    }

    /// Idle pooled connections — for reuse assertions in tests.
    #[cfg(test)]
    pub(crate) fn pooled_total(&self) -> usize {
        self.handle.with_idle(|idle| idle.len())
    }
}
