//! [`Worker`] / [`Shared`] policy and pool handles for [`Client`](crate::Client).

use std::{
    alloc::Allocator,
    cell::RefCell,
    collections::VecDeque,
    net::SocketAddr,
    rc::Rc,
    sync::Arc,
    time::Duration,
};

use default_system::{Deadline, System, sync::Mutex};

use crate::{
    conn::{Connection, Origin},
    error::Result,
    resolver::Resolve,
};

/// One client (and idle pool) per runtime worker (`!Send`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Worker;

/// One client shared across OS threads (`Send + Sync`).
///
/// Pool critical sections use [`default_system::sync::Mutex`] and must not span cooperative I/O.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Shared;

pub(crate) trait ShareSealed: Sized + 'static {
    type Handle<A: Allocator + Clone>: Clone + ClientHandle<A>;
}

impl ShareSealed for Worker {
    type Handle<A: Allocator + Clone> = Rc<WorkerInner<A>, A>;
}

impl ShareSealed for Shared {
    type Handle<A: Allocator + Clone> = Arc<SharedInner<A>, A>;
}

/// Sharing policy for [`Client`]. Implemented only for [`Worker`] and [`Shared`].
#[expect(private_bounds)] // sealed supertrait keeps `Handle` out of the public API
pub trait Share: ShareSealed {}

impl Share for Worker {}
impl Share for Shared {}

pub type WorkerClient<A> = Client<A, Worker>;
pub type SharedClient<A> = Client<A, Shared>;

pub(crate) trait ClientHandle<A: Allocator + Clone> {
    fn with_idle_mut<R>(&self, f: impl FnOnce(&mut VecDeque<Connection<A>, A>) -> R) -> R;
    #[cfg(test)]
    fn with_idle<R>(&self, f: impl FnOnce(&VecDeque<Connection<A>, A>) -> R) -> R;
    fn origin(&self) -> &Origin<A>;
    fn host_header(&self) -> &[u8];
    fn max_idle(&self) -> usize;
    fn max_idle_duration(&self) -> Duration;
    fn max_conn_lifetime(&self) -> Duration;
    fn max_response_body(&self) -> usize;
    fn tls_config(&self) -> Option<&Arc<rustls::ClientConfig>>;
    fn tcp_nodelay(&self) -> bool;
    fn tcp_sndbuf(&self) -> Option<usize>;
    fn tcp_rcvbuf(&self) -> Option<usize>;
    fn resolve(
        &self,
        system: &dyn System,
        host: &str,
        port: u16,
        deadline: Deadline,
        allocator: A,
    ) -> Result<Vec<SocketAddr, A>>;
    fn allocator(&self) -> A;
}

/// Keep-alive HTTP client bound to one origin. Cloning shares the idle pool under policy `S`.
pub struct Client<A: Allocator + Clone, S: Share = Worker> {
    pub(crate) handle: <S as ShareSealed>::Handle<A>,
}

impl<A: Allocator + Clone, S: Share> Clone for Client<A, S> {
    fn clone(&self) -> Self {
        Self {
            handle: self.handle.clone(),
        }
    }
}

pub(crate) struct WorkerInner<A: Allocator + Clone> {
    pub(crate) origin: Origin<A>,
    pub(crate) host_header: Vec<u8, A>,
    pub(crate) idle: RefCell<VecDeque<Connection<A>, A>>,
    pub(crate) max_idle: usize,
    pub(crate) max_idle_duration: Duration,
    pub(crate) max_conn_lifetime: Duration,
    pub(crate) max_response_body: usize,
    pub(crate) tls_config: Option<Arc<rustls::ClientConfig>>,
    pub(crate) tcp_nodelay: bool,
    pub(crate) tcp_sndbuf: Option<usize>,
    pub(crate) tcp_rcvbuf: Option<usize>,
    pub(crate) resolver: Rc<dyn Resolve<A>, A>,
    pub(crate) allocator: A,
}

pub(crate) struct SharedInner<A: Allocator + Clone> {
    pub(crate) origin: Origin<A>,
    pub(crate) host_header: Vec<u8, A>,
    pub(crate) idle: Mutex<VecDeque<Connection<A>, A>>,
    pub(crate) max_idle: usize,
    pub(crate) max_idle_duration: Duration,
    pub(crate) max_conn_lifetime: Duration,
    pub(crate) max_response_body: usize,
    pub(crate) tls_config: Option<Arc<rustls::ClientConfig>>,
    pub(crate) tcp_nodelay: bool,
    pub(crate) tcp_sndbuf: Option<usize>,
    pub(crate) tcp_rcvbuf: Option<usize>,
    pub(crate) resolver: Arc<dyn Resolve<A> + Send + Sync, A>,
    pub(crate) allocator: A,
}

// SAFETY: SharedInner is only constructed with Send+Sync pieces; the mutex protects the pool.
unsafe impl<A: Allocator + Clone + Send> Send for SharedInner<A> {}
unsafe impl<A: Allocator + Clone + Send + Sync> Sync for SharedInner<A> {}

impl<A: Allocator + Clone> ClientHandle<A> for Rc<WorkerInner<A>, A> {
    fn with_idle_mut<R>(&self, f: impl FnOnce(&mut VecDeque<Connection<A>, A>) -> R) -> R {
        f(&mut self.idle.borrow_mut())
    }

    #[cfg(test)]
    fn with_idle<R>(&self, f: impl FnOnce(&VecDeque<Connection<A>, A>) -> R) -> R {
        f(&self.idle.borrow())
    }

    fn origin(&self) -> &Origin<A> {
        &self.origin
    }
    fn host_header(&self) -> &[u8] {
        &self.host_header
    }
    fn max_idle(&self) -> usize {
        self.max_idle
    }
    fn max_idle_duration(&self) -> Duration {
        self.max_idle_duration
    }
    fn max_conn_lifetime(&self) -> Duration {
        self.max_conn_lifetime
    }
    fn max_response_body(&self) -> usize {
        self.max_response_body
    }
    fn tls_config(&self) -> Option<&Arc<rustls::ClientConfig>> {
        self.tls_config.as_ref()
    }
    fn tcp_nodelay(&self) -> bool {
        self.tcp_nodelay
    }
    fn tcp_sndbuf(&self) -> Option<usize> {
        self.tcp_sndbuf
    }
    fn tcp_rcvbuf(&self) -> Option<usize> {
        self.tcp_rcvbuf
    }
    fn resolve(
        &self,
        system: &dyn System,
        host: &str,
        port: u16,
        deadline: Deadline,
        allocator: A,
    ) -> Result<Vec<SocketAddr, A>> {
        self.resolver.resolve(system, host, port, deadline, allocator)
    }
    fn allocator(&self) -> A {
        self.allocator.clone()
    }
}

impl<A: Allocator + Clone> ClientHandle<A> for Arc<SharedInner<A>, A> {
    fn with_idle_mut<R>(&self, f: impl FnOnce(&mut VecDeque<Connection<A>, A>) -> R) -> R {
        f(&mut *self.idle.lock())
    }

    #[cfg(test)]
    fn with_idle<R>(&self, f: impl FnOnce(&VecDeque<Connection<A>, A>) -> R) -> R {
        f(&*self.idle.lock())
    }

    fn origin(&self) -> &Origin<A> {
        &self.origin
    }
    fn host_header(&self) -> &[u8] {
        &self.host_header
    }
    fn max_idle(&self) -> usize {
        self.max_idle
    }
    fn max_idle_duration(&self) -> Duration {
        self.max_idle_duration
    }
    fn max_conn_lifetime(&self) -> Duration {
        self.max_conn_lifetime
    }
    fn max_response_body(&self) -> usize {
        self.max_response_body
    }
    fn tls_config(&self) -> Option<&Arc<rustls::ClientConfig>> {
        self.tls_config.as_ref()
    }
    fn tcp_nodelay(&self) -> bool {
        self.tcp_nodelay
    }
    fn tcp_sndbuf(&self) -> Option<usize> {
        self.tcp_sndbuf
    }
    fn tcp_rcvbuf(&self) -> Option<usize> {
        self.tcp_rcvbuf
    }
    fn resolve(
        &self,
        system: &dyn System,
        host: &str,
        port: u16,
        deadline: Deadline,
        allocator: A,
    ) -> Result<Vec<SocketAddr, A>> {
        self.resolver.resolve(system, host, port, deadline, allocator)
    }
    fn allocator(&self) -> A {
        self.allocator.clone()
    }
}
