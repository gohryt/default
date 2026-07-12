//! PostgreSQL connection pool ([`Worker`] / [`Shared`]).

use std::{alloc::Allocator, cell::RefCell, rc::Rc, sync::Arc};

use default_system::{Deadline, System, sync::Mutex};

use crate::{Config, Connection, Result, message_allocation_error};

/// Pool capacity limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
#[must_use = "a PostgreSQL pool configuration must be passed to Pool::with_config_in or Pool::with_config_shared_in"]
pub struct PoolConfig {
    max_connections: usize,
}

impl PoolConfig {
    /// Cap on idle + leased + connecting transports.
    pub const fn with_max_connections(mut self, max_connections: usize) -> Self {
        self.max_connections = max_connections;
        self
    }

    pub const fn max_connections(&self) -> usize {
        self.max_connections
    }
}

impl Default for PoolConfig {
    fn default() -> Self {
        Self { max_connections: 8 }
    }
}

/// Pool counters snapshot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct PoolStats {
    pub max_connections: usize,
    pub open: usize,
    pub idle: usize,
    pub leased: usize,
    pub connecting: usize,
    pub acquire_exhaustions: u64,
    pub connect_attempts: u64,
    pub connect_failures: u64,
    pub returned_leases: u64,
    pub discarded_leases: u64,
}

pub(crate) struct PoolState<A: Allocator> {
    idle: Vec<Connection<A>, A>,
    open: usize,
    leased: usize,
    connecting: usize,
    acquire_exhaustions: u64,
    connect_attempts: u64,
    connect_failures: u64,
    returned_leases: u64,
    discarded_leases: u64,
}

/// One pool per runtime worker (`!Send`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Worker;

/// One pool shared across OS threads (`Send + Sync`).
///
/// Critical sections use [`default_system::sync::Mutex`] and must not span cooperative I/O.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Shared;

pub(crate) trait PoolShareSealed: Sized + 'static {
    type Handle<A: Allocator + Clone>: Clone + PoolHandle<A>;
}

impl PoolShareSealed for Worker {
    type Handle<A: Allocator + Clone> = Rc<WorkerPoolInner<A>, A>;
}

impl PoolShareSealed for Shared {
    type Handle<A: Allocator + Clone> = Arc<SharedPoolInner<A>, A>;
}

/// Sharing policy for [`Pool`]. Implemented only for [`Worker`] and [`Shared`].
#[expect(private_bounds)]
pub trait PoolShare: PoolShareSealed {}

impl PoolShare for Worker {}
impl PoolShare for Shared {}

pub type WorkerPool<A> = Pool<A, Worker>;
pub type SharedPool<A> = Pool<A, Shared>;

pub(crate) trait PoolHandle<A: Allocator + Clone> {
    fn with_state_mut<R>(&self, f: impl FnOnce(&mut PoolState<A>) -> R) -> R;
    fn with_state<R>(&self, f: impl FnOnce(&PoolState<A>) -> R) -> R;
    fn config(&self) -> &Config<A>;
    fn allocator(&self) -> A;
    fn max_connections(&self) -> usize;
}

pub(crate) struct WorkerPoolInner<A: Allocator + Clone> {
    config: Config<A>,
    allocator: A,
    max_connections: usize,
    state: RefCell<PoolState<A>>,
}

pub(crate) struct SharedPoolInner<A: Allocator + Clone> {
    config: Config<A>,
    allocator: A,
    max_connections: usize,
    state: Mutex<PoolState<A>>,
}

// SAFETY: constructed only with Send pieces; Mutex protects mutable pool state.
unsafe impl<A: Allocator + Clone + Send> Send for SharedPoolInner<A> {}
unsafe impl<A: Allocator + Clone + Send + Sync> Sync for SharedPoolInner<A> {}

impl<A: Allocator + Clone> PoolHandle<A> for Rc<WorkerPoolInner<A>, A> {
    fn with_state_mut<R>(&self, f: impl FnOnce(&mut PoolState<A>) -> R) -> R {
        f(&mut self.state.borrow_mut())
    }
    fn with_state<R>(&self, f: impl FnOnce(&PoolState<A>) -> R) -> R {
        f(&self.state.borrow())
    }
    fn config(&self) -> &Config<A> {
        &self.config
    }
    fn allocator(&self) -> A {
        self.allocator.clone()
    }
    fn max_connections(&self) -> usize {
        self.max_connections
    }
}

impl<A: Allocator + Clone> PoolHandle<A> for Arc<SharedPoolInner<A>, A> {
    fn with_state_mut<R>(&self, f: impl FnOnce(&mut PoolState<A>) -> R) -> R {
        f(&mut *self.state.lock())
    }
    fn with_state<R>(&self, f: impl FnOnce(&PoolState<A>) -> R) -> R {
        f(&*self.state.lock())
    }
    fn config(&self) -> &Config<A> {
        &self.config
    }
    fn allocator(&self) -> A {
        self.allocator.clone()
    }
    fn max_connections(&self) -> usize {
        self.max_connections
    }
}

/// Bounded connection pool under sharing policy `S`.
///
/// `try_acquire` never waits: idle lease, open a new connection under capacity, or `Ok(None)`.
/// Interior locks are not held across cooperative I/O.
pub struct Pool<A: Allocator + Clone, S: PoolShare = Worker> {
    handle: <S as PoolShareSealed>::Handle<A>,
}

impl<A: Allocator + Clone, S: PoolShare> Clone for Pool<A, S> {
    fn clone(&self) -> Self {
        Self {
            handle: self.handle.clone(),
        }
    }
}

impl<A: Allocator + Clone> Pool<A, Worker> {
    /// Worker-local pool; reserves idle storage up front.
    pub fn with_config_in(
        config: Config<A>,
        pool_config: PoolConfig,
        allocator: A,
    ) -> Result<Self> {
        let max_connections = pool_config.max_connections();
        let mut idle = Vec::new_in(allocator.clone());
        idle.try_reserve_exact(max_connections)
            .map_err(|_| message_allocation_error())?;
        let handle = Rc::try_new_in(
            WorkerPoolInner {
                config,
                allocator: allocator.clone(),
                max_connections,
                state: RefCell::new(PoolState {
                    idle,
                    open: 0,
                    leased: 0,
                    connecting: 0,
                    acquire_exhaustions: 0,
                    connect_attempts: 0,
                    connect_failures: 0,
                    returned_leases: 0,
                    discarded_leases: 0,
                }),
            },
            allocator,
        )
        .map_err(|_| message_allocation_error())?;
        Ok(Self { handle })
    }

    /// Same as [`with_config_in`](Self::with_config_in).
    pub fn worker_in(
        config: Config<A>,
        pool_config: PoolConfig,
        allocator: A,
    ) -> Result<Self> {
        Self::with_config_in(config, pool_config, allocator)
    }
}

impl<A: Allocator + Clone + Send + Sync> Pool<A, Shared> {
    /// Process-shared pool. `allocator` must be `Send + Sync` (e.g. [`ProcessHeap`](default_memory::ProcessHeap)).
    pub fn with_config_shared_in(
        config: Config<A>,
        pool_config: PoolConfig,
        allocator: A,
    ) -> Result<Self> {
        let max_connections = pool_config.max_connections();
        let mut idle = Vec::new_in(allocator.clone());
        idle.try_reserve_exact(max_connections)
            .map_err(|_| message_allocation_error())?;
        let handle = Arc::try_new_in(
            SharedPoolInner {
                config,
                allocator: allocator.clone(),
                max_connections,
                state: Mutex::new(PoolState {
                    idle,
                    open: 0,
                    leased: 0,
                    connecting: 0,
                    acquire_exhaustions: 0,
                    connect_attempts: 0,
                    connect_failures: 0,
                    returned_leases: 0,
                    discarded_leases: 0,
                }),
            },
            allocator,
        )
        .map_err(|_| message_allocation_error())?;
        Ok(Self { handle })
    }

    /// Same as [`with_config_shared_in`](Self::with_config_shared_in).
    pub fn shared_in(
        config: Config<A>,
        pool_config: PoolConfig,
        allocator: A,
    ) -> Result<Self> {
        Self::with_config_shared_in(config, pool_config, allocator)
    }
}

impl<A: Allocator + Clone, S: PoolShare> Pool<A, S> {
    fn reserve_connecting(&self, count_exhaustion: bool) -> Option<ConnectReservation<A, S>> {
        let max_connections = self.handle.max_connections();
        let reserved = self.handle.with_state_mut(|state| {
            if state.open >= max_connections {
                if count_exhaustion {
                    state.acquire_exhaustions = state.acquire_exhaustions.saturating_add(1);
                }
                return false;
            }
            state.open += 1;
            state.connecting += 1;
            state.connect_attempts = state.connect_attempts.saturating_add(1);
            true
        });
        if !reserved {
            return None;
        }
        Some(ConnectReservation {
            handle: self.handle.clone(),
            active: true,
        })
    }

    /// Acquires immediately, lazily connecting only when no idle transport exists.
    ///
    /// `Ok(None)` is the explicit overload boundary. A connect or authentication failure is
    /// returned as `Err` and releases the reserved slot for a future attempt.
    pub fn try_acquire(
        &self,
        system: &dyn System,
        deadline: Deadline,
    ) -> Result<Option<PoolLease<A, S>>> {
        let idle = self.handle.with_state_mut(|state| {
            if let Some(connection) = state.idle.pop() {
                state.leased += 1;
                Some(connection)
            } else {
                None
            }
        });
        if let Some(connection) = idle {
            return Ok(Some(PoolLease {
                connection: Some(connection),
                handle: self.handle.clone(),
            }));
        }

        let Some(reservation) = self.reserve_connecting(true) else {
            return Ok(None);
        };
        let connection = Connection::connect_in(
            system,
            self.handle.config(),
            deadline,
            self.handle.allocator(),
        )?;
        Ok(Some(reservation.finish_lease(connection)))
    }

    /// Establishes idle transports until at least `target` slots are open, capped by max size.
    pub fn warm(&self, system: &dyn System, target: usize, deadline: Deadline) -> Result<usize> {
        let target = target.min(self.handle.max_connections());
        loop {
            let open = self.handle.with_state(|state| state.open);
            if open >= target {
                return Ok(open);
            }
            let Some(reservation) = self.reserve_connecting(false) else {
                return Ok(self.handle.with_state(|state| state.open));
            };
            let connection = Connection::connect_in(
                system,
                self.handle.config(),
                deadline,
                self.handle.allocator(),
            )?;
            reservation.finish_idle(connection);
        }
    }

    /// Drops every idle transport locally. Leased transports are unaffected.
    pub fn clear_idle(&self) {
        self.handle.with_state_mut(|state| {
            let removed = state.idle.len();
            state.idle.clear();
            state.open = state.open.saturating_sub(removed);
        });
    }

    pub fn stats(&self) -> PoolStats {
        let max_connections = self.handle.max_connections();
        self.handle.with_state(|state| PoolStats {
            max_connections,
            open: state.open,
            idle: state.idle.len(),
            leased: state.leased,
            connecting: state.connecting,
            acquire_exhaustions: state.acquire_exhaustions,
            connect_attempts: state.connect_attempts,
            connect_failures: state.connect_failures,
            returned_leases: state.returned_leases,
            discarded_leases: state.discarded_leases,
        })
    }
}

struct ConnectReservation<A: Allocator + Clone, S: PoolShare> {
    handle: <S as PoolShareSealed>::Handle<A>,
    active: bool,
}

impl<A: Allocator + Clone, S: PoolShare> ConnectReservation<A, S> {
    fn finish_lease(mut self, connection: Connection<A>) -> PoolLease<A, S> {
        self.handle.with_state_mut(|state| {
            debug_assert!(state.connecting != 0);
            state.connecting = state.connecting.saturating_sub(1);
            state.leased += 1;
        });
        self.active = false;
        PoolLease {
            connection: Some(connection),
            handle: self.handle.clone(),
        }
    }

    fn finish_idle(mut self, connection: Connection<A>) {
        self.handle.with_state_mut(|state| {
            debug_assert!(state.connecting != 0);
            debug_assert!(state.idle.len() < state.idle.capacity());
            state.connecting = state.connecting.saturating_sub(1);
            state.idle.push(connection);
        });
        self.active = false;
    }
}

impl<A: Allocator + Clone, S: PoolShare> Drop for ConnectReservation<A, S> {
    fn drop(&mut self) {
        if self.active {
            self.handle.with_state_mut(|state| {
                debug_assert!(state.open != 0 && state.connecting != 0);
                state.open = state.open.saturating_sub(1);
                state.connecting = state.connecting.saturating_sub(1);
                state.connect_failures = state.connect_failures.saturating_add(1);
            });
        }
    }
}

/// Exclusive ownership of one pooled connection.
///
/// Drop returns only a synchronized `ReadyForQuery(Idle)` connection. A poisoned, busy, open, or
/// failed transaction is closed locally and replaced lazily by a future acquisition; Drop never
/// issues rollback, health-check, or reconnect I/O.
#[must_use = "a PostgreSQL pool lease must be held while its connection is in use"]
pub struct PoolLease<A: Allocator + Clone, S: PoolShare = Worker> {
    connection: Option<Connection<A>>,
    handle: <S as PoolShareSealed>::Handle<A>,
}

impl<A: Allocator + Clone, S: PoolShare> PoolLease<A, S> {
    /// Borrows the leased connection for diagnostics.
    pub fn connection(&self) -> &Connection<A> {
        self.connection
            .as_ref()
            .expect("a live pool lease always owns its connection")
    }

    /// Mutably borrows the leased connection for PostgreSQL operations.
    pub fn connection_mut(&mut self) -> &mut Connection<A> {
        self.connection
            .as_mut()
            .expect("a live pool lease always owns its connection")
    }

    /// Closes this transport locally even if it is synchronized and reusable.
    pub fn abort(mut self) {
        self.release(true);
    }

    fn release(&mut self, force_discard: bool) {
        let Some(connection) = self.connection.take() else {
            return;
        };
        let reusable = !force_discard && connection.is_reusable();
        self.handle.with_state_mut(|state| {
            debug_assert!(state.open != 0 && state.leased != 0);
            state.leased = state.leased.saturating_sub(1);
            if reusable {
                debug_assert!(state.idle.len() < state.idle.capacity());
                state.idle.push(connection);
                state.returned_leases = state.returned_leases.saturating_add(1);
            } else {
                state.open = state.open.saturating_sub(1);
                state.discarded_leases = state.discarded_leases.saturating_add(1);
            }
        });
    }
}

impl<A: Allocator + Clone, S: PoolShare> Drop for PoolLease<A, S> {
    fn drop(&mut self) {
        self.release(false);
    }
}
