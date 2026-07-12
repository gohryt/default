//! Internal server module — see parent [`crate::server`] docs.

use std::{
    alloc::Allocator,
    cell::Cell,
    rc::Rc,
};

use crate::error::{HttpError, Result};


pub(crate) struct AdmissionState {
    active: Cell<usize>,
    limit: usize,
}

/// Worker-local connection admission controller with allocator-explicit shared ownership.
///
/// Call [`try_acquire`](Self::try_acquire) before spawning a connection frame and move the
/// returned permit into that frame. When the limit is reached the application can shed the newly
/// accepted socket or stop accepting until a later turn. No lock, ambient allocator, or I/O is
/// hidden in acquisition/Drop.
pub struct ConnectionAdmission<A: Allocator + Clone> {
    inner: Rc<AdmissionState, A>,
}

impl<A: Allocator + Clone> Clone for ConnectionAdmission<A> {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }
}

impl<A: Allocator + Clone> ConnectionAdmission<A> {
    /// Creates a controller whose shared state is allocated by `allocator`.
    pub fn new_in(limit: usize, allocator: A) -> Result<Self> {
        let inner = Rc::try_new_in(
            AdmissionState {
                active: Cell::new(0),
                limit,
            },
            allocator,
        )
        .map_err(|_| HttpError::AllocationFailed)?;
        Ok(Self { inner })
    }

    /// Attempts to reserve one active connection without blocking or allocating.
    pub fn try_acquire(&self) -> Option<ConnectionPermit<A>> {
        let active = self.inner.active.get();
        if active >= self.inner.limit {
            return None;
        }
        self.inner.active.set(active + 1);
        Some(ConnectionPermit {
            inner: self.inner.clone(),
        })
    }

    /// Configured active-connection limit.
    pub fn limit(&self) -> usize {
        self.inner.limit
    }

    /// Currently held permits on this worker.
    pub fn active(&self) -> usize {
        self.inner.active.get()
    }

    /// Permits available without waiting.
    pub fn available(&self) -> usize {
        self.inner.limit.saturating_sub(self.inner.active.get())
    }
}

/// One admitted connection. Drop releases only local bookkeeping and performs no I/O.
#[must_use = "dropping the permit immediately releases the admitted connection slot"]
pub struct ConnectionPermit<A: Allocator + Clone> {
    inner: Rc<AdmissionState, A>,
}

impl<A: Allocator + Clone> Drop for ConnectionPermit<A> {
    fn drop(&mut self) {
        let active = self.inner.active.get();
        debug_assert!(active != 0, "an admission permit releases exactly once");
        self.inner.active.set(active.saturating_sub(1));
    }
}
