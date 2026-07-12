//! Internal server module — see parent [`crate::server`] docs.

use std::{
    alloc::Allocator,
    cell::Cell,
    net::SocketAddr,
    path::Path,
    time::Duration,
};

use default_contract::{
    Deadline, Network as GenericNetwork, SocketReader as GenericSocketReader,
};
use default_system::{Socket, System};

use crate::error::{HttpError, Result, TimeoutPhase};

use crate::server::constants::*;

pub(crate) struct ServerIo<'a> {
    pub(crate) system: &'a dyn System,
    /// A duration that becomes an absolute deadline immediately before the next socket receive.
    /// Fusing those operations avoids one clock read on the overwhelmingly common one-fill head.
    pub(crate) fresh_read_timeout: Cell<Option<Duration>>,
    pub(crate) read_deadline: Cell<Deadline>,
    pub(crate) write_deadline: Cell<Deadline>,
    pub(crate) write_timeout_phase: Cell<TimeoutPhase>,
}

impl<'a> ServerIo<'a> {
    pub(crate) fn new(system: &'a dyn System) -> Self {
        Self {
            system,
            fresh_read_timeout: Cell::new(None),
            read_deadline: Cell::new(Deadline::NEVER),
            write_deadline: Cell::new(Deadline::NEVER),
            write_timeout_phase: Cell::new(TimeoutPhase::ResponseWrite),
        }
    }

    pub(crate) fn set_read_deadline(&self, deadline: Deadline) {
        self.fresh_read_timeout.set(None);
        self.read_deadline.set(deadline);
    }

    pub(crate) fn set_read_timeout(&self, timeout: Option<Duration>) {
        self.read_deadline.set(Deadline::NEVER);
        self.fresh_read_timeout.set(timeout);
    }

    pub(crate) fn io_timeout(
        deadline: Deadline,
        now: std::time::Instant,
    ) -> std::io::Result<Option<Duration>> {
        match deadline.remaining(now) {
            Some(remaining) if remaining.is_zero() => {
                Err(std::io::Error::from(std::io::ErrorKind::TimedOut))
            }
            remaining => Ok(remaining),
        }
    }
}

impl GenericNetwork<Socket> for ServerIo<'_> {
    fn accept(&self, listener: &Socket) -> std::io::Result<Socket> {
        self.system.accept(listener)
    }

    fn connect(&self, address: SocketAddr) -> std::io::Result<Socket> {
        self.system.connect(address)
    }

    fn connect_timeout(&self, address: SocketAddr, timeout: Duration) -> std::io::Result<Socket> {
        self.system.connect_timeout(address, timeout)
    }

    fn connect_unix(&self, path: &Path) -> std::io::Result<Socket> {
        self.system.connect_unix(path)
    }

    fn connect_unix_abstract(&self, name: &[u8]) -> std::io::Result<Socket> {
        self.system.connect_unix_abstract(name)
    }

    fn send(&self, socket: &Socket, bytes: &[u8]) -> std::io::Result<usize> {
        let deadline = self.write_deadline.get();
        let Some(_) = deadline.instant() else {
            return self.system.send(socket, bytes);
        };
        let timeout = Self::io_timeout(deadline, self.system.now())?
            .expect("an enabled deadline has a remaining duration");
        self.system.send_timeout(socket, bytes, timeout)
    }

    fn send_timeout(
        &self,
        socket: &Socket,
        bytes: &[u8],
        timeout: Duration,
    ) -> std::io::Result<usize> {
        self.system.send_timeout(socket, bytes, timeout)
    }

    fn send_zc(&self, socket: &Socket, bytes: &[u8]) -> std::io::Result<usize> {
        self.send(socket, bytes)
    }

    fn recv(&self, socket: &Socket, bytes: &mut [u8]) -> std::io::Result<usize> {
        if let Some(timeout) = self.fresh_read_timeout.take() {
            self.read_deadline
                .set(Deadline::after(self.system.now(), timeout));
            return self.system.recv_timeout(socket, bytes, timeout);
        }
        let deadline = self.read_deadline.get();
        let Some(_) = deadline.instant() else {
            return self.system.recv(socket, bytes);
        };
        let timeout = Self::io_timeout(deadline, self.system.now())?
            .expect("an enabled deadline has a remaining duration");
        self.system.recv_timeout(socket, bytes, timeout)
    }

    fn recv_timeout(
        &self,
        socket: &Socket,
        bytes: &mut [u8],
        timeout: Duration,
    ) -> std::io::Result<usize> {
        self.system.recv_timeout(socket, bytes, timeout)
    }

    fn resolve(
        &self,
        host: &str,
        port: u16,
        callback: &mut dyn FnMut(SocketAddr),
    ) -> std::io::Result<()> {
        self.system.resolve(host, port, callback)
    }

    fn resolve_timeout(
        &self,
        host: &str,
        port: u16,
        callback: &mut dyn FnMut(SocketAddr),
        timeout: Duration,
    ) -> std::io::Result<()> {
        self.system.resolve_timeout(host, port, callback, timeout)
    }

    fn accept_multishot(&self, listener: &Socket) -> std::io::Result<Socket> {
        self.system.accept_multishot(listener)
    }

    fn recv_multishot(&self, socket: &Socket, bytes: &mut [u8]) -> std::io::Result<usize> {
        self.recv(socket, bytes)
    }

    fn set_tcp_options(
        &self,
        socket: &Socket,
        nodelay: bool,
        send_buffer: Option<usize>,
        receive_buffer: Option<usize>,
    ) -> std::io::Result<()> {
        self.system
            .set_tcp_options(socket, nodelay, send_buffer, receive_buffer)
    }
}

pub(crate) fn timeout_or_system(error: std::io::Error, phase: TimeoutPhase) -> HttpError {
    if error.kind() == std::io::ErrorKind::TimedOut {
        HttpError::Timeout(phase)
    } else {
        HttpError::System(error)
    }
}

/// Socket reader whose caller-owned `Vec` starts small and can grow to the request-head limit.
///
/// Each operation delegates to the shared transport reader with the retained `(filled, cursor)`
/// state. Rebinding is what lets the server resize allocator-backed storage without duplicating
/// buffering semantics or moving already received bytes.
pub(crate) struct AdaptiveSocketReader<'network, 'storage, SocketType, A: Allocator> {
    pub(crate) network: &'network dyn GenericNetwork<SocketType>,
    pub(crate) socket: &'network SocketType,
    pub(crate) buffer: &'storage mut Vec<u8, A>,
    pub(crate) filled: usize,
    pub(crate) cursor: usize,
}

impl<'network, 'storage, SocketType, A: Allocator>
    AdaptiveSocketReader<'network, 'storage, SocketType, A>
{
    pub(crate) fn new(
        network: &'network dyn GenericNetwork<SocketType>,
        socket: &'network SocketType,
        buffer: &'storage mut Vec<u8, A>,
    ) -> Self {
        Self {
            network,
            socket,
            buffer,
            filled: 0,
            cursor: 0,
        }
    }

    #[inline]
    pub(crate) fn buffered(&self) -> &[u8] {
        &self.buffer[self.cursor..self.filled]
    }

    #[inline]
    pub(crate) fn consume(&mut self, count: usize) {
        self.cursor = (self.cursor + count).min(self.filled);
    }

    #[inline]
    pub(crate) fn is_full(&self) -> bool {
        self.filled - self.cursor == self.buffer.len()
    }

    /// Doubles the buffer toward the hard request-head limit. Existing read-ahead and cursor state
    /// remain valid. `Ok(false)` means it was already at the limit.
    pub(crate) fn grow_head_buffer(&mut self) -> Result<bool> {
        if self.buffer.len() >= HEAD_BUFFER {
            return Ok(false);
        }
        let next_len = self.buffer.len().saturating_mul(2).min(HEAD_BUFFER);
        self.buffer
            .try_reserve_exact(next_len - self.buffer.len())
            .map_err(|_| HttpError::AllocationFailed)?;
        self.buffer.resize(next_len, 0);
        Ok(true)
    }

    #[inline]
    pub(crate) fn fill(&mut self) -> std::io::Result<usize> {
        let mut reader =
            GenericSocketReader::new(self.network, self.socket, self.buffer.as_mut_slice());
        reader.restore_state(self.filled, self.cursor);
        let result = reader.fill();
        (self.filled, self.cursor) = reader.state();
        result
    }

    #[inline]
    pub(crate) fn read(&mut self, output: &mut [u8]) -> std::io::Result<usize> {
        let mut reader =
            GenericSocketReader::new(self.network, self.socket, self.buffer.as_mut_slice());
        reader.restore_state(self.filled, self.cursor);
        let result = reader.read(output);
        (self.filled, self.cursor) = reader.state();
        result
    }
}

pub(crate) trait RequestBodySource {
    fn buffered(&self) -> &[u8];
    fn consume(&mut self, count: usize);
    fn fill(&mut self) -> std::io::Result<usize>;
    fn read(&mut self, output: &mut [u8]) -> std::io::Result<usize>;
}

impl<SocketType> RequestBodySource for GenericSocketReader<'_, SocketType> {
    fn buffered(&self) -> &[u8] {
        GenericSocketReader::buffered(self)
    }

    fn consume(&mut self, count: usize) {
        GenericSocketReader::consume(self, count);
    }

    fn fill(&mut self) -> std::io::Result<usize> {
        GenericSocketReader::fill(self)
    }

    fn read(&mut self, output: &mut [u8]) -> std::io::Result<usize> {
        GenericSocketReader::read(self, output)
    }
}

impl<SocketType, A: Allocator> RequestBodySource for AdaptiveSocketReader<'_, '_, SocketType, A> {
    fn buffered(&self) -> &[u8] {
        AdaptiveSocketReader::buffered(self)
    }

    fn consume(&mut self, count: usize) {
        AdaptiveSocketReader::consume(self, count);
    }

    fn fill(&mut self) -> std::io::Result<usize> {
        AdaptiveSocketReader::fill(self)
    }

    fn read(&mut self, output: &mut [u8]) -> std::io::Result<usize> {
        AdaptiveSocketReader::read(self, output)
    }
}

pub(crate) struct EmptyBodySource;

impl RequestBodySource for EmptyBodySource {
    fn buffered(&self) -> &[u8] {
        &[]
    }

    fn consume(&mut self, _count: usize) {}

    fn fill(&mut self) -> std::io::Result<usize> {
        Ok(0)
    }

    fn read(&mut self, _output: &mut [u8]) -> std::io::Result<usize> {
        Ok(0)
    }
}
