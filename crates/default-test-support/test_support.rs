//! Deterministic, platform-independent transport fixtures for protocol tests.
//!
//! This crate deliberately uses the standard test-process allocator. It is not a
//! production data path: it records bytes and owns scripts so HTTP, PostgreSQL,
//! and future protocol state machines can be tested against identical I/O edges.

use std::{
    cell::{RefCell, RefMut},
    collections::VecDeque,
    io::{self, ErrorKind, Read, Write},
    net::{IpAddr, Ipv4Addr, SocketAddr},
    path::Path,
    rc::Rc,
    time::Duration,
};

use default_contract::Network;

/// One result supplied to a transport read call.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ReadStep {
    /// Makes these bytes available. A smaller caller buffer consumes them over
    /// multiple reads without advancing to the next step.
    Data(Vec<u8>),
    /// Returns a clean end-of-stream (`Ok(0)`).
    Eof,
    /// Returns an I/O error of the selected kind.
    Error(ErrorKind),
}

impl From<Vec<u8>> for ReadStep {
    fn from(bytes: Vec<u8>) -> Self {
        Self::Data(bytes)
    }
}

impl From<&[u8]> for ReadStep {
    fn from(bytes: &[u8]) -> Self {
        Self::Data(bytes.to_vec())
    }
}

impl<const N: usize> From<&[u8; N]> for ReadStep {
    fn from(bytes: &[u8; N]) -> Self {
        Self::Data(bytes.to_vec())
    }
}

/// One result supplied to a transport write call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum WriteStep {
    /// Accepts at most this many bytes from the call.
    Accept(usize),
    /// Returns a zero-length write (`Ok(0)`).
    Zero,
    /// Returns an I/O error of the selected kind.
    Error(ErrorKind),
}

#[derive(Default)]
struct TransportState {
    reads: VecDeque<ReadStep>,
    current_read: Option<(Vec<u8>, usize)>,
    writes: VecDeque<WriteStep>,
    written: Vec<u8>,
    read_calls: usize,
    write_calls: usize,
}

/// A cloneable handle to one deterministic byte stream.
///
/// Clones share the script and recording. This lets a test retain one handle
/// while a [`ScriptedNetwork`] gives another to the protocol under test.
#[derive(Clone, Default)]
pub struct ScriptedTransport {
    inner: Rc<RefCell<TransportState>>,
}

impl std::fmt::Debug for ScriptedTransport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let state = self.inner.borrow();
        f.debug_struct("ScriptedTransport")
            .field("remaining_reads", &remaining_reads(&state))
            .field("remaining_writes", &state.writes.len())
            .field("written", &state.written)
            .field("read_calls", &state.read_calls)
            .field("write_calls", &state.write_calls)
            .finish()
    }
}

impl ScriptedTransport {
    /// Creates a transport from read and write scripts.
    ///
    /// Once read steps are exhausted, reads return EOF. Once write steps are
    /// exhausted, writes accept the complete input buffer.
    pub fn new(
        reads: impl IntoIterator<Item = ReadStep>,
        writes: impl IntoIterator<Item = WriteStep>,
    ) -> Self {
        Self {
            inner: Rc::new(RefCell::new(TransportState {
                reads: reads.into_iter().collect(),
                writes: writes.into_iter().collect(),
                ..TransportState::default()
            })),
        }
    }

    /// Creates a transport that returns `bytes` and then EOF.
    pub fn from_bytes(bytes: impl Into<Vec<u8>>) -> Self {
        Self::new(
            [ReadStep::Data(bytes.into()), ReadStep::Eof],
            std::iter::empty(),
        )
    }

    pub fn push_read(&self, step: ReadStep) {
        self.inner.borrow_mut().reads.push_back(step);
    }

    pub fn push_write(&self, step: WriteStep) {
        self.inner.borrow_mut().writes.push_back(step);
    }

    /// Returns a copy of all bytes accepted by successful writes.
    pub fn written(&self) -> Vec<u8> {
        self.inner.borrow().written.clone()
    }

    /// Runs `inspect` against the recorded bytes without cloning them.
    pub fn inspect_written<T>(&self, inspect: impl FnOnce(&[u8]) -> T) -> T {
        inspect(&self.inner.borrow().written)
    }

    pub fn clear_written(&self) {
        self.inner.borrow_mut().written.clear();
    }

    pub fn remaining_read_steps(&self) -> usize {
        remaining_reads(&self.inner.borrow())
    }

    pub fn remaining_write_steps(&self) -> usize {
        self.inner.borrow().writes.len()
    }

    pub fn read_calls(&self) -> usize {
        self.inner.borrow().read_calls
    }

    pub fn write_calls(&self) -> usize {
        self.inner.borrow().write_calls
    }

    fn state_mut(&self) -> RefMut<'_, TransportState> {
        self.inner.borrow_mut()
    }

    fn read_into(&self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }

        let mut state = self.state_mut();
        state.read_calls += 1;
        loop {
            if let Some((bytes, offset)) = state.current_read.as_mut() {
                let count = buf.len().min(bytes.len() - *offset);
                buf[..count].copy_from_slice(&bytes[*offset..*offset + count]);
                *offset += count;
                if *offset == bytes.len() {
                    state.current_read = None;
                }
                return Ok(count);
            }

            match state.reads.pop_front() {
                Some(ReadStep::Data(bytes)) if bytes.is_empty() => continue,
                Some(ReadStep::Data(bytes)) => state.current_read = Some((bytes, 0)),
                Some(ReadStep::Eof) | None => return Ok(0),
                Some(ReadStep::Error(kind)) => return Err(io::Error::from(kind)),
            }
        }
    }

    fn write_from(&self, buf: &[u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }

        let mut state = self.state_mut();
        state.write_calls += 1;
        let accepted = match state.writes.pop_front() {
            Some(WriteStep::Accept(limit)) => limit.min(buf.len()),
            Some(WriteStep::Zero) => return Ok(0),
            Some(WriteStep::Error(kind)) => return Err(io::Error::from(kind)),
            None => buf.len(),
        };
        state.written.extend_from_slice(&buf[..accepted]);
        Ok(accepted)
    }
}

fn remaining_reads(state: &TransportState) -> usize {
    state.reads.len() + usize::from(state.current_read.is_some())
}

impl Read for ScriptedTransport {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.read_into(buf)
    }
}

impl Write for ScriptedTransport {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.write_from(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Socket handle used by [`ScriptedNetwork`].
#[derive(Clone, Debug)]
pub struct ScriptedSocket {
    transport: ScriptedTransport,
}

impl ScriptedSocket {
    /// Wraps a scripted stream as a socket for direct server-side tests.
    pub fn new(transport: ScriptedTransport) -> Self {
        Self { transport }
    }

    /// Returns another handle to the socket's shared transport state.
    pub fn transport(&self) -> ScriptedTransport {
        self.transport.clone()
    }
}

/// A `default-contract` network backed by queued [`ScriptedTransport`]s.
///
/// Each `connect` or `accept` consumes one queued transport. Tests retain a
/// clone of that transport to append steps or inspect the bytes sent by the
/// protocol implementation.
#[derive(Debug)]
pub struct ScriptedNetwork {
    pending: RefCell<VecDeque<ScriptedTransport>>,
    resolved: Vec<SocketAddr>,
    connect_calls: RefCell<usize>,
    resolve_calls: RefCell<usize>,
    accept_calls: RefCell<usize>,
}

impl ScriptedNetwork {
    pub fn new(transport: ScriptedTransport) -> Self {
        Self {
            pending: RefCell::new(VecDeque::from([transport])),
            resolved: vec![SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0)],
            connect_calls: RefCell::new(0),
            resolve_calls: RefCell::new(0),
            accept_calls: RefCell::new(0),
        }
    }

    pub fn with_resolved_addresses(
        mut self,
        addresses: impl IntoIterator<Item = SocketAddr>,
    ) -> Self {
        self.resolved = addresses.into_iter().collect();
        self
    }

    pub fn queue_transport(&self, transport: ScriptedTransport) {
        self.pending.borrow_mut().push_back(transport);
    }

    pub fn pending_connections(&self) -> usize {
        self.pending.borrow().len()
    }

    pub fn connect_calls(&self) -> usize {
        *self.connect_calls.borrow()
    }

    pub fn resolve_calls(&self) -> usize {
        *self.resolve_calls.borrow()
    }

    pub fn accept_calls(&self) -> usize {
        *self.accept_calls.borrow()
    }

    fn next_socket(&self) -> io::Result<ScriptedSocket> {
        self.pending
            .borrow_mut()
            .pop_front()
            .map(ScriptedSocket::new)
            .ok_or_else(|| io::Error::from(ErrorKind::ConnectionRefused))
    }
}

impl Network<ScriptedSocket> for ScriptedNetwork {
    fn accept(&self, _listener: &ScriptedSocket) -> io::Result<ScriptedSocket> {
        *self.accept_calls.borrow_mut() += 1;
        self.next_socket()
    }

    fn connect(&self, _addr: SocketAddr) -> io::Result<ScriptedSocket> {
        *self.connect_calls.borrow_mut() += 1;
        self.next_socket()
    }

    fn connect_timeout(&self, addr: SocketAddr, timeout: Duration) -> io::Result<ScriptedSocket> {
        if timeout.is_zero() {
            Err(io::Error::from(ErrorKind::TimedOut))
        } else {
            self.connect(addr)
        }
    }

    fn connect_unix(&self, _path: &Path) -> io::Result<ScriptedSocket> {
        *self.connect_calls.borrow_mut() += 1;
        self.next_socket()
    }

    fn connect_unix_abstract(&self, _name: &[u8]) -> io::Result<ScriptedSocket> {
        *self.connect_calls.borrow_mut() += 1;
        self.next_socket()
    }

    fn send(&self, socket: &ScriptedSocket, buf: &[u8]) -> io::Result<usize> {
        socket.transport.write_from(buf)
    }

    fn send_timeout(
        &self,
        socket: &ScriptedSocket,
        buf: &[u8],
        timeout: Duration,
    ) -> io::Result<usize> {
        if timeout.is_zero() {
            Err(io::Error::from(ErrorKind::TimedOut))
        } else {
            self.send(socket, buf)
        }
    }

    fn recv(&self, socket: &ScriptedSocket, buf: &mut [u8]) -> io::Result<usize> {
        socket.transport.read_into(buf)
    }

    fn recv_timeout(
        &self,
        socket: &ScriptedSocket,
        buf: &mut [u8],
        timeout: Duration,
    ) -> io::Result<usize> {
        if timeout.is_zero() {
            Err(io::Error::from(ErrorKind::TimedOut))
        } else {
            self.recv(socket, buf)
        }
    }

    fn resolve(
        &self,
        _host: &str,
        port: u16,
        callback: &mut dyn FnMut(SocketAddr),
    ) -> io::Result<()> {
        *self.resolve_calls.borrow_mut() += 1;
        for address in &self.resolved {
            let address = if address.port() == 0 {
                SocketAddr::new(address.ip(), port)
            } else {
                *address
            };
            callback(address);
        }
        Ok(())
    }

    fn resolve_timeout(
        &self,
        host: &str,
        port: u16,
        callback: &mut dyn FnMut(SocketAddr),
        timeout: Duration,
    ) -> io::Result<()> {
        if timeout.is_zero() {
            Err(io::Error::from(ErrorKind::TimedOut))
        } else {
            self.resolve(host, port, callback)
        }
    }
}

#[cfg(test)]
mod test_support_test;
