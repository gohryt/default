use std::{
    io::{Error, ErrorKind},
    net::SocketAddr,
    path::Path,
    time::Duration,
};

use default_system::{Deadline, Socket, System};

use crate::TimeoutPhase;

#[derive(Debug)]
struct TimeoutMarker(TimeoutPhase);

impl std::fmt::Display for TimeoutMarker {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}", self.0)
    }
}

impl std::error::Error for TimeoutMarker {}

pub(crate) fn timeout_phase(error: &Error) -> Option<TimeoutPhase> {
    error
        .get_ref()
        .and_then(|source| source.downcast_ref::<TimeoutMarker>())
        .map(|marker| marker.0)
}

fn timeout_error(phase: TimeoutPhase) -> Error {
    Error::new(ErrorKind::TimedOut, TimeoutMarker(phase))
}

fn contextualize_timeout(
    system: &dyn System,
    deadline: Deadline,
    error: Error,
    phase: TimeoutPhase,
) -> Error {
    if error.kind() == ErrorKind::TimedOut && deadline.is_expired(system.now()) {
        timeout_error(phase)
    } else {
        error
    }
}

pub(crate) fn remaining(
    system: &dyn System,
    deadline: Deadline,
    phase: TimeoutPhase,
) -> std::io::Result<Option<Duration>> {
    match deadline.remaining(system.now()) {
        Some(duration) if duration.is_zero() => Err(timeout_error(phase)),
        duration => Ok(duration),
    }
}

/// A short-lived transport view which applies one absolute deadline to every blocking attempt.
///
/// `SocketWriter`, rustls, and the HTTP parsers keep using the ordinary `Network` vocabulary; this
/// adapter is the single seam which converts the remaining absolute budget to required timed
/// runtime operations. It is intentionally private so an owner cannot accidentally retain a stale
/// per-operation phase or deadline.
pub(crate) struct DeadlineNetwork<'a> {
    system: &'a dyn System,
    deadline: Deadline,
    phase: TimeoutPhase,
}

impl<'a> DeadlineNetwork<'a> {
    pub(crate) const fn new(
        system: &'a dyn System,
        deadline: Deadline,
        phase: TimeoutPhase,
    ) -> Self {
        Self {
            system,
            deadline,
            phase,
        }
    }

    fn bounded_deadline(&self, timeout: Duration) -> Deadline {
        self.deadline
            .earliest(Deadline::after(self.system.now(), timeout))
    }
}

impl default_contract::Network<Socket> for DeadlineNetwork<'_> {
    fn accept(&self, listener: &Socket) -> std::io::Result<Socket> {
        // The HTTP client never accepts. There is no timed accept capability in the shared
        // contract, so keep this implementation complete without pretending it is bounded.
        self.system.accept(listener)
    }

    fn connect(&self, address: SocketAddr) -> std::io::Result<Socket> {
        match remaining(self.system, self.deadline, self.phase)? {
            Some(timeout) => self
                .system
                .connect_timeout(address, timeout)
                .map_err(|error| {
                    contextualize_timeout(self.system, self.deadline, error, self.phase)
                }),
            None => self.system.connect(address),
        }
    }

    fn connect_timeout(&self, address: SocketAddr, timeout: Duration) -> std::io::Result<Socket> {
        let deadline = self.bounded_deadline(timeout);
        let timeout = remaining(self.system, deadline, self.phase)?
            .expect("an explicit timeout creates an enabled deadline");
        self.system
            .connect_timeout(address, timeout)
            .map_err(|error| contextualize_timeout(self.system, deadline, error, self.phase))
    }

    fn connect_unix(&self, path: &Path) -> std::io::Result<Socket> {
        remaining(self.system, self.deadline, self.phase)?;
        self.system.connect_unix(path)
    }

    fn connect_unix_abstract(&self, name: &[u8]) -> std::io::Result<Socket> {
        remaining(self.system, self.deadline, self.phase)?;
        self.system.connect_unix_abstract(name)
    }

    fn send(&self, socket: &Socket, input: &[u8]) -> std::io::Result<usize> {
        match remaining(self.system, self.deadline, self.phase)? {
            Some(timeout) => self
                .system
                .send_timeout(socket, input, timeout)
                .map_err(|error| {
                    contextualize_timeout(self.system, self.deadline, error, self.phase)
                }),
            None => self.system.send(socket, input),
        }
    }

    fn send_timeout(
        &self,
        socket: &Socket,
        input: &[u8],
        timeout: Duration,
    ) -> std::io::Result<usize> {
        let network = Self {
            system: self.system,
            deadline: self.bounded_deadline(timeout),
            phase: self.phase,
        };
        network.send(socket, input)
    }

    fn send_zc(&self, socket: &Socket, input: &[u8]) -> std::io::Result<usize> {
        self.send(socket, input)
    }

    fn recv(&self, socket: &Socket, output: &mut [u8]) -> std::io::Result<usize> {
        match remaining(self.system, self.deadline, self.phase)? {
            Some(timeout) => self
                .system
                .recv_timeout(socket, output, timeout)
                .map_err(|error| {
                    contextualize_timeout(self.system, self.deadline, error, self.phase)
                }),
            None => self.system.recv(socket, output),
        }
    }

    fn recv_timeout(
        &self,
        socket: &Socket,
        output: &mut [u8],
        timeout: Duration,
    ) -> std::io::Result<usize> {
        let network = Self {
            system: self.system,
            deadline: self.bounded_deadline(timeout),
            phase: self.phase,
        };
        network.recv(socket, output)
    }

    fn resolve(
        &self,
        host: &str,
        port: u16,
        callback: &mut dyn FnMut(SocketAddr),
    ) -> std::io::Result<()> {
        match remaining(self.system, self.deadline, self.phase)? {
            Some(timeout) => self
                .system
                .resolve_timeout(host, port, callback, timeout)
                .map_err(|error| {
                    contextualize_timeout(self.system, self.deadline, error, self.phase)
                }),
            None => self.system.resolve(host, port, callback),
        }
    }

    fn resolve_timeout(
        &self,
        host: &str,
        port: u16,
        callback: &mut dyn FnMut(SocketAddr),
        timeout: Duration,
    ) -> std::io::Result<()> {
        let deadline = self.bounded_deadline(timeout);
        let timeout = remaining(self.system, deadline, self.phase)?
            .expect("an explicit timeout creates an enabled deadline");
        self.system
            .resolve_timeout(host, port, callback, timeout)
            .map_err(|error| contextualize_timeout(self.system, deadline, error, self.phase))
    }

    fn accept_multishot(&self, listener: &Socket) -> std::io::Result<Socket> {
        self.system.accept_multishot(listener)
    }

    fn recv_multishot(&self, socket: &Socket, output: &mut [u8]) -> std::io::Result<usize> {
        self.recv(socket, output)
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
