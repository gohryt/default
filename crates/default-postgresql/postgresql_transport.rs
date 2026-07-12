use std::{
    alloc::Allocator,
    cell::RefCell,
    io::{Error, ErrorKind, Read, Write},
    path::Path,
    time::Duration,
};

use default_system::{Deadline, Socket, System};
use rustls::ClientConnection;

use crate::{PostgresError, Result, TimeoutPhase, TlsError};

const SSL_REQUEST: [u8; 8] = [0, 0, 0, 8, 4, 210, 22, 47];

#[derive(Debug)]
struct TimeoutMarker(TimeoutPhase);

impl std::fmt::Display for TimeoutMarker {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "PostgreSQL {:?} deadline expired", self.0)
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

fn contextualize_timeout(error: Error, phase: TimeoutPhase) -> Error {
    if error.kind() == ErrorKind::TimedOut {
        timeout_error(phase)
    } else {
        error
    }
}

fn remaining(
    system: &dyn System,
    deadline: Deadline,
    phase: TimeoutPhase,
) -> std::io::Result<Option<Duration>> {
    match deadline.remaining(system.now()) {
        Some(duration) if duration.is_zero() => Err(timeout_error(phase)),
        duration => Ok(duration),
    }
}

pub(crate) struct RawSocketStream<'a> {
    system: &'a dyn System,
    socket: &'a Socket,
    deadline: Deadline,
    phase: TimeoutPhase,
}

impl<'a> RawSocketStream<'a> {
    pub(crate) fn new(
        system: &'a dyn System,
        socket: &'a Socket,
        deadline: Deadline,
        phase: TimeoutPhase,
    ) -> Self {
        Self {
            system,
            socket,
            deadline,
            phase,
        }
    }
}

impl Read for RawSocketStream<'_> {
    fn read(&mut self, output: &mut [u8]) -> std::io::Result<usize> {
        match remaining(self.system, self.deadline, self.phase)? {
            Some(timeout) => self
                .system
                .recv_timeout(self.socket, output, timeout)
                .map_err(|error| contextualize_timeout(error, self.phase)),
            None => self.system.recv(self.socket, output),
        }
    }
}

impl Write for RawSocketStream<'_> {
    fn write(&mut self, input: &[u8]) -> std::io::Result<usize> {
        match remaining(self.system, self.deadline, self.phase)? {
            Some(timeout) => self
                .system
                .send_timeout(self.socket, input, timeout)
                .map_err(|error| contextualize_timeout(error, self.phase)),
            None => self.system.send(self.socket, input),
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

pub(crate) enum PostgresTransport<A: Allocator> {
    Closed,
    Plain {
        socket: Socket,
    },
    Tls {
        socket: Socket,
        session: RefCell<Box<ClientConnection, A>>,
    },
}

impl<A: Allocator> PostgresTransport<A> {
    pub(crate) fn plain(socket: Socket) -> Self {
        Self::Plain { socket }
    }

    pub(crate) fn socket(&self) -> &Socket {
        match self {
            Self::Plain { socket } | Self::Tls { socket, .. } => socket,
            Self::Closed => panic!("closed PostgreSQL transport has no socket"),
        }
    }

    /// Closes the raw transport immediately without attempting protocol or TLS cleanup I/O.
    pub(crate) fn close(&mut self) {
        let previous = std::mem::replace(self, Self::Closed);
        drop(previous);
    }

    pub(crate) fn network<'a>(
        &'a self,
        system: &'a dyn System,
        deadline: Deadline,
        phase: TimeoutPhase,
    ) -> TransportNetwork<'a, A> {
        TransportNetwork {
            system,
            transport: self,
            deadline,
            phase,
        }
    }

    pub(crate) fn negotiate_tls(
        system: &dyn System,
        socket: Socket,
        mut session: Box<ClientConnection, A>,
        deadline: Deadline,
    ) -> Result<Self> {
        let mut stream =
            RawSocketStream::new(system, &socket, deadline, TimeoutPhase::TlsHandshake);
        stream.write_all(&SSL_REQUEST)?;
        stream.flush()?;

        let mut response = [0u8; 1];
        stream.read_exact(&mut response)?;
        match response[0] {
            b'S' => {}
            b'N' => return Err(PostgresError::Tls(TlsError::RejectedByServer)),
            _ => return Err(PostgresError::Tls(TlsError::InvalidNegotiationResponse)),
        }

        while session.is_handshaking() {
            session.complete_io(&mut stream).map_err(|error| {
                if timeout_phase(&error).is_some() {
                    PostgresError::from(error)
                } else {
                    PostgresError::Tls(TlsError::Handshake)
                }
            })?;
        }

        Ok(Self::Tls {
            socket,
            session: RefCell::new(session),
        })
    }
}

pub(crate) struct TransportNetwork<'a, A: Allocator> {
    system: &'a dyn System,
    transport: &'a PostgresTransport<A>,
    deadline: Deadline,
    phase: TimeoutPhase,
}

impl<A: Allocator> TransportNetwork<'_, A> {
    fn raw<'a>(&'a self, socket: &'a Socket) -> RawSocketStream<'a> {
        RawSocketStream::new(self.system, socket, self.deadline, self.phase)
    }

    fn bounded_deadline(&self, timeout: Duration) -> Deadline {
        self.deadline
            .earliest(Deadline::after(self.system.now(), timeout))
    }
}

impl<A: Allocator> default_contract::Network<Socket> for TransportNetwork<'_, A> {
    fn accept(&self, listener: &Socket) -> std::io::Result<Socket> {
        self.system.accept(listener)
    }

    fn connect(&self, address: std::net::SocketAddr) -> std::io::Result<Socket> {
        match remaining(self.system, self.deadline, self.phase)? {
            Some(timeout) => self
                .system
                .connect_timeout(address, timeout)
                .map_err(|error| contextualize_timeout(error, self.phase)),
            None => self.system.connect(address),
        }
    }

    fn connect_timeout(
        &self,
        address: std::net::SocketAddr,
        timeout: Duration,
    ) -> std::io::Result<Socket> {
        let deadline = self.bounded_deadline(timeout);
        let timeout = remaining(self.system, deadline, self.phase)?
            .expect("an explicit timeout creates an enabled deadline");
        self.system
            .connect_timeout(address, timeout)
            .map_err(|error| contextualize_timeout(error, self.phase))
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
        // A rustls session can accept application bytes without touching the raw socket. Keep
        // the absolute operation deadline authoritative even on that buffered path.
        remaining(self.system, self.deadline, self.phase)?;
        match self.transport {
            PostgresTransport::Closed => Err(Error::new(
                ErrorKind::NotConnected,
                "PostgreSQL transport is closed",
            )),
            PostgresTransport::Plain { .. } => self.raw(socket).write(input),
            PostgresTransport::Tls { session, .. } => {
                let mut session = session.borrow_mut();
                let mut raw = self.raw(socket);
                let mut stream = rustls::Stream::new(session.as_mut(), &mut raw);
                let written = stream.write(input)?;
                stream.flush()?;
                Ok(written)
            }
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
            transport: self.transport,
            deadline: self.bounded_deadline(timeout),
            phase: self.phase,
        };
        network.send(socket, input)
    }

    fn send_zc(&self, socket: &Socket, input: &[u8]) -> std::io::Result<usize> {
        self.send(socket, input)
    }

    fn recv(&self, socket: &Socket, output: &mut [u8]) -> std::io::Result<usize> {
        // Rustls may already hold decrypted plaintext, so RawSocketStream::read alone cannot
        // enforce the operation deadline.
        remaining(self.system, self.deadline, self.phase)?;
        match self.transport {
            PostgresTransport::Closed => Err(Error::new(
                ErrorKind::NotConnected,
                "PostgreSQL transport is closed",
            )),
            PostgresTransport::Plain { .. } => self.raw(socket).read(output),
            PostgresTransport::Tls { session, .. } => {
                let mut session = session.borrow_mut();
                let mut raw = self.raw(socket);
                rustls::Stream::new(session.as_mut(), &mut raw).read(output)
            }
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
            transport: self.transport,
            deadline: self.bounded_deadline(timeout),
            phase: self.phase,
        };
        network.recv(socket, output)
    }

    fn resolve(
        &self,
        host: &str,
        port: u16,
        callback: &mut dyn FnMut(std::net::SocketAddr),
    ) -> std::io::Result<()> {
        match remaining(self.system, self.deadline, self.phase)? {
            Some(timeout) => self
                .system
                .resolve_timeout(host, port, callback, timeout)
                .map_err(|error| contextualize_timeout(error, self.phase)),
            None => self.system.resolve(host, port, callback),
        }
    }

    fn resolve_timeout(
        &self,
        host: &str,
        port: u16,
        callback: &mut dyn FnMut(std::net::SocketAddr),
        timeout: Duration,
    ) -> std::io::Result<()> {
        let deadline = self.bounded_deadline(timeout);
        let timeout = remaining(self.system, deadline, self.phase)?
            .expect("an explicit timeout creates an enabled deadline");
        self.system
            .resolve_timeout(host, port, callback, timeout)
            .map_err(|error| contextualize_timeout(error, self.phase))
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
