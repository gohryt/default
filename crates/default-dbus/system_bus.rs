//! A [`Network`]-driven D-Bus session — the pump over [`Connection`]: owns the
//! session-bus socket and moves bytes both ways straight-line (no async), parking the
//! frame on each socket op. Drives the same sans-I/O [`Connection`] the protocol core
//! defines. Linux-only.

use std::collections::VecDeque;

use anyhow::{Context, Result, bail};
use default_system::{Network, Socket};

use crate::{Address, Connection, Event, Message, Value};

/// One socket read per [`pump`](SystemBus::pump).
const CHUNK: usize = 8192;

/// A D-Bus session over the user's session bus: owns the Unix socket and the sans-I/O
/// [`Connection`], pumping bytes between them through a [`Network`].
pub struct SystemBus<A: std::alloc::Allocator + Clone> {
    socket: Socket,
    connection: Connection<A>,
    events: VecDeque<Event<A>, A>,
    /// Signals seen while awaiting a reply, kept for a later caller.
    signals: Vec<Message<A>, A>,
}

impl<A: std::alloc::Allocator + Clone> SystemBus<A> {
    /// Connects to the session bus and runs the SASL + `Hello` handshake over `system`,
    /// returning a session whose unique name is known.
    pub fn new_in(system: &dyn Network, alloc: A) -> Result<Self> {
        let socket = match Address::session()? {
            Address::Path(path) => system
                .connect_unix(&path)
                .with_context(|| format!("connecting to the session bus at {}", path.display()))?,
            Address::Abstract(name) => system
                .connect_unix_abstract(&name)
                .context("connecting to the session bus at an abstract socket")?,
        };
        let mut bus = Self {
            socket,
            connection: Connection::new_in(current_uid(), alloc.clone()),
            events: VecDeque::new_in(alloc.clone()),
            signals: Vec::new_in(alloc),
        };
        // The connection opens with the SASL line already queued; flush it, then pump
        // replies until the Hello handshake completes.
        bus.flush(system)?;
        while !bus.connection.is_connected() {
            bus.pump(system)?;
        }
        // The handshake might yield events (like `Event::Connected`); keep them.
        Ok(bus)
    }

    /// Issues a method `call` and pumps the bus until its reply arrives, returning the
    /// reply body (an error reply becomes an `Err`). Signals seen meanwhile are stashed.
    pub fn call(
        &mut self,
        system: &dyn Network,
        message: Message<A>,
    ) -> Result<std::vec::Vec<Value<A>, A>> {
        let serial = self.connection.call(message);
        self.flush(system)?;
        loop {
            if self.events.is_empty() {
                self.pump(system)?;
            }
            while let Some(event) = self.events.pop_front() {
                match event {
                    Event::Reply { reply_serial, body } if reply_serial == serial => {
                        return Ok(body);
                    }
                    Event::Error {
                        reply_serial,
                        name,
                        message,
                    } if reply_serial == serial => {
                        if let Some(message) = message {
                            bail!("D-Bus error {name}: {message}");
                        }
                        bail!("D-Bus error {name}");
                    }
                    Event::Signal(signal) => self.signals.push(signal),
                    _ => {}
                }
            }
        }
    }

    /// Our unique bus name (known once connected).
    pub fn unique_name(&self) -> Option<&str> {
        self.connection.unique_name()
    }

    /// Pumps the bus until a signal satisfying `matches` arrives (checking
    /// already-stashed signals first), returning it.
    pub fn wait_signal(
        &mut self,
        system: &dyn Network,
        matches: impl Fn(&Message<A>) -> bool,
    ) -> Result<Message<A>> {
        if let Some(index) = self.signals.iter().position(&matches) {
            return Ok(self.signals.remove(index));
        }
        loop {
            if self.events.is_empty() {
                self.pump(system)?;
            }
            while let Some(event) = self.events.pop_front() {
                if let Event::Signal(signal) = event {
                    if matches(&signal) {
                        return Ok(signal);
                    }
                    self.signals.push(signal);
                }
            }
        }
    }

    /// Writes everything the connection has queued to send.
    fn flush(&mut self, system: &dyn Network) -> Result<()> {
        let outgoing = self.connection.outgoing();
        let mut written = 0;
        while written < outgoing.len() {
            let sent = system
                .send(&self.socket, &outgoing[written..])
                .context("writing to the session bus")?;
            if sent == 0 {
                bail!("the session bus closed the connection");
            }
            written += sent;
        }
        Ok(())
    }

    /// Reads one chunk, feeds it to the connection, flushes any bytes that produced,
    /// and enqueues the events.
    fn pump(&mut self, system: &dyn Network) -> Result<()> {
        let mut buffer = [0u8; CHUNK];
        let read = system
            .recv(&self.socket, &mut buffer)
            .context("reading from the session bus")?;
        if read == 0 {
            bail!("the session bus closed the connection");
        }
        let events = self.connection.feed(&buffer[..read])?;
        self.flush(system)?;
        self.events.extend(events);
        Ok(())
    }
}

/// The process's real user id, for SASL EXTERNAL authentication.
fn current_uid() -> u32 {
    rustix::process::getuid().as_raw()
}
