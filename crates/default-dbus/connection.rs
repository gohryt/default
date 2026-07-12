//! The sans-I/O D-Bus [`Connection`] state machine, tying the [`auth`](crate::auth)
//! handshake to [`message`](crate::message) framing: SASL EXTERNAL → the mandatory
//! `Hello` → frame the inbound stream into [`Event`]s, matching replies by serial —
//! all socket-free. A *pump* [`feed`](Connection::feed)s received bytes, writes
//! [`outgoing`](Connection::outgoing), and [`call`](Connection::call)s after
//! [`Event::Connected`].

use anyhow::Result;

use crate::{
    auth::Auth,
    message::{Message, MessageType},
    wire::{Endian, Value},
};

/// Something the connection surfaces from [`Connection::feed`].
#[derive(Clone, Debug)]
pub enum Event<A: std::alloc::Allocator + Clone> {
    /// The handshake finished and `Hello` returned our unique bus name.
    Connected {
        unique_name: default_contract::String<A>,
    },
    /// A `METHOD_RETURN` answering the call with `reply_serial`.
    Reply {
        reply_serial: u32,
        body: std::vec::Vec<Value<A>, A>,
    },
    /// An `ERROR` answering the call with `reply_serial`.
    Error {
        reply_serial: u32,
        name: default_contract::String<A>,
        message: Option<default_contract::String<A>>,
    },
    /// A broadcast or directed signal.
    Signal(Message<A>),
}

/// A sans-I/O D-Bus session connection — see the module docs.
pub struct Connection<A: std::alloc::Allocator + Clone> {
    /// The byte order we marshal in (the wire layer reads either).
    endian: Endian,
    /// The SASL state, dropped once authenticated.
    auth: Option<Auth<A>>,
    authenticated: bool,
    /// Bytes queued to write to the socket.
    out: std::vec::Vec<u8, A>,
    /// Received bytes not yet framed into a message.
    incoming: std::vec::Vec<u8, A>,
    /// The last serial handed out (the next is this + 1, never zero).
    serial: u32,
    /// The serial of our `Hello`, so its reply becomes [`Event::Connected`].
    hello_serial: Option<u32>,
    unique_name: Option<default_contract::String<A>>,
}

impl<A: std::alloc::Allocator + Clone> Connection<A> {
    pub fn new_in(uid: u32, allocator: A) -> Self {
        let (auth, opening) = Auth::external_in(uid, allocator.clone());
        let mut out = std::vec::Vec::new_in(allocator.clone());
        out.extend_from_slice(&opening);
        Self {
            endian: Endian::Little,
            auth: Some(auth),
            authenticated: false,
            out,
            incoming: std::vec::Vec::new_in(allocator.clone()),
            serial: 0,
            hello_serial: None,
            unique_name: None,
        }
    }

    /// Our unique bus name, once [`Event::Connected`] has arrived.
    pub fn unique_name(&self) -> Option<&str> {
        self.unique_name.as_deref()
    }

    /// Whether the handshake completed and `Hello` was answered.
    pub fn is_connected(&self) -> bool {
        self.unique_name.is_some()
    }

    /// Queues a method `call`, assigns it the next serial, and returns that
    /// serial — match it against [`Event::Reply`] / [`Event::Error`]. Call only
    /// after [`Event::Connected`]; drain the queued bytes via
    /// [`outgoing`](Self::outgoing).
    pub fn call(&mut self, mut call: Message<A>) -> u32 {
        call.serial = self.next_serial();
        let serial = call.serial;
        self.out.extend_from_slice(&call.serialize(self.endian));
        serial
    }

    /// Drains the bytes queued to be written to the socket.
    pub fn outgoing(&mut self) -> std::vec::Vec<u8, A> {
        let alloc = self.out.allocator().clone();
        std::mem::replace(&mut self.out, std::vec::Vec::new_in(alloc))
    }

    /// Whether any bytes are queued to write.
    pub fn has_outgoing(&self) -> bool {
        !self.out.is_empty()
    }

    /// Feeds bytes received from the socket, returning any events they complete.
    /// Before authentication the bytes drive the SASL handshake (and trigger the
    /// `Hello` call on success); after it, they are framed into messages.
    pub fn feed(&mut self, bytes: &[u8]) -> Result<std::vec::Vec<Event<A>, A>> {
        let mut events = std::vec::Vec::new_in(self.incoming.allocator().clone());
        if !self.authenticated {
            let progress = self
                .auth
                .as_mut()
                .expect("auth is present until authentication completes")
                .feed(bytes)?;
            self.out.extend_from_slice(&progress.send);
            if progress.authenticated {
                self.authenticated = true;
                let mut auth = self.auth.take().expect("auth present");
                let buffer = auth.take_buffer();
                self.incoming.extend_from_slice(&buffer);
                self.send_hello();
                self.frame(&mut events)?;
            }
            return Ok(events);
        }
        self.incoming.extend_from_slice(bytes);
        self.frame(&mut events)?;
        Ok(events)
    }

    /// Queues the mandatory `org.freedesktop.DBus.Hello` call, recording its
    /// serial so the reply is recognised as [`Event::Connected`].
    fn send_hello(&mut self) {
        let alloc = self.out.allocator().clone();
        let mut hello = Message::method_call_in(
            Some("org.freedesktop.DBus"),
            "/org/freedesktop/DBus",
            Some("org.freedesktop.DBus"),
            "Hello",
            alloc,
        );
        hello.serial = self.next_serial();
        self.hello_serial = Some(hello.serial);
        self.out.extend_from_slice(&hello.serialize(self.endian));
    }

    /// Pulls every complete message out of the receive buffer into events.
    fn frame(&mut self, events: &mut std::vec::Vec<Event<A>, A>) -> Result<()> {
        while let Some((message, consumed)) =
            Message::parse(&self.incoming, self.incoming.allocator().clone())?
        {
            self.incoming.drain(..consumed);
            if let Some(event) = self.classify(message) {
                events.push(event);
            }
        }
        Ok(())
    }

    /// Turns a framed message into an [`Event`], recognising the `Hello` reply
    /// and ignoring inbound method calls (a pure client serves no methods).
    fn classify(&mut self, message: Message<A>) -> Option<Event<A>> {
        match message.kind {
            MessageType::MethodReturn => {
                let reply_serial = message.reply_serial().unwrap_or(0);
                if Some(reply_serial) == self.hello_serial {
                    let unique_name = message
                        .body
                        .first()
                        .and_then(Value::as_str)
                        .unwrap_or_default();
                    let unique_name = default_contract::String::from_str_in(
                        unique_name,
                        self.incoming.allocator().clone(),
                    );
                    self.unique_name = Some(unique_name.clone());
                    Some(Event::Connected { unique_name })
                } else {
                    Some(Event::Reply {
                        reply_serial,
                        body: message.body,
                    })
                }
            }
            MessageType::Error => {
                let allocator = self.incoming.allocator().clone();
                Some(Event::Error {
                    reply_serial: message.reply_serial().unwrap_or(0),
                    name: default_contract::String::from_str_in(
                        message.error_name().unwrap_or_default(),
                        allocator.clone(),
                    ),
                    message: message
                        .body
                        .first()
                        .and_then(Value::as_str)
                        .map(|value| default_contract::String::from_str_in(value, allocator)),
                })
            }
            MessageType::Signal => Some(Event::Signal(message)),
            MessageType::MethodCall => None,
        }
    }

    fn next_serial(&mut self) -> u32 {
        self.serial = self.serial.wrapping_add(1);
        if self.serial == 0 {
            self.serial = 1;
        }
        self.serial
    }
}
