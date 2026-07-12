#![feature(allocator_api)]

//! A **sans-I/O** D-Bus client: the protocol as pure state machines (no I/O, no
//! tasks) — resolve the bus [`Address`], the SASL [`Auth`] handshake, wire
//! marshalling, message framing, the [`Connection`] state machine — all by
//! consuming/producing bytes (the rustls/quinn-proto design; `anyhow`-only,
//! socket-free tests). Moving bytes is a *pump*'s job: this crate ships an
//! [`SystemBus`] pump driving the bytes over `default-runner` (Linux) plus the
//! FileChooser portal [`fulfill`] the backends call. An embedder preferring another
//! runtime writes its own pump against the same [`Connection`].

// The sans-I/O protocol core — no I/O, no runtime, `anyhow` only.
mod address;
mod auth;
mod connection;
mod message;
mod wire;
// The FileChooser portal `fulfill`. The portal flow is Linux-only; `fulfill` itself
// compiles everywhere (a stub off Linux), so an app can wire it unconditionally.
mod portal;

// The `default-system` pump driving the `Connection` on `default-runner` — used by
// `read_appearance` and the portal `fulfill`. Linux-only.
#[cfg(target_os = "linux")]
mod system_bus;

#[cfg(test)]
mod address_test;
#[cfg(test)]
mod auth_test;
#[cfg(test)]
mod connection_test;
#[cfg(test)]
mod message_test;
#[cfg(all(test, target_os = "linux"))]
mod system_bus_test;
#[cfg(test)]
mod wire_test;

pub use address::Address;
pub use auth::{Auth, Progress};
pub use connection::{Connection, Event};
pub use message::{Message, MessageType, field};
pub use portal::{fulfill, read_appearance};
#[cfg(target_os = "linux")]
pub use system_bus::SystemBus;
pub use wire::{Demarshaller, Endian, Marshaller, Value};
