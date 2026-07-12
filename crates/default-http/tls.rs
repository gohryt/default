//! TLS for https, via rustls with its supported `ring` crypto provider. Rustls is a
//! synchronous state machine; we drive its records over a [`SocketStream`] that maps
//! `std::io::Read`/`Write` onto the supplied [`Network::recv`]/[`Network::send`] view. The HTTP
//! client supplies a deadline-aware view; server and test callers may supply another policy.

use std::{
    io::{Read, Write},
    sync::Arc,
};

use default_system::{Network, Socket};
use rustls::{ClientConfig, ClientConnection, RootCertStore, pki_types::ServerName};

use crate::error::{HttpError, Result, TlsError};

/// Builds an explicitly requested external rustls object graph (Mozilla roots,
/// no client auth, session resumption memory cache). Rustls/std owns this graph
/// through the process allocator; caller allocator `A` is intentionally not implied.
pub fn default_client_config() -> Arc<ClientConfig> {
    let mut roots = RootCertStore::empty();
    roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let mut config = ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .expect("the ring provider supports the default protocol versions")
        .with_root_certificates(roots)
        .with_no_client_auth();
    config.resumption = rustls::client::Resumption::in_memory_sessions(256);
    Arc::new(config)
}

/// A fresh client-side TLS session for `host` (verified against the bundled roots).
pub fn new_connection(host: &str, config: Arc<ClientConfig>) -> Result<ClientConnection> {
    let name = ServerName::try_from(host.to_string())
        .map_err(|_| HttpError::Tls(TlsError::InvalidServerName))?;
    ClientConnection::new(config, name).map_err(|_| HttpError::Tls(TlsError::Handshake))
}

/// A `std::io::Read + Write` view of a [`Socket`] driven through `&dyn Network` — what
/// `rustls::Stream` reads/writes TLS records over.
pub struct SocketStream<'a> {
    system: &'a dyn Network,
    socket: &'a Socket,
}

impl<'a> SocketStream<'a> {
    pub fn new(system: &'a dyn Network, socket: &'a Socket) -> Self {
        Self { system, socket }
    }
}

impl Read for SocketStream<'_> {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        self.system.recv(self.socket, out)
    }
}

impl Write for SocketStream<'_> {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        self.system.send(self.socket, data)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}
