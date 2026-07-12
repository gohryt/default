//! PostgreSQL client TLS configuration and session construction.

use std::sync::Arc;

use rustls::{
    ClientConfig, ClientConnection, RootCertStore,
    pki_types::{CertificateDer, ServerName},
};

use crate::{PostgresError, Result, TlsError};

/// Builds a rustls client configuration using the bundled WebPKI roots.
///
/// Rustls and `Arc` use the process allocator. A PostgreSQL connection stores only the
/// outer `ClientConnection` box in its caller-selected allocator.
pub fn default_tls_config() -> Arc<ClientConfig> {
    let mut roots = RootCertStore::empty();
    roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
    client_config(roots)
}

/// Builds a rustls client configuration from caller-provided DER trust anchors.
///
/// Certificate copies and rustls' internal graph use the process allocator. This helper is
/// intended for private PKI; callers using public WebPKI roots should prefer
/// [`default_tls_config`].
pub fn tls_config_with_root_certificates(
    certificates: &[&[u8]],
) -> std::result::Result<Arc<ClientConfig>, TlsError> {
    let mut roots = RootCertStore::empty();
    for certificate in certificates {
        roots
            .add(CertificateDer::from((*certificate).to_vec()))
            .map_err(|_| TlsError::InvalidRootCertificate)?;
    }
    Ok(client_config(roots))
}

/// Builds a rustls client configuration from one or more PEM-encoded trust anchors.
///
/// Every certificate section is parsed and validated before a configuration is returned, and at
/// least one certificate is required. Rustls' PEM iterator ignores unrelated section kinds and
/// surrounding text.
pub fn tls_config_with_root_certificates_pem(
    certificates_pem: &[u8],
) -> std::result::Result<Arc<ClientConfig>, TlsError> {
    use rustls::pki_types::pem::PemObject;

    let mut roots = RootCertStore::empty();
    let mut count = 0usize;
    for certificate in CertificateDer::pem_slice_iter(certificates_pem) {
        let certificate = certificate.map_err(|_| TlsError::InvalidRootCertificate)?;
        roots
            .add(certificate)
            .map_err(|_| TlsError::InvalidRootCertificate)?;
        count += 1;
    }
    if count == 0 {
        return Err(TlsError::InvalidRootCertificate);
    }
    Ok(client_config(roots))
}

fn client_config(roots: RootCertStore) -> Arc<ClientConfig> {
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let mut config = ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .expect("the ring provider supports the default protocol versions")
        .with_root_certificates(roots)
        .with_no_client_auth();
    config.resumption = rustls::client::Resumption::in_memory_sessions(256);
    Arc::new(config)
}

pub(crate) fn new_connection(host: &str, config: Arc<ClientConfig>) -> Result<ClientConnection> {
    let server_name = ServerName::try_from(host.to_owned())
        .map_err(|_| PostgresError::Tls(TlsError::InvalidServerName))?;
    ClientConnection::new(config, server_name).map_err(|_| PostgresError::Tls(TlsError::Handshake))
}
