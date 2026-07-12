#![feature(allocator_api)]
#![feature(vec_fallible_shrink)]
//! PostgreSQL client over [`default_system`] capabilities (blocking-looking style, no coloring).
//!
//! Allocators are explicit (`*_in`). [`Pool`] defaults to [`Worker`]; [`Pool::with_config_shared_in`]
//! builds a process-shared [`SharedPool`] (`Send + Sync` allocator).

mod migration;
mod postgresql_machine;
mod postgresql_transport;
mod proto;
mod tls;
mod pool;
mod types;

#[cfg(test)]
mod postgresql_test;
#[cfg(test)]
mod tls_test;

use std::{alloc::Allocator, rc::Rc, sync::Arc};

use base64::{Engine, prelude::BASE64_STANDARD};
use default_system::{Deadline, Network, Socket, SocketReader, SocketWriter, System};
use default_url::Url;
use hmac::{Hmac, Mac};
pub use migration::{
    Migration, MigrationDrift, MigrationError, MigrationPlanError, MigrationReport,
    MigrationSqlError, Migrator,
};
pub use postgresql_machine::TransactionStatus;
use postgresql_machine::{
    ConnectionMachine, CopyInMachine, CopyInPhase, CopyOutMachine, OperationKind, PipelineMachine,
    QueryStreamMachine, TransactionMachine,
};
use postgresql_transport::PostgresTransport;
use proto::BackendMessage;
pub use proto::Column;
use sha2::{Digest, Sha256};
pub use tls::{
    default_tls_config, tls_config_with_root_certificates, tls_config_with_root_certificates_pem,
};
pub use types::{DecodeError, FromSql, FromSqlIn, ToSql};
pub use pool::{
    Pool, PoolConfig, PoolLease, PoolShare, PoolStats, Shared, SharedPool, Worker, WorkerPool,
};


pub type Result<T, E = PostgresError> = std::result::Result<T, E>;

/// Maximum backend message length including PostgreSQL's four-byte length field.
pub const MAX_WIRE_MESSAGE_SIZE: usize = 16 * 1024 * 1024;
/// Maximum complete response retained by buffered execute/pipeline operations.
pub const MAX_BUFFERED_RESPONSE_SIZE: usize = 64 * 1024 * 1024;
/// Maximum rows materialized by one buffered result.
pub const MAX_BUFFERED_ROWS: usize = 1_000_000;
/// High-water capacity retained by a connection message buffer between operations.
pub const MAX_CONNECTION_BUFFER_RETAIN: usize = 1024 * 1024;
/// Maximum server-selected SCRAM PBKDF2 work factor accepted by the client.
pub const MAX_SCRAM_ITERATIONS: u32 = 1_000_000;

fn validate_scram_iterations(iterations: u32) -> Result<u32> {
    if iterations == 0 || iterations > MAX_SCRAM_ITERATIONS {
        Err(PostgresError::Protocol(
            "SCRAM iteration count is outside the supported range".into(),
        ))
    } else {
        Ok(iterations)
    }
}

pub(crate) fn remaining_deadline(
    system: &dyn System,
    deadline: Deadline,
    phase: TimeoutPhase,
) -> Result<Option<std::time::Duration>> {
    match deadline.remaining(system.now()) {
        Some(duration) if duration.is_zero() => Err(PostgresError::Timeout(phase)),
        duration => Ok(duration),
    }
}

fn deadline_io_error(
    system: &dyn System,
    deadline: Deadline,
    error: std::io::Error,
    phase: TimeoutPhase,
) -> PostgresError {
    if error.kind() == std::io::ErrorKind::TimedOut && deadline.is_expired(system.now()) {
        PostgresError::Timeout(phase)
    } else {
        PostgresError::System(error)
    }
}

fn connect_resolved<T>(
    addresses: &[Option<std::net::SocketAddr>],
    deadline: Deadline,
    mut now: impl FnMut() -> std::time::Instant,
    mut connect: impl FnMut(std::net::SocketAddr, Option<std::time::Duration>) -> std::io::Result<T>,
) -> Result<T> {
    let mut last_error = None;
    for address in addresses.iter().flatten().copied() {
        let remaining = match deadline.remaining(now()) {
            Some(duration) if duration.is_zero() => {
                return Err(PostgresError::Timeout(TimeoutPhase::Connect));
            }
            duration => duration,
        };
        match connect(address, remaining) {
            Ok(socket) => return Ok(socket),
            Err(error) => {
                last_error = Some(error);
                // A platform or scripted connect can report ETIMEDOUT before the absolute
                // operation deadline. Preserve multi-address fallback until that deadline is
                // actually exhausted.
                if deadline.is_expired(now()) {
                    return Err(PostgresError::Timeout(TimeoutPhase::Connect));
                }
            }
        }
    }

    if deadline.is_expired(now()) {
        return Err(PostgresError::Timeout(TimeoutPhase::Connect));
    }
    Err(PostgresError::System(last_error.unwrap_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::AddrNotAvailable,
            "could not connect to any resolved PostgreSQL address",
        )
    })))
}

#[derive(Debug)]
#[non_exhaustive]
pub enum PostgresError {
    System(std::io::Error),
    Protocol(ProtocolError),
    Server(ServerError),
    Tls(TlsError),
    Timeout(TimeoutPhase),
}

/// TLS policy for a PostgreSQL connection.
///
/// `VerifyFull` is fail-closed with the bundled/default-root helpers: the server must accept
/// PostgreSQL TLS negotiation and its certificate must chain to the configured roots and match
/// [`Config::host`]. An arbitrary caller-supplied [`rustls::ClientConfig`] is a trusted security
/// policy boundary; installing a custom dangerous verifier can intentionally weaken that policy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum SslMode {
    /// Send PostgreSQL protocol bytes directly over TCP.
    #[default]
    Disable,
    /// Require TLS and the verifier policy in the explicitly supplied rustls configuration.
    VerifyFull,
}

/// TLS configuration or negotiation failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum TlsError {
    /// `VerifyFull` was selected without an explicit rustls client configuration.
    ConfigurationRequired,
    /// The configured host cannot be represented as a TLS server name.
    InvalidServerName,
    /// A caller-provided DER or PEM certificate cannot be used as a trust anchor.
    InvalidRootCertificate,
    /// The server rejected the PostgreSQL SSLRequest.
    RejectedByServer,
    /// The server returned an invalid SSLRequest negotiation byte.
    InvalidNegotiationResponse,
    /// The rustls handshake failed.
    Handshake,
}

impl std::fmt::Display for TlsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ConfigurationRequired => {
                f.write_str("sslmode=verify-full requires an explicit rustls ClientConfig")
            }
            Self::InvalidServerName => f.write_str("invalid PostgreSQL TLS server name"),
            Self::InvalidRootCertificate => f.write_str("invalid PostgreSQL TLS root certificate"),
            Self::RejectedByServer => f.write_str("PostgreSQL server rejected TLS negotiation"),
            Self::InvalidNegotiationResponse => {
                f.write_str("PostgreSQL server returned an invalid TLS negotiation response")
            }
            Self::Handshake => f.write_str("PostgreSQL TLS handshake failed"),
        }
    }
}

impl std::error::Error for TlsError {}

/// Phase whose absolute PostgreSQL deadline expired.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum TimeoutPhase {
    Resolve,
    Connect,
    TlsHandshake,
    Authentication,
    Query,
    Transaction,
    CopyIn,
    CopyOut,
    Pipeline,
}

impl std::fmt::Display for TimeoutPhase {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let phase = match self {
            Self::Resolve => "resolve",
            Self::Connect => "connect",
            Self::TlsHandshake => "TLS handshake",
            Self::Authentication => "authentication",
            Self::Query => "query",
            Self::Transaction => "transaction",
            Self::CopyIn => "COPY IN",
            Self::CopyOut => "COPY OUT",
            Self::Pipeline => "pipeline",
        };
        write!(f, "PostgreSQL {phase} deadline expired")
    }
}

/// Compact protocol failures; variants retain useful numeric context without
/// allocating formatted error strings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ProtocolError {
    /// A static protocol invariant failed.
    Message(&'static str),
    /// The backend selected an authentication method this client does not implement.
    UnsupportedAuthentication(i32),
    /// A backend frame used an unknown message tag.
    UnknownBackendMessage(u8),
    /// `ReadyForQuery` carried a byte other than `I`, `T`, or `E`.
    InvalidTransactionStatus(u8),
}

impl From<&'static str> for ProtocolError {
    fn from(message: &'static str) -> Self {
        Self::Message(message)
    }
}

impl std::fmt::Display for ProtocolError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Message(message) => f.write_str(message),
            Self::UnsupportedAuthentication(kind) => {
                write!(f, "unsupported authentication method: {kind}")
            }
            Self::UnknownBackendMessage(tag) => {
                write!(f, "unknown backend message tag: {tag:#04x}")
            }
            Self::InvalidTransactionStatus(status) => {
                write!(f, "invalid ReadyForQuery transaction status: {status:#04x}")
            }
        }
    }
}

#[derive(Clone)]
struct InlineText<const N: usize> {
    bytes: [u8; N],
    len: u8,
}

impl<const N: usize> InlineText<N> {
    const fn new() -> Self {
        assert!(N <= u8::MAX as usize, "InlineText length must fit in u8");
        Self {
            bytes: [0; N],
            len: 0,
        }
    }

    fn set(&mut self, value: &[u8]) {
        let value = std::str::from_utf8(value).unwrap_or("<invalid UTF-8>");
        let len = value.len().min(N);
        self.len = len as u8;
        self.bytes[..len].copy_from_slice(&value.as_bytes()[..len]);
    }

    fn as_str(&self) -> &str {
        // `set` only copies a valid UTF-8 prefix. If truncation split a codepoint,
        // trim back to the last valid boundary.
        let mut len = self.len as usize;
        while std::str::from_utf8(&self.bytes[..len]).is_err() {
            len -= 1;
        }
        unsafe { std::str::from_utf8_unchecked(&self.bytes[..len]) }
    }
}

impl<const N: usize> std::fmt::Debug for InlineText<N> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.as_str().fmt(f)
    }
}

/// An owned PostgreSQL error response stored entirely inline.
#[derive(Debug, Clone)]
pub struct ServerError {
    severity: InlineText<16>,
    code: InlineText<8>,
    message: InlineText<64>,
    detail: InlineText<32>,
}

impl ServerError {
    fn new() -> Self {
        Self {
            severity: InlineText::new(),
            code: InlineText::new(),
            message: InlineText::new(),
            detail: InlineText::new(),
        }
    }

    pub fn severity(&self) -> &str {
        self.severity.as_str()
    }
    pub fn code(&self) -> &str {
        self.code.as_str()
    }
    pub fn message(&self) -> &str {
        self.message.as_str()
    }
    pub fn detail(&self) -> &str {
        self.detail.as_str()
    }
}

impl std::fmt::Display for ServerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Postgres error {}: {}", self.code(), self.message())?;
        if !self.severity().is_empty() {
            write!(f, " ({})", self.severity())?;
        }
        if !self.detail().is_empty() {
            write!(f, ": {}", self.detail())?;
        }
        Ok(())
    }
}

impl std::fmt::Display for PostgresError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PostgresError::System(e) => write!(f, "I/O error: {}", e),
            PostgresError::Protocol(s) => write!(f, "PostgreSQL protocol error: {}", s),
            PostgresError::Server(s) => write!(f, "PostgreSQL error response: {}", s),
            PostgresError::Tls(error) => write!(f, "PostgreSQL TLS error: {error}"),
            PostgresError::Timeout(phase) => phase.fmt(f),
        }
    }
}

impl std::error::Error for PostgresError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::System(error) => Some(error),
            Self::Tls(error) => Some(error),
            _ => None,
        }
    }
}

impl From<std::io::Error> for PostgresError {
    fn from(err: std::io::Error) -> Self {
        match postgresql_transport::timeout_phase(&err) {
            Some(phase) => PostgresError::Timeout(phase),
            None => PostgresError::System(err),
        }
    }
}

#[non_exhaustive]
#[must_use = "a PostgreSQL configuration must be used to connect or construct a pool"]
pub struct Config<A: Allocator + Clone> {
    host: default_contract::String<A>,
    port: u16,
    user: default_contract::String<A>,
    password: Option<default_contract::String<A>>,
    database: Option<default_contract::String<A>>,
    ssl_mode: SslMode,
    tls_config: Option<Arc<rustls::ClientConfig>>,
    allocator: A,
}

impl<A: Allocator + Clone> std::fmt::Debug for Config<A> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Config")
            .field("host", &self.host)
            .field("port", &self.port)
            .field("user", &self.user)
            .field("password", &self.password.as_ref().map(|_| "[REDACTED]"))
            .field("database", &self.database)
            .field("ssl_mode", &self.ssl_mode)
            .field(
                "tls_config",
                &self.tls_config.as_ref().map(|_| "[CONFIGURED]"),
            )
            .finish_non_exhaustive()
    }
}

impl<A: Allocator + Clone> Config<A> {
    /// Fallibly creates the default PostgreSQL configuration in `allocator`.
    pub fn new_in(allocator: A) -> Result<Self> {
        Ok(Self {
            host: default_contract::String::try_from_str_in("127.0.0.1", allocator.clone())
                .map_err(|_| message_allocation_error())?,
            port: 5432,
            user: default_contract::String::try_from_str_in("postgres", allocator.clone())
                .map_err(|_| message_allocation_error())?,
            password: None,
            database: None,
            ssl_mode: SslMode::Disable,
            tls_config: None,
            allocator,
        })
    }

    /// Host name used when resolving the PostgreSQL server address.
    pub fn host(&self) -> &str {
        self.host.as_str()
    }

    /// TCP port used for the PostgreSQL connection.
    pub const fn port(&self) -> u16 {
        self.port
    }

    /// PostgreSQL role name sent during startup.
    pub fn user(&self) -> &str {
        self.user.as_str()
    }

    /// Optional clear-text password used by the negotiated authentication method.
    pub fn password(&self) -> Option<&str> {
        self.password.as_deref()
    }

    /// Optional database name sent during startup.
    pub fn database(&self) -> Option<&str> {
        self.database.as_deref()
    }

    /// TLS policy used during PostgreSQL connection startup.
    pub const fn ssl_mode(&self) -> SslMode {
        self.ssl_mode
    }

    /// Explicit rustls configuration used by [`SslMode::VerifyFull`].
    pub fn tls_config(&self) -> Option<&Arc<rustls::ClientConfig>> {
        self.tls_config.as_ref()
    }

    /// Replaces the host, allocating its owned copy in this config's allocator.
    pub fn with_host(mut self, host: &str) -> Result<Self> {
        let host = host
            .strip_prefix('[')
            .and_then(|host| host.strip_suffix(']'))
            .unwrap_or(host);
        self.host = default_contract::String::try_from_str_in(host, self.allocator.clone())
            .map_err(|_| message_allocation_error())?;
        Ok(self)
    }

    /// Replaces the TCP port.
    pub fn with_port(mut self, port: u16) -> Self {
        self.port = port;
        self
    }

    /// Replaces the role name, allocating its owned copy in this config's allocator.
    pub fn with_user(mut self, user: &str) -> Result<Self> {
        self.user = default_contract::String::try_from_str_in(user, self.allocator.clone())
            .map_err(|_| message_allocation_error())?;
        Ok(self)
    }

    /// Replaces the password, allocating its owned copy in this config's allocator.
    pub fn with_password(mut self, password: &str) -> Result<Self> {
        self.password = Some(
            default_contract::String::try_from_str_in(password, self.allocator.clone())
                .map_err(|_| message_allocation_error())?,
        );
        Ok(self)
    }

    /// Replaces the database name, allocating its owned copy in this config's allocator.
    pub fn with_database(mut self, database: &str) -> Result<Self> {
        self.database = Some(
            default_contract::String::try_from_str_in(database, self.allocator.clone())
                .map_err(|_| message_allocation_error())?,
        );
        Ok(self)
    }

    /// Selects the PostgreSQL TLS policy.
    pub const fn with_ssl_mode(mut self, ssl_mode: SslMode) -> Self {
        self.ssl_mode = ssl_mode;
        self
    }

    /// Replaces the explicit rustls configuration used by `VerifyFull`.
    ///
    /// This is trusted security-policy input. The standard helpers retain rustls' certificate-chain
    /// and host-name verifier; callers constructing a configuration directly are responsible for
    /// preserving that contract and avoiding a dangerous custom verifier.
    pub fn with_tls_config(mut self, tls_config: Option<Arc<rustls::ClientConfig>>) -> Self {
        self.tls_config = tls_config;
        self
    }

    /// Parses a PostgreSQL URL and owns all decoded strings in `allocator`.
    pub fn from_str_in(s: &str, allocator: A) -> Result<Self> {
        let parsed = Url::parse(s)
            .map_err(|_| PostgresError::Protocol("invalid PostgreSQL connection URL".into()))?;
        if parsed.scheme() != "postgresql" && parsed.scheme() != "postgres" {
            return Err(PostgresError::Protocol(
                "invalid PostgreSQL connection URL scheme".into(),
            ));
        }
        let mut ssl_mode = SslMode::Disable;
        let mut saw_ssl_mode = false;
        if let Some(query) = parsed.query() {
            for parameter in query.split('&') {
                let (name, value) = parameter.split_once('=').unwrap_or((parameter, ""));
                if name == "sslmode" {
                    if saw_ssl_mode {
                        return Err(PostgresError::Protocol(
                            "duplicate sslmode in PostgreSQL URL".into(),
                        ));
                    }
                    saw_ssl_mode = true;
                    ssl_mode = match value {
                        "disable" => SslMode::Disable,
                        "verify-full" => SslMode::VerifyFull,
                        "allow" | "prefer" | "require" | "verify-ca" => {
                            return Err(PostgresError::Protocol(
                                "unsupported PostgreSQL sslmode; use disable or verify-full".into(),
                            ));
                        }
                        _ => {
                            return Err(PostgresError::Protocol(
                                "invalid PostgreSQL sslmode; use disable or verify-full".into(),
                            ));
                        }
                    };
                }
            }
        }
        let parsed_host = parsed.host_str().unwrap_or("127.0.0.1");
        let parsed_host = parsed_host
            .strip_prefix('[')
            .and_then(|host| host.strip_suffix(']'))
            .unwrap_or(parsed_host);
        let host = default_contract::String::try_from_str_in(parsed_host, allocator.clone())
            .map_err(|_| message_allocation_error())?;
        let port = parsed.port().unwrap_or(5432);
        let user = default_contract::String::from_utf8_in(
            default_url::percent_decode_in(parsed.username(), false, allocator.clone())
                .map_err(|_| message_allocation_error())?,
        )
        .map_err(|_| PostgresError::Protocol("invalid username UTF-8 in PostgreSQL URL".into()))?;
        if user.is_empty() {
            return Err(PostgresError::Protocol(
                "missing username in PostgreSQL URL".into(),
            ));
        }
        let password = parsed
            .password()
            .map(|password| {
                default_url::percent_decode_in(password, false, allocator.clone())
                    .map_err(|_| PostgresError::System(message_allocation_error()))
                    .and_then(|bytes| {
                        default_contract::String::from_utf8_in(bytes).map_err(|_| {
                            PostgresError::Protocol(
                                "invalid password UTF-8 in PostgreSQL URL".into(),
                            )
                        })
                    })
            })
            .transpose()?;
        let database = {
            let path = parsed.path();
            if path.len() > 1 {
                Some(
                    default_contract::String::from_utf8_in(
                        default_url::percent_decode_in(&path[1..], false, allocator.clone())
                            .map_err(|_| message_allocation_error())?,
                    )
                    .map_err(|_| {
                        PostgresError::Protocol("invalid database UTF-8 in PostgreSQL URL".into())
                    })?,
                )
            } else {
                None
            }
        };

        Ok(Self {
            host,
            port,
            user,
            password,
            database,
            ssl_mode,
            tls_config: None,
            allocator,
        })
    }
}

#[derive(Debug)]
pub struct Row<'a, A: Allocator + Clone> {
    columns: Rc<Vec<Column<A>, A>, A>,
    values: Vec<Option<&'a [u8]>, A>,
}

impl<'a, A: Allocator + Clone> Row<'a, A> {
    pub fn get<T: FromSql<'a>>(&self, index: usize) -> Result<T, DecodeError> {
        let col = self
            .columns
            .get(index)
            .ok_or(DecodeError::IndexOutOfBounds)?;
        let val = self
            .values
            .get(index)
            .ok_or(DecodeError::IndexOutOfBounds)?;
        T::from_sql(col.type_oid(), col.format_code(), *val)
    }

    pub fn get_by_name<T: FromSql<'a>>(&self, name: &str) -> Result<T, DecodeError> {
        let idx = self
            .columns
            .iter()
            .position(|column| column.name() == name)
            .ok_or(DecodeError::ColumnNotFound)?;
        self.get(idx)
    }

    /// Decodes an owned value using `allocator` rather than an ambient heap.
    pub fn get_in<T, A2>(&self, index: usize, allocator: A2) -> Result<T, DecodeError>
    where
        A2: Allocator + Clone,
        T: FromSqlIn<'a, A2>,
    {
        let col = self
            .columns
            .get(index)
            .ok_or(DecodeError::IndexOutOfBounds)?;
        let val = self
            .values
            .get(index)
            .ok_or(DecodeError::IndexOutOfBounds)?;
        T::from_sql_in(col.type_oid(), col.format_code(), *val, allocator)
    }

    /// Looks up a column and decodes an owned value using `allocator`.
    pub fn get_by_name_in<T, A2>(&self, name: &str, allocator: A2) -> Result<T, DecodeError>
    where
        A2: Allocator + Clone,
        T: FromSqlIn<'a, A2>,
    {
        let idx = self
            .columns
            .iter()
            .position(|column| column.name() == name)
            .ok_or(DecodeError::ColumnNotFound)?;
        self.get_in(idx, allocator)
    }

    /// Metadata for this row's columns.
    pub fn columns(&self) -> &[Column<A>] {
        &self.columns
    }

    pub fn len(&self) -> usize {
        self.values.len()
    }

    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
}

#[derive(Debug)]
pub struct QueryResult<'a, A: Allocator + Clone> {
    columns: Rc<Vec<Column<A>, A>, A>,
    rows: Vec<Row<'a, A>, A>,
    command_tag: default_contract::String<A>,
}

impl<'a, A: Allocator + Clone> QueryResult<'a, A> {
    pub fn columns(&self) -> &[Column<A>] {
        &self.columns
    }

    pub fn rows(&self) -> &[Row<'a, A>] {
        &self.rows
    }

    pub fn command_tag(&self) -> &str {
        &self.command_tag
    }
}

/// Completion metadata for a command that cannot return rows.
#[derive(Debug)]
pub struct CommandResult<A: Allocator + Clone> {
    command_tag: default_contract::String<A>,
}

impl<A: Allocator + Clone> CommandResult<A> {
    pub fn command_tag(&self) -> &str {
        &self.command_tag
    }
}

#[cfg(test)]
fn parse_data_row_in<'a, A: Allocator + Clone>(
    payload: &'a [u8],
    columns: Rc<Vec<Column<A>, A>, A>,
    allocator: A,
) -> Result<Row<'a, A>> {
    let raw_values = proto::parse_data_row_in(payload, allocator.clone())?;
    Ok(Row {
        columns,
        values: raw_values,
    })
}

fn try_push_buffered_row<'a, A: Allocator + Clone>(
    rows: &mut Vec<Row<'a, A>, A>,
    row: Row<'a, A>,
) -> Result<()> {
    if rows.len() >= MAX_BUFFERED_ROWS {
        return Err(PostgresError::Protocol(
            "PostgreSQL result exceeds buffered row limit".into(),
        ));
    }
    rows.try_reserve(1)
        .map_err(|_| message_allocation_error())?;
    rows.push(row);
    Ok(())
}

fn trim_connection_buffer<A: Allocator>(buf: &mut Vec<u8, A>) {
    if buf.capacity() > MAX_CONNECTION_BUFFER_RETAIN {
        // Retention is an optimization. Failing to obtain a smaller allocation must not
        // turn a recoverable low-memory condition into `handle_alloc_error`.
        let _ = buf.try_shrink_to(MAX_CONNECTION_BUFFER_RETAIN);
    }
}

fn read_single_message<A: Allocator>(
    reader: &mut SocketReader<'_>,
    buf: &mut Vec<u8, A>,
) -> std::io::Result<(u8, usize)> {
    let (tag, _, len) = read_message_header(reader)?;
    let payload_len = len - 4;
    buf.clear();
    trim_connection_buffer(buf);
    buf.try_reserve_exact(payload_len)
        .map_err(|_| message_allocation_error())?;
    buf.resize(payload_len, 0);
    reader.read_exact(buf)?;

    Ok((tag, len))
}

fn read_single_message_append<A: Allocator>(
    reader: &mut SocketReader<'_>,
    buf: &mut Vec<u8, A>,
) -> std::io::Result<(u8, usize)> {
    let (tag, _, len) = read_message_header(reader)?;
    let payload_len = len - 4;
    let start = buf.len();
    let end = start
        .checked_add(payload_len)
        .ok_or_else(invalid_message_length)?;
    if end > MAX_BUFFERED_RESPONSE_SIZE {
        return Err(buffered_response_too_large());
    }
    buf.try_reserve_exact(payload_len)
        .map_err(|_| message_allocation_error())?;
    buf.resize(end, 0);
    reader.read_exact(&mut buf[start..])?;

    Ok((tag, len))
}

fn read_message_header(reader: &mut SocketReader<'_>) -> std::io::Result<(u8, [u8; 4], usize)> {
    let mut tag = [0u8; 1];
    let mut len = [0u8; 4];
    reader.read_exact(&mut tag)?;
    reader.read_exact(&mut len)?;
    let len_usize = decode_message_length(len)?;
    Ok((tag[0], len, len_usize))
}

fn decode_message_length(bytes: [u8; 4]) -> std::io::Result<usize> {
    let signed = i32::from_be_bytes(bytes);
    let len = usize::try_from(signed).map_err(|_| invalid_message_length())?;
    if len < 4 {
        return Err(invalid_message_length());
    }
    if len > MAX_WIRE_MESSAGE_SIZE {
        return Err(message_too_large_error());
    }
    Ok(len)
}

fn invalid_message_length() -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid message length")
}

fn message_too_large_error() -> std::io::Error {
    std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        "PostgreSQL message exceeds configured limit",
    )
}

fn buffered_response_too_large() -> std::io::Error {
    std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        "PostgreSQL buffered response exceeds configured limit",
    )
}

pub(crate) fn message_allocation_error() -> std::io::Error {
    std::io::Error::new(
        std::io::ErrorKind::OutOfMemory,
        "could not allocate PostgreSQL message buffer",
    )
}

fn try_rc_new_in<T, A: Allocator>(value: T, allocator: A) -> Result<Rc<T, A>> {
    Rc::try_new_in(value, allocator).map_err(|_| message_allocation_error().into())
}

fn try_concat_in<A: Allocator>(parts: &[&[u8]], allocator: A) -> Result<Vec<u8, A>> {
    let len = parts.iter().try_fold(0usize, |len, part| {
        len.checked_add(part.len())
            .ok_or_else(invalid_message_length)
    })?;
    let mut bytes = Vec::new_in(allocator);
    bytes
        .try_reserve_exact(len)
        .map_err(|_| message_allocation_error())?;
    for part in parts {
        bytes.extend_from_slice(part);
    }
    Ok(bytes)
}

fn try_string_from_str_in<A: Allocator + Clone>(
    value: &str,
    allocator: A,
) -> Result<default_contract::String<A>> {
    let mut bytes = Vec::new_in(allocator);
    bytes
        .try_reserve_exact(value.len())
        .map_err(|_| message_allocation_error())?;
    bytes.extend_from_slice(value.as_bytes());
    Ok(default_contract::String::from_utf8_in(bytes)
        .expect("bytes copied from str remain valid UTF-8"))
}

/// Append one complete backend frame (`tag + length + payload`) to `buf`.
fn read_framed_message_append<A: Allocator>(
    reader: &mut SocketReader<'_>,
    buf: &mut Vec<u8, A>,
) -> std::io::Result<u8> {
    let (tag, len_bytes, len) = read_message_header(reader)?;
    let frame_len = len.checked_add(1).ok_or_else(invalid_message_length)?;
    let start = buf.len();
    let end = start
        .checked_add(frame_len)
        .ok_or_else(invalid_message_length)?;
    if end > MAX_BUFFERED_RESPONSE_SIZE {
        return Err(buffered_response_too_large());
    }
    buf.try_reserve_exact(frame_len)
        .map_err(|_| message_allocation_error())?;
    buf.push(tag);
    buf.extend_from_slice(&len_bytes);
    buf.resize(end, 0);
    reader.read_exact(&mut buf[start + 5..end])?;
    Ok(tag)
}

fn read_framed_response<A: Allocator>(
    reader: &mut SocketReader<'_>,
    buf: &mut Vec<u8, A>,
) -> Result<TransactionStatus> {
    buf.clear();
    trim_connection_buffer(buf);
    loop {
        let start = buf.len();
        let tag = read_framed_message_append(reader, buf)?;
        let (_, payload, _) = buffered_frame(buf, start)?;
        let message = proto::parse_backend_message(tag, payload)?;
        if let BackendMessage::ReadyForQuery(status) = message {
            return Ok(status);
        }
    }
}

fn buffered_frame(buf: &[u8], offset: usize) -> Result<(u8, &[u8], usize)> {
    let header_end = offset.checked_add(5).ok_or(PostgresError::Protocol(
        "invalid buffered message length".into(),
    ))?;
    let header = buf
        .get(offset..header_end)
        .ok_or(PostgresError::Protocol("truncated buffered message".into()))?;
    let len = decode_message_length([header[1], header[2], header[3], header[4]])?;
    let end = offset
        .checked_add(1)
        .and_then(|start| start.checked_add(len))
        .ok_or(PostgresError::Protocol(
            "invalid buffered message length".into(),
        ))?;
    let payload = buf
        .get(header_end..end)
        .ok_or(PostgresError::Protocol("truncated buffered message".into()))?;
    Ok((header[0], payload, end))
}

struct ConnectionReader<A: Allocator> {
    buf: Vec<u8, A>,
    filled: usize,
    cursor: usize,
}

impl<A: Allocator> ConnectionReader<A> {
    fn reader<'a>(&'a mut self, system: &'a dyn Network, socket: &'a Socket) -> SocketReader<'a> {
        let mut r = SocketReader::new(system, socket, &mut self.buf);
        r.restore_state(self.filled, self.cursor);
        r
    }

    fn save_state(&mut self, filled: usize, cursor: usize) {
        self.filled = filled;
        self.cursor = cursor;
    }
}

pub struct Connection<A: Allocator> {
    transport: PostgresTransport<A>,
    buf: Vec<u8, A>,
    reader: ConnectionReader<A>,
    machine: ConnectionMachine,
}

impl<A: Allocator + Clone> Connection<A> {
    /// Connects using a borrowed configuration and stores all connection state in `allocator`.
    /// The returned connection does not borrow `config`.
    pub fn connect_in(
        system: &dyn System,
        config: &Config<impl Allocator + Clone>,
        deadline: Deadline,
        allocator: A,
    ) -> Result<Self> {
        // Prepare every caller-allocator-owned object before DNS or TCP side effects.
        let mut read_buf = Vec::new_in(allocator.clone());
        read_buf
            .try_reserve_exact(65536)
            .map_err(|_| message_allocation_error())?;
        read_buf.resize(65536, 0);
        let mut write_buf = Vec::new_in(allocator.clone());
        write_buf
            .try_reserve_exact(65536)
            .map_err(|_| message_allocation_error())?;
        write_buf.resize(65536, 0);

        let prepared_tls = match config.ssl_mode {
            SslMode::Disable => None,
            SslMode::VerifyFull => {
                let tls_config = config
                    .tls_config
                    .clone()
                    .ok_or(PostgresError::Tls(TlsError::ConfigurationRequired))?;
                let session = tls::new_connection(config.host(), tls_config)?;
                Some(
                    Box::try_new_in(session, allocator.clone())
                        .map_err(|_| message_allocation_error())?,
                )
            }
        };

        // Keep a bounded address set inline so dual-stack fallback needs no ambient allocation.
        let mut addresses = [None; 32];
        let mut address_count = 0usize;
        let resolve_result = match remaining_deadline(system, deadline, TimeoutPhase::Resolve)? {
            Some(timeout) => system.resolve_timeout(
                config.host.as_str(),
                config.port,
                &mut |addr| {
                    if address_count < addresses.len() {
                        addresses[address_count] = Some(addr);
                        address_count += 1;
                    }
                },
                timeout,
            ),
            None => system.resolve(config.host.as_str(), config.port, &mut |addr| {
                if address_count < addresses.len() {
                    addresses[address_count] = Some(addr);
                    address_count += 1;
                }
            }),
        };
        resolve_result
            .map_err(|error| deadline_io_error(system, deadline, error, TimeoutPhase::Resolve))?;
        if address_count == 0 {
            return Err(PostgresError::System(std::io::Error::new(
                std::io::ErrorKind::AddrNotAvailable,
                "could not resolve host",
            )));
        };

        let socket = connect_resolved(
            &addresses[..address_count],
            deadline,
            || system.now(),
            |address, remaining| match remaining {
                Some(timeout) => system.connect_timeout(address, timeout),
                None => system.connect(address),
            },
        )?;
        remaining_deadline(system, deadline, TimeoutPhase::Connect)?;
        system.set_tcp_options(&socket, true, None, None)?;

        let transport = match prepared_tls {
            Some(session) => PostgresTransport::negotiate_tls(system, socket, session, deadline)?,
            None => PostgresTransport::plain(socket),
        };

        let (read_filled, read_cursor, transaction_status) = {
            let network = transport.network(system, deadline, TimeoutPhase::Authentication);
            let mut reader = SocketReader::new(&network, transport.socket(), &mut read_buf);
            let mut writer = SocketWriter::new(&network, transport.socket(), &mut write_buf);

            write_startup_message(&mut writer, config)?;

            let mut msg_buf = Vec::new_in(allocator.clone());
            let transaction_status = loop {
                remaining_deadline(system, deadline, TimeoutPhase::Authentication)?;
                let (tag, _) = read_single_message(&mut reader, &mut msg_buf)?;
                let msg = proto::parse_backend_message(tag, &msg_buf)?;
                match msg {
                    BackendMessage::AuthenticationOk => {
                        // wait for Z
                    }
                    BackendMessage::AuthenticationCleartextPassword => {
                        let password = config.password.as_deref().ok_or_else(|| {
                            PostgresError::Protocol(
                                "password required by server but not provided".into(),
                            )
                        })?;
                        write_password_message(&mut writer, password)?;
                    }
                    BackendMessage::AuthenticationSASL { payload } => {
                        let mut has_scram = false;
                        let mut offset = 0;
                        while offset < payload.len() {
                            let mut end = offset;
                            while end < payload.len() && payload[end] != 0 {
                                end += 1;
                            }
                            if end > payload.len() || end == offset {
                                break;
                            }
                            if let Ok(mech) = std::str::from_utf8(&payload[offset..end])
                                && mech == "SCRAM-SHA-256"
                            {
                                has_scram = true;
                                break;
                            }
                            offset = end + 1;
                        }
                        if !has_scram {
                            return Err(PostgresError::Protocol(
                                "SCRAM-SHA-256 authentication required but not supported by server"
                                    .into(),
                            ));
                        }
                        let client_nonce = {
                            use std::hash::{BuildHasher, Hasher};
                            let mut bytes = [0u8; 18];
                            let state = std::collections::hash_map::RandomState::new();
                            for i in 0..3 {
                                let mut hasher = state.build_hasher();
                                hasher.write_usize(i);
                                let val = hasher.finish();
                                let start = i * 8;
                                let end = (start + 8).min(18);
                                bytes[start..end]
                                    .copy_from_slice(&val.to_ne_bytes()[..end - start]);
                            }
                            let mut buf = Vec::new_in(allocator.clone());
                            buf.try_reserve_exact(24)
                                .map_err(|_| message_allocation_error())?;
                            buf.resize(24, 0);
                            BASE64_STANDARD.encode_slice(bytes, &mut buf).unwrap();
                            buf
                        };
                        let client_first_message_bare = try_concat_in(
                            &[b"n=", config.user.as_bytes(), b",r=", &client_nonce],
                            allocator.clone(),
                        )?;
                        let client_first_message = try_concat_in(
                            &[b"n,,", &client_first_message_bare],
                            allocator.clone(),
                        )?;
                        remaining_deadline(system, deadline, TimeoutPhase::Authentication)?;
                        write_sasl_initial_response(
                            &mut writer,
                            "SCRAM-SHA-256",
                            std::str::from_utf8(&client_first_message).unwrap(),
                        )?;

                        let mut msg_buf_continue = Vec::new_in(allocator.clone());
                        remaining_deadline(system, deadline, TimeoutPhase::Authentication)?;
                        let (tag_cont, _) =
                            read_single_message(&mut reader, &mut msg_buf_continue)?;
                        let msg_continue =
                            proto::parse_backend_message(tag_cont, &msg_buf_continue)?;
                        let server_first_message = match msg_continue {
                            BackendMessage::AuthenticationSASLContinue { data } => {
                                std::str::from_utf8(data).map_err(|_| {
                                    PostgresError::Protocol("invalid SASLContinue UTF-8".into())
                                })?
                            }
                            _ => {
                                return Err(PostgresError::Protocol(
                                    "expected AuthenticationSASLContinue, got unexpected message"
                                        .into(),
                                ));
                            }
                        };

                        let mut server_nonce = None;
                        let mut salt_b64 = None;
                        let mut iterations = None;
                        for part in server_first_message.split(',') {
                            if part.len() < 3 {
                                continue;
                            }
                            let key = &part[..2];
                            let val = &part[2..];
                            match key {
                                "r=" => server_nonce = Some(val),
                                "s=" => salt_b64 = Some(val),
                                "i=" => {
                                    iterations = Some(val.parse::<u32>().map_err(|_| {
                                        PostgresError::Protocol(
                                            "invalid SCRAM iteration count".into(),
                                        )
                                    })?)
                                }
                                _ => {}
                            }
                        }
                        let server_nonce = server_nonce.ok_or_else(|| {
                            PostgresError::Protocol("missing r= in server challenge".into())
                        })?;
                        let salt_b64_str = salt_b64.ok_or_else(|| {
                            PostgresError::Protocol("missing s= in server challenge".into())
                        })?;
                        let iterations = iterations.ok_or_else(|| {
                            PostgresError::Protocol("missing i= in server challenge".into())
                        })?;
                        let iterations = validate_scram_iterations(iterations)?;

                        if !server_nonce.starts_with(std::str::from_utf8(&client_nonce).unwrap()) {
                            return Err(PostgresError::Protocol(
                                "server nonce does not match client nonce".into(),
                            ));
                        }
                        let salt_bytes = salt_b64_str.as_bytes();
                        let max_salt_len = salt_bytes
                            .len()
                            .checked_mul(3)
                            .ok_or_else(invalid_message_length)?
                            / 4;
                        let mut salt = Vec::new_in(allocator.clone());
                        salt.try_reserve_exact(max_salt_len)
                            .map_err(|_| message_allocation_error())?;
                        salt.resize(max_salt_len, 0);
                        let salt_len = BASE64_STANDARD
                            .decode_slice(salt_bytes, &mut salt)
                            .map_err(|_| {
                                PostgresError::Protocol("invalid SCRAM salt base64".into())
                            })?;
                        salt.truncate(salt_len);

                        let client_final_message_without_proof = try_concat_in(
                            &[b"c=biws,r=", server_nonce.as_bytes()],
                            allocator.clone(),
                        )?;
                        let auth_message = try_concat_in(
                            &[
                                &client_first_message_bare,
                                b",",
                                server_first_message.as_bytes(),
                                b",",
                                &client_final_message_without_proof,
                            ],
                            allocator.clone(),
                        )?;

                        let password = config.password.as_deref().ok_or_else(|| {
                            PostgresError::Protocol(
                                "password required by server but not provided".into(),
                            )
                        })?;

                        let mut salted_password = [0u8; 32];
                        remaining_deadline(system, deadline, TimeoutPhase::Authentication)?;
                        pbkdf2::pbkdf2::<Hmac<Sha256>>(
                            password.as_bytes(),
                            &salt,
                            iterations,
                            &mut salted_password,
                        )
                        .map_err(|_| PostgresError::Protocol("PBKDF2 failed".into()))?;
                        remaining_deadline(system, deadline, TimeoutPhase::Authentication)?;

                        type HmacSha256 = Hmac<Sha256>;

                        let mut client_key_mac = HmacSha256::new_from_slice(&salted_password)
                            .map_err(|_| {
                                PostgresError::Protocol("invalid HMAC client key".into())
                            })?;
                        client_key_mac.update(b"Client Key");
                        let client_key = client_key_mac.finalize().into_bytes();

                        let mut hasher = Sha256::new();
                        hasher.update(client_key);
                        let stored_key = hasher.finalize();

                        let mut client_sig_mac =
                            HmacSha256::new_from_slice(&stored_key).map_err(|_| {
                                PostgresError::Protocol("invalid HMAC client signature".into())
                            })?;
                        client_sig_mac.update(auth_message.as_slice());
                        let client_signature = client_sig_mac.finalize().into_bytes();

                        let mut client_proof = [0u8; 32];
                        for i in 0..32 {
                            client_proof[i] = client_key[i] ^ client_signature[i];
                        }

                        let mut client_proof_b64 = Vec::new_in(allocator.clone());
                        client_proof_b64
                            .try_reserve_exact(44)
                            .map_err(|_| message_allocation_error())?;
                        client_proof_b64.resize(44, 0);
                        let proof_len = BASE64_STANDARD
                            .encode_slice(client_proof, &mut client_proof_b64)
                            .unwrap();
                        client_proof_b64.truncate(proof_len);

                        let client_final_message = try_concat_in(
                            &[
                                &client_final_message_without_proof,
                                b",p=",
                                &client_proof_b64,
                            ],
                            allocator.clone(),
                        )?;

                        remaining_deadline(system, deadline, TimeoutPhase::Authentication)?;
                        write_sasl_response(
                            &mut writer,
                            std::str::from_utf8(&client_final_message).unwrap(),
                        )?;

                        let mut msg_buf_final = Vec::new_in(allocator.clone());
                        remaining_deadline(system, deadline, TimeoutPhase::Authentication)?;
                        let (tag_final, _) = read_single_message(&mut reader, &mut msg_buf_final)?;
                        let msg_final = proto::parse_backend_message(tag_final, &msg_buf_final)?;
                        let server_final_message = match msg_final {
                            BackendMessage::AuthenticationSASLFinal { data } => {
                                std::str::from_utf8(data).map_err(|_| {
                                    PostgresError::Protocol("invalid SASLFinal UTF-8".into())
                                })?
                            }
                            _ => {
                                return Err(PostgresError::Protocol(
                                    "expected AuthenticationSASLFinal, got unexpected message"
                                        .into(),
                                ));
                            }
                        };
                        let mut server_signature_b64 = None;
                        for part in server_final_message.split(',') {
                            if let Some(signature) = part.strip_prefix("v=") {
                                server_signature_b64 = Some(signature);
                            }
                        }
                        let sig_b64 = server_signature_b64.ok_or_else(|| {
                            PostgresError::Protocol(
                                "missing signature (v=) in server SASLFinal message".into(),
                            )
                        })?;
                        let sig_bytes = sig_b64.as_bytes();
                        let max_sig_len = sig_bytes
                            .len()
                            .checked_mul(3)
                            .ok_or_else(invalid_message_length)?
                            / 4;
                        let mut server_sig = Vec::new_in(allocator.clone());
                        server_sig
                            .try_reserve_exact(max_sig_len)
                            .map_err(|_| message_allocation_error())?;
                        server_sig.resize(max_sig_len, 0);
                        let sig_len = BASE64_STANDARD
                            .decode_slice(sig_bytes, &mut server_sig)
                            .map_err(|_| {
                                PostgresError::Protocol("invalid server signature base64".into())
                            })?;
                        server_sig.truncate(sig_len);

                        let mut server_key_mac = HmacSha256::new_from_slice(&salted_password)
                            .map_err(|_| {
                                PostgresError::Protocol("invalid HMAC server key".into())
                            })?;
                        server_key_mac.update(b"Server Key");
                        let server_key = server_key_mac.finalize().into_bytes();

                        let mut server_sig_mac =
                            HmacSha256::new_from_slice(&server_key).map_err(|_| {
                                PostgresError::Protocol("invalid HMAC server signature".into())
                            })?;
                        server_sig_mac.update(auth_message.as_slice());
                        let expected_server_signature = server_sig_mac.finalize().into_bytes();

                        if server_sig != expected_server_signature.as_slice() {
                            return Err(PostgresError::Protocol(
                                "server signature verification failed".into(),
                            ));
                        }
                        remaining_deadline(system, deadline, TimeoutPhase::Authentication)?;
                    }
                    BackendMessage::BackendKeyData => {}
                    BackendMessage::ParameterStatus => {}
                    BackendMessage::ErrorResponse(err_payload) => {
                        let err_msg = proto::parse_error_response(err_payload);
                        return Err(PostgresError::Server(err_msg));
                    }
                    BackendMessage::ReadyForQuery(status) => {
                        break status;
                    }
                    _ => {}
                }
            };
            let (filled, cursor) = reader.state();
            (filled, cursor, transaction_status)
        };

        Ok(Self {
            transport,
            buf: Vec::new_in(allocator),
            reader: ConnectionReader {
                buf: read_buf,
                filled: read_filled,
                cursor: read_cursor,
            },
            machine: ConnectionMachine::ready(transaction_status),
        })
    }
}

impl<A: Allocator> Connection<A> {
    /// Whether this connection is safe to return to a general-purpose pool.
    ///
    /// A connection is reusable only after `ReadyForQuery(Idle)`. An open or failed transaction
    /// remains healthy for explicit recovery commands, but must not be handed to another caller.
    pub fn is_reusable(&self) -> bool {
        self.machine.is_reusable()
    }

    /// Last transaction state confirmed at a synchronization boundary.
    /// `None` means the connection is busy or terminally poisoned.
    pub fn transaction_status(&self) -> Option<TransactionStatus> {
        self.machine.transaction_status()
    }

    fn ensure_ready(&self) -> Result<()> {
        self.machine
            .transaction_status()
            .map(|_| ())
            .ok_or(PostgresError::Protocol(
                "connection is not synchronized and ready for a query".into(),
            ))
    }

    fn begin_operation(&mut self, operation: OperationKind) -> Result<()> {
        self.machine
            .begin(operation)
            .map_err(PostgresError::Protocol)
    }

    fn observe_ready(
        &mut self,
        operation: OperationKind,
        status: TransactionStatus,
        remain_busy: bool,
    ) -> Result<()> {
        if let Err(error) = self.machine.observe_ready(operation, status, remain_busy) {
            self.machine.poison();
            return Err(PostgresError::Protocol(error));
        }
        Ok(())
    }

    fn poison(&mut self) {
        self.machine.poison();
    }

    fn close_poisoned(&mut self) {
        self.machine.poison();
        self.transport.close();
    }
}

fn drain_until_ready<A: Allocator>(
    conn: &mut Connection<A>,
    system: &dyn System,
    deadline: Deadline,
    phase: TimeoutPhase,
) -> Result<TransactionStatus> {
    remaining_deadline(system, deadline, phase)?;
    let (result, (filled, cursor)) = {
        let network = conn.transport.network(system, deadline, phase);
        let mut reader = conn.reader.reader(&network, conn.transport.socket());
        let result = (|| {
            let mut discard = [0u8; 4096];
            loop {
                remaining_deadline(system, deadline, phase)?;
                let (tag, _, len) = read_message_header(&mut reader)?;
                let mut remaining = len - 4;
                if tag == b'Z' {
                    if remaining != 1 {
                        return Err(PostgresError::Protocol(
                            "ReadyForQuery must carry exactly one transaction-status byte".into(),
                        ));
                    }
                    let mut status = [0u8; 1];
                    reader.read_exact(&mut status)?;
                    let BackendMessage::ReadyForQuery(status) =
                        proto::parse_backend_message(tag, &status)?
                    else {
                        unreachable!();
                    };
                    return Ok(status);
                }
                while remaining > 0 {
                    let chunk = remaining.min(discard.len());
                    reader.read_exact(&mut discard[..chunk])?;
                    remaining -= chunk;
                }
            }
        })();
        (result, reader.state())
    };
    conn.reader.save_state(filled, cursor);
    result
}

fn begin_copy<A: Allocator + Clone>(
    conn: &mut Connection<A>,
    system: &dyn System,
    deadline: Deadline,
    query: &str,
    expected_tag: u8,
) -> Result<()> {
    conn.ensure_ready()?;
    validate_query_message(query)?;
    let operation = match expected_tag {
        b'G' => OperationKind::CopyIn,
        b'H' => OperationKind::CopyOut,
        _ => {
            return Err(PostgresError::Protocol(
                "invalid expected COPY response tag".into(),
            ));
        }
    };
    let phase = match operation {
        OperationKind::CopyIn => TimeoutPhase::CopyIn,
        OperationKind::CopyOut => TimeoutPhase::CopyOut,
        _ => unreachable!(),
    };
    remaining_deadline(system, deadline, phase)?;
    conn.begin_operation(operation)?;
    let mut write_buf = [0u8; 8192];
    let write_result = {
        let network = conn.transport.network(system, deadline, phase);
        let mut writer = SocketWriter::new(&network, conn.transport.socket(), &mut write_buf);
        write_query(&mut writer, query)
    };
    if let Err(err) = write_result {
        conn.poison();
        return Err(err.into());
    }

    let alloc = conn.buf.allocator().clone();
    let mut msg_buf = Vec::new_in(alloc);
    let (result, (filled, cursor)) = {
        let network = conn.transport.network(system, deadline, phase);
        let mut reader = conn.reader.reader(&network, conn.transport.socket());
        let result: Result<(Option<ServerError>, Option<TransactionStatus>)> = (|| loop {
            let (tag, _) = read_single_message(&mut reader, &mut msg_buf)?;
            let msg = proto::parse_backend_message(tag, &msg_buf)?;
            match msg {
                BackendMessage::ErrorResponse(payload) => {
                    let server_error = proto::parse_error_response(payload);
                    let status = loop {
                        let (tag, _) = read_single_message(&mut reader, &mut msg_buf)?;
                        if let BackendMessage::ReadyForQuery(status) =
                            proto::parse_backend_message(tag, &msg_buf)?
                        {
                            break status;
                        }
                    };
                    break Ok((Some(server_error), Some(status)));
                }
                _ if tag == expected_tag => break Ok((None, None)),
                BackendMessage::NoticeResponse
                | BackendMessage::NotificationResponse
                | BackendMessage::ParameterStatus => {}
                _ => {
                    break Err(PostgresError::Protocol(
                        "unexpected response while starting COPY".into(),
                    ));
                }
            }
        })();
        (result, reader.state())
    };
    conn.reader.save_state(filled, cursor);
    match result {
        Ok((Some(error), Some(status))) => {
            conn.observe_ready(operation, status, false)?;
            Err(PostgresError::Server(error))
        }
        Ok((None, None)) => Ok(()),
        Ok(_) => {
            conn.poison();
            Err(PostgresError::Protocol(
                "inconsistent COPY startup transition".into(),
            ))
        }
        Err(error) => {
            conn.poison();
            Err(error)
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ControlCommand {
    Begin,
    Commit,
    Rollback,
    Other,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ControlResponse {
    status: TransactionStatus,
    command: Option<ControlCommand>,
}

impl<A: Allocator + Clone> Connection<A> {
    /// Executes one fixed transaction-control statement without allocating result metadata.
    /// The connection buffer remains the only growable wire storage.
    fn execute_control(
        &mut self,
        system: &dyn System,
        query: &'static str,
        deadline: Deadline,
    ) -> Result<ControlResponse> {
        self.ensure_ready()?;
        validate_query_message(query)?;
        remaining_deadline(system, deadline, TimeoutPhase::Transaction)?;
        self.begin_operation(OperationKind::BufferedQuery)?;
        let mut write_buf = [0u8; 8192];
        let write_result = {
            let network = self
                .transport
                .network(system, deadline, TimeoutPhase::Transaction);
            let mut writer = SocketWriter::new(&network, self.transport.socket(), &mut write_buf);
            write_query(&mut writer, query)
        };
        if let Err(error) = write_result {
            self.poison();
            return Err(error.into());
        }

        let (read_result, (filled, cursor)) = {
            let network = self
                .transport
                .network(system, deadline, TimeoutPhase::Transaction);
            let mut reader = self.reader.reader(&network, self.transport.socket());
            let result = read_framed_response(&mut reader, &mut self.buf);
            (result, reader.state())
        };
        self.reader.save_state(filled, cursor);
        let status = match read_result {
            Ok(status) => status,
            Err(error) => {
                self.poison();
                return Err(error);
            }
        };
        self.observe_ready(OperationKind::BufferedQuery, status, false)?;

        let response = (|| {
            let mut response_error = None;
            let mut command = None;
            let mut offset = 0;
            while offset < self.buf.len() {
                let (tag, payload, next) = buffered_frame(&self.buf, offset)?;
                offset = next;
                match proto::parse_backend_message(tag, payload)? {
                    BackendMessage::ErrorResponse(payload) if response_error.is_none() => {
                        response_error = Some(proto::parse_error_response(payload));
                    }
                    BackendMessage::CommandComplete(tag) => {
                        if command.is_some() {
                            return Err(PostgresError::Protocol(
                                "transaction control returned multiple command tags".into(),
                            ));
                        }
                        command = Some(match tag {
                            "BEGIN" => ControlCommand::Begin,
                            "COMMIT" => ControlCommand::Commit,
                            "ROLLBACK" => ControlCommand::Rollback,
                            _ => ControlCommand::Other,
                        });
                    }
                    _ => {}
                }
            }
            Ok::<_, PostgresError>((response_error, command))
        })();
        match response {
            Ok((Some(error), _)) => Err(PostgresError::Server(error)),
            Ok((None, command)) => Ok(ControlResponse { status, command }),
            Err(error) => {
                self.poison();
                Err(error)
            }
        }
    }

    /// Begins an explicit transaction and exclusively borrows this connection until it is
    /// committed, rolled back, or locally aborted.
    pub fn transaction(
        &mut self,
        system: &dyn System,
        deadline: Deadline,
    ) -> Result<Transaction<'_, A>> {
        if self.transaction_status() != Some(TransactionStatus::Idle) {
            return Err(PostgresError::Protocol(
                "a transaction requires a ready idle connection".into(),
            ));
        }
        let response = match self.execute_control(system, "BEGIN", deadline) {
            Ok(response) => response,
            Err(error) => {
                // A rejected BEGIN normally reaches Ready(Idle) and remains reusable. Any other
                // state would leave a transaction without its owning wrapper, so fail closed.
                if !self.is_reusable() {
                    self.poison();
                }
                return Err(error);
            }
        };
        if response.status != TransactionStatus::InTransaction
            || response.command != Some(ControlCommand::Begin)
        {
            self.poison();
            return Err(PostgresError::Protocol(
                "BEGIN did not enter a transaction with the expected command tag".into(),
            ));
        }
        Ok(Transaction {
            conn: self,
            deadline,
            machine: TransactionMachine::new(),
        })
    }

    pub fn execute_in<A2: Allocator + Clone>(
        &mut self,
        system: &dyn System,
        query: &str,
        deadline: Deadline,
        allocator: A2,
    ) -> Result<QueryResult<'_, A2>> {
        self.ensure_ready()?;
        validate_query_message(query)?;
        remaining_deadline(system, deadline, TimeoutPhase::Query)?;
        self.begin_operation(OperationKind::BufferedQuery)?;
        let mut write_buf = [0u8; 8192];
        let write_result = {
            let network = self
                .transport
                .network(system, deadline, TimeoutPhase::Query);
            let mut writer = SocketWriter::new(&network, self.transport.socket(), &mut write_buf);
            write_query(&mut writer, query)
        };
        if let Err(err) = write_result {
            self.poison();
            return Err(err.into());
        }

        let (read_result, (f, c)) = {
            let network = self
                .transport
                .network(system, deadline, TimeoutPhase::Query);
            let mut reader = self.reader.reader(&network, self.transport.socket());
            let result = read_framed_response(&mut reader, &mut self.buf);
            (result, reader.state())
        };
        self.reader.save_state(f, c);
        let status = match read_result {
            Ok(status) => status,
            Err(error) => {
                self.poison();
                return Err(error);
            }
        };
        self.observe_ready(OperationKind::BufferedQuery, status, false)?;

        let mut columns = try_rc_new_in(Vec::new_in(allocator.clone()), allocator.clone())?;
        let mut rows = Vec::new_in(allocator.clone());
        let mut command_tag = default_contract::String::new_in(allocator.clone());
        let mut pending_error = None;

        let mut offset = 0;
        while offset < self.buf.len() {
            let (tag, payload, next) = buffered_frame(&self.buf, offset)?;
            offset = next;

            let msg = proto::parse_backend_message(tag, payload)?;
            match msg {
                BackendMessage::RowDescription { payload } => {
                    let cols = proto::parse_row_description_in(payload, allocator.clone())?;
                    columns = try_rc_new_in(cols, allocator.clone())?;
                }
                BackendMessage::DataRow { payload } => {
                    let raw_values = proto::parse_data_row_in(payload, allocator.clone())?;
                    try_push_buffered_row(
                        &mut rows,
                        Row {
                            columns: columns.clone(),
                            values: raw_values,
                        },
                    )?;
                }
                BackendMessage::CommandComplete(t) => {
                    command_tag = try_string_from_str_in(t, allocator.clone())?;
                }
                BackendMessage::ErrorResponse(err_payload) => {
                    let err_msg = proto::parse_error_response(err_payload);
                    pending_error = Some(PostgresError::Server(err_msg));
                }
                _ => {}
            }
        }

        if let Some(err) = pending_error {
            Err(err)
        } else {
            Ok(QueryResult {
                columns,
                rows,
                command_tag,
            })
        }
    }

    pub fn execute_params_in<A2: Allocator + Clone>(
        &mut self,
        system: &dyn System,
        query: &str,
        params: &[&dyn ToSql],
        deadline: Deadline,
        allocator: A2,
    ) -> Result<QueryResult<'_, A2>> {
        self.ensure_ready()?;
        // The extended-query batch belongs to the connection allocation domain. Build and
        // validate all of it before entering Busy or exposing any prefix to the backend.
        let wire = prepare_extended_query_in(query, params, self.buf.allocator().clone())?;

        remaining_deadline(system, deadline, TimeoutPhase::Query)?;
        self.begin_operation(OperationKind::ExtendedQuery)?;
        let mut write_buf = [0u8; 8192];
        let write_result = {
            let network = self
                .transport
                .network(system, deadline, TimeoutPhase::Query);
            let mut writer = SocketWriter::new(&network, self.transport.socket(), &mut write_buf);
            writer.write(&wire).and_then(|_| writer.flush())
        };
        drop(wire);
        if let Err(err) = write_result {
            self.poison();
            return Err(err.into());
        }

        let (read_result, (f, c)) = {
            let network = self
                .transport
                .network(system, deadline, TimeoutPhase::Query);
            let mut reader = self.reader.reader(&network, self.transport.socket());
            let result = read_framed_response(&mut reader, &mut self.buf);
            (result, reader.state())
        };
        self.reader.save_state(f, c);
        let status = match read_result {
            Ok(status) => status,
            Err(error) => {
                self.poison();
                return Err(error);
            }
        };
        self.observe_ready(OperationKind::ExtendedQuery, status, false)?;

        let mut columns = try_rc_new_in(Vec::new_in(allocator.clone()), allocator.clone())?;
        let mut rows = Vec::new_in(allocator.clone());
        let mut command_tag = default_contract::String::new_in(allocator.clone());
        let mut pending_error = None;

        let mut offset = 0;
        while offset < self.buf.len() {
            let (tag, payload, next) = buffered_frame(&self.buf, offset)?;
            offset = next;

            let msg = proto::parse_backend_message(tag, payload)?;
            match msg {
                BackendMessage::RowDescription { payload } => {
                    let cols = proto::parse_row_description_in(payload, allocator.clone())?;
                    columns = try_rc_new_in(cols, allocator.clone())?;
                }
                BackendMessage::DataRow { payload } => {
                    let raw_values = proto::parse_data_row_in(payload, allocator.clone())?;
                    try_push_buffered_row(
                        &mut rows,
                        Row {
                            columns: columns.clone(),
                            values: raw_values,
                        },
                    )?;
                }
                BackendMessage::CommandComplete(t) => {
                    command_tag = try_string_from_str_in(t, allocator.clone())?;
                }
                BackendMessage::ErrorResponse(err_payload) => {
                    let err_msg = proto::parse_error_response(err_payload);
                    pending_error = Some(PostgresError::Server(err_msg));
                }
                _ => {}
            }
        }

        if let Some(err) = pending_error {
            Err(err)
        } else {
            Ok(QueryResult {
                columns,
                rows,
                command_tag,
            })
        }
    }

    pub fn query_stream(
        &mut self,
        system: &dyn System,
        query: &str,
        deadline: Deadline,
    ) -> Result<RowStream<'_, A>> {
        self.ensure_ready()?;
        validate_query_message(query)?;
        // Allocate every fallible piece of stream state before putting the query on the
        // wire. An OOM here must leave the connection synchronized and immediately reusable.
        let alloc = self.buf.allocator().clone();
        let columns = try_rc_new_in(Vec::new_in(alloc.clone()), alloc.clone())?;
        let command_tag = default_contract::String::new_in(alloc);

        remaining_deadline(system, deadline, TimeoutPhase::Query)?;
        self.begin_operation(OperationKind::RowStream)?;
        let mut write_buf = [0u8; 8192];
        let write_result = {
            let network = self
                .transport
                .network(system, deadline, TimeoutPhase::Query);
            let mut writer = SocketWriter::new(&network, self.transport.socket(), &mut write_buf);
            write_query(&mut writer, query)
        };
        if let Err(err) = write_result {
            self.poison();
            return Err(err.into());
        }

        Ok(RowStream {
            conn: self,
            deadline,
            columns,
            command_tag,
            machine: QueryStreamMachine::new(),
        })
    }

    /// Starts a lending row stream through PostgreSQL's extended-query protocol.
    ///
    /// Stream metadata and the complete `Parse + Bind + Describe + Execute + Sync` batch are
    /// allocated and encoded with the connection allocator before any wire I/O. Consequently an
    /// allocation, size-validation, or [`ToSql::encode`] failure leaves this connection ready.
    pub fn query_params_stream(
        &mut self,
        system: &dyn System,
        query: &str,
        params: &[&dyn ToSql],
        deadline: Deadline,
    ) -> Result<RowStream<'_, A>> {
        self.ensure_ready()?;
        let alloc = self.buf.allocator().clone();
        let columns = try_rc_new_in(Vec::new_in(alloc.clone()), alloc.clone())?;
        let command_tag = default_contract::String::new_in(alloc.clone());
        let wire = prepare_extended_query_in(query, params, alloc)?;

        remaining_deadline(system, deadline, TimeoutPhase::Query)?;
        self.begin_operation(OperationKind::RowStream)?;
        let mut write_buf = [0u8; 8192];
        let write_result = {
            let network = self
                .transport
                .network(system, deadline, TimeoutPhase::Query);
            let mut writer = SocketWriter::new(&network, self.transport.socket(), &mut write_buf);
            writer.write(&wire).and_then(|_| writer.flush())
        };
        drop(wire);
        if let Err(error) = write_result {
            self.poison();
            return Err(error.into());
        }

        Ok(RowStream {
            conn: self,
            deadline,
            columns,
            command_tag,
            machine: QueryStreamMachine::new(),
        })
    }

    pub fn copy_in_writer(
        &mut self,
        system: &dyn System,
        query: &str,
        deadline: Deadline,
    ) -> Result<CopyInWriter<'_, A>> {
        begin_copy(self, system, deadline, query, b'G')?;

        Ok(CopyInWriter {
            conn: self,
            deadline,
            machine: CopyInMachine::new(),
        })
    }

    pub fn copy_out_stream(
        &mut self,
        system: &dyn System,
        query: &str,
        deadline: Deadline,
    ) -> Result<CopyOutStream<'_, A>> {
        begin_copy(self, system, deadline, query, b'H')?;

        Ok(CopyOutStream {
            conn: self,
            deadline,
            machine: CopyOutMachine::new(),
        })
    }

    /// Creates a pipeline owner. No I/O is performed until [`Pipeline::send`] / [`Pipeline::send_batch`].
    pub fn pipeline(&mut self, deadline: Deadline) -> Pipeline<'_, A> {
        Pipeline {
            conn: self,
            deadline,
            machine: PipelineMachine::new(),
        }
    }
}

/// An explicitly owned PostgreSQL transaction lifecycle.
///
/// Statements and lending row streams may temporarily borrow this value, but the underlying
/// connection cannot escape the transaction. Finish with [`commit`](Self::commit) or
/// [`rollback`](Self::rollback). Dropping or [`abort`](Self::abort) performs no protocol I/O and
/// terminally poisons the connection so an open transaction can never enter a pool.
#[must_use = "a PostgreSQL transaction must be committed, rolled back, or aborted"]
pub struct Transaction<'conn, A: Allocator> {
    conn: &'conn mut Connection<A>,
    deadline: Deadline,
    machine: TransactionMachine,
}

impl<'conn, A: Allocator + Clone> Transaction<'conn, A> {
    /// Last transaction state confirmed by `ReadyForQuery`.
    ///
    /// `None` means a nested operation terminally desynchronized the connection.
    pub fn status(&self) -> Option<TransactionStatus> {
        self.conn.transaction_status()
    }

    fn ensure_queryable(&self) -> Result<()> {
        self.machine
            .require_active()
            .map_err(PostgresError::Protocol)?;
        match self.status() {
            Some(TransactionStatus::InTransaction) => Ok(()),
            Some(TransactionStatus::FailedTransaction) => Err(PostgresError::Protocol(
                "the transaction is failed and must be rolled back".into(),
            )),
            _ => Err(PostgresError::Protocol(
                "the transaction connection is not synchronized".into(),
            )),
        }
    }

    pub fn execute_in<'result, A2: Allocator + Clone>(
        &'result mut self,
        system: &dyn System,
        query: &str,
        allocator: A2,
    ) -> Result<QueryResult<'result, A2>> {
        self.ensure_queryable()?;
        self.conn
            .execute_in(system, query, self.deadline, allocator)
    }

    pub fn execute_params_in<'result, A2: Allocator + Clone>(
        &'result mut self,
        system: &dyn System,
        query: &str,
        params: &[&dyn ToSql],
        allocator: A2,
    ) -> Result<QueryResult<'result, A2>> {
        self.ensure_queryable()?;
        self.conn
            .execute_params_in(system, query, params, self.deadline, allocator)
    }

    pub fn query_stream<'stream>(
        &'stream mut self,
        system: &dyn System,
        query: &str,
    ) -> Result<RowStream<'stream, A>> {
        self.ensure_queryable()?;
        self.conn.query_stream(system, query, self.deadline)
    }

    pub fn query_params_stream<'stream>(
        &'stream mut self,
        system: &dyn System,
        query: &str,
        params: &[&dyn ToSql],
    ) -> Result<RowStream<'stream, A>> {
        self.ensure_queryable()?;
        self.conn
            .query_params_stream(system, query, params, self.deadline)
    }

    fn complete_locally(&mut self) -> Result<()> {
        if let Err(error) = self.machine.complete() {
            self.conn.poison();
            return Err(PostgresError::Protocol(error));
        }
        Ok(())
    }

    fn fail_locally(&mut self) {
        self.machine.fail();
        self.conn.poison();
    }

    fn finish(
        mut self,
        system: &dyn System,
        query: &'static str,
        expected: ControlCommand,
    ) -> Result<()> {
        self.machine
            .require_active()
            .map_err(PostgresError::Protocol)?;
        if !matches!(
            self.status(),
            Some(TransactionStatus::InTransaction | TransactionStatus::FailedTransaction)
        ) {
            self.fail_locally();
            return Err(PostgresError::Protocol(
                "transaction completion requires a synchronized transaction state".into(),
            ));
        }

        let response = match self.conn.execute_control(system, query, self.deadline) {
            Ok(response) => response,
            Err(error) => {
                // Deferred constraints can report an error while still completing the
                // transaction and reaching Ready(Idle). Preserve that reusable boundary.
                if self.conn.is_reusable() {
                    self.complete_locally()?;
                } else {
                    self.fail_locally();
                }
                return Err(error);
            }
        };

        if response.status != TransactionStatus::Idle {
            self.fail_locally();
            return Err(PostgresError::Protocol(
                "transaction completion did not reach ReadyForQuery(Idle)".into(),
            ));
        }

        if response.command == Some(expected) {
            return self.complete_locally();
        }

        if expected == ControlCommand::Commit && response.command == Some(ControlCommand::Rollback)
        {
            // PostgreSQL responds this way to COMMIT in a failed transaction. The connection is
            // synchronized and reusable, but reporting a successful commit would lose data.
            self.complete_locally()?;
            return Err(PostgresError::Protocol(
                "COMMIT completed as ROLLBACK because the transaction was failed".into(),
            ));
        }

        self.fail_locally();
        Err(PostgresError::Protocol(
            "transaction completion returned an unexpected command tag".into(),
        ))
    }

    /// Commits this transaction and requires `ReadyForQuery(Idle)` plus a `COMMIT` command tag.
    pub fn commit(self, system: &dyn System) -> Result<()> {
        self.finish(system, "COMMIT", ControlCommand::Commit)
    }

    /// Rolls this transaction back and requires `ReadyForQuery(Idle)` plus a `ROLLBACK` tag.
    pub fn rollback(self, system: &dyn System) -> Result<()> {
        self.finish(system, "ROLLBACK", ControlCommand::Rollback)
    }

    /// Abandons the transaction locally. No bytes are read or written.
    pub fn abort(mut self) {
        if self.machine.is_active() {
            self.fail_locally();
        }
    }
}

impl<A: Allocator> Drop for Transaction<'_, A> {
    fn drop(&mut self) {
        if self.machine.is_active() {
            self.machine.fail();
            self.conn.poison();
        }
    }
}


/// A sequence of fully written simple queries with explicitly counted responses.
///
/// Read every response or call [`discard`](Self::discard). Dropping with pending responses performs
/// no I/O and terminally poisons the borrowed connection.
#[must_use = "a PostgreSQL pipeline must be read, discarded, or aborted"]
pub struct Pipeline<'conn, A: Allocator> {
    conn: &'conn mut Connection<A>,
    deadline: Deadline,
    machine: PipelineMachine,
}

impl<'conn, A: Allocator + Clone> Pipeline<'conn, A> {
    /// Number of complete query messages whose `ReadyForQuery` response is still pending.
    pub const fn pending(&self) -> usize {
        self.machine.pending()
    }

    pub fn send_batch(&mut self, system: &dyn System, queries: &[&str]) -> Result<()> {
        for query in queries {
            validate_query_message(query)?;
        }
        let pending = self
            .machine
            .checked_pending_after(queries.len())
            .map_err(PostgresError::Protocol)?;
        if queries.is_empty() {
            return Ok(());
        }
        if let Err(error) = remaining_deadline(system, self.deadline, TimeoutPhase::Pipeline) {
            if self.machine.pending() != 0 {
                self.machine.fail();
                self.conn.poison();
            }
            return Err(error);
        }
        if self.machine.pending() == 0 {
            self.conn.ensure_ready()?;
            self.conn.begin_operation(OperationKind::Pipeline)?;
        } else {
            self.conn
                .machine
                .require(OperationKind::Pipeline)
                .map_err(PostgresError::Protocol)?;
        }
        self.machine.begin_send(pending);
        let mut write_buf = [0u8; 8192];
        let result = {
            let network =
                self.conn
                    .transport
                    .network(system, self.deadline, TimeoutPhase::Pipeline);
            let mut writer =
                SocketWriter::new(&network, self.conn.transport.socket(), &mut write_buf);
            (|| {
                for query in queries {
                    queue_query(&mut writer, query)?;
                }
                writer.flush()
            })()
        };
        if let Err(err) = result {
            // A buffered writer may already have flushed a prefix. The number of server
            // responses is then unknowable, so fail closed instead of guessing in Drop.
            self.machine.fail();
            self.conn.poison();
            return Err(err.into());
        }
        if let Err(error) = self.machine.commit_send() {
            self.machine.fail();
            self.conn.poison();
            return Err(PostgresError::Protocol(error));
        }
        Ok(())
    }

    pub fn send(&mut self, system: &dyn System, query: &str) -> Result<()> {
        self.send_batch(system, &[query])
    }

    /// Reads and materializes the next response in `allocator`.
    pub fn read_next_in<A2: Allocator + Clone>(
        &mut self,
        system: &dyn System,
        allocator: A2,
    ) -> Result<Option<QueryResult<'_, A2>>> {
        if self.machine.pending() == 0 {
            return Ok(None);
        }
        self.conn
            .machine
            .require(OperationKind::Pipeline)
            .map_err(PostgresError::Protocol)?;
        if let Err(error) = remaining_deadline(system, self.deadline, TimeoutPhase::Pipeline) {
            self.machine.fail();
            self.conn.poison();
            return Err(error);
        }

        let (read_result, (f, c)) = {
            let network =
                self.conn
                    .transport
                    .network(system, self.deadline, TimeoutPhase::Pipeline);
            let mut reader = self
                .conn
                .reader
                .reader(&network, self.conn.transport.socket());
            let result = read_framed_response(&mut reader, &mut self.conn.buf);
            (result, reader.state())
        };
        self.conn.reader.save_state(f, c);
        let status = match read_result {
            Ok(status) => status,
            Err(error) => {
                // The reader may have consumed a frame header or payload prefix. No later
                // drain can safely assume that it starts on a backend-message boundary.
                self.machine.fail();
                self.conn.poison();
                return Err(error);
            }
        };
        // One complete response (through ReadyForQuery) has been consumed even if
        // decoding its buffered payload below fails.
        let remaining = match self.machine.finish_response() {
            Ok(remaining) => remaining,
            Err(error) => {
                self.machine.fail();
                self.conn.poison();
                return Err(PostgresError::Protocol(error));
            }
        };
        self.conn
            .observe_ready(OperationKind::Pipeline, status, remaining != 0)?;

        let mut columns = try_rc_new_in(Vec::new_in(allocator.clone()), allocator.clone())?;
        let mut rows = Vec::new_in(allocator.clone());
        let mut command_tag = default_contract::String::new_in(allocator.clone());
        let mut pending_error = None;

        let mut offset = 0;
        while offset < self.conn.buf.len() {
            let (tag, payload, next) = buffered_frame(&self.conn.buf, offset)?;
            offset = next;

            let msg = proto::parse_backend_message(tag, payload)?;
            match msg {
                BackendMessage::RowDescription { payload } => {
                    let cols = proto::parse_row_description_in(payload, allocator.clone())?;
                    columns = try_rc_new_in(cols, allocator.clone())?;
                }
                BackendMessage::DataRow { payload } => {
                    let raw_values = proto::parse_data_row_in(payload, allocator.clone())?;
                    try_push_buffered_row(
                        &mut rows,
                        Row {
                            columns: columns.clone(),
                            values: raw_values,
                        },
                    )?;
                }
                BackendMessage::CommandComplete(t) => {
                    command_tag = try_string_from_str_in(t, allocator.clone())?;
                }
                BackendMessage::ErrorResponse(err_payload) => {
                    let err_msg = proto::parse_error_response(err_payload);
                    pending_error = Some(PostgresError::Server(err_msg));
                }
                _ => {}
            }
        }

        if let Some(err) = pending_error {
            Err(err)
        } else {
            Ok(Some(QueryResult {
                columns,
                rows,
                command_tag,
            }))
        }
    }

    /// Explicitly drains all unread responses through their `ReadyForQuery` boundaries.
    pub fn discard(mut self, system: &dyn System) -> Result<()> {
        while self.machine.pending() != 0 {
            let status = match drain_until_ready(
                self.conn,
                system,
                self.deadline,
                TimeoutPhase::Pipeline,
            ) {
                Ok(status) => status,
                Err(error) => {
                    self.machine.fail();
                    self.conn.poison();
                    return Err(error);
                }
            };
            let remaining = match self.machine.finish_response() {
                Ok(remaining) => remaining,
                Err(error) => {
                    self.machine.fail();
                    self.conn.poison();
                    return Err(PostgresError::Protocol(error));
                }
            };
            self.conn
                .observe_ready(OperationKind::Pipeline, status, remaining != 0)?;
        }
        Ok(())
    }

    /// Abandons pending responses locally. No bytes are read or written.
    pub fn abort(mut self) {
        if self.machine.has_unfinished_work() {
            self.machine.fail();
            self.conn.poison();
        }
    }
}

impl<'conn, A: Allocator> Drop for Pipeline<'conn, A> {
    fn drop(&mut self) {
        if self.machine.has_unfinished_work() {
            self.machine.fail();
            self.conn.poison();
        }
    }
}

fn queue_query(writer: &mut SocketWriter<'_>, query: &str) -> std::io::Result<()> {
    let query_bytes = query.as_bytes();
    let len = query_message_length(query)?;

    writer.write(b"Q")?;
    writer.write(&len.to_be_bytes())?;
    writer.write(query_bytes)?;
    writer.write(&[0])?;
    Ok(())
}

fn validate_query_message(query: &str) -> std::io::Result<()> {
    if query.as_bytes().contains(&0) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "query contains an interior NUL byte",
        ));
    }
    query_message_length(query).map(|_| ())
}

fn query_message_length(query: &str) -> std::io::Result<i32> {
    let payload_len = query
        .len()
        .checked_add(1)
        .ok_or_else(|| message_too_large("query message is too large"))?;
    checked_message_length(payload_len, "query message is too large")
}

fn write_startup_message<A: Allocator + Clone>(
    writer: &mut SocketWriter<'_>,
    config: &Config<A>,
) -> std::io::Result<()> {
    let mut params_len = 5usize
        .checked_add(config.user.len())
        .and_then(|len| len.checked_add(1))
        .ok_or_else(|| message_too_large("startup message is too large"))?;
    if let Some(db) = &config.database {
        params_len = params_len
            .checked_add(9)
            .and_then(|len| len.checked_add(db.len()))
            .and_then(|len| len.checked_add(1))
            .ok_or_else(|| message_too_large("startup message is too large"))?;
    }
    params_len = params_len
        .checked_add(22)
        .ok_or_else(|| message_too_large("startup message is too large"))?;
    let len = params_len
        .checked_add(8)
        .and_then(|len| i32::try_from(len).ok())
        .ok_or_else(|| message_too_large("startup message is too large"))?;

    writer.write(&len.to_be_bytes())?;
    writer.write(&(196608i32).to_be_bytes())?;

    writer.write(b"user\0")?;
    writer.write(config.user.as_bytes())?;
    writer.write(&[0])?;

    if let Some(db) = &config.database {
        writer.write(b"database\0")?;
        writer.write(db.as_bytes())?;
        writer.write(&[0])?;
    }

    writer.write(b"client_encoding\0UTF8\0")?;
    writer.write(&[0])?;
    writer.flush()?;
    Ok(())
}

fn write_password_message(writer: &mut SocketWriter<'_>, password: &str) -> std::io::Result<()> {
    let pwd_bytes = password.as_bytes();
    let payload_len = pwd_bytes
        .len()
        .checked_add(1)
        .ok_or_else(|| message_too_large("password message is too large"))?;
    let len = checked_message_length(payload_len, "password message is too large")?;

    writer.write(b"p")?;
    writer.write(&len.to_be_bytes())?;
    writer.write(pwd_bytes)?;
    writer.write(&[0])?;
    writer.flush()?;
    Ok(())
}

fn write_query(writer: &mut SocketWriter<'_>, query: &str) -> std::io::Result<()> {
    queue_query(writer, query)?;
    writer.flush()?;
    Ok(())
}

fn write_sasl_initial_response(
    writer: &mut SocketWriter<'_>,
    mechanism: &str,
    payload: &str,
) -> std::io::Result<()> {
    let mech_bytes = mechanism.as_bytes();
    let pay_bytes = payload.as_bytes();
    let payload_len = mech_bytes
        .len()
        .checked_add(1)
        .and_then(|len| len.checked_add(4))
        .and_then(|len| len.checked_add(pay_bytes.len()))
        .ok_or_else(|| message_too_large("SASL initial response is too large"))?;
    let len = checked_message_length(payload_len, "SASL initial response is too large")?;
    let sasl_len = i32::try_from(pay_bytes.len())
        .map_err(|_| message_too_large("SASL payload is too large"))?;

    writer.write(b"p")?;
    writer.write(&len.to_be_bytes())?;
    writer.write(mech_bytes)?;
    writer.write(&[0])?;
    writer.write(&sasl_len.to_be_bytes())?;
    writer.write(pay_bytes)?;
    writer.flush()?;
    Ok(())
}

fn write_sasl_response(writer: &mut SocketWriter<'_>, payload: &str) -> std::io::Result<()> {
    let bytes = payload.as_bytes();
    let len = checked_message_length(bytes.len(), "SASL response is too large")?;

    writer.write(b"p")?;
    writer.write(&len.to_be_bytes())?;
    writer.write(bytes)?;
    writer.flush()?;
    Ok(())
}

/// Builds the unnamed-statement/portal extended-query batch without exposing a partial prefix to
/// the transport. This is intentionally owned by the connection allocator rather than the result
/// allocator: it is protocol write state, and it is dropped immediately after the flush.
fn prepare_extended_query_in<A: Allocator + Clone>(
    query: &str,
    params: &[&dyn ToSql],
    allocator: A,
) -> Result<Vec<u8, A>> {
    validate_query_message(query)?;
    let param_count = i16::try_from(params.len()).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "too many query parameters",
        )
    })?;

    #[derive(Clone, Copy)]
    struct ParameterPlan {
        oid: i32,
        format: i16,
        encoded: Option<usize>,
    }

    // Call each sizing/type hook once. Besides avoiding repeated dynamic dispatch, this turns the
    // ToSql stability contract into concrete checked metadata before exact-capacity reservation.
    let mut parameter_plan = Vec::new_in(allocator.clone());
    parameter_plan
        .try_reserve_exact(params.len())
        .map_err(|_| message_allocation_error())?;
    for param in params {
        let encoded = param.encoded_len();
        if let Some(encoded) = encoded {
            i32::try_from(encoded).map_err(|_| {
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "parameter is too large")
            })?;
        }
        parameter_plan.push(ParameterPlan {
            oid: param.type_oid(),
            format: param.format_code(),
            encoded,
        });
    }

    let oid_bytes = parameter_plan
        .len()
        .checked_mul(4)
        .ok_or_else(|| message_too_large("parse message is too large"))?;
    let parse_payload = query
        .len()
        .checked_add(4) // empty statement NUL, query NUL, parameter count
        .and_then(|length| length.checked_add(oid_bytes))
        .ok_or_else(|| message_too_large("parse message is too large"))?;
    let parse_length = checked_message_length(parse_payload, "parse message is too large")?;

    let format_bytes = parameter_plan
        .len()
        .checked_mul(2)
        .ok_or_else(|| message_too_large("bind message is too large"))?;
    let mut bind_payload = 8usize // two empty names, two counts, result-format count
        .checked_add(format_bytes)
        .ok_or_else(|| message_too_large("bind message is too large"))?;
    for param in &parameter_plan {
        let encoded = param.encoded.unwrap_or(0);
        bind_payload = bind_payload
            .checked_add(4)
            .and_then(|length| length.checked_add(encoded))
            .ok_or_else(|| message_too_large("bind message is too large"))?;
    }
    let bind_length = checked_message_length(bind_payload, "bind message is too large")?;

    // Describe unnamed portal (6), Execute unnamed portal with no row cap (9), Sync (4). Message
    // lengths include their own four-byte field; each wire frame also has a one-byte tag.
    let describe_length = 6i32;
    let execute_length = 9i32;
    let sync_length = 4i32;
    let total = [
        parse_length,
        bind_length,
        describe_length,
        execute_length,
        sync_length,
    ]
    .into_iter()
    .try_fold(0usize, |total, length| {
        let length = usize::try_from(length).ok()?;
        total.checked_add(1)?.checked_add(length)
    })
    .ok_or_else(|| message_too_large("extended query batch is too large"))?;

    let mut wire = Vec::new_in(allocator);
    wire.try_reserve_exact(total)
        .map_err(|_| message_allocation_error())?;

    wire.push(b'P');
    wire.extend_from_slice(&parse_length.to_be_bytes());
    wire.push(0); // unnamed statement
    wire.extend_from_slice(query.as_bytes());
    wire.push(0);
    wire.extend_from_slice(&param_count.to_be_bytes());
    for param in &parameter_plan {
        wire.extend_from_slice(&param.oid.to_be_bytes());
    }

    wire.push(b'B');
    wire.extend_from_slice(&bind_length.to_be_bytes());
    wire.extend_from_slice(&[0, 0]); // unnamed portal and statement
    wire.extend_from_slice(&param_count.to_be_bytes());
    for param in &parameter_plan {
        wire.extend_from_slice(&param.format.to_be_bytes());
    }
    wire.extend_from_slice(&param_count.to_be_bytes());
    for (param, plan) in params.iter().zip(&parameter_plan) {
        let Some(expected) = plan.encoded else {
            wire.extend_from_slice(&(-1i32).to_be_bytes());
            continue;
        };
        let encoded_length = i32::try_from(expected).map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "parameter is too large")
        })?;
        wire.extend_from_slice(&encoded_length.to_be_bytes());
        let mut written = 0usize;
        param.encode(&mut |bytes| {
            let next = written.checked_add(bytes.len()).ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "parameter encoding exceeds its declared length",
                )
            })?;
            if next > expected {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "parameter encoding exceeds its declared length",
                ));
            }
            wire.extend_from_slice(bytes);
            written = next;
            Ok(())
        })?;
        if written != expected {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "parameter encoding is shorter than its declared length",
            )
            .into());
        }
    }
    wire.extend_from_slice(&0i16.to_be_bytes()); // text results

    wire.push(b'D');
    wire.extend_from_slice(&describe_length.to_be_bytes());
    wire.extend_from_slice(&[b'P', 0]);
    wire.push(b'E');
    wire.extend_from_slice(&execute_length.to_be_bytes());
    wire.push(0);
    wire.extend_from_slice(&0i32.to_be_bytes());
    wire.push(b'S');
    wire.extend_from_slice(&sync_length.to_be_bytes());

    debug_assert_eq!(wire.len(), total);
    Ok(wire)
}

fn checked_message_length(payload_len: usize, message: &'static str) -> std::io::Result<i32> {
    payload_len
        .checked_add(4)
        .and_then(|len| i32::try_from(len).ok())
        .ok_or_else(|| message_too_large(message))
}

fn message_too_large(message: &'static str) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidInput, message)
}

/// A row-at-a-time simple- or extended-query response.
///
/// Read through `ReadyForQuery` or call [`discard`](Self::discard). Dropping an active stream
/// performs no I/O and terminally poisons the borrowed connection.
#[must_use = "a PostgreSQL row stream must be read, discarded, or aborted"]
pub struct RowStream<'conn, A: Allocator + Clone> {
    conn: &'conn mut Connection<A>,
    deadline: Deadline,
    columns: Rc<Vec<Column<A>, A>, A>,
    command_tag: default_contract::String<A>,
    machine: QueryStreamMachine,
}

impl<'conn, A: Allocator + Clone> RowStream<'conn, A> {
    fn fail_after_read<T>(&mut self, error: PostgresError) -> Result<T> {
        // The current backend message has already been consumed. Retrying would skip it
        // (or use incomplete metadata), so make the stream terminal and fail the connection
        // closed instead of returning silently corrupted rows.
        self.machine.fail();
        self.conn.poison();
        Err(error)
    }

    fn complete_at_ready(&mut self, status: TransactionStatus) -> Result<()> {
        if let Err(error) = self.machine.complete() {
            self.conn.poison();
            return Err(PostgresError::Protocol(error));
        }
        if let Err(error) = self
            .conn
            .observe_ready(OperationKind::RowStream, status, false)
        {
            self.conn.poison();
            return Err(error);
        }
        Ok(())
    }

    pub fn columns(&self) -> &[Column<A>] {
        &self.columns
    }

    /// Whether this stream normally reached `ReadyForQuery`.
    pub fn is_complete(&self) -> bool {
        self.machine.is_complete()
    }

    /// Whether this stream is active, normally complete, or terminally failed.
    pub fn terminal_state(&self) -> default_contract::TerminalState {
        self.machine.terminal_state()
    }

    /// Command tag from `CommandComplete` (empty until the stream finishes).
    pub fn command_tag(&self) -> &str {
        self.command_tag.as_str()
    }

    /// Read one row. The returned row borrows this stream's wire buffer, so it must be
    /// dropped before calling `next` again.
    ///
    /// ```compile_fail
    /// #![feature(allocator_api)]
    /// use std::alloc::Allocator;
    /// use default_postgresql::RowStream;
    /// fn cannot_advance_with_a_live_row<A: Allocator + Clone>(
    ///     stream: &mut RowStream<'_, A>,
    ///     system: &dyn default_system::System,
    /// ) {
    ///     let row = stream.next_row(system).unwrap().unwrap();
    ///     let _ = stream.next_row(system); // the previous row still borrows the wire buffer
    ///     drop(row);
    /// }
    /// ```
    pub fn next_row(&mut self, system: &dyn System) -> Result<Option<Row<'_, A>>> {
        if self.machine.is_complete() {
            return Ok(None);
        }
        self.machine
            .require_active()
            .map_err(PostgresError::Protocol)?;
        self.conn
            .machine
            .require(OperationKind::RowStream)
            .map_err(PostgresError::Protocol)?;
        if let Err(error) = remaining_deadline(system, self.deadline, TimeoutPhase::Query) {
            return self.fail_after_read(error);
        }

        loop {
            let tag = {
                let (result, (f, c)) = {
                    let network = self.conn.transport.network(
                        system,
                        self.deadline,
                        TimeoutPhase::Query,
                    );
                    let mut reader = self
                        .conn
                        .reader
                        .reader(&network, self.conn.transport.socket());
                    let result = read_single_message(&mut reader, &mut self.conn.buf);
                    (result, reader.state())
                };
                self.conn.reader.save_state(f, c);
                match result {
                    Ok((tag, _)) => tag,
                    Err(err) => return self.fail_after_read(err.into()),
                }
            };

            match tag {
                b'T' => {
                    let alloc = self.conn.buf.allocator().clone();
                    let columns = (|| {
                        let cols = proto::parse_row_description_in(&self.conn.buf, alloc.clone())?;
                        try_rc_new_in(cols, alloc)
                    })();
                    match columns {
                        Ok(columns) => self.columns = columns,
                        Err(error) => return self.fail_after_read(error),
                    }
                }
                b'D' => break,
                b'C' => {
                    let command_tag = (|| {
                        let BackendMessage::CommandComplete(tag) =
                            proto::parse_backend_message(tag, &self.conn.buf)?
                        else {
                            unreachable!();
                        };
                        try_string_from_str_in(tag, self.conn.buf.allocator().clone())
                    })();
                    match command_tag {
                        Ok(command_tag) => self.command_tag = command_tag,
                        Err(error) => return self.fail_after_read(error),
                    };
                }
                b'Z' => {
                    let status = match proto::parse_backend_message(tag, &self.conn.buf) {
                        Ok(BackendMessage::ReadyForQuery(status)) => status,
                        Ok(_) => unreachable!(),
                        Err(error) => return self.fail_after_read(error),
                    };
                    self.complete_at_ready(status)?;
                    return Ok(None);
                }
                b'E' => {
                    let err_msg = match proto::parse_backend_message(tag, &self.conn.buf) {
                        Ok(BackendMessage::ErrorResponse(err_payload)) => {
                            proto::parse_error_response(err_payload)
                        }
                        Ok(_) => unreachable!(),
                        Err(error) => return self.fail_after_read(error),
                    };
                    let status = match drain_until_ready(
                        self.conn,
                        system,
                        self.deadline,
                        TimeoutPhase::Query,
                    ) {
                        Ok(status) => status,
                        Err(error) => return self.fail_after_read(error),
                    };
                    self.complete_at_ready(status)?;
                    return Err(PostgresError::Server(err_msg));
                }
                _ => {
                    if let Err(error) = proto::parse_backend_message(tag, &self.conn.buf) {
                        return self.fail_after_read(error);
                    }
                }
            }
        }

        let alloc = self.conn.buf.allocator().clone();
        let values = match proto::parse_data_row_in(&self.conn.buf, alloc) {
            Ok(values) => values,
            Err(error) => {
                self.machine.fail();
                self.conn.machine.poison();
                return Err(error);
            }
        };
        Ok(Some(Row {
            columns: self.columns.clone(),
            values,
        }))
    }

    /// Explicitly drains the unread response through `ReadyForQuery`.
    pub fn discard(mut self, system: &dyn System) -> Result<()> {
        if self.machine.is_complete() {
            return Ok(());
        }
        self.machine
            .require_active()
            .map_err(PostgresError::Protocol)?;
        self.conn
            .machine
            .require(OperationKind::RowStream)
            .map_err(PostgresError::Protocol)?;
        let status =
            match drain_until_ready(self.conn, system, self.deadline, TimeoutPhase::Query) {
                Ok(status) => status,
                Err(error) => return self.fail_after_read(error),
            };
        self.complete_at_ready(status)
    }

    /// Abandons the unread response locally. No bytes are read or written.
    pub fn abort(mut self) {
        if self.machine.is_active() {
            self.machine.fail();
            self.conn.poison();
        }
    }
}

impl<A: Allocator + Clone> Drop for RowStream<'_, A> {
    fn drop(&mut self) {
        if self.machine.is_active() {
            self.machine.fail();
            self.conn.poison();
        }
    }
}

/// A streaming `COPY FROM STDIN` request.
///
/// Complete it with [`finish_in`](Self::finish_in) or report an application failure with
/// [`fail`](Self::fail). Dropping an active writer performs no I/O and poisons the connection.
#[must_use = "a PostgreSQL COPY IN writer must be finished, failed, or aborted"]
pub struct CopyInWriter<'conn, A: Allocator> {
    conn: &'conn mut Connection<A>,
    deadline: Deadline,
    machine: CopyInMachine,
}

impl<'conn, A: Allocator + Clone> CopyInWriter<'conn, A> {
    fn fail_connection<T>(&mut self, error: PostgresError) -> Result<T> {
        self.machine.fail();
        self.conn.poison();
        Err(error)
    }

    fn require_writing(&self) -> Result<()> {
        self.machine
            .require_writing()
            .map_err(PostgresError::Protocol)?;
        self.conn
            .machine
            .require(OperationKind::CopyIn)
            .map_err(PostgresError::Protocol)
    }

    fn await_ready(&mut self) -> Result<()> {
        if let Err(error) = self.machine.await_ready() {
            return self.fail_connection(PostgresError::Protocol(error));
        }
        Ok(())
    }

    fn complete_at_ready(&mut self, status: TransactionStatus) -> Result<()> {
        if let Err(error) = self.machine.complete() {
            return self.fail_connection(PostgresError::Protocol(error));
        }
        if let Err(error) = self
            .conn
            .observe_ready(OperationKind::CopyIn, status, false)
        {
            self.conn.poison();
            return Err(error);
        }
        Ok(())
    }

    pub fn write(&mut self, system: &dyn System, chunk: &[u8]) -> Result<()> {
        self.require_writing()?;
        if let Err(error) = remaining_deadline(system, self.deadline, TimeoutPhase::CopyIn) {
            return self.fail_connection(error);
        }
        let len = checked_message_length(chunk.len(), "COPY data chunk is too large")?;
        let mut write_buf = [0u8; 8192];
        let result = {
            let network =
                self.conn
                    .transport
                    .network(system, self.deadline, TimeoutPhase::CopyIn);
            let mut writer =
                SocketWriter::new(&network, self.conn.transport.socket(), &mut write_buf);
            (|| {
                writer.write(b"d")?;
                writer.write(&len.to_be_bytes())?;
                writer.write(chunk)?;
                writer.flush()
            })()
        };
        if let Err(err) = result {
            return self.fail_connection(err.into());
        }
        Ok(())
    }

    pub fn fail(mut self, system: &dyn System, err_msg: &str) -> Result<()> {
        self.require_writing()?;
        if let Err(error) = remaining_deadline(system, self.deadline, TimeoutPhase::CopyIn) {
            return self.fail_connection(error);
        }
        let err_bytes = err_msg.as_bytes();
        let payload_len = err_bytes
            .len()
            .checked_add(1)
            .ok_or_else(|| message_too_large("COPY failure message is too large"))?;
        let len = checked_message_length(payload_len, "COPY failure message is too large")?;
        let mut write_buf = [0u8; 8192];
        let result = {
            let network =
                self.conn
                    .transport
                    .network(system, self.deadline, TimeoutPhase::CopyIn);
            let mut writer =
                SocketWriter::new(&network, self.conn.transport.socket(), &mut write_buf);
            (|| {
                writer.write(b"f")?;
                writer.write(&len.to_be_bytes())?;
                writer.write(err_bytes)?;
                writer.write(&[0])?;
                writer.flush()
            })()
        };
        if let Err(err) = result {
            return self.fail_connection(err.into());
        }
        self.await_ready()?;

        let alloc = self.conn.buf.allocator().clone();
        let mut msg_buf = Vec::new_in(alloc);
        let (read_result, (f, c)) = {
            let network =
                self.conn
                    .transport
                    .network(system, self.deadline, TimeoutPhase::CopyIn);
            let mut reader = self
                .conn
                .reader
                .reader(&network, self.conn.transport.socket());
            let result: Result<(Option<PostgresError>, TransactionStatus)> = (|| {
                let mut pending_error = None;
                loop {
                    let (t, _) = read_single_message(&mut reader, &mut msg_buf)?;
                    let msg = proto::parse_backend_message(t, &msg_buf)?;
                    match msg {
                        BackendMessage::ErrorResponse(err_payload) => {
                            let err_msg = proto::parse_error_response(err_payload);
                            pending_error = Some(PostgresError::Server(err_msg));
                        }
                        BackendMessage::ReadyForQuery(status) => {
                            return Ok((pending_error, status));
                        }
                        _ => {}
                    }
                }
            })();
            (result, reader.state())
        };
        self.conn.reader.save_state(f, c);
        let (pending_error, status) = match read_result {
            Ok(result) => result,
            Err(error) => return self.fail_connection(error),
        };
        self.complete_at_ready(status)?;

        if let Some(err) = pending_error {
            Err(err)
        } else {
            Ok(())
        }
    }

    /// Finishes COPY IN and owns its command tag in `allocator`.
    pub fn finish_in<A2: Allocator + Clone>(
        mut self,
        system: &dyn System,
        allocator: A2,
    ) -> Result<CommandResult<A2>> {
        self.require_writing()?;
        if let Err(error) = remaining_deadline(system, self.deadline, TimeoutPhase::CopyIn) {
            return self.fail_connection(error);
        }
        let mut write_buf = [0u8; 8192];

        let mut copy_done = [0u8; 5];
        copy_done[0] = b'c';
        copy_done[1..5].copy_from_slice(&4i32.to_be_bytes());
        let result = {
            let network =
                self.conn
                    .transport
                    .network(system, self.deadline, TimeoutPhase::CopyIn);
            let mut writer =
                SocketWriter::new(&network, self.conn.transport.socket(), &mut write_buf);
            (|| {
                writer.write(&copy_done)?;
                writer.flush()
            })()
        };
        if let Err(err) = result {
            return self.fail_connection(err.into());
        }
        self.await_ready()?;

        self.conn.buf.clear();
        trim_connection_buffer(&mut self.conn.buf);
        let (read_result, (f, c)) = {
            let network =
                self.conn
                    .transport
                    .network(system, self.deadline, TimeoutPhase::CopyIn);
            let mut reader = self
                .conn
                .reader
                .reader(&network, self.conn.transport.socket());
            let result: Result<(usize, usize, Option<PostgresError>, TransactionStatus)> = (|| {
                let mut tag_offset = 0;
                let mut tag_len = 0;
                let mut pending_error = None;
                loop {
                    let start = self.conn.buf.len();
                    let (t, _) = read_single_message_append(&mut reader, &mut self.conn.buf)?;
                    let msg = proto::parse_backend_message(t, &self.conn.buf[start..])?;
                    match msg {
                        BackendMessage::CommandComplete(tag) => {
                            let tag_start_ptr = tag.as_ptr() as usize;
                            let buf_start_ptr = self.conn.buf.as_ptr() as usize;
                            tag_offset = tag_start_ptr.checked_sub(buf_start_ptr).ok_or(
                                PostgresError::Protocol(
                                    "command tag is outside the message buffer".into(),
                                ),
                            )?;
                            tag_len = tag.len();
                        }
                        BackendMessage::ErrorResponse(err_payload) => {
                            let err_msg = proto::parse_error_response(err_payload);
                            pending_error = Some(PostgresError::Server(err_msg));
                        }
                        BackendMessage::ReadyForQuery(status) => {
                            return Ok((tag_offset, tag_len, pending_error, status));
                        }
                        _ => {}
                    }
                }
            })(
            );
            (result, reader.state())
        };
        self.conn.reader.save_state(f, c);
        let (tag_offset, tag_len, pending_error, status) = match read_result {
            Ok(result) => result,
            Err(error) => return self.fail_connection(error),
        };
        self.complete_at_ready(status)?;

        if let Some(err) = pending_error {
            Err(err)
        } else {
            let command_tag = if tag_len > 0 {
                let tag_end = tag_offset
                    .checked_add(tag_len)
                    .ok_or(PostgresError::Protocol("invalid command tag length".into()))?;
                let tag = std::str::from_utf8(
                    self.conn
                        .buf
                        .get(tag_offset..tag_end)
                        .ok_or(PostgresError::Protocol("invalid command tag range".into()))?,
                )
                .map_err(|_| PostgresError::Protocol("invalid command tag UTF-8".into()))?;
                try_string_from_str_in(tag, allocator.clone())?
            } else {
                default_contract::String::new_in(allocator)
            };
            Ok(CommandResult { command_tag })
        }
    }

    /// Abandons the COPY operation locally. No bytes are read or written.
    pub fn abort(mut self) {
        if self.machine.phase() != CopyInPhase::Complete {
            self.machine.fail();
            self.conn.poison();
        }
    }
}

impl<A: Allocator> Drop for CopyInWriter<'_, A> {
    fn drop(&mut self) {
        if self.machine.phase() != CopyInPhase::Complete {
            self.machine.fail();
            self.conn.poison();
        }
    }
}

/// A streaming `COPY TO STDOUT` response.
///
/// Read through `ReadyForQuery` or call [`discard`](Self::discard). Dropping an active stream
/// performs no I/O and terminally poisons the borrowed connection.
#[must_use = "a PostgreSQL COPY OUT stream must be read, discarded, or aborted"]
pub struct CopyOutStream<'conn, A: Allocator> {
    conn: &'conn mut Connection<A>,
    deadline: Deadline,
    machine: CopyOutMachine,
}

impl<'conn, A: Allocator + Clone> CopyOutStream<'conn, A> {
    /// Whether this stream normally reached `ReadyForQuery`.
    pub fn is_complete(&self) -> bool {
        self.machine.is_complete()
    }

    /// Whether this stream is active, normally complete, or terminally failed.
    pub fn terminal_state(&self) -> default_contract::TerminalState {
        self.machine.terminal_state()
    }

    fn fail_after_read<T>(&mut self, error: PostgresError) -> Result<T> {
        self.machine.fail();
        self.conn.poison();
        Err(error)
    }

    fn complete_at_ready(&mut self, status: TransactionStatus) -> Result<()> {
        if let Err(error) = self.machine.complete() {
            self.conn.poison();
            return Err(PostgresError::Protocol(error));
        }
        if let Err(error) = self
            .conn
            .observe_ready(OperationKind::CopyOut, status, false)
        {
            self.conn.poison();
            return Err(error);
        }
        Ok(())
    }

    /// Read one COPY chunk. The returned slice borrows the stream buffer and must be
    /// released before requesting the next chunk.
    pub fn next_chunk(&mut self, system: &dyn System) -> Result<Option<&[u8]>> {
        if self.machine.is_complete() {
            return Ok(None);
        }
        self.machine
            .require_active()
            .map_err(PostgresError::Protocol)?;
        self.conn
            .machine
            .require(OperationKind::CopyOut)
            .map_err(PostgresError::Protocol)?;
        if let Err(error) = remaining_deadline(system, self.deadline, TimeoutPhase::CopyOut) {
            return self.fail_after_read(error);
        }

        loop {
            let tag = {
                let (result, (f, c)) = {
                    let network = self.conn.transport.network(
                        system,
                        self.deadline,
                        TimeoutPhase::CopyOut,
                    );
                    let mut reader = self
                        .conn
                        .reader
                        .reader(&network, self.conn.transport.socket());
                    let result = read_single_message(&mut reader, &mut self.conn.buf);
                    (result, reader.state())
                };
                self.conn.reader.save_state(f, c);
                match result {
                    Ok((tag, _)) => tag,
                    Err(err) => return self.fail_after_read(err.into()),
                }
            };

            match tag {
                b'd' => break,
                b'E' => {
                    let err_msg = match proto::parse_backend_message(tag, &self.conn.buf) {
                        Ok(BackendMessage::ErrorResponse(err_payload)) => {
                            proto::parse_error_response(err_payload)
                        }
                        Ok(_) => unreachable!(),
                        Err(error) => return self.fail_after_read(error),
                    };
                    let status = match drain_until_ready(
                        self.conn,
                        system,
                        self.deadline,
                        TimeoutPhase::CopyOut,
                    ) {
                        Ok(status) => status,
                        Err(error) => return self.fail_after_read(error),
                    };
                    self.complete_at_ready(status)?;
                    return Err(PostgresError::Server(err_msg));
                }
                b'Z' => {
                    let status = match proto::parse_backend_message(tag, &self.conn.buf) {
                        Ok(BackendMessage::ReadyForQuery(status)) => status,
                        Ok(_) => unreachable!(),
                        Err(error) => return self.fail_after_read(error),
                    };
                    self.complete_at_ready(status)?;
                    return Ok(None);
                }
                _ => {
                    if let Err(error) = proto::parse_backend_message(tag, &self.conn.buf) {
                        return self.fail_after_read(error);
                    }
                }
            }
        }

        let payload = match proto::parse_backend_message(b'd', &self.conn.buf) {
            Ok(BackendMessage::CopyData(payload)) => payload,
            Ok(_) => unreachable!(),
            Err(error) => {
                self.machine.fail();
                self.conn.machine.poison();
                return Err(error);
            }
        };
        Ok(Some(payload))
    }

    /// Explicitly drains the unread response through `ReadyForQuery`.
    pub fn discard(mut self, system: &dyn System) -> Result<()> {
        if self.machine.is_complete() {
            return Ok(());
        }
        self.machine
            .require_active()
            .map_err(PostgresError::Protocol)?;
        self.conn
            .machine
            .require(OperationKind::CopyOut)
            .map_err(PostgresError::Protocol)?;
        let status =
            match drain_until_ready(self.conn, system, self.deadline, TimeoutPhase::CopyOut) {
                Ok(status) => status,
                Err(error) => return self.fail_after_read(error),
            };
        self.complete_at_ready(status)
    }

    /// Abandons the unread response locally. No bytes are read or written.
    pub fn abort(mut self) {
        if self.machine.is_active() {
            self.machine.fail();
            self.conn.poison();
        }
    }
}

impl<A: Allocator> Drop for CopyOutStream<'_, A> {
    fn drop(&mut self) {
        if self.machine.is_active() {
            self.machine.fail();
            self.conn.poison();
        }
    }
}
