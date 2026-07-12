use std::{
    io::{Read, Write},
    sync::Arc,
    time::Duration,
};

use default_memory::Gpa;
#[cfg(target_os = "linux")]
use default_runner_linux::Runtime;
#[cfg(target_os = "windows")]
use default_runner_windows::Runtime;
use default_system::Deadline;
use rcgen::{CertifiedKey, generate_simple_self_signed};
use rustls::{
    ClientConfig, ServerConfig, ServerConnection, StreamOwned,
    pki_types::{PrivateKeyDer, PrivatePkcs8KeyDer},
};

use crate::{Config, Connection, Pool, PoolConfig, PostgresError, SslMode, TimeoutPhase, TlsError};

const SSL_REQUEST: [u8; 8] = [0, 0, 0, 8, 4, 210, 22, 47];

struct TlsConfigs {
    client: Arc<ClientConfig>,
    server: Arc<ServerConfig>,
}

fn tls_configs(subject_alt_names: &[&str]) -> TlsConfigs {
    let CertifiedKey { cert, signing_key } = generate_simple_self_signed(
        subject_alt_names
            .iter()
            .map(|name| (*name).to_owned())
            .collect::<Vec<_>>(),
    )
    .unwrap();

    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let server = ServerConfig::builder_with_provider(provider.clone())
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_no_client_auth()
        .with_single_cert(
            vec![cert.der().clone()],
            PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(signing_key.serialize_der())),
        )
        .unwrap();

    let client = crate::tls_config_with_root_certificates(&[cert.der().as_ref()]).unwrap();

    TlsConfigs {
        client,
        server: Arc::new(server),
    }
}

#[test]
fn private_root_builder_accepts_pem_and_rejects_non_certificate_input() {
    let CertifiedKey { cert, .. } = generate_simple_self_signed(["localhost".to_owned()]).unwrap();
    assert!(crate::tls_config_with_root_certificates_pem(cert.pem().as_bytes()).is_ok());
    assert!(crate::tls_config_with_root_certificates_pem(b"not a certificate").is_err());
}

fn tls_config(port: u16, client: Arc<ClientConfig>) -> Config<Gpa<'static>> {
    Config::new_in(Gpa::process())
        .unwrap()
        .with_host("127.0.0.1")
        .unwrap()
        .with_port(port)
        .with_user("testuser")
        .unwrap()
        .with_ssl_mode(SslMode::VerifyFull)
        .with_tls_config(Some(client))
}

fn accept_tls(
    listener: &std::net::TcpListener,
    server: Arc<ServerConfig>,
) -> StreamOwned<ServerConnection, std::net::TcpStream> {
    let (mut socket, _) = listener.accept().unwrap();
    let mut ssl_request = [0u8; SSL_REQUEST.len()];
    socket.read_exact(&mut ssl_request).unwrap();
    assert_eq!(ssl_request, SSL_REQUEST);
    socket.write_all(b"S").unwrap();
    socket.flush().unwrap();
    StreamOwned::new(ServerConnection::new(server).unwrap(), socket)
}

fn read_frontend_message(stream: &mut impl Read) -> (u8, Vec<u8>) {
    let mut tag = [0u8; 1];
    let mut len = [0u8; 4];
    stream.read_exact(&mut tag).unwrap();
    stream.read_exact(&mut len).unwrap();
    let len = usize::try_from(i32::from_be_bytes(len)).unwrap();
    let mut payload = vec![0u8; len - 4];
    stream.read_exact(&mut payload).unwrap();
    (tag[0], payload)
}

fn write_backend_message(stream: &mut impl Write, tag: u8, payload: &[u8]) {
    let len = i32::try_from(payload.len() + 4).unwrap();
    stream.write_all(&[tag]).unwrap();
    stream.write_all(&len.to_be_bytes()).unwrap();
    stream.write_all(payload).unwrap();
}

fn authenticate(stream: &mut (impl Read + Write)) {
    let mut len = [0u8; 4];
    stream.read_exact(&mut len).unwrap();
    let len = usize::try_from(i32::from_be_bytes(len)).unwrap();
    let mut startup = vec![0u8; len - 4];
    stream.read_exact(&mut startup).unwrap();
    write_backend_message(stream, b'R', &0i32.to_be_bytes());
    write_backend_message(stream, b'Z', b"I");
    stream.flush().unwrap();
}

fn write_query_result(stream: &mut impl Write, value: &str) {
    let mut description = Vec::new();
    description.extend_from_slice(&1i16.to_be_bytes());
    description.extend_from_slice(b"num\0");
    description.extend_from_slice(&0i32.to_be_bytes());
    description.extend_from_slice(&0i16.to_be_bytes());
    description.extend_from_slice(&23i32.to_be_bytes());
    description.extend_from_slice(&4i16.to_be_bytes());
    description.extend_from_slice(&(-1i32).to_be_bytes());
    description.extend_from_slice(&0i16.to_be_bytes());

    let mut row = Vec::new();
    row.extend_from_slice(&1i16.to_be_bytes());
    row.extend_from_slice(&i32::try_from(value.len()).unwrap().to_be_bytes());
    row.extend_from_slice(value.as_bytes());

    write_backend_message(stream, b'T', &description);
    write_backend_message(stream, b'D', &row);
    write_backend_message(stream, b'C', b"SELECT 1\0");
    write_backend_message(stream, b'Z', b"I");
    stream.flush().unwrap();
}

fn expect_query(stream: &mut impl Read, expected: &str) {
    let (tag, payload) = read_frontend_message(stream);
    assert_eq!(tag, b'Q');
    assert_eq!(payload.last(), Some(&0));
    assert_eq!(
        std::str::from_utf8(&payload[..payload.len() - 1]).unwrap(),
        expected
    );
}

#[test]
fn verify_full_negotiates_tls_and_reuses_the_pooled_transport() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let tls = tls_configs(&["127.0.0.1"]);
    let server_config = tls.server.clone();
    let server = std::thread::spawn(move || {
        let mut stream = accept_tls(&listener, server_config);
        authenticate(&mut stream);
        expect_query(&mut stream, "SELECT 1");
        write_query_result(&mut stream, "1");
        expect_query(&mut stream, "SELECT 2");
        write_query_result(&mut stream, "2");
    });

    let config = tls_config(port, tls.client);
    Runtime::new().unwrap().block_on(64 * 1024, move |system| {
        let pool = Pool::with_config_in(
            config,
            PoolConfig::default().with_max_connections(1),
            Gpa::process(),
        )
        .unwrap();
        let connect_deadline = Deadline::after(system.now(), Duration::from_secs(5));
        {
            let mut lease = pool.try_acquire(system, connect_deadline).unwrap().unwrap();
            let result = lease
                .connection_mut()
                .execute_in(system, "SELECT 1", connect_deadline, Gpa::process())
                .unwrap();
            assert_eq!(result.rows()[0].get::<i32>(0), Ok(1));
        }
        assert_eq!(pool.stats().idle, 1);
        {
            let mut lease = pool
                .try_acquire(system, Deadline::at(system.now()))
                .unwrap()
                .unwrap();
            let query_deadline = Deadline::after(system.now(), Duration::from_secs(5));
            let result = lease
                .connection_mut()
                .execute_in(system, "SELECT 2", query_deadline, Gpa::process())
                .unwrap();
            assert_eq!(result.rows()[0].get::<i32>(0), Ok(2));
        }
        assert_eq!(pool.stats().connect_attempts, 1);
    });
    server.join().unwrap();
}

#[test]
fn verify_full_rejects_server_refusal_without_plaintext_downgrade() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let tls = tls_configs(&["127.0.0.1"]);
    let server = std::thread::spawn(move || {
        let (mut socket, _) = listener.accept().unwrap();
        let mut request = [0u8; SSL_REQUEST.len()];
        socket.read_exact(&mut request).unwrap();
        assert_eq!(request, SSL_REQUEST);
        socket.write_all(b"N").unwrap();
        socket.flush().unwrap();
        socket
            .set_read_timeout(Some(Duration::from_millis(250)))
            .unwrap();
        let mut byte = [0u8; 1];
        match socket.read(&mut byte) {
            Ok(0) => {}
            Err(error)
                if matches!(
                    error.kind(),
                    std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
                ) => {}
            other => panic!("client sent plaintext after TLS rejection: {other:?}"),
        }
    });

    let config = tls_config(port, tls.client);
    Runtime::new().unwrap().block_on(64 * 1024, move |system| {
        let error = match Connection::connect_in(
            system,
            &config,
            Deadline::after(system.now(), Duration::from_secs(5)),
            Gpa::process(),
        ) {
            Ok(_) => panic!("TLS-rejected connection unexpectedly succeeded"),
            Err(error) => error,
        };
        assert!(matches!(
            error,
            PostgresError::Tls(TlsError::RejectedByServer)
        ));
    });
    server.join().unwrap();
}

#[test]
fn verify_full_rejects_an_invalid_negotiation_byte() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let tls = tls_configs(&["127.0.0.1"]);
    let server = std::thread::spawn(move || {
        let (mut socket, _) = listener.accept().unwrap();
        let mut request = [0u8; SSL_REQUEST.len()];
        socket.read_exact(&mut request).unwrap();
        assert_eq!(request, SSL_REQUEST);
        socket.write_all(b"?").unwrap();
        socket.flush().unwrap();
    });

    let config = tls_config(port, tls.client);
    let (sender, receiver) = std::sync::mpsc::sync_channel(1);
    Runtime::new().unwrap().block_on(64 * 1024, move |system| {
        let result = Connection::connect_in(
            system,
            &config,
            Deadline::after(system.now(), Duration::from_secs(5)),
            Gpa::process(),
        );
        sender
            .send(matches!(
                result,
                Err(PostgresError::Tls(TlsError::InvalidNegotiationResponse))
            ))
            .unwrap();
    });
    assert!(receiver.recv().unwrap());
    server.join().unwrap();
}

#[test]
fn verify_full_requires_configuration_before_network_io() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let config = Config::new_in(Gpa::process())
        .unwrap()
        .with_host("127.0.0.1")
        .unwrap()
        .with_port(port)
        .with_user("testuser")
        .unwrap()
        .with_ssl_mode(SslMode::VerifyFull);
    let (sender, receiver) = std::sync::mpsc::sync_channel(1);
    Runtime::new().unwrap().block_on(64 * 1024, move |system| {
        let result = Connection::connect_in(
            system,
            &config,
            Deadline::after(system.now(), Duration::from_secs(5)),
            Gpa::process(),
        );
        sender
            .send(matches!(
                result,
                Err(PostgresError::Tls(TlsError::ConfigurationRequired))
            ))
            .unwrap();
    });

    assert!(receiver.recv().unwrap());
    listener.set_nonblocking(true).unwrap();
    assert!(matches!(
        listener.accept(),
        Err(error) if error.kind() == std::io::ErrorKind::WouldBlock
    ));
}

#[test]
fn verify_full_rejects_a_certificate_for_another_host() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let tls = tls_configs(&["localhost"]);
    let server_config = tls.server.clone();
    let server = std::thread::spawn(move || {
        let mut stream = accept_tls(&listener, server_config);
        let mut byte = [0u8; 1];
        let _ = stream.read(&mut byte);
    });

    let config = tls_config(port, tls.client);
    Runtime::new().unwrap().block_on(64 * 1024, move |system| {
        let error = match Connection::connect_in(
            system,
            &config,
            Deadline::after(system.now(), Duration::from_secs(5)),
            Gpa::process(),
        ) {
            Ok(_) => panic!("wrong-host TLS connection unexpectedly succeeded"),
            Err(error) => error,
        };
        assert!(matches!(error, PostgresError::Tls(TlsError::Handshake)));
    });
    server.join().unwrap();
}

#[test]
fn verify_full_rejects_a_certificate_from_an_untrusted_root() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server_tls = tls_configs(&["127.0.0.1"]);
    let untrusted_tls = tls_configs(&["127.0.0.1"]);
    let server_config = server_tls.server.clone();
    let server = std::thread::spawn(move || {
        let mut stream = accept_tls(&listener, server_config);
        let mut byte = [0u8; 1];
        let _ = stream.read(&mut byte);
    });

    let config = tls_config(port, untrusted_tls.client);
    let (sender, receiver) = std::sync::mpsc::sync_channel(1);
    Runtime::new().unwrap().block_on(64 * 1024, move |system| {
        let result = Connection::connect_in(
            system,
            &config,
            Deadline::after(system.now(), Duration::from_secs(5)),
            Gpa::process(),
        );
        sender
            .send(matches!(
                result,
                Err(PostgresError::Tls(TlsError::Handshake))
            ))
            .unwrap();
    });
    assert!(receiver.recv().unwrap());
    server.join().unwrap();
}

#[test]
fn stalled_tls_handshake_expires_in_the_tls_phase() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let tls = tls_configs(&["127.0.0.1"]);
    let server = std::thread::spawn(move || {
        let (mut socket, _) = listener.accept().unwrap();
        let mut request = [0u8; SSL_REQUEST.len()];
        socket.read_exact(&mut request).unwrap();
        assert_eq!(request, SSL_REQUEST);
        socket.write_all(b"S").unwrap();
        socket.flush().unwrap();
        std::thread::sleep(Duration::from_millis(750));
    });

    let config = tls_config(port, tls.client);
    Runtime::new().unwrap().block_on(64 * 1024, move |system| {
        let error = match Connection::connect_in(
            system,
            &config,
            Deadline::after(system.now(), Duration::from_millis(500)),
            Gpa::process(),
        ) {
            Ok(_) => panic!("stalled TLS handshake unexpectedly succeeded"),
            Err(error) => error,
        };
        assert!(matches!(
            error,
            PostgresError::Timeout(TimeoutPhase::TlsHandshake)
        ));
    });
    server.join().unwrap();
}

#[test]
fn query_deadline_poisoning_and_pre_io_expiry_are_distinct() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let tls = tls_configs(&["127.0.0.1"]);
    let server_config = tls.server.clone();
    let server = std::thread::spawn(move || {
        let mut stream = accept_tls(&listener, server_config);
        authenticate(&mut stream);
        // The already-expired request below must not reach the wire.
        expect_query(&mut stream, "SELECT pg_sleep");
        std::thread::sleep(Duration::from_millis(300));
    });

    let config = tls_config(port, tls.client);
    Runtime::new().unwrap().block_on(64 * 1024, move |system| {
        let mut connection = Connection::connect_in(
            system,
            &config,
            Deadline::after(system.now(), Duration::from_secs(5)),
            Gpa::process(),
        )
        .unwrap();

        let expired = connection
            .execute_in(
                system,
                "SELECT never_sent",
                Deadline::at(system.now()),
                Gpa::process(),
            )
            .unwrap_err();
        assert!(matches!(
            expired,
            PostgresError::Timeout(TimeoutPhase::Query)
        ));
        assert!(connection.is_reusable());

        let timeout = connection
            .execute_in(
                system,
                "SELECT pg_sleep",
                Deadline::after(system.now(), Duration::from_millis(100)),
                Gpa::process(),
            )
            .unwrap_err();
        assert!(matches!(
            timeout,
            PostgresError::Timeout(TimeoutPhase::Query)
        ));
        assert!(!connection.is_reusable());
    });
    server.join().unwrap();
}

#[test]
fn authentication_stall_expires_in_the_authentication_phase() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = std::thread::spawn(move || {
        let (mut socket, _) = listener.accept().unwrap();
        let mut len = [0u8; 4];
        socket.read_exact(&mut len).unwrap();
        let len = usize::try_from(i32::from_be_bytes(len)).unwrap();
        let mut startup = vec![0u8; len - 4];
        socket.read_exact(&mut startup).unwrap();
        std::thread::sleep(Duration::from_millis(300));
    });

    let config = Config::new_in(Gpa::process())
        .unwrap()
        .with_host("127.0.0.1")
        .unwrap()
        .with_port(port)
        .with_user("testuser")
        .unwrap();
    let (sender, receiver) = std::sync::mpsc::sync_channel(1);
    Runtime::new().unwrap().block_on(64 * 1024, move |system| {
        let pool = Pool::with_config_in(
            config,
            PoolConfig::default().with_max_connections(1),
            Gpa::process(),
        )
        .unwrap();
        let result = pool.try_acquire(
            system,
            Deadline::after(system.now(), Duration::from_millis(100)),
        );
        let is_auth_timeout = matches!(
            result,
            Err(PostgresError::Timeout(TimeoutPhase::Authentication))
        );
        let stats = pool.stats();
        sender
            .send((
                is_auth_timeout,
                stats.open,
                stats.connecting,
                stats.connect_attempts,
                stats.connect_failures,
            ))
            .unwrap();
    });

    let observed = receiver.recv().unwrap();
    assert_eq!(observed, (true, 0, 0, 1, 1));
    server.join().unwrap();
}

#[test]
fn buffered_tls_rows_cannot_outlive_the_stream_deadline() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let tls = tls_configs(&["127.0.0.1"]);
    let server_config = tls.server.clone();
    let server = std::thread::spawn(move || {
        let mut stream = accept_tls(&listener, server_config);
        authenticate(&mut stream);
        expect_query(&mut stream, "SELECT two_rows");

        let mut description = Vec::new();
        description.extend_from_slice(&1i16.to_be_bytes());
        description.extend_from_slice(b"num\0");
        description.extend_from_slice(&0i32.to_be_bytes());
        description.extend_from_slice(&0i16.to_be_bytes());
        description.extend_from_slice(&23i32.to_be_bytes());
        description.extend_from_slice(&4i16.to_be_bytes());
        description.extend_from_slice(&(-1i32).to_be_bytes());
        description.extend_from_slice(&0i16.to_be_bytes());

        let row = |value: &str| {
            let mut payload = Vec::new();
            payload.extend_from_slice(&1i16.to_be_bytes());
            payload.extend_from_slice(&i32::try_from(value.len()).unwrap().to_be_bytes());
            payload.extend_from_slice(value.as_bytes());
            payload
        };
        write_backend_message(&mut stream, b'T', &description);
        write_backend_message(&mut stream, b'D', &row("1"));
        write_backend_message(&mut stream, b'D', &row("2"));
        write_backend_message(&mut stream, b'C', b"SELECT 2\0");
        write_backend_message(&mut stream, b'Z', b"I");
        stream.flush().unwrap();
    });

    let config = tls_config(port, tls.client);
    let (sender, receiver) = std::sync::mpsc::sync_channel(1);
    Runtime::new().unwrap().block_on(64 * 1024, move |system| {
        let mut connection = Connection::connect_in(
            system,
            &config,
            Deadline::after(system.now(), Duration::from_secs(5)),
            Gpa::process(),
        )
        .unwrap();
        let stream_deadline = Deadline::after(system.now(), Duration::from_millis(100));
        let mut stream = connection
            .query_stream(system, "SELECT two_rows", stream_deadline)
            .unwrap();
        let first = stream.next_row(system).unwrap().unwrap().get::<i32>(0).unwrap();
        system.sleep(Duration::from_millis(150));
        let second_is_timeout = matches!(
            stream.next_row(system),
            Err(PostgresError::Timeout(TimeoutPhase::Query))
        );
        let terminal = stream.terminal_state();
        drop(stream);
        sender
            .send((first, second_is_timeout, terminal, connection.is_reusable()))
            .unwrap();
    });

    let (first, second_is_timeout, terminal, reusable) = receiver.recv().unwrap();
    assert_eq!(first, 1);
    assert!(second_is_timeout);
    assert_eq!(terminal, default_contract::TerminalState::Failed);
    assert!(!reusable);
    server.join().unwrap();
}
