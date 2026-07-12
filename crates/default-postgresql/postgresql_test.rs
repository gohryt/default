use std::{
    alloc::{AllocError, Allocator, Global, Layout},
    cell::Cell,
    io::{Read, Write},
    ptr::NonNull,
    rc::Rc,
};

use base64::{Engine, prelude::BASE64_STANDARD};
use default_memory::{FixedBufferAllocator, Gpa, TrackingAllocator};
#[cfg(target_os = "linux")]
use default_runner_linux::Runtime;
#[cfg(target_os = "windows")]
use default_runner_windows::Runtime;
use default_system::{Deadline, System};
use hmac::{Hmac, Mac};
use sha2::Sha256;

use crate::{
    Column, Config, Connection, DecodeError, Pool, PoolConfig, PostgresError, QueryResult, Result,
    SslMode, ToSql, TransactionStatus, connect_resolved, parse_data_row_in,
    proto::parse_error_response, trim_connection_buffer, validate_scram_iterations,
};

fn connect(system: &dyn System, config: Config<Gpa<'static>>) -> Result<Connection<Gpa<'static>>> {
    Connection::connect_in(system, &config, Deadline::NEVER, Gpa::process())
}

fn test_config(port: u16) -> Config<Gpa<'static>> {
    Config::new_in(Gpa::process())
        .unwrap()
        .with_host("127.0.0.1")
        .unwrap()
        .with_port(port)
        .with_user("testuser")
        .unwrap()
}

#[test]
fn connect_falls_back_after_early_address_timeout() {
    let first = "127.0.0.1:5432".parse().unwrap();
    let second = "127.0.0.2:5432".parse().unwrap();
    let addresses = [Some(first), Some(second)];
    let start = std::time::Instant::now();
    let deadline = Deadline::after(start, std::time::Duration::from_secs(1));
    let mut attempted = Vec::new();

    let connected = connect_resolved(
        &addresses,
        deadline,
        || start,
        |address, remaining| {
            assert!(remaining.is_some_and(|duration| !duration.is_zero()));
            attempted.push(address);
            if address == first {
                Err(std::io::Error::from(std::io::ErrorKind::TimedOut))
            } else {
                Ok(address)
            }
        },
    )
    .unwrap();

    assert_eq!(connected, second);
    assert_eq!(attempted, [first, second]);

    let error = connect_resolved(
        &[Some(first)],
        Deadline::NEVER,
        || start,
        |_address, remaining| {
            assert_eq!(remaining, None);
            Err::<std::net::SocketAddr, _>(std::io::Error::from(std::io::ErrorKind::TimedOut))
        },
    )
    .unwrap_err();
    assert!(matches!(
        error,
        PostgresError::System(error) if error.kind() == std::io::ErrorKind::TimedOut
    ));
}

fn execute<'conn, A: Allocator + Clone>(
    conn: &'conn mut Connection<A>,
    system: &dyn System,
    query: &str,
) -> Result<QueryResult<'conn, Gpa<'static>>> {
    conn.execute_in(system, query, Deadline::NEVER, Gpa::process())
}

fn execute_params<'conn, 'params, A: Allocator + Clone>(
    conn: &'conn mut Connection<A>,
    system: &dyn System,
    query: &str,
    params: &'params [&'params dyn ToSql],
) -> Result<QueryResult<'conn, Gpa<'static>>> {
    conn.execute_params_in(system, query, params, Deadline::NEVER, Gpa::process())
}

fn read_frontend_message(stream: &mut std::net::TcpStream) -> (u8, Vec<u8>) {
    let mut tag = [0u8; 1];
    let mut len = [0u8; 4];
    stream.read_exact(&mut tag).unwrap();
    stream.read_exact(&mut len).unwrap();
    let len = usize::try_from(i32::from_be_bytes(len)).unwrap();
    assert!(len >= 4);
    let mut payload = vec![0u8; len - 4];
    stream.read_exact(&mut payload).unwrap();
    (tag[0], payload)
}

fn write_backend_message(stream: &mut std::net::TcpStream, tag: u8, payload: &[u8]) {
    let len = i32::try_from(payload.len() + 4).unwrap();
    stream.write_all(&[tag]).unwrap();
    stream.write_all(&len.to_be_bytes()).unwrap();
    stream.write_all(payload).unwrap();
}

fn authenticate_test_connection(stream: &mut std::net::TcpStream) {
    let mut len = [0u8; 4];
    stream.read_exact(&mut len).unwrap();
    let len = usize::try_from(i32::from_be_bytes(len)).unwrap();
    let mut startup = vec![0u8; len - 4];
    stream.read_exact(&mut startup).unwrap();
    write_backend_message(stream, b'R', &0i32.to_be_bytes());
    write_backend_message(stream, b'Z', b"I");
    stream.flush().unwrap();
}

fn test_row_description() -> Vec<u8> {
    let mut payload = Vec::new();
    payload.extend_from_slice(&1i16.to_be_bytes());
    payload.extend_from_slice(b"num\0");
    payload.extend_from_slice(&0i32.to_be_bytes());
    payload.extend_from_slice(&0i16.to_be_bytes());
    payload.extend_from_slice(&23i32.to_be_bytes());
    payload.extend_from_slice(&4i16.to_be_bytes());
    payload.extend_from_slice(&(-1i32).to_be_bytes());
    payload.extend_from_slice(&0i16.to_be_bytes());
    payload
}

fn test_data_row(value: &str) -> Vec<u8> {
    let mut payload = Vec::new();
    payload.extend_from_slice(&1i16.to_be_bytes());
    payload.extend_from_slice(&i32::try_from(value.len()).unwrap().to_be_bytes());
    payload.extend_from_slice(value.as_bytes());
    payload
}

fn write_test_query_result(stream: &mut std::net::TcpStream, value: &str) {
    write_backend_message(stream, b'T', &test_row_description());
    write_backend_message(stream, b'D', &test_data_row(value));
    write_backend_message(stream, b'C', b"SELECT 1\0");
    write_backend_message(stream, b'Z', b"I");
    stream.flush().unwrap();
}

fn expect_simple_query(stream: &mut std::net::TcpStream, expected: &str) {
    let (tag, query) = read_frontend_message(stream);
    assert_eq!(tag, b'Q');
    assert_eq!(query.last(), Some(&0));
    assert_eq!(
        std::str::from_utf8(&query[..query.len() - 1]).unwrap(),
        expected
    );
}

fn write_command_ready(stream: &mut std::net::TcpStream, command: &str, status: u8) {
    let mut payload = command.as_bytes().to_vec();
    payload.push(0);
    write_backend_message(stream, b'C', &payload);
    write_backend_message(stream, b'Z', &[status]);
    stream.flush().unwrap();
}

fn read_next_backend_tag<A: Allocator>(conn: &mut Connection<A>, system: &dyn System) -> u8 {
    let mut payload = Vec::new_in(Gpa::process());
    let (result, (filled, cursor)) = {
        let network = conn
            .transport
            .network(system, Deadline::NEVER, crate::TimeoutPhase::Query);
        let mut reader = conn.reader.reader(&network, conn.transport.socket());
        let result = crate::read_single_message(&mut reader, &mut payload);
        (result, reader.state())
    };
    conn.reader.save_state(filled, cursor);
    result.unwrap().0
}

#[derive(Clone)]
struct ToggleAllocator {
    fail: Rc<Cell<bool>>,
}

unsafe impl Allocator for ToggleAllocator {
    fn allocate(&self, layout: Layout) -> std::result::Result<NonNull<[u8]>, AllocError> {
        if self.fail.get() {
            Err(AllocError)
        } else {
            Global.allocate(layout)
        }
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        unsafe { Global.deallocate(ptr, layout) }
    }
}

#[derive(Clone)]
struct FailAfterAllocator {
    remaining: Rc<Cell<Option<usize>>>,
}

unsafe impl Allocator for FailAfterAllocator {
    fn allocate(&self, layout: Layout) -> std::result::Result<NonNull<[u8]>, AllocError> {
        if let Some(remaining) = self.remaining.get() {
            if remaining == 0 {
                return Err(AllocError);
            }
            self.remaining.set(Some(remaining - 1));
        }
        Global.allocate(layout)
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        unsafe { Global.deallocate(ptr, layout) }
    }
}

#[derive(Clone, Copy)]
enum InvalidParameter {
    Short,
    Long,
    Error,
}

impl ToSql for InvalidParameter {
    fn type_oid(&self) -> i32 {
        17
    }

    fn encoded_len(&self) -> Option<usize> {
        Some(match self {
            Self::Short => 4,
            Self::Long => 2,
            Self::Error => 1,
        })
    }

    fn encode(&self, write: &mut dyn FnMut(&[u8]) -> std::io::Result<()>) -> std::io::Result<()> {
        match self {
            Self::Short | Self::Long => write(b"abc"),
            Self::Error => Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "custom parameter encoding failed",
            )),
        }
    }

    fn format_code(&self) -> i16 {
        1
    }
}

#[test]
fn connection_buffer_retention_is_best_effort_when_shrink_allocation_fails() {
    let fail = Rc::new(Cell::new(false));
    let allocator = ToggleAllocator { fail: fail.clone() };
    let mut buffer = Vec::new_in(allocator);
    buffer
        .try_reserve_exact(crate::MAX_CONNECTION_BUFFER_RETAIN + 1)
        .unwrap();
    buffer.resize(crate::MAX_CONNECTION_BUFFER_RETAIN + 1, 0);
    buffer.clear();

    fail.set(true);
    trim_connection_buffer(&mut buffer);
    assert!(buffer.capacity() > crate::MAX_CONNECTION_BUFFER_RETAIN);
}

#[test]
fn query_stream_allocation_failure_happens_before_the_query_is_sent() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server_thread = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        authenticate_test_connection(&mut stream);

        // The failed streaming query must never reach the wire. The first frontend
        // message is therefore the follow-up query issued after allocation recovers.
        let (tag, query) = read_frontend_message(&mut stream);
        assert_eq!(tag, b'Q');
        let query = std::str::from_utf8(&query).unwrap();
        assert!(query.contains("SELECT 2"));
        assert!(!query.contains("SELECT 1"));
        write_test_query_result(&mut stream, "2");
    });

    let runtime = Runtime::new().unwrap();
    let config = test_config(port);
    runtime.block_on(64 * 1024, move |system| {
        let fail = Rc::new(Cell::new(false));
        let allocator = ToggleAllocator { fail: fail.clone() };
        let mut conn = Connection::connect_in(system, &config, Deadline::NEVER, allocator).unwrap();

        fail.set(true);
        let error = match conn.query_stream(system, "SELECT 1", Deadline::NEVER) {
            Ok(_) => panic!("stream construction unexpectedly succeeded"),
            Err(error) => error,
        };
        assert!(matches!(
            error,
            crate::PostgresError::System(ref error)
                if error.kind() == std::io::ErrorKind::OutOfMemory
        ));

        fail.set(false);
        let result = execute(&mut conn, system, "SELECT 2").unwrap();
        assert_eq!(result.rows()[0].get::<i32>(0), Ok(2));
    });
    server_thread.join().unwrap();
}

#[test]
fn query_stream_decode_failure_is_terminal_instead_of_skipping_a_message() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server_thread = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        authenticate_test_connection(&mut stream);
        let (tag, query) = read_frontend_message(&mut stream);
        assert_eq!(tag, b'Q');
        assert!(std::str::from_utf8(&query).unwrap().contains("SELECT 1"));
        write_test_query_result(&mut stream, "1");
    });

    let runtime = Runtime::new().unwrap();
    let config = test_config(port);
    runtime.block_on(64 * 1024, move |system| {
        let fail = Rc::new(Cell::new(false));
        let allocator = ToggleAllocator { fail: fail.clone() };
        let mut conn = Connection::connect_in(system, &config, Deadline::NEVER, allocator).unwrap();
        // Keep wire buffering allocation-free so the injected failure lands while
        // materializing owned RowDescription metadata after the complete frame is read.
        conn.buf.try_reserve_exact(1024).unwrap();
        let mut stream = conn
            .query_stream(system, "SELECT 1", Deadline::NEVER)
            .unwrap();

        // RowDescription has been consumed when its owned column metadata allocation fails.
        fail.set(true);
        let error = match stream.next_row(system) {
            Ok(_) => panic!("stream decoding unexpectedly succeeded"),
            Err(error) => error,
        };
        assert!(matches!(
            error,
            crate::PostgresError::System(ref error)
                if error.kind() == std::io::ErrorKind::OutOfMemory
        ));
        assert!(!stream.machine.is_active());
        assert!(!stream.machine.is_complete());
        assert_eq!(stream.conn.transaction_status(), None);

        // A retry must not advance to DataRow with missing columns.
        fail.set(false);
        assert!(matches!(
            stream.next_row(system),
            Err(crate::PostgresError::Protocol(_))
        ));
        drop(stream);
        assert_eq!(conn.transaction_status(), None);
    });
    server_thread.join().unwrap();
}

#[test]
fn query_stream_wire_allocation_failure_after_header_is_terminal() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server_thread = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        authenticate_test_connection(&mut stream);
        let (tag, query) = read_frontend_message(&mut stream);
        assert_eq!(tag, b'Q');
        assert!(std::str::from_utf8(&query).unwrap().contains("SELECT 1"));
        write_test_query_result(&mut stream, "1");
    });

    let runtime = Runtime::new().unwrap();
    let config = test_config(port);
    runtime.block_on(64 * 1024, move |system| {
        let fail = Rc::new(Cell::new(false));
        let allocator = ToggleAllocator { fail: fail.clone() };
        let mut conn = Connection::connect_in(system, &config, Deadline::NEVER, allocator).unwrap();
        let mut stream = conn
            .query_stream(system, "SELECT 1", Deadline::NEVER)
            .unwrap();

        fail.set(true);
        let error = match stream.next_row(system) {
            Ok(_) => panic!("stream read unexpectedly succeeded"),
            Err(error) => error,
        };
        assert!(matches!(
            error,
            crate::PostgresError::System(ref error)
                if error.kind() == std::io::ErrorKind::OutOfMemory
        ));
        assert!(!stream.machine.is_active());
        assert!(!stream.machine.is_complete());
        assert_eq!(stream.conn.transaction_status(), None);
        drop(stream);
        assert_eq!(conn.transaction_status(), None);
    });
    server_thread.join().unwrap();
}

#[test]
fn copy_out_wire_allocation_failure_after_header_is_terminal() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server_thread = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        authenticate_test_connection(&mut stream);
        let (tag, query) = read_frontend_message(&mut stream);
        assert_eq!(tag, b'Q');
        assert!(std::str::from_utf8(&query).unwrap().contains("COPY"));
        write_backend_message(&mut stream, b'H', &[0, 0, 0]);
        write_backend_message(&mut stream, b'd', b"copy payload");
        write_backend_message(&mut stream, b'c', &[]);
        write_backend_message(&mut stream, b'C', b"COPY 1\0");
        write_backend_message(&mut stream, b'Z', b"I");
        stream.flush().unwrap();
    });

    let runtime = Runtime::new().unwrap();
    let config = test_config(port);
    runtime.block_on(64 * 1024, move |system| {
        let fail = Rc::new(Cell::new(false));
        let allocator = ToggleAllocator { fail: fail.clone() };
        let mut conn = Connection::connect_in(system, &config, Deadline::NEVER, allocator).unwrap();
        let mut stream = conn
            .copy_out_stream(system, "COPY data TO stdout", Deadline::NEVER)
            .unwrap();

        fail.set(true);
        let error = stream.next_chunk(system).unwrap_err();
        assert!(matches!(
            error,
            crate::PostgresError::System(ref error)
                if error.kind() == std::io::ErrorKind::OutOfMemory
        ));
        assert!(!stream.machine.is_active());
        assert!(!stream.machine.is_complete());
        assert_eq!(stream.conn.transaction_status(), None);
        drop(stream);
        assert_eq!(conn.transaction_status(), None);
    });
    server_thread.join().unwrap();
}

#[test]
fn pipeline_wire_allocation_failure_after_header_is_terminal() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server_thread = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        authenticate_test_connection(&mut stream);
        let (tag, query) = read_frontend_message(&mut stream);
        assert_eq!(tag, b'Q');
        assert!(std::str::from_utf8(&query).unwrap().contains("SELECT 1"));
        write_test_query_result(&mut stream, "1");
    });

    let runtime = Runtime::new().unwrap();
    let config = test_config(port);
    runtime.block_on(64 * 1024, move |system| {
        let fail = Rc::new(Cell::new(false));
        let allocator = ToggleAllocator { fail: fail.clone() };
        let mut conn = Connection::connect_in(system, &config, Deadline::NEVER, allocator).unwrap();
        let mut pipeline = conn.pipeline(Deadline::NEVER);
        pipeline.send(system, "SELECT 1").unwrap();

        fail.set(true);
        let error = match pipeline.read_next_in(system, Gpa::process()) {
            Ok(_) => panic!("pipeline read unexpectedly succeeded"),
            Err(error) => error,
        };
        assert!(matches!(
            error,
            crate::PostgresError::System(ref error)
                if error.kind() == std::io::ErrorKind::OutOfMemory
        ));
        assert_eq!(pipeline.pending(), 0);
        assert_eq!(pipeline.conn.transaction_status(), None);
        drop(pipeline);
        assert_eq!(conn.transaction_status(), None);
    });
    server_thread.join().unwrap();
}

#[test]
fn pipeline_result_allocation_failure_after_ready_preserves_connection() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server_thread = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        authenticate_test_connection(&mut stream);
        expect_simple_query(&mut stream, "SELECT 1");
        write_test_query_result(&mut stream, "1");
        expect_simple_query(&mut stream, "SELECT 2");
        write_test_query_result(&mut stream, "2");
    });

    let runtime = Runtime::new().unwrap();
    let config = test_config(port);
    runtime.block_on(64 * 1024, move |system| {
        let mut conn = connect(system, config).unwrap();
        let mut pipeline = conn.pipeline(Deadline::NEVER);
        pipeline.send(system, "SELECT 1").unwrap();

        let fail = Rc::new(Cell::new(true));
        let allocator = ToggleAllocator { fail };
        let error = match pipeline.read_next_in(system, allocator) {
            Ok(_) => panic!("pipeline result allocation unexpectedly succeeded"),
            Err(error) => error,
        };
        assert!(matches!(
            error,
            crate::PostgresError::System(ref error)
                if error.kind() == std::io::ErrorKind::OutOfMemory
        ));
        assert_eq!(pipeline.pending(), 0);
        assert_eq!(
            pipeline.conn.transaction_status(),
            Some(TransactionStatus::Idle)
        );
        drop(pipeline);
        assert!(conn.is_reusable());

        let result = execute(&mut conn, system, "SELECT 2").unwrap();
        assert_eq!(result.rows()[0].get::<i32>(0), Ok(2));
    });
    server_thread.join().unwrap();
}

#[test]
fn scram_iteration_budget_rejects_zero_and_excessive_work() {
    assert!(validate_scram_iterations(0).is_err());
    assert_eq!(validate_scram_iterations(4096).unwrap(), 4096);
    assert!(validate_scram_iterations(crate::MAX_SCRAM_ITERATIONS + 1).is_err());
}

#[test]
fn ready_for_query_rejects_missing_unknown_and_trailing_status_bytes() {
    assert!(crate::proto::parse_backend_message(b'Z', b"").is_err());
    assert!(crate::proto::parse_backend_message(b'Z', b"X").is_err());
    assert!(crate::proto::parse_backend_message(b'Z', b"II").is_err());
    assert!(crate::proto::parse_backend_message(b'Z', b"I").is_ok());
}

#[test]
fn asynchronous_parameter_status_is_strictly_validated() {
    assert!(crate::proto::parse_backend_message(b'S', b"client_encoding\0UTF8\0").is_ok());
    assert!(crate::proto::parse_backend_message(b'S', b"client_encoding").is_err());
    assert!(crate::proto::parse_backend_message(b'S', b"client_encoding\0UTF8").is_err());
    assert!(crate::proto::parse_backend_message(b'S', b"client_encoding\0UTF8\0trailing").is_err());
}

#[test]
fn connection_retains_ready_for_query_transaction_status() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server_thread = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        authenticate_test_connection(&mut stream);

        let (_, query) = read_frontend_message(&mut stream);
        assert!(String::from_utf8_lossy(&query).contains("BEGIN"));
        write_backend_message(&mut stream, b'C', b"BEGIN\0");
        write_backend_message(&mut stream, b'Z', b"T");
        stream.flush().unwrap();

        let (_, query) = read_frontend_message(&mut stream);
        assert!(String::from_utf8_lossy(&query).contains("BROKEN"));
        write_backend_message(
            &mut stream,
            b'E',
            b"SERROR\0C42601\0Msynthetic statement failure\0\0",
        );
        write_backend_message(&mut stream, b'Z', b"E");
        stream.flush().unwrap();

        let (_, query) = read_frontend_message(&mut stream);
        assert!(String::from_utf8_lossy(&query).contains("ROLLBACK"));
        write_backend_message(&mut stream, b'C', b"ROLLBACK\0");
        write_backend_message(&mut stream, b'Z', b"I");
        stream.flush().unwrap();
    });

    let runtime = Runtime::new().unwrap();
    let config = test_config(port);
    runtime.block_on(64 * 1024, move |system| {
        let mut conn = connect(system, config).unwrap();
        assert_eq!(conn.transaction_status(), Some(TransactionStatus::Idle));
        assert!(conn.is_reusable());

        drop(execute(&mut conn, system, "BEGIN").unwrap());
        assert_eq!(
            conn.transaction_status(),
            Some(TransactionStatus::InTransaction)
        );
        assert!(!conn.is_reusable());

        assert!(execute(&mut conn, system, "BROKEN").is_err());
        assert_eq!(
            conn.transaction_status(),
            Some(TransactionStatus::FailedTransaction)
        );
        assert!(!conn.is_reusable());

        drop(execute(&mut conn, system, "ROLLBACK").unwrap());
        assert_eq!(conn.transaction_status(), Some(TransactionStatus::Idle));
        assert!(conn.is_reusable());
    });
    server_thread.join().unwrap();
}

#[test]
fn typed_transaction_commits_only_after_idle_boundary() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server_thread = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        authenticate_test_connection(&mut stream);

        expect_simple_query(&mut stream, "BEGIN");
        write_command_ready(&mut stream, "BEGIN", b'T');
        expect_simple_query(&mut stream, "INSERT INTO test VALUES (1)");
        write_command_ready(&mut stream, "INSERT 0 1", b'T');
        expect_simple_query(&mut stream, "COMMIT");
        write_command_ready(&mut stream, "COMMIT", b'I');
    });

    Runtime::new().unwrap().block_on(64 * 1024, move |system| {
        let mut conn = connect(system, test_config(port)).unwrap();
        let mut transaction = conn.transaction(system, Deadline::NEVER).unwrap();
        assert_eq!(transaction.status(), Some(TransactionStatus::InTransaction));
        let result = transaction
            .execute_in(system, "INSERT INTO test VALUES (1)", Gpa::process())
            .unwrap();
        assert_eq!(result.command_tag(), "INSERT 0 1");
        drop(result);
        transaction.commit(system).unwrap();
        assert!(conn.is_reusable());
    });
    server_thread.join().unwrap();
}

#[test]
fn typed_transaction_error_can_be_rolled_back() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server_thread = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        authenticate_test_connection(&mut stream);

        expect_simple_query(&mut stream, "BEGIN");
        write_command_ready(&mut stream, "BEGIN", b'T');
        expect_simple_query(&mut stream, "BROKEN");
        write_backend_message(
            &mut stream,
            b'E',
            b"SERROR\0C42601\0Msynthetic statement failure\0\0",
        );
        write_backend_message(&mut stream, b'Z', b"E");
        stream.flush().unwrap();
        expect_simple_query(&mut stream, "ROLLBACK");
        write_command_ready(&mut stream, "ROLLBACK", b'I');
    });

    Runtime::new().unwrap().block_on(64 * 1024, move |system| {
        let mut conn = connect(system, test_config(port)).unwrap();
        let mut transaction = conn.transaction(system, Deadline::NEVER).unwrap();
        assert!(transaction.execute_in(system, "BROKEN", Gpa::process()).is_err());
        assert_eq!(
            transaction.status(),
            Some(TransactionStatus::FailedTransaction)
        );
        assert!(transaction.execute_in(system, "SELECT 1", Gpa::process()).is_err());
        transaction.rollback(system).unwrap();
        assert!(conn.is_reusable());
    });
    server_thread.join().unwrap();
}

#[test]
fn commit_of_failed_transaction_reports_rollback_but_preserves_connection() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server_thread = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        authenticate_test_connection(&mut stream);

        expect_simple_query(&mut stream, "BEGIN");
        write_command_ready(&mut stream, "BEGIN", b'T');
        expect_simple_query(&mut stream, "BROKEN");
        write_backend_message(
            &mut stream,
            b'E',
            b"SERROR\0C42601\0Msynthetic statement failure\0\0",
        );
        write_backend_message(&mut stream, b'Z', b"E");
        stream.flush().unwrap();
        expect_simple_query(&mut stream, "COMMIT");
        write_command_ready(&mut stream, "ROLLBACK", b'I');
    });

    Runtime::new().unwrap().block_on(64 * 1024, move |system| {
        let mut conn = connect(system, test_config(port)).unwrap();
        let mut transaction = conn.transaction(system, Deadline::NEVER).unwrap();
        assert!(transaction.execute_in(system, "BROKEN", Gpa::process()).is_err());
        let error = transaction.commit(system).unwrap_err();
        assert!(error.to_string().contains("completed as ROLLBACK"));
        assert!(conn.is_reusable());
    });
    server_thread.join().unwrap();
}

#[test]
fn dropping_typed_transaction_performs_no_io_and_poisons_connection() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let (check_tx, check_rx) = std::sync::mpsc::channel();
    let (checked_tx, checked_rx) = std::sync::mpsc::channel();
    let server_thread = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        authenticate_test_connection(&mut stream);
        expect_simple_query(&mut stream, "BEGIN");
        write_command_ready(&mut stream, "BEGIN", b'T');

        check_rx.recv().unwrap();
        stream
            .set_read_timeout(Some(std::time::Duration::from_millis(250)))
            .unwrap();
        let mut byte = [0u8; 1];
        match stream.read(&mut byte) {
            Err(error)
                if matches!(
                    error.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) => {}
            result => panic!("Transaction Drop unexpectedly wrote to the socket: {result:?}"),
        }
        checked_tx.send(()).unwrap();
    });

    Runtime::new().unwrap().block_on(64 * 1024, move |system| {
        let mut conn = connect(system, test_config(port)).unwrap();
        let transaction = conn.transaction(system, Deadline::NEVER).unwrap();
        drop(transaction);
        assert_eq!(conn.transaction_status(), None);
        check_tx.send(()).unwrap();
        checked_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .unwrap();
    });
    server_thread.join().unwrap();
}

#[test]
fn bounded_pool_reuses_idle_connection_and_sheds_at_capacity() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server_thread = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        authenticate_test_connection(&mut stream);
        expect_simple_query(&mut stream, "SELECT 1");
        write_test_query_result(&mut stream, "1");
        expect_simple_query(&mut stream, "SELECT 2");
        write_test_query_result(&mut stream, "2");
    });

    Runtime::new().unwrap().block_on(64 * 1024, move |system| {
        let pool = Pool::with_config_in(
            test_config(port),
            PoolConfig::default().with_max_connections(1),
            Gpa::process(),
        )
        .unwrap();
        let mut first = pool.try_acquire(system, Deadline::NEVER).unwrap().unwrap();
        assert!(pool.try_acquire(system, Deadline::NEVER).unwrap().is_none());
        assert_eq!(
            first
                .connection_mut()
                .execute_in(system, "SELECT 1", Deadline::NEVER, Gpa::process())
                .unwrap()
                .rows()[0]
                .get::<i32>(0),
            Ok(1)
        );
        drop(first);

        let stats = pool.stats();
        assert_eq!((stats.open, stats.idle, stats.leased), (1, 1, 0));
        assert_eq!(stats.acquire_exhaustions, 1);
        assert_eq!(stats.connect_attempts, 1);
        assert_eq!(stats.returned_leases, 1);

        let mut second = pool.try_acquire(system, Deadline::NEVER).unwrap().unwrap();
        assert_eq!(
            second
                .connection_mut()
                .execute_in(system, "SELECT 2", Deadline::NEVER, Gpa::process())
                .unwrap()
                .rows()[0]
                .get::<i32>(0),
            Ok(2)
        );
        second.abort();
        let stats = pool.stats();
        assert_eq!((stats.open, stats.idle, stats.leased), (0, 0, 0));
        assert_eq!(stats.discarded_leases, 1);
    });
    server_thread.join().unwrap();
}

#[test]
fn pool_discards_open_transaction_and_connects_a_replacement() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server_thread = std::thread::spawn(move || {
        let (mut first, _) = listener.accept().unwrap();
        authenticate_test_connection(&mut first);
        expect_simple_query(&mut first, "BEGIN");
        write_command_ready(&mut first, "BEGIN", b'T');

        let (mut replacement, _) = listener.accept().unwrap();
        authenticate_test_connection(&mut replacement);
        expect_simple_query(&mut replacement, "SELECT 2");
        write_test_query_result(&mut replacement, "2");
    });

    Runtime::new().unwrap().block_on(64 * 1024, move |system| {
        let pool = Pool::with_config_in(
            test_config(port),
            PoolConfig::default().with_max_connections(1),
            Gpa::process(),
        )
        .unwrap();
        let mut first = pool.try_acquire(system, Deadline::NEVER).unwrap().unwrap();
        let transaction = first
            .connection_mut()
            .transaction(system, Deadline::NEVER)
            .unwrap();
        drop(transaction);
        drop(first);
        assert_eq!(pool.stats().discarded_leases, 1);

        let mut replacement = pool.try_acquire(system, Deadline::NEVER).unwrap().unwrap();
        assert_eq!(
            replacement
                .connection_mut()
                .execute_in(system, "SELECT 2", Deadline::NEVER, Gpa::process())
                .unwrap()
                .rows()[0]
                .get::<i32>(0),
            Ok(2)
        );
        replacement.abort();
        assert_eq!(pool.stats().connect_attempts, 2);
    });
    server_thread.join().unwrap();
}

#[test]
fn pool_connect_failure_releases_reserved_capacity() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);

    Runtime::new().unwrap().block_on(64 * 1024, move |system| {
        let pool = Pool::with_config_in(
            test_config(port),
            PoolConfig::default().with_max_connections(1),
            Gpa::process(),
        )
        .unwrap();
        assert!(pool.try_acquire(system, Deadline::NEVER).is_err());
        let stats = pool.stats();
        assert_eq!(
            (stats.open, stats.idle, stats.leased, stats.connecting),
            (0, 0, 0, 0)
        );
        assert_eq!((stats.connect_attempts, stats.connect_failures), (1, 1));

        // The failed reservation did not consume the sole slot permanently.
        assert!(pool.try_acquire(system, Deadline::NEVER).is_err());
        let stats = pool.stats();
        assert_eq!((stats.connect_attempts, stats.connect_failures), (2, 2));
    });
}

#[test]
fn pool_lease_release_is_allocation_free_after_construction() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server_thread = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        authenticate_test_connection(&mut stream);
    });

    Runtime::new().unwrap().block_on(64 * 1024, move |system| {
        let fail = Rc::new(Cell::new(false));
        let allocator = ToggleAllocator { fail: fail.clone() };
        let config = Config::new_in(allocator.clone())
            .unwrap()
            .with_host("127.0.0.1")
            .unwrap()
            .with_port(port)
            .with_user("testuser")
            .unwrap();
        let pool = Pool::with_config_in(
            config,
            PoolConfig::default().with_max_connections(1),
            allocator,
        )
        .unwrap();
        let lease = pool.try_acquire(system, Deadline::NEVER).unwrap().unwrap();

        fail.set(true);
        drop(lease);
        assert_eq!((pool.stats().open, pool.stats().idle), (1, 1));
        pool.clear_idle();
        assert_eq!(pool.stats().open, 0);
    });
    server_thread.join().unwrap();
}

#[test]
fn pool_connections_use_the_pool_allocator_not_the_config_allocator() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server_thread = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        authenticate_test_connection(&mut stream);
    });

    Runtime::new().unwrap().block_on(64 * 1024, move |system| {
        let config_fail = Rc::new(Cell::new(false));
        let config_allocator = ToggleAllocator {
            fail: config_fail.clone(),
        };
        let config = Config::new_in(config_allocator)
            .unwrap()
            .with_host("127.0.0.1")
            .unwrap()
            .with_port(port)
            .with_user("testuser")
            .unwrap();

        let pool_allocator = ToggleAllocator {
            fail: Rc::new(Cell::new(false)),
        };
        let pool = Pool::with_config_in(
            config,
            PoolConfig::default().with_max_connections(1),
            pool_allocator,
        )
        .unwrap();

        config_fail.set(true);
        let lease = pool.try_acquire(system, Deadline::NEVER).unwrap().unwrap();
        assert_eq!(
            lease.connection().transaction_status(),
            Some(TransactionStatus::Idle)
        );
    });
    server_thread.join().unwrap();
}

#[test]
fn shared_pool_constructors_are_send_sync() {
    // Shared pools require a Send+Sync allocator. ProcessHeap is the explicit process-wide root;
    // worker-local Gpa is !Send and stays on the Worker path.
    let heap = default_memory::ProcessHeap::new();
    let pool = Pool::shared_in(
        Config::new_in(heap).unwrap(),
        PoolConfig::default().with_max_connections(1),
        heap,
    )
    .unwrap();
    let _ = pool.clone();
    fn assert_send_sync<T: Send + Sync>(_: &T) {}
    assert_send_sync(&pool);
    let _ = Pool::worker_in(
        Config::new_in(Gpa::process()).unwrap(),
        PoolConfig::default(),
        Gpa::process(),
    )
    .unwrap();
}

#[test]
fn dropping_row_stream_performs_no_io_and_poisons_connection() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server_thread = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        authenticate_test_connection(&mut stream);
        let (tag, _) = read_frontend_message(&mut stream);
        assert_eq!(tag, b'Q');

        write_backend_message(&mut stream, b'T', &test_row_description());
        write_backend_message(&mut stream, b'D', &test_data_row("1"));
        write_backend_message(&mut stream, b'D', &test_data_row("2"));
        write_backend_message(&mut stream, b'C', b"SELECT 2\0");
        write_backend_message(&mut stream, b'Z', b"I");
        write_backend_message(&mut stream, b'S', b"application_name\0test\0");
        stream.flush().unwrap();
    });

    let runtime = Runtime::new().unwrap();
    let config = test_config(port);
    runtime.block_on(64 * 1024, move |system| {
        let mut conn = connect(system, config).unwrap();
        let mut rows = conn
            .query_stream(system, "SELECT two rows", Deadline::NEVER)
            .unwrap();
        let row = rows.next_row(system).unwrap().unwrap();
        assert_eq!(row.get::<i32>(0), Ok(1));
        drop(row);
        drop(rows);

        assert_eq!(conn.transaction_status(), None);
        assert_eq!(read_next_backend_tag(&mut conn, system), b'D');
    });
    server_thread.join().unwrap();
}

#[test]
fn dropping_copy_out_performs_no_io_and_poisons_connection() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server_thread = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        authenticate_test_connection(&mut stream);
        let (tag, _) = read_frontend_message(&mut stream);
        assert_eq!(tag, b'Q');

        write_backend_message(&mut stream, b'H', &[0, 0, 0]);
        write_backend_message(&mut stream, b'd', b"first");
        write_backend_message(&mut stream, b'd', b"second");
        write_backend_message(&mut stream, b'c', &[]);
        write_backend_message(&mut stream, b'C', b"COPY 2\0");
        write_backend_message(&mut stream, b'Z', b"I");
        write_backend_message(&mut stream, b'S', b"application_name\0test\0");
        stream.flush().unwrap();
    });

    let runtime = Runtime::new().unwrap();
    let config = test_config(port);
    runtime.block_on(64 * 1024, move |system| {
        let mut conn = connect(system, config).unwrap();
        let mut copy = conn
            .copy_out_stream(system, "COPY data TO stdout", Deadline::NEVER)
            .unwrap();
        assert_eq!(copy.next_chunk(system).unwrap(), Some(b"first".as_slice()));
        drop(copy);

        assert_eq!(conn.transaction_status(), None);
        assert_eq!(read_next_backend_tag(&mut conn, system), b'd');
    });
    server_thread.join().unwrap();
}

#[test]
fn dropping_pipeline_performs_no_io_and_poisons_connection() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server_thread = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        authenticate_test_connection(&mut stream);
        let (tag, _) = read_frontend_message(&mut stream);
        assert_eq!(tag, b'Q');

        write_test_query_result(&mut stream, "1");
        write_backend_message(&mut stream, b'S', b"application_name\0test\0");
        stream.flush().unwrap();
    });

    let runtime = Runtime::new().unwrap();
    let config = test_config(port);
    runtime.block_on(64 * 1024, move |system| {
        let mut conn = connect(system, config).unwrap();
        let mut pipeline = conn.pipeline(Deadline::NEVER);
        pipeline.send(system, "SELECT 1").unwrap();
        drop(pipeline);

        assert_eq!(conn.transaction_status(), None);
        assert_eq!(read_next_backend_tag(&mut conn, system), b'T');
    });
    server_thread.join().unwrap();
}

#[test]
fn dropping_copy_in_neither_reads_ready_nor_writes_copy_fail() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let (check_tx, check_rx) = std::sync::mpsc::channel();
    let (checked_tx, checked_rx) = std::sync::mpsc::channel();
    let server_thread = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        authenticate_test_connection(&mut stream);
        let (tag, _) = read_frontend_message(&mut stream);
        assert_eq!(tag, b'Q');

        write_backend_message(&mut stream, b'G', &[0, 0, 0]);
        write_backend_message(&mut stream, b'Z', b"I");
        write_backend_message(&mut stream, b'S', b"application_name\0test\0");
        stream.flush().unwrap();

        check_rx.recv().unwrap();
        stream
            .set_read_timeout(Some(std::time::Duration::from_millis(250)))
            .unwrap();
        let mut byte = [0u8; 1];
        match stream.read(&mut byte) {
            Err(error)
                if matches!(
                    error.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) => {}
            result => panic!("COPY IN Drop unexpectedly wrote to the socket: {result:?}"),
        }
        checked_tx.send(()).unwrap();
    });

    let runtime = Runtime::new().unwrap();
    let config = test_config(port);
    runtime.block_on(64 * 1024, move |system| {
        let mut conn = connect(system, config).unwrap();
        let copy = conn
            .copy_in_writer(system, "COPY data FROM stdin", Deadline::NEVER)
            .unwrap();
        drop(copy);

        assert_eq!(conn.transaction_status(), None);
        assert_eq!(read_next_backend_tag(&mut conn, system), b'Z');
        check_tx.send(()).unwrap();
        checked_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .unwrap();
    });
    server_thread.join().unwrap();
}

#[test]
fn copy_startup_ignores_valid_asynchronous_backend_messages() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server_thread = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        authenticate_test_connection(&mut stream);
        expect_simple_query(&mut stream, "COPY data FROM STDIN");

        write_backend_message(
            &mut stream,
            b'N',
            b"SNOTICE\0C00000\0Masynchronous notice\0\0",
        );
        let mut notification = 17i32.to_be_bytes().to_vec();
        notification.extend_from_slice(b"stage17\0payload\0");
        write_backend_message(&mut stream, b'A', &notification);
        write_backend_message(&mut stream, b'S', b"application_name\0stage17\0");
        write_backend_message(&mut stream, b'G', &[0, 0, 0]);
        stream.flush().unwrap();
    });

    Runtime::new().unwrap().block_on(64 * 1024, move |system| {
        let mut connection = connect(system, test_config(port)).unwrap();
        let writer = connection
            .copy_in_writer(
                system,
                "COPY data FROM STDIN",
                Deadline::after(system.now(), std::time::Duration::from_secs(5)),
            )
            .unwrap();
        writer.abort();
        assert_eq!(connection.transaction_status(), None);
    });
    server_thread.join().unwrap();
}

#[test]
fn config_parses_credentials_defaults_and_percent_encoding() {
    let cfg = Config::from_str_in(
        "postgresql://user:password@host:5432/dbname",
        Gpa::process(),
    )
    .unwrap();
    assert_eq!(cfg.user(), "user");
    assert_eq!(cfg.password(), Some("password"));
    assert_eq!(cfg.host(), "host");
    assert_eq!(cfg.port(), 5432);
    assert_eq!(cfg.database(), Some("dbname"));

    let cfg = Config::from_str_in(
        "postgresql://user%20name:pass%40word@host:5432/db%20name",
        Gpa::process(),
    )
    .unwrap();
    assert_eq!(cfg.user(), "user name");
    assert_eq!(cfg.password(), Some("pass@word"));
    assert_eq!(cfg.host(), "host");
    assert_eq!(cfg.port(), 5432);
    assert_eq!(cfg.database(), Some("db name"));

    let cfg = Config::from_str_in("postgres://postgres@127.0.0.1/", Gpa::process()).unwrap();
    assert_eq!(cfg.user(), "postgres");
    assert_eq!(cfg.password(), None);
    assert_eq!(cfg.host(), "127.0.0.1");
    assert_eq!(cfg.port(), 5432);
    assert_eq!(cfg.database(), None);

    let plaintext = Config::from_str_in(
        "postgres://postgres@localhost/db?sslmode=disable",
        Gpa::process(),
    )
    .unwrap();
    assert_eq!(plaintext.ssl_mode(), SslMode::Disable);

    let tls = Config::from_str_in(
        "postgres://postgres@localhost/db?sslmode=verify-full",
        Gpa::process(),
    )
    .unwrap();
    assert_eq!(tls.ssl_mode(), SslMode::VerifyFull);

    let ipv6 = Config::from_str_in(
        "postgresql://postgres@[::1]/db?sslmode=verify-full",
        Gpa::process(),
    )
    .unwrap();
    assert_eq!(ipv6.host(), "::1");
    assert!(crate::tls::new_connection(ipv6.host(), crate::default_tls_config()).is_ok());

    let bracketed = Config::new_in(Gpa::process())
        .unwrap()
        .with_host("[::1]")
        .unwrap();
    assert_eq!(bracketed.host(), "::1");

    for sslmode in ["prefer", "allow", "require", "verify-ca"] {
        let url = format!("postgres://postgres@localhost/db?sslmode={sslmode}");
        let error = Config::from_str_in(&url, Gpa::process()).unwrap_err();
        assert!(error.to_string().contains("unsupported PostgreSQL sslmode"));
    }
    for url in [
        "postgres://postgres@localhost/db?sslmode=disable&sslmode=verify-full",
        "postgres://postgres@localhost/db?sslmode=verify-full&sslmode=verify-full",
    ] {
        let error = Config::from_str_in(url, Gpa::process()).unwrap_err();
        assert!(error.to_string().contains("duplicate sslmode"));
    }

    assert!(Config::from_str_in("postgres://%FF@localhost/db", Gpa::process()).is_err());
}

#[test]
fn config_construction_reports_allocator_exhaustion() {
    let mut storage = [];
    let fixed = FixedBufferAllocator::new(&mut storage);
    assert!(Config::new_in(&fixed).is_err());
    assert!(Config::from_str_in("postgres://user@localhost/db", &fixed).is_err());
}

#[test]
fn config_debug_redacts_password() {
    let config = Config::from_str_in(
        "postgres://user:super-secret@localhost/database",
        Gpa::process(),
    )
    .unwrap();
    let debug = format!("{config:?}");
    assert!(debug.contains("[REDACTED]"));
    assert!(!debug.contains("super-secret"));
}

#[test]
fn error_response_preserves_severity_code_and_message() {
    let mut payload = Vec::new();
    payload.push(b'S');
    payload.extend_from_slice(b"ERROR\0");
    payload.push(b'C');
    payload.extend_from_slice(b"42P01\0");
    payload.push(b'M');
    payload.extend_from_slice(b"relation \"foo\" does not exist\0");
    payload.push(0);

    let err_msg = parse_error_response(&payload);
    assert_eq!(err_msg.severity(), "ERROR");
    assert_eq!(err_msg.code(), "42P01");
    assert_eq!(err_msg.message(), "relation \"foo\" does not exist");
}

#[test]
fn postgres_error_remains_compact_and_inline() {
    assert!(std::mem::size_of::<crate::ServerError>() <= 128);
    assert!(std::mem::size_of::<crate::PostgresError>() <= 128);
}

#[test]
fn row_description_decodes_column_metadata() {
    let mut payload = Vec::new();
    payload.extend_from_slice(&2i16.to_be_bytes());

    payload.extend_from_slice(b"id\0");
    payload.extend_from_slice(&0i32.to_be_bytes());
    payload.extend_from_slice(&0i16.to_be_bytes());
    payload.extend_from_slice(&23i32.to_be_bytes());
    payload.extend_from_slice(&4i16.to_be_bytes());
    payload.extend_from_slice(&(-1i32).to_be_bytes());
    payload.extend_from_slice(&0i16.to_be_bytes());

    payload.extend_from_slice(b"name\0");
    payload.extend_from_slice(&0i32.to_be_bytes());
    payload.extend_from_slice(&0i16.to_be_bytes());
    payload.extend_from_slice(&25i32.to_be_bytes());
    payload.extend_from_slice(&(-1i16).to_be_bytes());
    payload.extend_from_slice(&(-1i32).to_be_bytes());
    payload.extend_from_slice(&0i16.to_be_bytes());

    let cols = crate::proto::parse_row_description_in(&payload, Gpa::process()).unwrap();
    drop(payload);
    assert_eq!(cols.len(), 2);
    assert_eq!(cols[0].name(), "id");
    assert_eq!(cols[0].type_oid(), 23);
    assert_eq!(cols[0].format_code(), 0);
    assert_eq!(cols[1].name(), "name");
    assert_eq!(cols[1].type_oid(), 25);
    assert_eq!(cols[1].format_code(), 0);
}

#[test]
fn malformed_signed_lengths_are_rejected_before_allocation() {
    assert!(super::decode_message_length((-1i32).to_be_bytes()).is_err());
    let oversized = i32::try_from(crate::MAX_WIRE_MESSAGE_SIZE + 1).unwrap();
    assert!(super::decode_message_length(oversized.to_be_bytes()).is_err());
    assert!(
        crate::proto::parse_row_description_in(&(-1i16).to_be_bytes(), Gpa::process()).is_err()
    );
    assert!(crate::proto::parse_data_row_in(&(-1i16).to_be_bytes(), Gpa::process()).is_err());

    let mut invalid_value = Vec::new();
    invalid_value.extend_from_slice(&1i16.to_be_bytes());
    invalid_value.extend_from_slice(&(-2i32).to_be_bytes());
    assert!(crate::proto::parse_data_row_in(&invalid_value, Gpa::process()).is_err());
}

#[test]
fn data_row_decodes_values_nulls_and_named_lookups() {
    let mut cols_vec = Vec::new_in(Gpa::process());
    cols_vec.push(Column {
        name: default_contract::String::from_str_in("id", Gpa::process()),
        type_oid: 23,
        format: 0,
    });
    cols_vec.push(Column {
        name: default_contract::String::from_str_in("name", Gpa::process()),
        type_oid: 25,
        format: 0,
    });
    let columns = Rc::new_in(cols_vec, Gpa::process());

    let mut payload = Vec::new();
    payload.extend_from_slice(&2i16.to_be_bytes());

    payload.extend_from_slice(&2i32.to_be_bytes());
    payload.extend_from_slice(b"42");

    payload.extend_from_slice(&(-1i32).to_be_bytes());

    let row = parse_data_row_in(&payload, columns, Gpa::process()).unwrap();
    assert_eq!(row.len(), 2);
    assert_eq!(row.get::<&str>(0), Ok("42"));
    assert_eq!(row.get::<&str>(1), Err(DecodeError::Null));
    assert_eq!(row.get_by_name::<&str>("id"), Ok("42"));
    let owned: default_contract::String<Gpa<'static>> =
        row.get_by_name_in("id", Gpa::process()).unwrap();
    assert_eq!(owned, "42");
    assert_eq!(row.get_by_name::<&str>("name"), Err(DecodeError::Null));
    assert_eq!(
        row.get_by_name::<&str>("missing"),
        Err(DecodeError::ColumnNotFound)
    );
}

#[test]
fn scram_sha256_authenticates_then_executes_a_query() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();

    let server_thread = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();

        // 1. Read StartupMessage
        let mut len_buf = [0u8; 4];
        stream.read_exact(&mut len_buf).unwrap();
        let len = i32::from_be_bytes(len_buf) as usize;
        let mut payload = vec![0u8; len - 4];
        stream.read_exact(&mut payload).unwrap();
        let payload_str = String::from_utf8_lossy(&payload);
        assert!(payload_str.contains("user"));
        assert!(payload_str.contains("testuser"));

        // 2. Send AuthenticationSASL 'R' (auth_type 10) with mechanism SCRAM-SHA-256
        let mut auth_msg = Vec::new();
        auth_msg.push(b'R');
        let mech = b"SCRAM-SHA-256\0\0";
        let msg_len = 4 + 4 + mech.len();
        auth_msg.extend_from_slice(&(msg_len as i32).to_be_bytes());
        auth_msg.extend_from_slice(&10i32.to_be_bytes());
        auth_msg.extend_from_slice(mech);
        stream.write_all(&auth_msg).unwrap();
        stream.flush().unwrap();

        // 3. Read SASLInitialResponse 'p'
        let mut tag_buf = [0u8; 1];
        stream.read_exact(&mut tag_buf).unwrap();
        assert_eq!(tag_buf[0], b'p');
        stream.read_exact(&mut len_buf).unwrap();
        let init_len = i32::from_be_bytes(len_buf) as usize;
        let mut init_payload = vec![0u8; init_len - 4];
        stream.read_exact(&mut init_payload).unwrap();

        let mech_len = init_payload.iter().position(|&b| b == 0).unwrap();
        assert_eq!(&init_payload[..mech_len], b"SCRAM-SHA-256");
        let client_first_len = i32::from_be_bytes([
            init_payload[mech_len + 1],
            init_payload[mech_len + 2],
            init_payload[mech_len + 3],
            init_payload[mech_len + 4],
        ]) as usize;
        let client_first_message =
            String::from_utf8_lossy(&init_payload[mech_len + 5..mech_len + 5 + client_first_len])
                .into_owned();

        let mut client_nonce = String::new();
        for part in client_first_message.split(',') {
            if let Some(nonce) = part.strip_prefix("r=") {
                client_nonce = nonce.to_string();
            }
        }
        assert!(!client_nonce.is_empty());
        let client_first_message_bare = format!("n=testuser,r={}", client_nonce);

        // 4. Send AuthenticationSASLContinue 'R' (auth_type 11)
        let server_nonce = format!("{}serverpart12345", client_nonce);
        let server_first_message = format!("r={},s=c2FsdA==,i=4096", server_nonce);

        let mut cont_msg = Vec::new();
        cont_msg.push(b'R');
        let cont_len = 4 + 4 + server_first_message.len();
        cont_msg.extend_from_slice(&(cont_len as i32).to_be_bytes());
        cont_msg.extend_from_slice(&11i32.to_be_bytes());
        cont_msg.extend_from_slice(server_first_message.as_bytes());
        stream.write_all(&cont_msg).unwrap();
        stream.flush().unwrap();

        // 5. Read SASLResponse 'p'
        stream.read_exact(&mut tag_buf).unwrap();
        assert_eq!(tag_buf[0], b'p');
        stream.read_exact(&mut len_buf).unwrap();
        let resp_len = i32::from_be_bytes(len_buf) as usize;
        let mut resp_payload = vec![0u8; resp_len - 4];
        stream.read_exact(&mut resp_payload).unwrap();
        let client_final_message = String::from_utf8_lossy(&resp_payload).into_owned();

        let mut client_proof_b64 = String::new();
        for part in client_final_message.split(',') {
            if let Some(proof) = part.strip_prefix("p=") {
                client_proof_b64 = proof.to_string();
            }
        }
        assert!(!client_proof_b64.is_empty());

        // Compute ServerSignature
        let client_final_message_without_proof = format!("c=biws,r={}", server_nonce);
        let auth_message = format!(
            "{},{},{}",
            client_first_message_bare, server_first_message, client_final_message_without_proof
        );

        type HmacSha256 = Hmac<Sha256>;
        let mut salted_password = [0u8; 32];
        pbkdf2::pbkdf2::<HmacSha256>(b"testpass", b"salt", 4096, &mut salted_password).unwrap();

        let mut server_key_mac = HmacSha256::new_from_slice(&salted_password).unwrap();
        server_key_mac.update(b"Server Key");
        let server_key = server_key_mac.finalize().into_bytes();

        let mut server_sig_mac = HmacSha256::new_from_slice(&server_key).unwrap();
        server_sig_mac.update(auth_message.as_bytes());
        let server_signature = server_sig_mac.finalize().into_bytes();
        let server_signature_b64 = BASE64_STANDARD.encode(server_signature);

        // 6. Send AuthenticationSASLFinal 'R' (auth_type 12)
        let server_final_payload = format!("v={}", server_signature_b64);
        let mut final_msg = Vec::new();
        final_msg.push(b'R');
        let final_len = 4 + 4 + server_final_payload.len();
        final_msg.extend_from_slice(&(final_len as i32).to_be_bytes());
        final_msg.extend_from_slice(&12i32.to_be_bytes());
        final_msg.extend_from_slice(server_final_payload.as_bytes());
        stream.write_all(&final_msg).unwrap();

        // Send AuthenticationOk 'R'
        let mut ok_msg = Vec::new();
        ok_msg.push(b'R');
        ok_msg.extend_from_slice(&8i32.to_be_bytes());
        ok_msg.extend_from_slice(&0i32.to_be_bytes());
        stream.write_all(&ok_msg).unwrap();

        // Send ReadyForQuery 'Z'
        let mut rfq_msg = Vec::new();
        rfq_msg.push(b'Z');
        rfq_msg.extend_from_slice(&5i32.to_be_bytes());
        rfq_msg.push(b'I');
        stream.write_all(&rfq_msg).unwrap();
        stream.flush().unwrap();

        // 7. Read QueryMessage 'Q'
        stream.read_exact(&mut tag_buf).unwrap();
        assert_eq!(tag_buf[0], b'Q');
        stream.read_exact(&mut len_buf).unwrap();
        let q_len = i32::from_be_bytes(len_buf) as usize;
        let mut q_payload = vec![0u8; q_len - 4];
        stream.read_exact(&mut q_payload).unwrap();
        let q_str = String::from_utf8_lossy(&q_payload);
        assert!(q_str.contains("SELECT * FROM users"));

        let mut r_desc = Vec::new();
        r_desc.push(b'T');
        let mut r_payload = Vec::new();
        r_payload.extend_from_slice(&1i16.to_be_bytes());
        r_payload.extend_from_slice(b"name\0");
        r_payload.extend_from_slice(&0i32.to_be_bytes());
        r_payload.extend_from_slice(&0i16.to_be_bytes());
        r_payload.extend_from_slice(&25i32.to_be_bytes());
        r_payload.extend_from_slice(&(-1i16).to_be_bytes());
        r_payload.extend_from_slice(&(-1i32).to_be_bytes());
        r_payload.extend_from_slice(&0i16.to_be_bytes());
        r_desc.extend_from_slice(&((r_payload.len() + 4) as i32).to_be_bytes());
        r_desc.extend_from_slice(&r_payload);
        stream.write_all(&r_desc).unwrap();

        let mut d_row = Vec::new();
        d_row.push(b'D');
        let mut d_payload = Vec::new();
        d_payload.extend_from_slice(&1i16.to_be_bytes());
        d_payload.extend_from_slice(&3i32.to_be_bytes());
        d_payload.extend_from_slice(b"Bob");
        d_row.extend_from_slice(&((d_payload.len() + 4) as i32).to_be_bytes());
        d_row.extend_from_slice(&d_payload);
        stream.write_all(&d_row).unwrap();

        let mut cmd_comp = Vec::new();
        cmd_comp.push(b'C');
        let mut c_payload = Vec::new();
        c_payload.extend_from_slice(b"SELECT 1\0");
        cmd_comp.extend_from_slice(&((c_payload.len() + 4) as i32).to_be_bytes());
        cmd_comp.extend_from_slice(&c_payload);
        stream.write_all(&cmd_comp).unwrap();

        stream.write_all(&rfq_msg).unwrap();
        stream.flush().unwrap();
    });

    let runtime = Runtime::new().unwrap();

    let config = test_config(port)
        .with_password("testpass")
        .unwrap()
        .with_database("testdb")
        .unwrap();

    runtime.block_on(65536, move |system| {
        let mut conn = connect(system, config).unwrap();
        let res = execute(&mut conn, system, "SELECT * FROM users").unwrap();
        assert_eq!(res.command_tag(), "SELECT 1");
        assert_eq!(res.columns().len(), 1);
        assert_eq!(res.columns()[0].name(), "name");
        assert_eq!(res.rows().len(), 1);
        assert_eq!(res.rows()[0].get::<&str>(0), Ok("Bob"));
        assert_eq!(res.rows()[0].get_by_name::<&str>("name"), Ok("Bob"));
    });

    server_thread.join().unwrap();
}

#[test]
fn copy_in_and_copy_out_follow_the_wire_protocol() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();

    let server_thread = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();

        // 1. Read StartupMessage
        let mut len_buf = [0u8; 4];
        stream.read_exact(&mut len_buf).unwrap();
        let len = i32::from_be_bytes(len_buf) as usize;
        let mut payload = vec![0u8; len - 4];
        stream.read_exact(&mut payload).unwrap();

        // 2. Send AuthenticationOk 'R' (auth_type 0)
        let mut auth_ok = Vec::new();
        auth_ok.push(b'R');
        auth_ok.extend_from_slice(&8i32.to_be_bytes());
        auth_ok.extend_from_slice(&0i32.to_be_bytes());
        stream.write_all(&auth_ok).unwrap();

        // Send ReadyForQuery 'Z'
        let mut rfq_msg = Vec::new();
        rfq_msg.push(b'Z');
        rfq_msg.extend_from_slice(&5i32.to_be_bytes());
        rfq_msg.push(b'I');
        stream.write_all(&rfq_msg).unwrap();
        stream.flush().unwrap();

        // 3. Read QueryMessage 'Q' (COPY IN)
        let mut tag_buf = [0u8; 1];
        stream.read_exact(&mut tag_buf).unwrap();
        assert_eq!(tag_buf[0], b'Q');
        stream.read_exact(&mut len_buf).unwrap();
        let q_len = i32::from_be_bytes(len_buf) as usize;
        let mut q_payload = vec![0u8; q_len - 4];
        stream.read_exact(&mut q_payload).unwrap();
        let q_str = String::from_utf8_lossy(&q_payload);
        assert!(q_str.contains("COPY mytable FROM stdin"));

        // Send CopyInResponse 'G'
        let mut copy_in_resp = Vec::new();
        copy_in_resp.push(b'G');
        copy_in_resp.extend_from_slice(&9i32.to_be_bytes());
        copy_in_resp.push(0); // text format
        copy_in_resp.extend_from_slice(&1i16.to_be_bytes()); // 1 field
        copy_in_resp.extend_from_slice(&0i16.to_be_bytes()); // format code 0
        stream.write_all(&copy_in_resp).unwrap();
        stream.flush().unwrap();

        // 4. Read CopyData 'd'
        stream.read_exact(&mut tag_buf).unwrap();
        assert_eq!(tag_buf[0], b'd');
        stream.read_exact(&mut len_buf).unwrap();
        let d_len = i32::from_be_bytes(len_buf) as usize;
        let mut d_payload = vec![0u8; d_len - 4];
        stream.read_exact(&mut d_payload).unwrap();
        assert_eq!(&d_payload, b"hello copy data");

        // 5. Read CopyDone 'c'
        stream.read_exact(&mut tag_buf).unwrap();
        assert_eq!(tag_buf[0], b'c');
        stream.read_exact(&mut len_buf).unwrap();
        let c_len = i32::from_be_bytes(len_buf) as usize;
        assert_eq!(c_len, 4);

        // Send CommandComplete 'C'
        let mut cmd_comp = Vec::new();
        cmd_comp.push(b'C');
        let mut c_payload = Vec::new();
        c_payload.extend_from_slice(b"COPY 1\0");
        cmd_comp.extend_from_slice(&((c_payload.len() + 4) as i32).to_be_bytes());
        cmd_comp.extend_from_slice(&c_payload);
        stream.write_all(&cmd_comp).unwrap();

        // Send ReadyForQuery 'Z'
        stream.write_all(&rfq_msg).unwrap();
        stream.flush().unwrap();

        // 6. Read QueryMessage 'Q' (COPY OUT)
        stream.read_exact(&mut tag_buf).unwrap();
        assert_eq!(tag_buf[0], b'Q');
        stream.read_exact(&mut len_buf).unwrap();
        let q_len2 = i32::from_be_bytes(len_buf) as usize;
        let mut q_payload2 = vec![0u8; q_len2 - 4];
        stream.read_exact(&mut q_payload2).unwrap();
        let q_str2 = String::from_utf8_lossy(&q_payload2);
        assert!(q_str2.contains("COPY mytable TO stdout"));

        // Send CopyOutResponse 'H'
        let mut copy_out_resp = Vec::new();
        copy_out_resp.push(b'H');
        copy_out_resp.extend_from_slice(&9i32.to_be_bytes());
        copy_out_resp.push(0); // text format
        copy_out_resp.extend_from_slice(&1i16.to_be_bytes());
        copy_out_resp.extend_from_slice(&0i16.to_be_bytes());
        stream.write_all(&copy_out_resp).unwrap();

        // Send CopyData 'd' (multiple messages)
        let mut d_msg1 = Vec::new();
        d_msg1.push(b'd');
        d_msg1.extend_from_slice(&10i32.to_be_bytes()); // length is 10 (4 length + 6 payload "part1\n")
        d_msg1.extend_from_slice(b"part1\n");
        stream.write_all(&d_msg1).unwrap();

        let mut d_msg2 = Vec::new();
        d_msg2.push(b'd');
        d_msg2.extend_from_slice(&10i32.to_be_bytes()); // length is 10 (4 length + 6 payload "part2\n")
        d_msg2.extend_from_slice(b"part2\n");
        stream.write_all(&d_msg2).unwrap();

        // Send CopyDone 'c'
        let mut c_msg = Vec::new();
        c_msg.push(b'c');
        c_msg.extend_from_slice(&4i32.to_be_bytes());
        stream.write_all(&c_msg).unwrap();

        // Send CommandComplete 'C'
        let mut cmd_comp2 = Vec::new();
        cmd_comp2.push(b'C');
        let mut c_payload2 = Vec::new();
        c_payload2.extend_from_slice(b"COPY 2\0");
        cmd_comp2.extend_from_slice(&((c_payload2.len() + 4) as i32).to_be_bytes());
        cmd_comp2.extend_from_slice(&c_payload2);
        stream.write_all(&cmd_comp2).unwrap();

        // Send ReadyForQuery 'Z'
        stream.write_all(&rfq_msg).unwrap();
        stream.flush().unwrap();
    });

    let runtime = Runtime::new().unwrap();
    let config = test_config(port);

    runtime.block_on(65536, move |system| {
        let mut conn = connect(system, config).unwrap();

        // Test copy_in
        let mut writer = conn
            .copy_in_writer(system, "COPY mytable FROM stdin", Deadline::NEVER)
            .unwrap();
        writer.write(system, b"hello copy data").unwrap();
        let res_in = writer.finish_in(system, Gpa::process()).unwrap();
        assert_eq!(res_in.command_tag(), "COPY 1");

        // Test copy_out
        let mut data_out = Vec::new();
        let mut stream = conn
            .copy_out_stream(system, "COPY mytable TO stdout", Deadline::NEVER)
            .unwrap();
        while let Some(chunk) = stream.next_chunk(system).unwrap() {
            data_out.extend_from_slice(chunk);
        }
        assert_eq!(data_out, b"part1\npart2\n");
    });

    server_thread.join().unwrap();
}

#[test]
fn copy_in_result_allocation_failure_after_ready_preserves_connection() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server_thread = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        authenticate_test_connection(&mut stream);
        expect_simple_query(&mut stream, "COPY data FROM stdin");
        write_backend_message(&mut stream, b'G', &[0, 0, 0]);
        stream.flush().unwrap();

        let (tag, payload) = read_frontend_message(&mut stream);
        assert_eq!(tag, b'c');
        assert!(payload.is_empty());
        write_command_ready(&mut stream, "COPY 0", b'I');

        expect_simple_query(&mut stream, "SELECT 2");
        write_test_query_result(&mut stream, "2");
    });

    let runtime = Runtime::new().unwrap();
    let config = test_config(port);
    runtime.block_on(64 * 1024, move |system| {
        let mut conn = connect(system, config).unwrap();
        let writer = conn
            .copy_in_writer(system, "COPY data FROM stdin", Deadline::NEVER)
            .unwrap();
        let fail = Rc::new(Cell::new(true));
        let allocator = ToggleAllocator { fail };
        let error = match writer.finish_in(system, allocator) {
            Ok(_) => panic!("COPY result allocation unexpectedly succeeded"),
            Err(error) => error,
        };
        assert!(matches!(
            error,
            crate::PostgresError::System(ref error)
                if error.kind() == std::io::ErrorKind::OutOfMemory
        ));
        assert!(conn.is_reusable());

        let result = execute(&mut conn, system, "SELECT 2").unwrap();
        assert_eq!(result.rows()[0].get::<i32>(0), Ok(2));
    });
    server_thread.join().unwrap();
}

#[test]
fn sql_types_decode_text_binary_bytea_and_null_values() {
    use crate::{FromSql, FromSqlIn};

    let tracker = TrackingAllocator::new(Gpa::process());

    // test text formats (format = 0)
    assert_eq!(<&str>::from_sql(25, 0, Some(b"hello")), Ok("hello"));
    let owned_text: default_contract::String<&TrackingAllocator<Gpa<'static>>> =
        FromSqlIn::from_sql_in(25, 0, Some(b"world"), &tracker).unwrap();
    assert_eq!(owned_text, "world");
    assert_eq!(<i32>::from_sql(23, 0, Some(b"123")), Ok(123));
    assert_eq!(<i64>::from_sql(20, 0, Some(b"456789")), Ok(456789));
    assert_eq!(<f32>::from_sql(700, 0, Some(b"1.25")), Ok(1.25f32));
    assert_eq!(<f64>::from_sql(701, 0, Some(b"2.5")), Ok(2.5f64));
    assert_eq!(<bool>::from_sql(16, 0, Some(b"t")), Ok(true));
    assert_eq!(<bool>::from_sql(16, 0, Some(b"f")), Ok(false));

    // test binary formats (format = 1)
    let int_bytes = 42i32.to_be_bytes();
    assert_eq!(<i32>::from_sql(23, 1, Some(&int_bytes)), Ok(42));

    let long_bytes = 123456789i64.to_be_bytes();
    assert_eq!(<i64>::from_sql(20, 1, Some(&long_bytes)), Ok(123456789));

    let float_bytes = 1.25f32.to_be_bytes();
    assert_eq!(<f32>::from_sql(700, 1, Some(&float_bytes)), Ok(1.25f32));

    let double_bytes = 1.125f64.to_be_bytes();
    assert_eq!(<f64>::from_sql(701, 1, Some(&double_bytes)), Ok(1.125f64));

    let bool_true = [1u8];
    let bool_false = [0u8];
    assert_eq!(<bool>::from_sql(16, 1, Some(&bool_true)), Ok(true));
    assert_eq!(<bool>::from_sql(16, 1, Some(&bool_false)), Ok(false));

    // test bytea (format = 0 as hex-escaped text, or format = 1 as raw bytes)
    let decoded_hex: Vec<u8, &TrackingAllocator<Gpa<'static>>> =
        FromSqlIn::from_sql_in(17, 0, Some(b"\\x010203"), &tracker).unwrap();
    assert_eq!(decoded_hex, [1u8, 2, 3]);
    assert_eq!(
        <&[u8]>::from_sql(17, 1, Some(&[4, 5, 6])),
        Ok(&[4u8, 5, 6][..])
    );
    let decoded_binary: Vec<u8, &TrackingAllocator<Gpa<'static>>> =
        FromSqlIn::from_sql_in(17, 1, Some(&[4, 5, 6]), &tracker).unwrap();
    assert_eq!(decoded_binary, [4u8, 5, 6]);

    // test null values
    assert_eq!(<Option<&str>>::from_sql(25, 0, None), Ok(None));
    assert_eq!(
        <Option<&str>>::from_sql(25, 0, Some(b"hello")),
        Ok(Some("hello"))
    );

    let (_, current, _) = tracker.stats();
    assert!(current >= owned_text.len() + decoded_hex.len() + decoded_binary.len());
}

#[test]
fn owned_sql_decode_reports_allocator_exhaustion() {
    use crate::FromSqlIn;

    let mut storage = [];
    let fixed = FixedBufferAllocator::new(&mut storage);
    let decoded: std::result::Result<
        default_contract::String<&FixedBufferAllocator<'_>>,
        DecodeError,
    > = FromSqlIn::from_sql_in(25, 0, Some(b"owned"), &fixed);
    assert!(matches!(decoded, Err(DecodeError::AllocationFailed)));
}

#[test]
fn to_sql_reports_lengths_formats_and_encoded_bytes() {
    fn encoded(value: &dyn ToSql) -> Vec<u8> {
        let mut bytes = Vec::new();
        value
            .encode(&mut |chunk| {
                bytes.extend_from_slice(chunk);
                Ok(())
            })
            .unwrap();
        bytes
    }

    let integer = 42i32;
    assert_eq!(integer.encoded_len(), Some(4));
    assert_eq!(integer.format_code(), 1);
    assert_eq!(encoded(&integer), 42i32.to_be_bytes());

    let text = "hello";
    assert_eq!(text.encoded_len(), Some(5));
    assert_eq!(text.format_code(), 0);
    assert_eq!(encoded(&text), b"hello");

    let allocated_text = default_contract::String::from_str_in("owned", Gpa::process());
    assert_eq!(encoded(&allocated_text), b"owned");

    let mut allocated_bytes = Vec::new_in(Gpa::process());
    allocated_bytes.extend_from_slice(b"bytes");
    assert_eq!(encoded(&allocated_bytes), b"bytes");

    let null: Option<i64> = None;
    assert_eq!(null.encoded_len(), None);
    assert!(encoded(&null).is_empty());
}

#[test]
fn copy_in_fail_sends_copy_fail_and_surfaces_the_server_error() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();

    let server_thread = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();

        // 1. Read StartupMessage
        let mut len_buf = [0u8; 4];
        stream.read_exact(&mut len_buf).unwrap();
        let len = i32::from_be_bytes(len_buf) as usize;
        let mut payload = vec![0u8; len - 4];
        stream.read_exact(&mut payload).unwrap();

        // 2. Send AuthenticationOk 'R'
        let mut auth_ok = Vec::new();
        auth_ok.push(b'R');
        auth_ok.extend_from_slice(&8i32.to_be_bytes());
        auth_ok.extend_from_slice(&0i32.to_be_bytes());
        stream.write_all(&auth_ok).unwrap();

        // Send ReadyForQuery 'Z'
        let mut rfq_msg = Vec::new();
        rfq_msg.push(b'Z');
        rfq_msg.extend_from_slice(&5i32.to_be_bytes());
        rfq_msg.push(b'I');
        stream.write_all(&rfq_msg).unwrap();
        stream.flush().unwrap();

        // 3. Read QueryMessage 'Q'
        let mut tag_buf = [0u8; 1];
        stream.read_exact(&mut tag_buf).unwrap();
        assert_eq!(tag_buf[0], b'Q');
        stream.read_exact(&mut len_buf).unwrap();
        let q_len = i32::from_be_bytes(len_buf) as usize;
        let mut q_payload = vec![0u8; q_len - 4];
        stream.read_exact(&mut q_payload).unwrap();

        // Send CopyInResponse 'G'
        let mut copy_in_resp = Vec::new();
        copy_in_resp.push(b'G');
        copy_in_resp.extend_from_slice(&9i32.to_be_bytes());
        copy_in_resp.push(0);
        copy_in_resp.extend_from_slice(&1i16.to_be_bytes());
        copy_in_resp.extend_from_slice(&0i16.to_be_bytes());
        stream.write_all(&copy_in_resp).unwrap();
        stream.flush().unwrap();

        // 4. Read CopyFail 'f'
        stream.read_exact(&mut tag_buf).unwrap();
        assert_eq!(tag_buf[0], b'f');
        stream.read_exact(&mut len_buf).unwrap();
        let f_len = i32::from_be_bytes(len_buf) as usize;
        let mut f_payload = vec![0u8; f_len - 4];
        stream.read_exact(&mut f_payload).unwrap();
        assert!(String::from_utf8_lossy(&f_payload).contains("client read error"));

        // Send ErrorResponse 'E' (acknowledging copy failure)
        let mut err_resp = Vec::new();
        err_resp.push(b'E');
        let mut err_payload = Vec::new();
        err_payload.push(b'S');
        err_payload.extend_from_slice(b"ERROR\0");
        err_payload.push(b'C');
        err_payload.extend_from_slice(b"57014\0");
        err_payload.push(b'M');
        err_payload.extend_from_slice(b"canceled copy\0");
        err_payload.push(0);
        err_resp.extend_from_slice(&((err_payload.len() + 4) as i32).to_be_bytes());
        err_resp.extend_from_slice(&err_payload);
        stream.write_all(&err_resp).unwrap();

        // Send ReadyForQuery 'Z'
        stream.write_all(&rfq_msg).unwrap();
        stream.flush().unwrap();
    });

    let runtime = Runtime::new().unwrap();
    let config = test_config(port);

    runtime.block_on(65536, move |system| {
        let mut conn = connect(system, config).unwrap();

        let writer = conn
            .copy_in_writer(system, "COPY mytable FROM stdin", Deadline::NEVER)
            .unwrap();
        let res = writer.fail(system, "client read error: disk full");

        assert!(res.is_err());
        let err_str = format!("{:?}", res.err().unwrap());
        assert!(err_str.contains("canceled copy"));
    });

    server_thread.join().unwrap();
}

#[test]
fn explicitly_discarding_a_row_stream_drains_rows_and_keeps_connection_reusable() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server_thread = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        authenticate_test_connection(&mut stream);

        let (tag, query) = read_frontend_message(&mut stream);
        assert_eq!(tag, b'Q');
        assert!(String::from_utf8_lossy(&query).contains("generate_series"));
        write_backend_message(&mut stream, b'T', &test_row_description());
        write_backend_message(&mut stream, b'D', &test_data_row("1"));
        write_backend_message(&mut stream, b'D', &test_data_row("2"));
        write_backend_message(&mut stream, b'C', b"SELECT 2\0");
        write_backend_message(&mut stream, b'Z', b"I");
        stream.flush().unwrap();

        let (tag, query) = read_frontend_message(&mut stream);
        assert_eq!(tag, b'Q');
        assert!(String::from_utf8_lossy(&query).contains("SELECT 3"));
        write_test_query_result(&mut stream, "3");
    });

    let runtime = Runtime::new().unwrap();
    let config = test_config(port);
    runtime.block_on(64 * 1024, move |system| {
        let mut conn = connect(system, config).unwrap();
        {
            let mut rows = conn
                .query_stream(
                    system,
                    "SELECT generate_series(1, 2) AS num",
                    Deadline::NEVER,
                )
                .unwrap();
            let row = rows.next_row(system).unwrap().unwrap();
            assert_eq!(row.get_by_name::<i32>("num"), Ok(1));
            drop(row);
            rows.discard(system).unwrap();
        }

        let result = execute(&mut conn, system, "SELECT 3").unwrap();
        assert_eq!(result.rows()[0].get::<i32>(0), Ok(3));
    });
    server_thread.join().unwrap();
}

#[test]
fn explicitly_discarding_copy_out_drains_chunks_and_leaves_connection_reusable() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server_thread = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        authenticate_test_connection(&mut stream);

        let (tag, query) = read_frontend_message(&mut stream);
        assert_eq!(tag, b'Q');
        assert!(String::from_utf8_lossy(&query).contains("COPY"));
        write_backend_message(&mut stream, b'H', &[0, 0, 0]);
        write_backend_message(&mut stream, b'd', b"first");
        write_backend_message(&mut stream, b'd', b"second");
        write_backend_message(&mut stream, b'c', &[]);
        write_backend_message(&mut stream, b'C', b"COPY 2\0");
        write_backend_message(&mut stream, b'Z', b"I");
        stream.flush().unwrap();

        let (tag, query) = read_frontend_message(&mut stream);
        assert_eq!(tag, b'Q');
        assert!(String::from_utf8_lossy(&query).contains("SELECT 3"));
        write_test_query_result(&mut stream, "3");
    });

    let runtime = Runtime::new().unwrap();
    let config = test_config(port);
    runtime.block_on(64 * 1024, move |system| {
        let mut conn = connect(system, config).unwrap();
        {
            let mut copy = conn
                .copy_out_stream(system, "COPY data TO stdout", Deadline::NEVER)
                .unwrap();
            assert_eq!(copy.next_chunk(system).unwrap(), Some(b"first".as_slice()));
            copy.discard(system).unwrap();
        }

        let result = execute(&mut conn, system, "SELECT 3").unwrap();
        assert_eq!(result.rows()[0].get::<i32>(0), Ok(3));
    });
    server_thread.join().unwrap();
}

#[test]
fn explicitly_failing_copy_in_sends_copy_fail_and_leaves_connection_reusable() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server_thread = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        authenticate_test_connection(&mut stream);

        let (tag, query) = read_frontend_message(&mut stream);
        assert_eq!(tag, b'Q');
        assert!(String::from_utf8_lossy(&query).contains("COPY"));
        write_backend_message(&mut stream, b'G', &[0, 0, 0]);
        stream.flush().unwrap();

        let (tag, message) = read_frontend_message(&mut stream);
        assert_eq!(tag, b'f');
        assert!(String::from_utf8_lossy(&message).contains("application aborted COPY"));
        write_backend_message(&mut stream, b'E', b"SERROR\0C57014\0MCOPY aborted\0\0");
        write_backend_message(&mut stream, b'Z', b"I");
        stream.flush().unwrap();

        let (tag, query) = read_frontend_message(&mut stream);
        assert_eq!(tag, b'Q');
        assert!(String::from_utf8_lossy(&query).contains("SELECT 3"));
        write_test_query_result(&mut stream, "3");
    });

    let runtime = Runtime::new().unwrap();
    let config = test_config(port);
    runtime.block_on(64 * 1024, move |system| {
        let mut conn = connect(system, config).unwrap();
        {
            let copy = conn
                .copy_in_writer(system, "COPY data FROM stdin", Deadline::NEVER)
                .unwrap();
            assert!(copy.fail(system, "application aborted COPY").is_err());
        }

        let result = execute(&mut conn, system, "SELECT 3").unwrap();
        assert_eq!(result.rows()[0].get::<i32>(0), Ok(3));
    });
    server_thread.join().unwrap();
}

#[test]
fn explicitly_discarding_a_pipeline_drains_unread_results_and_leaves_connection_reusable() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();

    let server_thread = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();

        // 1. Read StartupMessage
        let mut len_buf = [0u8; 4];
        stream.read_exact(&mut len_buf).unwrap();
        let len = i32::from_be_bytes(len_buf) as usize;
        let mut payload = vec![0u8; len - 4];
        stream.read_exact(&mut payload).unwrap();

        // 2. Send AuthenticationOk 'R'
        let mut auth_ok = Vec::new();
        auth_ok.push(b'R');
        auth_ok.extend_from_slice(&8i32.to_be_bytes());
        auth_ok.extend_from_slice(&0i32.to_be_bytes());
        stream.write_all(&auth_ok).unwrap();

        // Send ReadyForQuery 'Z'
        let mut rfq_msg = Vec::new();
        rfq_msg.push(b'Z');
        rfq_msg.extend_from_slice(&5i32.to_be_bytes());
        rfq_msg.push(b'I');
        stream.write_all(&rfq_msg).unwrap();
        stream.flush().unwrap();

        // 3. Read Query 1
        let mut tag_buf = [0u8; 1];
        stream.read_exact(&mut tag_buf).unwrap();
        assert_eq!(tag_buf[0], b'Q');
        stream.read_exact(&mut len_buf).unwrap();
        let q1_len = i32::from_be_bytes(len_buf) as usize;
        let mut q1_payload = vec![0u8; q1_len - 4];
        stream.read_exact(&mut q1_payload).unwrap();
        assert!(String::from_utf8_lossy(&q1_payload).contains("SELECT 1"));

        // 4. Read Query 2
        stream.read_exact(&mut tag_buf).unwrap();
        assert_eq!(tag_buf[0], b'Q');
        stream.read_exact(&mut len_buf).unwrap();
        let q2_len = i32::from_be_bytes(len_buf) as usize;
        let mut q2_payload = vec![0u8; q2_len - 4];
        stream.read_exact(&mut q2_payload).unwrap();
        assert!(String::from_utf8_lossy(&q2_payload).contains("SELECT 2"));

        // 5. Send Response for Query 1
        // RowDescription 'T'
        let mut t_msg = Vec::new();
        t_msg.push(b'T');
        let mut t_payload = Vec::new();
        t_payload.extend_from_slice(&1i16.to_be_bytes()); // 1 field
        t_payload.extend_from_slice(b"num\0"); // field name
        t_payload.extend_from_slice(&0i32.to_be_bytes()); // table OID
        t_payload.extend_from_slice(&0i16.to_be_bytes()); // attr num
        t_payload.extend_from_slice(&23i32.to_be_bytes()); // type OID (i32)
        t_payload.extend_from_slice(&4i16.to_be_bytes()); // type len
        t_payload.extend_from_slice(&(-1i32).to_be_bytes()); // type modifier
        t_payload.extend_from_slice(&0i16.to_be_bytes()); // format code
        t_msg.extend_from_slice(&((t_payload.len() + 4) as i32).to_be_bytes());
        t_msg.extend_from_slice(&t_payload);
        stream.write_all(&t_msg).unwrap();

        // DataRow 'D'
        let mut d_msg = Vec::new();
        d_msg.push(b'D');
        let mut d_payload = Vec::new();
        d_payload.extend_from_slice(&1i16.to_be_bytes()); // 1 value
        d_payload.extend_from_slice(&1i32.to_be_bytes()); // len 1
        d_payload.push(b'1'); // value
        d_msg.extend_from_slice(&((d_payload.len() + 4) as i32).to_be_bytes());
        d_msg.extend_from_slice(&d_payload);
        stream.write_all(&d_msg).unwrap();

        // CommandComplete 'C'
        let mut c_msg = Vec::new();
        c_msg.push(b'C');
        let mut c_payload = Vec::new();
        c_payload.extend_from_slice(b"SELECT 1\0");
        c_msg.extend_from_slice(&((c_payload.len() + 4) as i32).to_be_bytes());
        c_msg.extend_from_slice(&c_payload);
        stream.write_all(&c_msg).unwrap();

        // ReadyForQuery 'Z'
        stream.write_all(&rfq_msg).unwrap();

        // 6. Send Response for Query 2
        // RowDescription 'T'
        stream.write_all(&t_msg).unwrap();

        // DataRow 'D'
        let mut d_msg2 = Vec::new();
        d_msg2.push(b'D');
        let mut d_payload2 = Vec::new();
        d_payload2.extend_from_slice(&1i16.to_be_bytes()); // 1 value
        d_payload2.extend_from_slice(&1i32.to_be_bytes()); // len 1
        d_payload2.push(b'2'); // value
        d_msg2.extend_from_slice(&((d_payload2.len() + 4) as i32).to_be_bytes());
        d_msg2.extend_from_slice(&d_payload2);
        stream.write_all(&d_msg2).unwrap();

        // CommandComplete 'C'
        let mut c_msg2 = Vec::new();
        c_msg2.push(b'C');
        let mut c_payload2 = Vec::new();
        c_payload2.extend_from_slice(b"SELECT 2\0");
        c_msg2.extend_from_slice(&((c_payload2.len() + 4) as i32).to_be_bytes());
        c_msg2.extend_from_slice(&c_payload2);
        stream.write_all(&c_msg2).unwrap();

        // ReadyForQuery 'Z'
        stream.write_all(&rfq_msg).unwrap();
        stream.flush().unwrap();

        // 7. Read Query 3 (sent after the explicit pipeline discard)
        stream.read_exact(&mut tag_buf).unwrap();
        assert_eq!(tag_buf[0], b'Q');
        stream.read_exact(&mut len_buf).unwrap();
        let q3_len = i32::from_be_bytes(len_buf) as usize;
        let mut q3_payload = vec![0u8; q3_len - 4];
        stream.read_exact(&mut q3_payload).unwrap();
        assert!(String::from_utf8_lossy(&q3_payload).contains("SELECT 3"));

        // Send Response for Query 3
        stream.write_all(&t_msg).unwrap();
        let mut d_msg3 = Vec::new();
        d_msg3.push(b'D');
        let mut d_payload3 = Vec::new();
        d_payload3.extend_from_slice(&1i16.to_be_bytes()); // 1 value
        d_payload3.extend_from_slice(&1i32.to_be_bytes()); // len 1
        d_payload3.push(b'3'); // value
        d_msg3.extend_from_slice(&((d_payload3.len() + 4) as i32).to_be_bytes());
        d_msg3.extend_from_slice(&d_payload3);
        stream.write_all(&d_msg3).unwrap();

        let mut c_msg3 = Vec::new();
        c_msg3.push(b'C');
        let mut c_payload3 = Vec::new();
        c_payload3.extend_from_slice(b"SELECT 3\0");
        c_msg3.extend_from_slice(&((c_payload3.len() + 4) as i32).to_be_bytes());
        c_msg3.extend_from_slice(&c_payload3);
        stream.write_all(&c_msg3).unwrap();

        // ReadyForQuery 'Z'
        stream.write_all(&rfq_msg).unwrap();
        stream.flush().unwrap();
    });

    let runtime = Runtime::new().unwrap();
    let config = test_config(port);

    runtime.block_on(65536, move |system| {
        let mut conn = connect(system, config).unwrap();

        {
            let mut pipeline = conn.pipeline(Deadline::NEVER);
            pipeline.send_batch(system, &["SELECT 1", "SELECT 2"]).unwrap();

            // Read query 1 result
            let res1 = pipeline.read_next_in(system, Gpa::process()).unwrap().unwrap();
            assert_eq!(res1.command_tag(), "SELECT 1");
            assert_eq!(res1.rows()[0].get::<i32>(0), Ok(1));
            drop(res1);

            // Leave query 2 unread, then explicitly drain it through ReadyForQuery.
            pipeline.discard(system).unwrap();
        }

        // If discard did not drain SELECT 2, this would return its stale response.
        let res3 = execute(&mut conn, system, "SELECT 3").unwrap();
        assert_eq!(res3.command_tag(), "SELECT 3");
        assert_eq!(res3.rows()[0].get::<i32>(0), Ok(3));
    });

    server_thread.join().unwrap();
}

#[test]
fn extended_query_sends_parameters_and_decodes_rows() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();

    let server_thread = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();

        // 1. Read StartupMessage
        let mut len_buf = [0u8; 4];
        stream.read_exact(&mut len_buf).unwrap();
        let len = i32::from_be_bytes(len_buf) as usize;
        let mut payload = vec![0u8; len - 4];
        stream.read_exact(&mut payload).unwrap();

        // 2. Send AuthenticationOk 'R'
        let mut auth_ok = Vec::new();
        auth_ok.push(b'R');
        auth_ok.extend_from_slice(&8i32.to_be_bytes());
        auth_ok.extend_from_slice(&0i32.to_be_bytes());
        stream.write_all(&auth_ok).unwrap();

        // Send ReadyForQuery 'Z'
        let mut rfq_msg = Vec::new();
        rfq_msg.push(b'Z');
        rfq_msg.extend_from_slice(&5i32.to_be_bytes());
        rfq_msg.push(b'I');
        stream.write_all(&rfq_msg).unwrap();
        stream.flush().unwrap();

        // 3. Read Parse Message 'P'
        let mut tag_buf = [0u8; 1];
        stream.read_exact(&mut tag_buf).unwrap();
        assert_eq!(tag_buf[0], b'P');
        stream.read_exact(&mut len_buf).unwrap();
        let p_len = i32::from_be_bytes(len_buf) as usize;
        let mut p_payload = vec![0u8; p_len - 4];
        stream.read_exact(&mut p_payload).unwrap();

        // 4. Read Bind Message 'B'
        stream.read_exact(&mut tag_buf).unwrap();
        assert_eq!(tag_buf[0], b'B');
        stream.read_exact(&mut len_buf).unwrap();
        let b_len = i32::from_be_bytes(len_buf) as usize;
        let mut b_payload = vec![0u8; b_len - 4];
        stream.read_exact(&mut b_payload).unwrap();

        // 5. Read Describe Message 'D'
        stream.read_exact(&mut tag_buf).unwrap();
        assert_eq!(tag_buf[0], b'D');
        stream.read_exact(&mut len_buf).unwrap();
        let d_len = i32::from_be_bytes(len_buf) as usize;
        let mut d_payload = vec![0u8; d_len - 4];
        stream.read_exact(&mut d_payload).unwrap();

        // 6. Read Execute Message 'E'
        stream.read_exact(&mut tag_buf).unwrap();
        assert_eq!(tag_buf[0], b'E');
        stream.read_exact(&mut len_buf).unwrap();
        let e_len = i32::from_be_bytes(len_buf) as usize;
        let mut e_payload = vec![0u8; e_len - 4];
        stream.read_exact(&mut e_payload).unwrap();

        // 7. Read Sync Message 'S'
        stream.read_exact(&mut tag_buf).unwrap();
        assert_eq!(tag_buf[0], b'S');
        stream.read_exact(&mut len_buf).unwrap();
        let s_len = i32::from_be_bytes(len_buf) as usize;
        assert_eq!(s_len, 4);

        // 8. Send Responses
        // ParseComplete '1'
        let mut parse_complete = Vec::new();
        parse_complete.push(b'1');
        parse_complete.extend_from_slice(&4i32.to_be_bytes());
        stream.write_all(&parse_complete).unwrap();

        // BindComplete '2'
        let mut bind_complete = Vec::new();
        bind_complete.push(b'2');
        bind_complete.extend_from_slice(&4i32.to_be_bytes());
        stream.write_all(&bind_complete).unwrap();

        // RowDescription 'T'
        let mut t_msg = Vec::new();
        t_msg.push(b'T');
        let mut t_payload = Vec::new();
        t_payload.extend_from_slice(&2i16.to_be_bytes()); // 2 fields

        t_payload.extend_from_slice(b"id\0"); // field 1
        t_payload.extend_from_slice(&0i32.to_be_bytes());
        t_payload.extend_from_slice(&0i16.to_be_bytes());
        t_payload.extend_from_slice(&23i32.to_be_bytes()); // type OID (i32)
        t_payload.extend_from_slice(&4i16.to_be_bytes());
        t_payload.extend_from_slice(&(-1i32).to_be_bytes());
        t_payload.extend_from_slice(&0i16.to_be_bytes());

        t_payload.extend_from_slice(b"name\0"); // field 2
        t_payload.extend_from_slice(&0i32.to_be_bytes());
        t_payload.extend_from_slice(&0i16.to_be_bytes());
        t_payload.extend_from_slice(&25i32.to_be_bytes()); // type OID (text)
        t_payload.extend_from_slice(&(-1i16).to_be_bytes());
        t_payload.extend_from_slice(&(-1i32).to_be_bytes());
        t_payload.extend_from_slice(&0i16.to_be_bytes());

        t_msg.extend_from_slice(&((t_payload.len() + 4) as i32).to_be_bytes());
        t_msg.extend_from_slice(&t_payload);
        stream.write_all(&t_msg).unwrap();

        // DataRow 'D'
        let mut d_msg = Vec::new();
        d_msg.push(b'D');
        let mut d_payload = Vec::new();
        d_payload.extend_from_slice(&2i16.to_be_bytes()); // 2 values
        d_payload.extend_from_slice(&2i32.to_be_bytes()); // len 2
        d_payload.extend_from_slice(b"42"); // id
        d_payload.extend_from_slice(&5i32.to_be_bytes()); // len 5
        d_payload.extend_from_slice(b"Alice"); // name
        d_msg.extend_from_slice(&((d_payload.len() + 4) as i32).to_be_bytes());
        d_msg.extend_from_slice(&d_payload);
        stream.write_all(&d_msg).unwrap();

        // CommandComplete 'C'
        let mut c_msg = Vec::new();
        c_msg.push(b'C');
        let mut c_payload = Vec::new();
        c_payload.extend_from_slice(b"SELECT 1\0");
        c_msg.extend_from_slice(&((c_payload.len() + 4) as i32).to_be_bytes());
        c_msg.extend_from_slice(&c_payload);
        stream.write_all(&c_msg).unwrap();

        // ReadyForQuery 'Z'
        stream.write_all(&rfq_msg).unwrap();
        stream.flush().unwrap();
    });

    let runtime = Runtime::new().unwrap();
    let config = test_config(port);

    runtime.block_on(65536, move |system| {
        let mut conn = connect(system, config).unwrap();

        let id_param = 42i32;
        let name_param = "Alice";
        let res = execute_params(
            &mut conn,
            system,
            "SELECT id, name FROM users WHERE id = $1 AND name = $2",
            &[&id_param, &name_param],
        )
        .unwrap();

        assert_eq!(res.command_tag(), "SELECT 1");
        assert_eq!(res.rows().len(), 1);
        assert_eq!(res.rows()[0].get::<i32>(0), Ok(42));
        assert_eq!(res.rows()[0].get::<&str>(1), Ok("Alice"));
    });

    server_thread.join().unwrap();
}

#[test]
fn parameterized_query_stream_uses_extended_wire_and_lends_each_row() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server_thread = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        authenticate_test_connection(&mut stream);

        let query = "SELECT generate_series(1, $1) AS num";
        let (tag, parse) = read_frontend_message(&mut stream);
        assert_eq!(tag, b'P');
        let mut expected_parse = Vec::new();
        expected_parse.push(0);
        expected_parse.extend_from_slice(query.as_bytes());
        expected_parse.push(0);
        expected_parse.extend_from_slice(&1i16.to_be_bytes());
        expected_parse.extend_from_slice(&23i32.to_be_bytes());
        assert_eq!(parse, expected_parse);

        let (tag, bind) = read_frontend_message(&mut stream);
        assert_eq!(tag, b'B');
        let mut expected_bind = vec![0, 0];
        expected_bind.extend_from_slice(&1i16.to_be_bytes());
        expected_bind.extend_from_slice(&1i16.to_be_bytes());
        expected_bind.extend_from_slice(&1i16.to_be_bytes());
        expected_bind.extend_from_slice(&4i32.to_be_bytes());
        expected_bind.extend_from_slice(&2i32.to_be_bytes());
        expected_bind.extend_from_slice(&0i16.to_be_bytes());
        assert_eq!(bind, expected_bind);

        assert_eq!(read_frontend_message(&mut stream), (b'D', vec![b'P', 0]));
        assert_eq!(
            read_frontend_message(&mut stream),
            (b'E', vec![0, 0, 0, 0, 0])
        );
        assert_eq!(read_frontend_message(&mut stream), (b'S', Vec::new()));

        write_backend_message(&mut stream, b'1', &[]);
        write_backend_message(&mut stream, b'2', &[]);
        write_backend_message(&mut stream, b'T', &test_row_description());
        write_backend_message(&mut stream, b'D', &test_data_row("1"));
        write_backend_message(&mut stream, b'D', &test_data_row("2"));
        write_backend_message(&mut stream, b'C', b"SELECT 2\0");
        write_backend_message(&mut stream, b'Z', b"I");
        stream.flush().unwrap();
    });

    Runtime::new().unwrap().block_on(64 * 1024, move |system| {
        let mut conn = connect(system, test_config(port)).unwrap();
        let count = 2i32;
        let mut rows = conn
            .query_params_stream(
                system,
                "SELECT generate_series(1, $1) AS num",
                &[&count],
                Deadline::NEVER,
            )
            .unwrap();
        assert_eq!(
            rows.terminal_state(),
            default_contract::TerminalState::Active
        );

        let first = rows.next_row(system).unwrap().unwrap();
        assert_eq!(first.get_by_name::<i32>("num"), Ok(1));
        drop(first);
        let second = rows.next_row(system).unwrap().unwrap();
        assert_eq!(second.get::<i32>(0), Ok(2));
        drop(second);
        assert!(rows.next_row(system).unwrap().is_none());
        assert!(rows.is_complete());
        assert_eq!(rows.command_tag(), "SELECT 2");
        assert_eq!(
            rows.terminal_state(),
            default_contract::TerminalState::Complete
        );
        drop(rows);
        assert!(conn.is_reusable());
    });

    server_thread.join().unwrap();
}

#[test]
fn parameterized_row_stream_discard_reaches_ready_for_query() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server_thread = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        authenticate_test_connection(&mut stream);
        for expected in *b"PBDES" {
            assert_eq!(read_frontend_message(&mut stream).0, expected);
        }
        write_backend_message(&mut stream, b'1', &[]);
        write_backend_message(&mut stream, b'2', &[]);
        write_backend_message(&mut stream, b'T', &test_row_description());
        write_backend_message(&mut stream, b'D', &test_data_row("1"));
        write_backend_message(&mut stream, b'D', &test_data_row("2"));
        write_backend_message(&mut stream, b'C', b"SELECT 2\0");
        write_backend_message(&mut stream, b'Z', b"I");
        stream.flush().unwrap();

        let (tag, query) = read_frontend_message(&mut stream);
        assert_eq!(tag, b'Q');
        assert!(String::from_utf8_lossy(&query).contains("SELECT 3"));
        write_test_query_result(&mut stream, "3");
    });

    Runtime::new().unwrap().block_on(64 * 1024, move |system| {
        let mut conn = connect(system, test_config(port)).unwrap();
        let count = 2i32;
        let mut rows = conn
            .query_params_stream(
                system,
                "SELECT generate_series(1, $1)",
                &[&count],
                Deadline::NEVER,
            )
            .unwrap();
        let first = rows.next_row(system).unwrap().unwrap();
        assert_eq!(first.get::<i32>(0), Ok(1));
        drop(first);
        rows.discard(system).unwrap();
        assert!(conn.is_reusable());

        let result = execute(&mut conn, system, "SELECT 3").unwrap();
        assert_eq!(result.rows()[0].get::<i32>(0), Ok(3));
    });

    server_thread.join().unwrap();
}

#[test]
fn parameterized_stream_setup_failures_happen_before_wire_io() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server_thread = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        authenticate_test_connection(&mut stream);

        // Neither the failed allocation nor the invalid custom encoder may expose a Parse prefix.
        let (tag, query) = read_frontend_message(&mut stream);
        assert_eq!(tag, b'Q');
        assert!(String::from_utf8_lossy(&query).contains("SELECT 3"));
        write_test_query_result(&mut stream, "3");
    });

    Runtime::new().unwrap().block_on(64 * 1024, move |system| {
        let remaining = Rc::new(Cell::new(None));
        let allocator = FailAfterAllocator {
            remaining: remaining.clone(),
        };
        let config = Config::new_in(allocator.clone())
            .unwrap()
            .with_host("127.0.0.1")
            .unwrap()
            .with_port(port)
            .with_user("testuser")
            .unwrap();
        let mut conn = Connection::connect_in(system, &config, Deadline::NEVER, allocator).unwrap();

        // Column Rc and parameter metadata succeed; exact wire-plan reservation then fails.
        remaining.set(Some(2));
        let value = 1i32;
        let allocation_error =
            match conn.query_params_stream(system, "SELECT $1", &[&value], Deadline::NEVER) {
                Ok(_) => panic!("wire-plan allocation unexpectedly succeeded"),
                Err(error) => error,
            };
        assert!(matches!(
            allocation_error,
            crate::PostgresError::System(ref error)
                if error.kind() == std::io::ErrorKind::OutOfMemory
        ));
        assert_eq!(conn.transaction_status(), Some(TransactionStatus::Idle));

        remaining.set(None);
        for invalid in [
            InvalidParameter::Short,
            InvalidParameter::Long,
            InvalidParameter::Error,
        ] {
            let expected_kind = match invalid {
                InvalidParameter::Error => std::io::ErrorKind::InvalidData,
                InvalidParameter::Short | InvalidParameter::Long => {
                    std::io::ErrorKind::InvalidInput
                }
            };
            let encoding_error =
                match conn.query_params_stream(system, "SELECT $1", &[&invalid], Deadline::NEVER) {
                    Ok(_) => panic!("invalid parameter encoding unexpectedly succeeded"),
                    Err(error) => error,
                };
            assert!(matches!(
                encoding_error,
                crate::PostgresError::System(ref error) if error.kind() == expected_kind
            ));
            assert_eq!(conn.transaction_status(), Some(TransactionStatus::Idle));
        }

        let result = execute(&mut conn, system, "SELECT 3").unwrap();
        assert_eq!(result.rows()[0].get::<i32>(0), Ok(3));
    });

    server_thread.join().unwrap();
}
