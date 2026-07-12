use std::io::{Read, Write};

use default_memory::{FixedBufferAllocator, Gpa};
#[cfg(target_os = "linux")]
use default_runner_linux::Runtime;
#[cfg(target_os = "windows")]
use default_runner_windows::Runtime;
use default_system::Deadline;

use super::*;
use crate::{Config, Connection, TimeoutPhase};

fn decode_hex<const N: usize>(hex: &str) -> [u8; N] {
    assert_eq!(hex.len(), N * 2);
    let mut output = [0u8; N];
    for (index, output) in output.iter_mut().enumerate() {
        *output = u8::from_str_radix(&hex[index * 2..index * 2 + 2], 16).unwrap();
    }
    output
}

#[test]
fn migration_checksum_is_sqlx_compatible_sha384() {
    let migration = Migration::new(1, "known digest", "abc");
    assert_eq!(
        migration.checksum(),
        decode_hex(
            "cb00753f45a35e8bb5a03d699ac65007272c32ab0eded1631a8b605a43ff5bed\
             8086072ba1e7cc2358baeca134c825a7"
                .replace(char::is_whitespace, "")
                .as_str(),
        )
    );
}

#[test]
fn advisory_lock_key_matches_sqlx_postgresql_crc32_scheme() {
    assert_eq!(
        sqlx_compatible_lock_key("postgres"),
        368_907_709_894_077_238
    );
}

#[test]
fn statement_splitter_preserves_postgresql_quoted_semicolons_and_comments() {
    let sql = r#"
-- leading ; comment
CREATE TABLE "semi;colon" (value TEXT);
INSERT INTO "semi;colon" VALUES ('a;b'), (E'c\';d');
DO $body$
BEGIN
    RAISE NOTICE 'inside;body';
END
$body$;
/* outer ; /* nested ; */ still comment */
SELECT 1;
"#;
    let statements = Statements::new(sql)
        .collect::<std::result::Result<Vec<_>, _>>()
        .unwrap();

    assert_eq!(statements.len(), 4);
    assert!(statements[0].contains("CREATE TABLE"));
    assert!(statements[1].contains("'a;b'"));
    assert!(statements[2].contains("inside;body"));
    assert!(statements[3].ends_with("SELECT 1"));
}

#[test]
fn statement_splitter_tracks_rule_groups_dollar_boundaries_and_cr_comments() {
    let sql = "CREATE RULE stage17_rule AS ON INSERT TO source DO ALSO (\
               INSERT INTO audit VALUES (1); NOTIFY stage17);\
               SELECT foo$tag$bar;\
               -- comment ending with CR;\rSELECT $тег$one;two$тег$;";
    let statements = Statements::new(sql)
        .collect::<std::result::Result<Vec<_>, _>>()
        .unwrap();

    assert_eq!(statements.len(), 3);
    assert!(statements[0].contains("VALUES (1); NOTIFY"));
    assert!(statements[1].contains("foo$tag$bar"));
    assert!(statements[2].contains("one;two"));

    let identifiers = Statements::new("\u{2003}; SELECT * FROM begin atomic;")
        .collect::<std::result::Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(identifiers, ["\u{2003}", "SELECT * FROM begin atomic"]);

    let dollar_identifier = Statements::new(r#"SELECT foo$e'abc\'; SELECT 2; -- '"#)
        .collect::<std::result::Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(dollar_identifier.len(), 2);
    assert!(dollar_identifier[0].contains("foo$e"));
    assert!(dollar_identifier[1].contains("SELECT 2"));

    let atomic = Statements::new(
        "CREATE OR REPLACE FUNCTION stage17_answer() RETURNS integer \
         BEGIN ATOMIC RETURN CASE WHEN true THEN 42 ELSE 0 END; END; SELECT 17;",
    )
    .collect::<std::result::Result<Vec<_>, _>>()
    .unwrap();
    assert_eq!(atomic.len(), 2);
    assert!(atomic[0].contains("THEN 42 ELSE 0 END; END"));
    assert_eq!(atomic[1], "SELECT 17");

    let continued_escape = Statements::new("SELECT E'first'\n'second\\';still string'; SELECT 18;")
        .collect::<std::result::Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(continued_escape.len(), 2);
    assert!(continued_escape[0].contains(";still string"));

    let commented_continuation = Statements::new(
        "SELECT E'first' -- join across newline\n'second\\';still string'; SELECT 19;",
    )
    .collect::<std::result::Result<Vec<_>, _>>()
    .unwrap();
    assert_eq!(commented_continuation.len(), 2);
    assert!(commented_continuation[0].contains(";still string"));
}

#[test]
fn migration_plan_rejects_invalid_input_before_runtime_work() {
    let invalid_versions = [
        Migration::new(2, "second", "SELECT 2"),
        Migration::new(1, "first", "SELECT 1"),
    ];
    assert!(matches!(
        Migrator::new(&invalid_versions).validate(),
        Err(MigrationPlanError::NonIncreasingVersion { .. })
    ));

    let transaction_control = [Migration::new(
        1,
        "escape",
        "/* hidden */ -- still hidden\n COMMIT",
    )];
    assert!(matches!(
        Migrator::new(&transaction_control).validate(),
        Err(MigrationPlanError::InvalidSql {
            error: MigrationSqlError::TransactionControl,
            ..
        })
    ));

    let commit_after_backslash_identifier = [Migration::new(
        1,
        "quoted identifier cannot hide transaction control",
        r#"SELECT e"alias\" FROM (VALUES (1)) AS t(e); COMMIT; -- ""#,
    )];
    assert!(matches!(
        Migrator::new(&commit_after_backslash_identifier).validate(),
        Err(MigrationPlanError::InvalidSql {
            error: MigrationSqlError::TransactionControl,
            ..
        })
    ));

    let commit_after_atomic_argument = [Migration::new(
        1,
        "argument names cannot start an atomic body",
        "CREATE FUNCTION f(begin atomic) RETURNS integer LANGUAGE SQL RETURN 1; \
         COMMIT; END;",
    )];
    assert!(matches!(
        Migrator::new(&commit_after_atomic_argument).validate(),
        Err(MigrationPlanError::InvalidSql {
            error: MigrationSqlError::TransactionControl,
            ..
        })
    ));

    let commit_after_case_alias = [Migration::new(
        1,
        "CASE labels cannot hide transaction control",
        "CREATE FUNCTION f() RETURNS integer LANGUAGE SQL \
         BEGIN ATOMIC SELECT 1 AS case; END; COMMIT; END;",
    )];
    assert!(matches!(
        Migrator::new(&commit_after_case_alias).validate(),
        Err(MigrationPlanError::InvalidSql {
            error: MigrationSqlError::UnsupportedAtomicCase,
            ..
        })
    ));

    let simple_case = [Migration::new(
        1,
        "ambiguous simple CASE",
        "CREATE FUNCTION f(x integer) RETURNS integer \
         BEGIN ATOMIC RETURN CASE x WHEN 1 THEN 2 ELSE 3 END; END",
    )];
    assert!(matches!(
        Migrator::new(&simple_case).validate(),
        Err(MigrationPlanError::InvalidSql {
            error: MigrationSqlError::UnsupportedAtomicCase,
            ..
        })
    ));

    let unterminated = [Migration::new(1, "broken", "SELECT $tag$broken")];
    assert!(matches!(
        Migrator::new(&unterminated).validate(),
        Err(MigrationPlanError::InvalidSql {
            error: MigrationSqlError::UnterminatedDollarQuotedString,
            ..
        })
    ));

    let empty = [Migration::new(
        1,
        "empty",
        " -- comment only;\n /* still empty */",
    )];
    assert!(matches!(
        Migrator::new(&empty).validate(),
        Err(MigrationPlanError::EmptySql { .. })
    ));

    let unclosed_group = [Migration::new(1, "broken group", "SELECT (1;")];
    assert!(matches!(
        Migrator::new(&unclosed_group).validate(),
        Err(MigrationPlanError::InvalidSql {
            error: MigrationSqlError::UnterminatedParenthesis,
            ..
        })
    ));

    let copy = [Migration::new(
        1,
        "stream takeover",
        "COPY stage17 FROM STDIN",
    )];
    assert!(matches!(
        Migrator::new(&copy).validate(),
        Err(MigrationPlanError::InvalidSql {
            error: MigrationSqlError::UnsupportedCopy,
            ..
        })
    ));

    let atomic_body = [Migration::new(
        1,
        "compound body",
        "CREATE FUNCTION answer() RETURNS integer \
         BEGIN ATOMIC RETURN 42; END",
    )];
    Migrator::new(&atomic_body).validate().unwrap();

    let nul_in_comment = [Migration::new(1, "nul", "SELECT 1; -- hidden\0")];
    assert!(matches!(
        Migrator::new(&nul_in_comment).validate(),
        Err(MigrationPlanError::InvalidSql {
            error: MigrationSqlError::InteriorNul,
            ..
        })
    ));
}

#[test]
fn applied_history_must_be_a_prefix_of_the_embedded_plan() {
    let checksum = [0; 48];
    assert_eq!(
        first_out_of_order(&[
            PreparedMigration {
                checksum,
                applied: true,
            },
            PreparedMigration {
                checksum,
                applied: false,
            },
        ]),
        None
    );
    assert_eq!(
        first_out_of_order(&[
            PreparedMigration {
                checksum,
                applied: false,
            },
            PreparedMigration {
                checksum,
                applied: true,
            },
        ]),
        Some(0)
    );
}

fn read_frontend_message(stream: &mut std::net::TcpStream) -> (u8, Vec<u8>) {
    let mut tag = [0u8; 1];
    let mut len = [0u8; 4];
    stream.read_exact(&mut tag).unwrap();
    stream.read_exact(&mut len).unwrap();
    let len = usize::try_from(i32::from_be_bytes(len)).unwrap();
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

fn authenticate(stream: &mut std::net::TcpStream) {
    let mut len = [0u8; 4];
    stream.read_exact(&mut len).unwrap();
    let len = usize::try_from(i32::from_be_bytes(len)).unwrap();
    let mut startup = vec![0u8; len - 4];
    stream.read_exact(&mut startup).unwrap();
    write_backend_message(stream, b'R', &0i32.to_be_bytes());
    write_backend_message(stream, b'Z', b"I");
    stream.flush().unwrap();
}

fn read_simple_query(stream: &mut std::net::TcpStream) -> String {
    let (tag, payload) = read_frontend_message(stream);
    assert_eq!(tag, b'Q');
    assert_eq!(payload.last(), Some(&0));
    std::str::from_utf8(&payload[..payload.len() - 1])
        .unwrap()
        .to_owned()
}

fn read_extended_query(stream: &mut std::net::TcpStream) -> String {
    let mut query = None;
    loop {
        let (tag, payload) = read_frontend_message(stream);
        if tag == b'P' {
            assert_eq!(payload.first(), Some(&0));
            let end = payload[1..].iter().position(|byte| *byte == 0).unwrap() + 1;
            query = Some(std::str::from_utf8(&payload[1..end]).unwrap().to_owned());
        }
        if tag == b'S' {
            return query.expect("extended batch contains Parse");
        }
    }
}

fn respond_command(stream: &mut std::net::TcpStream, command: &str, status: u8) {
    let mut command = command.as_bytes().to_vec();
    command.push(0);
    write_backend_message(stream, b'C', &command);
    write_backend_message(stream, b'Z', &[status]);
    stream.flush().unwrap();
}

fn respond_extended(stream: &mut std::net::TcpStream, command: &str) {
    write_backend_message(stream, b'1', b"");
    write_backend_message(stream, b'2', b"");
    write_backend_message(stream, b'n', b"");
    respond_command(stream, command, b'T');
}

fn respond_extended_with_notice(stream: &mut std::net::TcpStream, command: &str) {
    write_backend_message(stream, b'1', b"");
    write_backend_message(stream, b'2', b"");
    write_backend_message(stream, b'n', b"");
    write_backend_message(
        stream,
        b'N',
        b"SNOTICE\0C42P07\0Mrelation already exists\0\0",
    );
    respond_command(stream, command, b'T');
}

fn text_row_description() -> Vec<u8> {
    let mut payload = Vec::new();
    payload.extend_from_slice(&1i16.to_be_bytes());
    payload.extend_from_slice(b"current_database\0");
    payload.extend_from_slice(&0i32.to_be_bytes());
    payload.extend_from_slice(&0i16.to_be_bytes());
    payload.extend_from_slice(&25i32.to_be_bytes());
    payload.extend_from_slice(&(-1i16).to_be_bytes());
    payload.extend_from_slice(&(-1i32).to_be_bytes());
    payload.extend_from_slice(&0i16.to_be_bytes());
    payload
}

fn text_data_row(value: &str) -> Vec<u8> {
    let mut payload = Vec::new();
    payload.extend_from_slice(&1i16.to_be_bytes());
    payload.extend_from_slice(&i32::try_from(value.len()).unwrap().to_be_bytes());
    payload.extend_from_slice(value.as_bytes());
    payload
}

fn respond_extended_text_row(stream: &mut std::net::TcpStream, value: &str) {
    write_backend_message(stream, b'1', b"");
    write_backend_message(stream, b'2', b"");
    write_backend_message(stream, b'T', &text_row_description());
    write_backend_message(stream, b'D', &text_data_row(value));
    respond_command(stream, "SELECT 1", b'T');
}

fn is_lock_timeout_query(query: &str) -> bool {
    query.contains("set_config") && query.contains("'lock_timeout'")
}

#[test]
fn migrator_splits_and_commits_one_advisory_locked_transaction() {
    static MIGRATIONS: [Migration; 1] = [Migration::new(
        17,
        "two statements",
        "CREATE TABLE stage17_table (id BIGINT); INSERT INTO stage17_table VALUES (17);",
    )];

    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        authenticate(&mut stream);
        let mut queries = Vec::new();

        queries.push(read_simple_query(&mut stream));
        respond_command(&mut stream, "BEGIN", b'T');

        queries.push(read_extended_query(&mut stream));
        respond_extended(&mut stream, "SET");

        queries.push(read_extended_query(&mut stream));
        respond_extended(&mut stream, "SET");

        queries.push(read_extended_query(&mut stream));
        respond_extended_text_row(&mut stream, "stage17_database");

        queries.push(read_extended_query(&mut stream));
        respond_extended(&mut stream, "SELECT 1");

        queries.push(read_extended_query(&mut stream));
        respond_extended(&mut stream, "SELECT 1");

        queries.push(read_extended_query(&mut stream));
        respond_extended(&mut stream, "SELECT 1");

        queries.push(read_extended_query(&mut stream));
        respond_extended_with_notice(&mut stream, "CREATE TABLE");

        queries.push(read_extended_query(&mut stream));
        respond_extended(&mut stream, "SELECT 1");

        queries.push(read_simple_query(&mut stream));
        respond_command(&mut stream, "SELECT 0", b'T');

        queries.push(read_extended_query(&mut stream));
        respond_extended(&mut stream, "SET");

        queries.push(read_extended_query(&mut stream));
        respond_extended(&mut stream, "SELECT 1");

        queries.push(read_extended_query(&mut stream));
        respond_extended(&mut stream, "CREATE TABLE");

        queries.push(read_extended_query(&mut stream));
        respond_extended(&mut stream, "SET");

        queries.push(read_extended_query(&mut stream));
        respond_extended(&mut stream, "SELECT 1");

        queries.push(read_extended_query(&mut stream));
        respond_extended(&mut stream, "INSERT 0 1");

        queries.push(read_extended_query(&mut stream));
        respond_extended(&mut stream, "SELECT 1");

        queries.push(read_extended_query(&mut stream));
        respond_extended(&mut stream, "INSERT 0 1");

        queries.push(read_extended_query(&mut stream));
        respond_extended(&mut stream, "SELECT 1");

        queries.push(read_simple_query(&mut stream));
        respond_command(&mut stream, "COMMIT", b'I');

        queries
    });

    let config = Config::new_in(Gpa::process())
        .unwrap()
        .with_host("127.0.0.1")
        .unwrap()
        .with_port(port)
        .with_user("testuser")
        .unwrap();
    let (sender, receiver) = std::sync::mpsc::sync_channel(1);
    Runtime::new().unwrap().block_on(256 * 1024, move |system| {
        let deadline = Deadline::after(system.now(), std::time::Duration::from_secs(5));
        let mut connection = Connection::connect_in(system, &config, deadline, Gpa::process())
            .expect("connect migration test client");
        let result =
            Migrator::new(&MIGRATIONS).run_in(system, &mut connection, deadline, Gpa::process());
        sender.send((result, connection.is_reusable())).unwrap();
    });

    let (report, reusable) = receiver.recv().unwrap();
    assert_eq!(
        report.unwrap(),
        MigrationReport {
            already_applied: 0,
            applied: 1,
        }
    );
    assert!(reusable);

    let queries = server.join().unwrap();
    assert_eq!(queries[0], "BEGIN");
    assert_eq!(queries[1], "SET TRANSACTION ISOLATION LEVEL READ COMMITTED");
    assert_eq!(queries[2], "SET LOCAL standard_conforming_strings TO on");
    assert_eq!(queries[3], "SELECT current_database()");
    assert!(is_lock_timeout_query(&queries[4]));
    assert!(queries[5].contains("pg_advisory_xact_lock"));
    assert!(is_lock_timeout_query(&queries[6]));
    assert!(queries[7].contains("CREATE TABLE IF NOT EXISTS _sqlx_migrations"));
    assert!(is_lock_timeout_query(&queries[8]));
    assert!(queries[9].contains("SELECT version, description"));
    assert_eq!(queries[10], "SET LOCAL standard_conforming_strings TO on");
    assert!(is_lock_timeout_query(&queries[11]));
    assert_eq!(queries[12], "CREATE TABLE stage17_table (id BIGINT)");
    assert_eq!(queries[13], "SET LOCAL standard_conforming_strings TO on");
    assert!(is_lock_timeout_query(&queries[14]));
    assert_eq!(queries[15], "INSERT INTO stage17_table VALUES (17)");
    assert!(is_lock_timeout_query(&queries[16]));
    assert!(queries[17].contains("INSERT INTO _sqlx_migrations"));
    assert!(is_lock_timeout_query(&queries[18]));
    assert_eq!(queries[19], "COMMIT");
}

#[test]
fn advisory_lock_timeout_closes_the_backend_transaction() {
    static MIGRATIONS: [Migration; 1] = [Migration::new(17, "lock timeout", "SELECT 17")];

    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        authenticate(&mut stream);
        assert_eq!(read_simple_query(&mut stream), "BEGIN");
        respond_command(&mut stream, "BEGIN", b'T');
        assert_eq!(
            read_extended_query(&mut stream),
            "SET TRANSACTION ISOLATION LEVEL READ COMMITTED"
        );
        respond_extended(&mut stream, "SET");
        assert_eq!(
            read_extended_query(&mut stream),
            "SET LOCAL standard_conforming_strings TO on"
        );
        respond_extended(&mut stream, "SET");
        assert_eq!(
            read_extended_query(&mut stream),
            "SELECT current_database()"
        );
        respond_extended_text_row(&mut stream, "stage17_database");
        assert!(is_lock_timeout_query(&read_extended_query(&mut stream)));
        respond_extended(&mut stream, "SELECT 1");
        assert!(read_extended_query(&mut stream).contains("pg_advisory_xact_lock"));

        stream
            .set_read_timeout(Some(std::time::Duration::from_secs(3)))
            .unwrap();
        let mut byte = [0; 1];
        match stream.read(&mut byte) {
            Ok(0) => true,
            Err(error)
                if matches!(
                    error.kind(),
                    std::io::ErrorKind::ConnectionReset
                        | std::io::ErrorKind::ConnectionAborted
                        | std::io::ErrorKind::BrokenPipe
                ) =>
            {
                true
            }
            _ => false,
        }
    });

    let config = Config::new_in(Gpa::process())
        .unwrap()
        .with_host("127.0.0.1")
        .unwrap()
        .with_port(port)
        .with_user("testuser")
        .unwrap();
    let (sender, receiver) = std::sync::mpsc::sync_channel(1);
    Runtime::new().unwrap().block_on(256 * 1024, move |system| {
        let connect_deadline = Deadline::after(system.now(), std::time::Duration::from_secs(5));
        let mut connection =
            Connection::connect_in(system, &config, connect_deadline, Gpa::process()).unwrap();
        let deadline = Deadline::after(system.now(), std::time::Duration::from_secs(1));
        let error = Migrator::new(&MIGRATIONS)
            .run_in(system, &mut connection, deadline, Gpa::process())
            .unwrap_err();
        sender.send((error, connection.is_reusable())).unwrap();
    });

    let (error, reusable) = receiver.recv().unwrap();
    assert!(matches!(
        error,
        MigrationError::Postgres(PostgresError::Timeout(TimeoutPhase::Query))
    ));
    assert!(!reusable);
    assert!(
        server.join().unwrap(),
        "timed-out backend socket stayed open"
    );
}

#[test]
fn migration_scratch_allocation_failure_happens_before_wire_io() {
    static MIGRATIONS: [Migration; 1] = [Migration::new(17, "allocation", "SELECT 17")];

    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        authenticate(&mut stream);

        // The first post-authentication message must be this probe. In particular, a failed
        // migration preparation must not expose BEGIN or any other partial protocol prefix.
        let query = read_simple_query(&mut stream);
        respond_command(&mut stream, "SELECT 1", b'I');
        query
    });

    let config = Config::new_in(Gpa::process())
        .unwrap()
        .with_host("127.0.0.1")
        .unwrap()
        .with_port(port)
        .with_user("testuser")
        .unwrap();
    let (sender, receiver) = std::sync::mpsc::sync_channel(1);
    Runtime::new().unwrap().block_on(256 * 1024, move |system| {
        let deadline = Deadline::after(system.now(), std::time::Duration::from_secs(5));
        let mut connection = Connection::connect_in(system, &config, deadline, Gpa::process())
            .expect("connect allocation test client");
        let mut empty = [];
        let scratch = FixedBufferAllocator::new(&mut empty);
        let error = Migrator::new(&MIGRATIONS)
            .run_in(system, &mut connection, deadline, &scratch)
            .unwrap_err();
        let reusable_before_probe = connection.is_reusable();
        let probe = connection.execute_in(system, "SELECT 1", deadline, Gpa::process());
        sender
            .send((error, reusable_before_probe, probe.is_ok()))
            .unwrap();
    });

    let (error, reusable_before_probe, probe_succeeded) = receiver.recv().unwrap();
    assert!(matches!(error, MigrationError::Allocation));
    assert!(reusable_before_probe);
    assert!(probe_succeeded);
    assert_eq!(server.join().unwrap(), "SELECT 1");
}
