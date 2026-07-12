use std::io::{Read, Write};

use default_postgresql::PoolConfig;

use super::*;

#[test]
fn database_pool_sheds_while_leased_and_returns_idle_connection() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut len = [0u8; 4];
        stream.read_exact(&mut len).unwrap();
        let len = usize::try_from(i32::from_be_bytes(len)).unwrap();
        let mut startup = vec![0u8; len - 4];
        stream.read_exact(&mut startup).unwrap();

        stream.write_all(b"R\0\0\0\x08\0\0\0\0").unwrap();
        stream.write_all(b"Z\0\0\0\x05I").unwrap();
        stream.flush().unwrap();
    });

    let runtime = runner::Runtime::new().unwrap();
    runtime.block_on(64 * 1024, move |system| {
        let gpa = Gpa::process();
        let config = Config::new_in(gpa.clone())
            .unwrap()
            .with_host("127.0.0.1")
            .unwrap()
            .with_port(port)
            .with_user("testuser")
            .unwrap();
        let pool = Pool::with_config_in(
            config,
            PoolConfig::default().with_max_connections(1),
            gpa.clone(),
        )
        .unwrap();
        let context = WorkerContext {
            router: Router::new_in(gpa.clone()).unwrap(),
            db: pool,
            http: Client::new_in("http://httpbin.org", gpa.clone()).unwrap(),
            server: Server::new_in(gpa.clone()),
            admission: ConnectionAdmission::new_in(MAX_CONNECTIONS_PER_WORKER, gpa).unwrap(),
        };

        let lease = match context.db.try_acquire(system, Deadline::NEVER) {
            Ok(Some(lease)) => lease,
            Err(_) => panic!("ready database connection was not leased"),
            Ok(None) => panic!("new database pool unexpectedly exhausted"),
        };
        assert_eq!(context.db.stats().leased, 1);
        assert!(
            context
                .db
                .try_acquire(system, Deadline::NEVER)
                .unwrap()
                .is_none()
        );

        drop(lease);
        let stats = context.db.stats();
        assert_eq!((stats.open, stats.idle, stats.leased), (1, 1, 0));
    });
    server.join().unwrap();
}
