#![feature(allocator_api)]

//! Cooperative HTTP + PostgreSQL example (router, admission, SSE, WebSocket).
//!
//! ```text
//! cargo run --bin http_server
//! cargo run --bin http_server -- --multi
//! cargo run --bin http_server -- --multi --shared-clients
//! ```
//!
//! Default multi mode builds Worker HTTP + PG clients per OS thread on [`Gpa`].
//! `--shared-clients` builds one Shared client/pool on [`ProcessHeap`] for all workers;

use std::{alloc::Allocator, net::SocketAddr, time::Duration};

use anyhow::Result;
use clap::Parser;
use default_http::{
    Client, ConnectionAdmission, Handler, Method, Params, Router, Server, Share,
    Shared as HttpShared, SseMessage, WebSocketAccept, WebSocketMessageKind, Worker as HttpWorker,
    server::{Request, ResponseWriter},
};
use default_memory::{Gpa, ProcessHeap};
use default_postgresql::{
    Config, Pool, PoolConfig, PoolShare, Shared as PgShared, Worker as PgWorker,
};
#[cfg(target_os = "linux")]
use default_runner_linux as runner;
#[cfg(target_os = "windows")]
use default_runner_windows as runner;
use default_system::{Deadline, Socket, System};
use runner::Cluster;

const PORT: u16 = 8080;
const STACK_SIZE: usize = 256 * 1024;
const NUM_WORKERS: usize = 3;
const MAX_CONNECTIONS_PER_WORKER: usize = 1_024;
const DATABASE_OPERATION_TIMEOUT: Duration = Duration::from_secs(30);
const UPSTREAM_HTTP_TIMEOUT: Duration = Duration::from_secs(10);
const RESPONSE_WRITE_RESERVE: Duration = Duration::from_millis(250);
const DB_URL: &str = "postgresql://postgres:secret@127.0.0.1/postgres";

type WorkerGpa = Gpa<'static>;
type WorkerServer = Server<WorkerGpa>;

fn proxy_deadline(system: &dyn System, handler_deadline: Deadline) -> Deadline {
    let upstream = Deadline::after(system.now(), UPSTREAM_HTTP_TIMEOUT);
    let reserved_handler = handler_deadline
        .instant()
        .map_or(Deadline::NEVER, |instant| {
            Deadline::at(
                instant
                    .checked_sub(RESPONSE_WRITE_RESERVE)
                    .unwrap_or_else(|| system.now()),
            )
        });
    upstream.earliest(reserved_handler)
}

struct WorkerContext<A, S, PA, PS>
where
    A: Allocator + Clone + 'static,
    S: Share + 'static,
    PA: Allocator + Clone + 'static,
    PS: PoolShare + 'static,
{
    router: Router<AppState<A, S>, WorkerGpa>,
    db: Pool<PA, PS>,
    http: Client<A, S>,
    server: WorkerServer,
    admission: ConnectionAdmission<WorkerGpa>,
}

struct AppState<A, S>
where
    A: Allocator + Clone + 'static,
    S: Share + 'static,
{
    http: Client<A, S>,
}

#[allow(clippy::result_large_err)]
fn database_pool_worker(gpa: WorkerGpa) -> default_postgresql::Result<Pool<WorkerGpa, PgWorker>> {
    let config = Config::from_str_in(DB_URL, gpa.clone())?;
    Pool::worker_in(config, PoolConfig::default().with_max_connections(1), gpa)
}

#[allow(clippy::result_large_err)]
fn database_pool_shared(
    heap: ProcessHeap,
    max_connections: usize,
) -> default_postgresql::Result<Pool<ProcessHeap, PgShared>> {
    let config = Config::from_str_in(DB_URL, heap)?;
    Pool::shared_in(
        config,
        PoolConfig::default().with_max_connections(max_connections),
        heap,
    )
}

#[derive(Parser, Debug)]
#[command(
    name = "http_server",
    about = "Cooperative HTTP and PostgreSQL server example"
)]
struct Cli {
    /// Run the server in multi-threaded cluster mode
    #[arg(long)]
    multi: bool,
    /// One Shared HTTP client + PG pool for all workers (requires `--multi`).
    #[arg(long, requires = "multi")]
    shared_clients: bool,
}

fn main() -> Result<()> {
    let args = Cli::parse();

    match (args.multi, args.shared_clients) {
        (false, _) => run_single_threaded(),
        (true, false) => run_multi_threaded_worker(),
        (true, true) => run_multi_threaded_shared(),
    }
}

fn handler<A, S, F>(allocator: WorkerGpa, f: F) -> Handler<AppState<A, S>, WorkerGpa>
where
    A: Allocator + Clone + 'static,
    S: Share + 'static,
    F: for<'exchange, 'request, 'route, 'params, 'writer> Fn(
            &'exchange dyn default_system::System,
            &'request mut Request<'exchange>,
            &'params Params<'route, WorkerGpa>,
            &'writer mut ResponseWriter<'exchange>,
            &mut AppState<A, S>,
        ) -> default_http::Result<()>
        + Send
        + Sync
        + 'static,
{
    let handler = Box::try_new_in(f, allocator).expect("allocate HTTP handler");
    let handler: Handler<AppState<A, S>, WorkerGpa> = handler;
    handler
}

fn build_router<A, S, PA, PS>(gpa: WorkerGpa) -> Router<AppState<A, S>, WorkerGpa>
where
    A: Allocator + Clone + 'static,
    S: Share + 'static,
    PA: Allocator + Clone + 'static,
    PS: PoolShare + 'static,
{
    let mut router = Router::new_in(gpa.clone()).expect("allocate HTTP router");

    // GET /
    router
        .insert(
            Method::Get,
            "/",
            handler(gpa.clone(), |_system, _req, _params, w, _state| {
                let current_thread = std::thread::current();
                let thread_name = current_thread.name().unwrap_or("main");
                let body = default_system::format_in!(
                    w.arena(),
                    "Welcome to the default-framework unified HTTP server!\n\
             Handled by thread: {}\n\
             Try endpoints: /db, /http, /events, /ws, /users/:id",
                    thread_name
                );
                w.send(w.text(&body)?)?;
                Ok(())
            }),
        )
        .unwrap();

    // GET /db
    router
        .insert(
            Method::Get,
            "/db",
            handler(gpa.clone(), |system, _req, _params, w, _state| {
                let current_thread = std::thread::current();
                let thread_name = current_thread.name().unwrap_or("main");
                let deadline = Deadline::after(system.now(), DATABASE_OPERATION_TIMEOUT);

                runner::with_context::<WorkerContext<A, S, PA, PS>, _>(|ctx| {
                    let mut db = match ctx.db.try_acquire(system, deadline) {
                        Ok(Some(db)) => db,
                        Ok(None) => {
                            let body = default_system::format_in!(
                                w.arena(),
                                "[{}] Database connection is busy; retry this request",
                                thread_name
                            );
                            let response = w.text(&body)?.with_status(503);
                            w.send(response)?;
                            return Ok(());
                        }
                        Err(error) => {
                            let body = default_system::format_in!(
                                w.arena(),
                                "[{}] Database reconnect failed: {}\n\
                                 Start Postgres with:\n\
                                 docker run --name pg-test -e POSTGRES_PASSWORD=secret -e POSTGRES_DB=postgres -p 5432:5432 -d postgres",
                                thread_name,
                                error
                            );
                            let response = w.text(&body)?.with_status(503);
                            w.send(response)?;
                            return Ok(());
                        }
                    };

                    let (status, body) = match db.connection_mut().execute_in(
                        system,
                        "SELECT version(), current_database(), current_user;",
                        deadline,
                        w.arena(),
                    ) {
                        Ok(result) => {
                            let version = result.rows()[0].get::<&str>(0).unwrap();
                            let db_name = result.rows()[0].get::<&str>(1).unwrap();
                            let user = result.rows()[0].get::<&str>(2).unwrap();

                            (
                                200,
                                default_system::format_in!(
                                    w.arena(),
                                    "[{}] Database connection OK (Allocated in Arena)!\n\nVersion: {}\nDatabase: {}\nUser: {}",
                                    thread_name,
                                    version,
                                    db_name,
                                    user
                                ),
                            )
                        }
                        Err(e) => {
                            let status = if db.connection().is_reusable() {
                                500
                            } else {
                                503
                            };
                            (
                                status,
                                default_system::format_in!(
                                    w.arena(),
                                    "[{}] Database query error: {}",
                                    thread_name,
                                    e
                                ),
                            )
                        }
                    };
                    drop(db);

                    let response = w.text(&body)?.with_status(status);
                    w.send(response)?;
                    Ok(())
                })
            }),
        )
        .unwrap();

    // GET /http
    router
        .insert(
            Method::Get,
            "/http",
            handler(gpa.clone(), |system, _req, _params, w, state| {
                let current_thread = std::thread::current();
                let thread_name = current_thread.name().unwrap_or("main");
                println!("[{}] Forwarding request to httpbin.org...", thread_name);
                let upstream_deadline = proxy_deadline(system, w.handler_deadline());
                let req_res = state
                    .http
                    .get("/get")
                    .and_then(|req| req.send(system, upstream_deadline));

                let mut resp = match req_res {
                    Ok(r) => r,
                    Err(e) => {
                        let body = default_system::format_in!(
                            w.arena(),
                            "[{}] Failed to contact httpbin: {}",
                            thread_name,
                            e
                        );
                        let err_resp = w.text(&body)?.with_status(502);
                        w.send(err_resp)?;
                        return Ok(());
                    }
                };

                match resp.bytes_in(system, w.arena()) {
                    Ok(bytes) => {
                        let body_str = std::str::from_utf8(&bytes).unwrap_or("invalid utf8");
                        w.send(w.json(body_str)?)?;
                    }
                    Err(e) => {
                        let body = default_system::format_in!(
                            w.arena(),
                            "[{}] Failed to read response body: {}",
                            thread_name,
                            e
                        );
                        let err_resp = w.text(&body)?.with_status(502);
                        w.send(err_resp)?;
                    }
                }
                Ok(())
            }),
        )
        .unwrap();

    // GET /events
    router
        .insert(
            Method::Get,
            "/events",
            handler(gpa.clone(), |_system, _req, _params, w, _state| {
                let headers = default_http::Headers::new_in(w.arena());
                let mut events = w.start_sse(&headers)?;
                events.send(SseMessage::comment("connected"))?;
                events.send(
                    SseMessage::new("ready")
                        .with_event("status")
                        .with_id("1")
                        .with_retry_millis(3000),
                )?;
                events.finish()?;
                Ok(())
            }),
        )
        .unwrap();

    // GET /ws
    router
        .insert(
            Method::Get,
            "/ws",
            handler(gpa.clone(), |system, req, _params, w, _state| {
                let arena = w.arena();
                let mut socket = w.accept_websocket(req, WebSocketAccept::new())?;
                let message = socket.read_message_in(system, 64 * 1024, arena)?;
                match message.kind() {
                    WebSocketMessageKind::Text => {
                        socket
                            .send_text(system, message.text().expect("validated WebSocket text"))?;
                    }
                    WebSocketMessageKind::Binary => {
                        socket.send_binary(system, message.payload())?
                    }
                    WebSocketMessageKind::Close => return Ok(()),
                    WebSocketMessageKind::Ping | WebSocketMessageKind::Pong => {
                        unreachable!("read_message_in handles control traffic internally")
                    }
                    _ => return Err(default_http::WebSocketError::InvalidFrame.into()),
                }
                socket.send_close(system, 1000, "echo complete")?;
                Ok(())
            }),
        )
        .unwrap();

    // GET /users/:id
    router
        .insert(
            Method::Get,
            "/users/:id",
            handler(gpa, |_system, _req, params, w, _state| {
                let current_thread = std::thread::current();
                let thread_name = current_thread.name().unwrap_or("main");
                let user_id = params.get("id").unwrap_or("unknown");
                let body = default_system::format_in!(
                    w.arena(),
                    "[{}] Handled GET /users/:id\nUser ID: {}",
                    thread_name,
                    user_id
                );
                w.send(w.text(&body)?)?;
                Ok(())
            }),
        )
        .unwrap();

    router
}

fn serve_connection_routed<A, S, PA, PS>(
    system: &dyn default_system::System,
    client: &Socket,
    http_client: &Client<A, S>,
    http_server: &WorkerServer,
) where
    A: Allocator + Clone + 'static,
    S: Share + 'static,
    PA: Allocator + Clone + 'static,
    PS: PoolShare + 'static,
{
    let mut state = AppState {
        http: http_client.clone(),
    };

    let serve_res = http_server.serve_connection(system, client, |system, request, w| {
        runner::with_context::<WorkerContext<A, S, PA, PS>, _>(|ctx| {
            match ctx
                .router
                .match_route(request.method(), request.path())
                .map_err(|_| default_http::HttpError::AllocationFailed)?
            {
                Some((handler, params)) => handler(system, request, &params, w, &mut state),
                None => w.send(w.status_response(404)),
            }
        })
    });

    if let Err(e) = serve_res {
        eprintln!("Error serving connection: {}", e);
    }
}

fn warm_db<A, S>(system: &dyn System, db: &Pool<A, S>, label: &str)
where
    A: Allocator + Clone,
    S: PoolShare,
{
    let deadline = Deadline::after(system.now(), DATABASE_OPERATION_TIMEOUT);
    match db.warm(system, 1, deadline) {
        Ok(_) => println!("{label} connected to PostgreSQL successfully!"),
        Err(e) => {
            eprintln!("\n{label} warning: Failed to connect to PostgreSQL: {e}");
            eprintln!("To run a local Postgres instance for testing, you can use Docker:");
            eprintln!(
                "  docker run --name pg-test -e POSTGRES_PASSWORD=secret -e POSTGRES_DB=postgres -p 5432:5432 -d postgres\n"
            );
        }
    }
}

fn run_single_threaded() -> Result<()> {
    let runtime = runner::Runtime::new()?;
    println!(
        "Starting SINGLE-THREADED HTTP server on 127.0.0.1:{} (Worker clients)...",
        PORT
    );

    runtime.block_on(STACK_SIZE, move |system| {
        let gpa = Gpa::process();
        let db = database_pool_worker(gpa.clone()).expect("allocate PostgreSQL pool");
        warm_db(system, &db, "Single-thread");

        let context = WorkerContext {
            router: build_router::<WorkerGpa, HttpWorker, WorkerGpa, PgWorker>(gpa.clone()),
            db,
            http: Client::worker_in("http://httpbin.org", gpa.clone())
                .expect("allocate HTTP client"),
            server: Server::new_in(gpa.clone()),
            admission: ConnectionAdmission::new_in(MAX_CONNECTIONS_PER_WORKER, gpa)
                .expect("allocate connection admission state"),
        };
        let http_client = context.http.clone();
        let http_server = context.server.clone();
        let admission = context.admission.clone();

        runner::with_context_raw(&context, move || {
            let addr = SocketAddr::from(([127, 0, 0, 1], PORT));
            let (listener, bound) = Socket::bind(addr).expect("failed to bind socket");
            println!("Server listening on http://{}...", bound);

            loop {
                match system.accept(&listener) {
                    Ok(client) => {
                        let Some(permit) = admission.try_acquire() else {
                            drop(client);
                            continue;
                        };
                        let http_client = http_client.clone();
                        let http_server = http_server.clone();

                        runner::spawn(STACK_SIZE, move |system| {
                            let _permit = permit;
                            serve_connection_routed::<WorkerGpa, HttpWorker, WorkerGpa, PgWorker>(
                                system,
                                &client,
                                &http_client,
                                &http_server,
                            );
                        });
                    }
                    Err(e) => {
                        eprintln!("Accept error: {}", e);
                    }
                }
            }
        });
    });

    Ok(())
}

fn run_multi_threaded_worker() -> Result<()> {
    let mut cluster = Cluster::new().pin_to_cores(true);
    let mut senders = Vec::new();

    for i in 0..NUM_WORKERS {
        let (tx, rx) = runner::channel::<Socket>();
        senders.push(tx);

        cluster = cluster.worker_with_context(
            format!("worker-{}", i),
            STACK_SIZE,
            move |system, worker| {
                println!(
                    "Worker {} (core {:?}) started [Worker clients]",
                    worker.index, worker.core
                );

                let gpa = Gpa::process();
                let db = database_pool_worker(gpa.clone()).expect("allocate PostgreSQL pool");
                warm_db(system, &db, &format!("Worker {}", worker.index));

                WorkerContext {
                    router: build_router::<WorkerGpa, HttpWorker, WorkerGpa, PgWorker>(gpa.clone()),
                    db,
                    http: Client::worker_in("http://httpbin.org", gpa.clone())
                        .expect("allocate HTTP client"),
                    server: Server::new_in(gpa.clone()),
                    admission: ConnectionAdmission::new_in(MAX_CONNECTIONS_PER_WORKER, gpa)
                        .expect("allocate connection admission state"),
                }
            },
            move |system, context, _worker| {
                let http_client = context.http.clone();
                let http_server = context.server.clone();

                loop {
                    let client = rx.recv(system);
                    let Some(permit) = context.admission.try_acquire() else {
                        drop(client);
                        continue;
                    };
                    let http_client = http_client.clone();
                    let http_server = http_server.clone();

                    runner::spawn(STACK_SIZE, move |system| {
                        let _permit = permit;
                        serve_connection_routed::<WorkerGpa, HttpWorker, WorkerGpa, PgWorker>(
                            system,
                            &client,
                            &http_client,
                            &http_server,
                        );
                    });
                }
            },
        );
    }

    attach_listener(cluster, senders, "MULTI-THREADED (Worker clients)")
}

fn run_multi_threaded_shared() -> Result<()> {
    let heap = ProcessHeap::new();
    let shared_http =
        Client::shared_in("http://httpbin.org", heap).expect("allocate shared HTTP client");
    let shared_db =
        database_pool_shared(heap, NUM_WORKERS).expect("allocate shared PostgreSQL pool");

    let mut cluster = Cluster::new().pin_to_cores(true);
    let mut senders = Vec::new();

    for i in 0..NUM_WORKERS {
        let (tx, rx) = runner::channel::<Socket>();
        senders.push(tx);
        let http = shared_http.clone();
        let db = shared_db.clone();

        cluster = cluster.worker_with_context(
            format!("worker-{}", i),
            STACK_SIZE,
            move |system, worker| {
                println!(
                    "Worker {} (core {:?}) started [Shared clients]",
                    worker.index, worker.core
                );

                let gpa = Gpa::process();
                let db = db.clone();
                let http = http.clone();
                warm_db(system, &db, &format!("Worker {}", worker.index));

                WorkerContext {
                    router: build_router::<ProcessHeap, HttpShared, ProcessHeap, PgShared>(
                        gpa.clone(),
                    ),
                    db,
                    http,
                    server: Server::new_in(gpa.clone()),
                    admission: ConnectionAdmission::new_in(MAX_CONNECTIONS_PER_WORKER, gpa)
                        .expect("allocate connection admission state"),
                }
            },
            move |system, context, _worker| {
                let http_client = context.http.clone();
                let http_server = context.server.clone();

                loop {
                    let client = rx.recv(system);
                    let Some(permit) = context.admission.try_acquire() else {
                        drop(client);
                        continue;
                    };
                    let http_client = http_client.clone();
                    let http_server = http_server.clone();

                    runner::spawn(STACK_SIZE, move |system| {
                        let _permit = permit;
                        serve_connection_routed::<ProcessHeap, HttpShared, ProcessHeap, PgShared>(
                            system,
                            &client,
                            &http_client,
                            &http_server,
                        );
                    });
                }
            },
        );
    }

    attach_listener(
        cluster,
        senders,
        "MULTI-THREADED (Shared HTTP + PG clients)",
    )
}

fn attach_listener(
    mut cluster: Cluster,
    senders: Vec<runner::Sender<Socket>>,
    mode_label: &str,
) -> Result<()> {
    let senders_clone = senders.clone();

    cluster = cluster.worker_with_context(
        "listener",
        STACK_SIZE,
        move |_io, worker| {
            let addr = SocketAddr::from(([127, 0, 0, 1], PORT));
            let (listener, bound) = Socket::bind(addr).expect("failed to bind listener socket");
            println!(
                "Listener (core {:?}) started on http://{}...",
                worker.core, bound
            );
            (listener, senders_clone.clone())
        },
        move |system, context, _worker| {
            let (listener, senders) = context;
            let mut rr = 0;
            loop {
                match system.accept(listener) {
                    Ok(client) => {
                        senders[rr].send(client);
                        rr = (rr + 1) % NUM_WORKERS;
                    }
                    Err(e) => {
                        eprintln!("Accept error: {}", e);
                    }
                }
            }
        },
    );

    println!("Starting {} on 127.0.0.1:{}...", mode_label, PORT);
    let handle = cluster.run()?;
    handle.join();

    Ok(())
}

#[cfg(test)]
mod http_server_test;
