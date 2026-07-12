use std::{
    alloc::Global,
    cell::Cell,
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    rc::Rc,
    thread,
    time::Duration,
};

#[cfg(target_os = "linux")]
use default_runner_linux as runner;
#[cfg(target_os = "windows")]
use default_runner_windows as runner;
use default_system::{Deadline, System, TerminalState};
use runner::Runtime;

use crate::{Client, Config, HttpError, TimeoutPhase, WebSocketEntropy};

const SHORT_DEADLINE: Duration = Duration::from_millis(150);
const SERVER_STALL: Duration = Duration::from_millis(500);

fn read_request_head(stream: &mut TcpStream) {
    let _ = read_request_head_bytes(stream);
}

fn read_request_head_bytes(stream: &mut TcpStream) -> Vec<u8> {
    stream
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    let mut buffered = Vec::new();
    let mut chunk = [0u8; 512];
    loop {
        let count = stream.read(&mut chunk).expect("read request head");
        if count == 0 {
            return buffered;
        }
        buffered.extend_from_slice(&chunk[..count]);
        if buffered.windows(4).any(|window| window == b"\r\n\r\n") {
            return buffered;
        }
    }
}

struct CountingEntropy {
    calls: Rc<Cell<usize>>,
}

impl WebSocketEntropy for CountingEntropy {
    fn fill(&mut self, output: &mut [u8]) -> std::io::Result<()> {
        self.calls.set(self.calls.get() + 1);
        output.fill(7);
        Ok(())
    }
}

#[test]
fn expired_exchange_deadline_fails_before_resolution() {
    Runtime::new()
        .unwrap()
        .block_on(256 * 1024, |system: &dyn System| {
            let error = Client::new_in("http://deadline.invalid", Global)
                .unwrap()
                .get("/")
                .unwrap()
                .send(system, Deadline::at(system.now()))
                .err()
                .expect("an expired deadline must fail");
            assert!(matches!(error, HttpError::Timeout(TimeoutPhase::Resolve)));
        });
}

#[test]
fn one_exchange_deadline_bounds_response_head_and_body() {
    let head_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let head_address = head_listener.local_addr().unwrap();
    let head_server = thread::spawn(move || {
        let (mut stream, _) = head_listener.accept().unwrap();
        read_request_head(&mut stream);
        thread::sleep(SERVER_STALL);
    });

    Runtime::new()
        .unwrap()
        .block_on(256 * 1024, move |system: &dyn System| {
            let deadline = Deadline::after(system.now(), SHORT_DEADLINE);
            let error = Client::new_in(&format!("http://{head_address}"), Global)
                .unwrap()
                .get("/")
                .unwrap()
                .send(system, deadline)
                .err()
                .expect("a stalled response head must time out");
            assert!(matches!(
                error,
                HttpError::Timeout(TimeoutPhase::ResponseHead)
            ));
        });
    head_server.join().unwrap();

    let body_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let body_address = body_listener.local_addr().unwrap();
    let body_server = thread::spawn(move || {
        let (mut stream, _) = body_listener.accept().unwrap();
        read_request_head(&mut stream);
        stream
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 1\r\n\r\n")
            .unwrap();
        stream.flush().unwrap();
        thread::sleep(SERVER_STALL);
    });

    Runtime::new()
        .unwrap()
        .block_on(256 * 1024, move |system: &dyn System| {
            let deadline = Deadline::after(system.now(), SHORT_DEADLINE);
            let mut response = Client::new_in(&format!("http://{body_address}"), Global)
                .unwrap()
                .get("/")
                .unwrap()
                .send(system, deadline)
                .unwrap();
            let error = response
                .read(system, &mut [0u8; 1])
                .expect_err("a stalled body must time out");
            assert!(matches!(
                error,
                HttpError::Timeout(TimeoutPhase::ResponseBody)
            ));
            assert_eq!(response.terminal_state(), TerminalState::Failed);
        });
    body_server.join().unwrap();
}

#[test]
fn streaming_writer_keeps_the_start_deadline() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        read_request_head(&mut stream);
        let mut byte = [0u8; 1];
        let _ = stream.read(&mut byte);
    });

    Runtime::new()
        .unwrap()
        .block_on(256 * 1024, move |system: &dyn System| {
            let deadline = Deadline::after(system.now(), SHORT_DEADLINE);
            let mut writer = Client::new_in(&format!("http://{address}"), Global)
                .unwrap()
                .post("/")
                .unwrap()
                .start_fixed(system, 1, deadline)
                .unwrap();
            system.sleep(SHORT_DEADLINE + Duration::from_millis(50));
            let error = writer
                .write(system, b"x")
                .expect_err("a delayed streaming write must retain the start deadline");
            assert!(matches!(
                error,
                HttpError::Timeout(TimeoutPhase::RequestWrite)
            ));
            assert_eq!(writer.terminal_state(), TerminalState::Failed);
        });
    server.join().unwrap();
}

#[test]
fn tls_handshake_has_its_own_timeout_phase() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let server = thread::spawn(move || {
        let (_stream, _) = listener.accept().unwrap();
        thread::sleep(SERVER_STALL);
    });

    Runtime::new()
        .unwrap()
        .block_on(256 * 1024, move |system: &dyn System| {
            let client = Client::with_config_in(
                &format!("https://{address}"),
                Config::default().with_tls_config(Some(crate::default_tls_config())),
                Global,
            )
            .unwrap();
            let error = client
                .get("/")
                .unwrap()
                .send(system, Deadline::after(system.now(), SHORT_DEADLINE))
                .err()
                .expect("a silent TLS peer must time out");
            assert!(matches!(
                error,
                HttpError::Timeout(TimeoutPhase::TlsHandshake)
            ));
        });
    server.join().unwrap();
}

#[test]
fn sse_uses_a_fresh_per_event_deadline_without_consuming_on_preexpiry() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        read_request_head(&mut stream);
        stream
            .write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: 13\r\n\r\ndata: ready\n\n",
            )
            .unwrap();
        stream.flush().unwrap();
    });

    Runtime::new()
        .unwrap()
        .block_on(256 * 1024, move |system: &dyn System| {
            let handshake_deadline = Deadline::after(system.now(), SHORT_DEADLINE);
            let response = Client::new_in(&format!("http://{address}"), Global)
                .unwrap()
                .get("/events")
                .unwrap()
                .send(system, handshake_deadline)
                .unwrap();
            system.sleep(SHORT_DEADLINE + Duration::from_millis(50));

            let mut events = response.into_sse_in(Global).unwrap();
            let error = events
                .read_event(system, Deadline::at(system.now()))
                .err()
                .expect("a pre-expired event deadline must fail");
            assert!(matches!(error, HttpError::Timeout(TimeoutPhase::SseRead)));
            assert_eq!(events.terminal_state(), TerminalState::Active);

            let event = events
                .read_event(
                    system,
                    Deadline::after(system.now(), Duration::from_secs(1)),
                )
                .unwrap()
                .unwrap();
            assert_eq!(event.data(), "ready");
        });
    server.join().unwrap();
}

#[test]
fn websocket_preexpired_operations_are_retryable_and_do_not_consume_entropy() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let request = read_request_head_bytes(&mut stream);
        let request = std::str::from_utf8(&request).unwrap();
        let key = request
            .lines()
            .find_map(|line| {
                let (name, value) = line.split_once(':')?;
                name.eq_ignore_ascii_case("sec-websocket-key")
                    .then(|| value.trim())
            })
            .expect("client WebSocket key");
        let (accept, length) = crate::websocket::accept_value(key).unwrap();
        write!(
            stream,
            "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {}\r\n\r\n",
            std::str::from_utf8(&accept[..length]).unwrap()
        )
        .unwrap();
        stream.write_all(b"\x81\x02ok").unwrap();
        stream.flush().unwrap();
    });

    Runtime::new()
        .unwrap()
        .block_on(256 * 1024, move |system: &dyn System| {
            let calls = Rc::new(Cell::new(0));
            let entropy = CountingEntropy {
                calls: calls.clone(),
            };
            let mut websocket = Client::new_in(&format!("ws://{address}"), Global)
                .unwrap()
                .websocket("/")
                .unwrap()
                .upgrade_websocket(
                    system,
                    Deadline::after(system.now(), Duration::from_secs(1)),
                    entropy,
                )
                .unwrap();
            assert_eq!(calls.get(), 1, "the handshake consumes one entropy fill");

            let expired = Deadline::at(system.now());
            let write_error = websocket
                .send_text(system, expired, "late")
                .expect_err("a pre-expired write must fail");
            assert!(matches!(
                write_error,
                HttpError::Timeout(TimeoutPhase::WebSocketWrite)
            ));
            assert_eq!(calls.get(), 1, "pre-expiry must precede mask entropy");
            assert_eq!(websocket.terminal_state(), TerminalState::Active);

            let read_error = websocket
                .read(system, Deadline::at(system.now()), &mut [0u8; 8])
                .err()
                .expect("a pre-expired read must fail");
            assert!(matches!(
                read_error,
                HttpError::Timeout(TimeoutPhase::WebSocketRead)
            ));
            assert_eq!(websocket.terminal_state(), TerminalState::Active);

            let message = websocket
                .read_message_in(
                    system,
                    Deadline::after(system.now(), Duration::from_secs(1)),
                    8,
                    Global,
                )
                .unwrap();
            assert_eq!(message.text(), Some("ok"));
        });
    server.join().unwrap();
}
