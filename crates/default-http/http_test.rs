//! Integration tests: the client runs on the platform runtime against a tiny std-thread TCP
//! server that speaks fixed HTTP/1.1 responses.

use std::{
    alloc::{AllocError, Allocator, Global, Layout},
    cell::{Cell, RefCell},
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    ptr::NonNull,
    rc::Rc,
    thread::{self, JoinHandle},
    time::Duration,
};

use default_memory::{FixedBufferAllocator, Gpa};
#[cfg(target_os = "linux")]
use default_runner_linux as runner;
#[cfg(target_os = "windows")]
use default_runner_windows as runner;
use default_system::{Deadline, System};
use runner::Runtime;

use crate::{
    Client, DohResolver, GaiResolver, HttpError, SseDecoder, WebSocketEntropy, WebSocketMessageKind,
};

#[derive(Clone)]
struct ToggleAllocator(Rc<Cell<bool>>);

unsafe impl Allocator for ToggleAllocator {
    fn allocate(&self, layout: Layout) -> std::result::Result<NonNull<[u8]>, AllocError> {
        if self.0.get() {
            Err(AllocError)
        } else {
            Global.allocate(layout)
        }
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        unsafe { Global.deallocate(ptr, layout) }
    }
}

fn origin_base(url: &str) -> String {
    let parsed = default_url::Url::parse(url).expect("test URL");
    let scheme = parsed.scheme();
    let host = parsed.host_str().expect("host");
    match parsed.port() {
        Some(port) => format!("{scheme}://{host}:{port}"),
        None => format!("{scheme}://{host}"),
    }
}

fn new_client(base: &str) -> Client<Gpa<'static>> {
    Client::new_in(base, Gpa::process()).unwrap()
}

fn new_client_for_url(url: &str) -> Client<Gpa<'static>> {
    new_client(&origin_base(url))
}

fn client_with_config(base: &str, config: crate::Config) -> Client<Gpa<'static>> {
    Client::with_config_in(base, config, Gpa::process()).unwrap()
}

fn client_with_config_for_url(url: &str, config: crate::Config) -> Client<Gpa<'static>> {
    client_with_config(&origin_base(url), config)
}

fn doh_resolver_with_url(url_pattern: String) -> DohResolver<Gpa<'static>> {
    DohResolver::with_url_and_tls_in(&url_pattern, crate::default_tls_config(), Gpa::process())
        .unwrap()
}

/// Reads the request head (up to the blank line) so the response is sent only after the
/// client's request lands.
fn read_request_head(stream: &mut TcpStream) {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 512];
    loop {
        let n = stream.read(&mut tmp).expect("server read");
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&tmp[..n]);
        if buf.windows(4).any(|window| window == b"\r\n\r\n") {
            break;
        }
    }
}

fn read_request_head_bytes(stream: &mut TcpStream) -> Vec<u8> {
    let mut buffer = Vec::new();
    let mut scratch = [0u8; 512];
    loop {
        let count = stream.read(&mut scratch).expect("server read");
        if count == 0 {
            return buffer;
        }
        buffer.extend_from_slice(&scratch[..count]);
        if buffer.windows(4).any(|window| window == b"\r\n\r\n") {
            return buffer;
        }
    }
}

fn websocket_header<'a>(head: &'a str, name: &str) -> Option<&'a str> {
    head.lines().find_map(|line| {
        let (field, value) = line.split_once(':')?;
        field.eq_ignore_ascii_case(name).then(|| value.trim())
    })
}

fn small_server_frame(first: u8, payload: &[u8]) -> Vec<u8> {
    assert!(payload.len() <= 125);
    let mut frame = Vec::with_capacity(payload.len() + 2);
    frame.push(first);
    frame.push(u8::try_from(payload.len()).unwrap());
    frame.extend_from_slice(payload);
    frame
}

fn server_frame(first: u8, payload: &[u8]) -> Vec<u8> {
    let mut frame = Vec::with_capacity(payload.len() + 4);
    frame.push(first);
    if payload.len() <= 125 {
        frame.push(u8::try_from(payload.len()).unwrap());
    } else {
        frame.push(126);
        frame.extend_from_slice(&u16::try_from(payload.len()).unwrap().to_be_bytes());
    }
    frame.extend_from_slice(payload);
    frame
}

fn read_small_client_frame(stream: &mut TcpStream) -> (u8, [u8; 4], Vec<u8>) {
    let mut base = [0u8; 2];
    stream.read_exact(&mut base).expect("client frame head");
    assert_ne!(base[1] & 0x80, 0, "client frame must be masked");
    let length = usize::from(base[1] & 0x7f);
    assert!(length <= 125, "test helper expects a small frame");
    let mut mask = [0u8; 4];
    stream.read_exact(&mut mask).expect("client frame mask");
    let mut payload = vec![0u8; length];
    stream
        .read_exact(&mut payload)
        .expect("client frame payload");
    for (index, byte) in payload.iter_mut().enumerate() {
        *byte ^= mask[index % mask.len()];
    }
    (base[0], mask, payload)
}

struct SequenceEntropy(u8);

impl WebSocketEntropy for SequenceEntropy {
    fn fill(&mut self, output: &mut [u8]) -> std::io::Result<()> {
        for byte in output {
            *byte = self.0;
            self.0 = self.0.wrapping_add(1);
        }
        Ok(())
    }
}

#[derive(Clone)]
struct AllocationBudget {
    remaining: Rc<Cell<usize>>,
}

unsafe impl Allocator for AllocationBudget {
    fn allocate(&self, layout: Layout) -> std::result::Result<NonNull<[u8]>, AllocError> {
        let remaining = self.remaining.get();
        if remaining == 0 {
            return Err(AllocError);
        }
        self.remaining.set(remaining - 1);
        Global.allocate(layout)
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        unsafe { Global.deallocate(ptr, layout) }
    }
}

/// Reads one complete fixed/chunked request and returns its exact wire bytes.
fn read_complete_request(stream: &mut TcpStream) -> Vec<u8> {
    stream
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    let mut request = Vec::new();
    let mut tmp = [0u8; 512];
    let head_end = loop {
        let n = stream.read(&mut tmp).expect("server request read");
        if n == 0 {
            return request;
        }
        request.extend_from_slice(&tmp[..n]);
        if let Some(index) = request.windows(4).position(|window| window == b"\r\n\r\n") {
            break index + 4;
        }
    };

    let head = String::from_utf8_lossy(&request[..head_end]);
    let content_length = head.lines().find_map(|line| {
        let (name, value) = line.split_once(':')?;
        name.eq_ignore_ascii_case("content-length")
            .then(|| value.trim().parse::<usize>().unwrap())
    });
    let chunked = head.lines().any(|line| {
        line.split_once(':').is_some_and(|(name, value)| {
            name.eq_ignore_ascii_case("transfer-encoding")
                && value.trim().eq_ignore_ascii_case("chunked")
        })
    });
    drop(head);

    if let Some(length) = content_length {
        while request.len() < head_end + length {
            let n = stream.read(&mut tmp).expect("server fixed body read");
            if n == 0 {
                break;
            }
            request.extend_from_slice(&tmp[..n]);
        }
        request.truncate((head_end + length).min(request.len()));
    } else if chunked {
        while !request[head_end..].ends_with(b"0\r\n\r\n") {
            let n = stream.read(&mut tmp).expect("server chunked body read");
            if n == 0 {
                break;
            }
            request.extend_from_slice(&tmp[..n]);
        }
    }
    request
}

/// Accepts one connection, reads one request head, writes `response`, then holds the
/// socket briefly so the client reads the bytes before it closes.
fn serve_once(listener: TcpListener, response: &'static str) -> JoinHandle<()> {
    thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept");
        read_request_head(&mut stream);
        stream.write_all(response.as_bytes()).expect("server write");
        stream.flush().ok();
        thread::sleep(Duration::from_millis(50));
    })
}

#[test]
fn websocket_client_preserves_upgrade_read_ahead_and_masks_every_control_path() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept");
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let request = read_request_head_bytes(&mut stream);
        let head = std::str::from_utf8(&request).expect("ASCII WebSocket request");
        let key = websocket_header(head, "sec-websocket-key").expect("generated key");
        let (accept, accept_len) = crate::websocket::accept_value(key).unwrap();

        let mut response = format!(
            "HTTP/1.1 101 Switching Protocols\r\n\
             Upgrade: websocket\r\n\
             Connection: Upgrade\r\n\
             Sec-WebSocket-Accept: {}\r\n\
             Sec-WebSocket-Protocol: superchat\r\n\r\n",
            std::str::from_utf8(&accept[..accept_len]).unwrap()
        )
        .into_bytes();
        // The response head, a fragmented text message, and an interleaved ping are one socket
        // write. The client must retain everything read past the HTTP head.
        response.extend_from_slice(&small_server_frame(0x01, b"hel"));
        response.extend_from_slice(&small_server_frame(0x89, b"control"));
        response.extend_from_slice(&small_server_frame(0x80, b"lo"));
        stream.write_all(&response).expect("upgrade and frames");
        stream.flush().unwrap();

        let (pong_head, pong_mask, pong) = read_small_client_frame(&mut stream);
        let (text_head, text_mask, text) = read_small_client_frame(&mut stream);

        let close_payload = [0x03, 0xe8, b'd', b'o', b'n', b'e'];
        stream
            .write_all(&small_server_frame(0x88, &close_payload))
            .expect("server close");
        stream.flush().unwrap();
        let (close_head, close_mask, close) = read_small_client_frame(&mut stream);

        (
            head.contains("GET /chat HTTP/1.1\r\n"),
            websocket_header(head, "upgrade") == Some("websocket"),
            websocket_header(head, "sec-websocket-version") == Some("13"),
            pong_head,
            pong_mask,
            pong,
            text_head,
            text_mask,
            text,
            close_head,
            close_mask,
            close,
        )
    });

    let url = format!("ws://{address}/chat");
    Runtime::new()
        .unwrap()
        .block_on(256 * 1024, move |system: &dyn System| {
            let client = new_client_for_url(&url);
            let mut socket = client
                .websocket(&url)
                .unwrap()
                .header("Sec-WebSocket-Protocol", "chat, superchat")
                .unwrap()
                .upgrade_websocket(system, Deadline::NEVER, SequenceEntropy(0))
                .unwrap();
            assert_eq!(socket.protocol(), Some("superchat"));

            // The ping payload is larger than the remaining data-message budget. Control frames
            // are still consumed and answered without counting against that budget.
            let message = socket.read_message_in(system, Deadline::NEVER, 5, Gpa::process()).unwrap();
            assert_eq!(message.kind(), WebSocketMessageKind::Text);
            assert_eq!(message.text(), Some("hello"));
            socket.send_text(system, Deadline::NEVER, "client").unwrap();

            let close = socket.read_message_in(system, Deadline::NEVER, 125, Gpa::process()).unwrap();
            assert_eq!(close.kind(), WebSocketMessageKind::Close);
            assert_eq!(close.close_code(), Some(1000));
            assert_eq!(close.close_reason(), Some("done"));
            assert!(socket.terminal_state().is_complete());
            assert_eq!(client.pooled_total(), 0);
        });

    let (
        request_line,
        upgrade,
        version,
        pong_head,
        pong_mask,
        pong,
        text_head,
        text_mask,
        text,
        close_head,
        close_mask,
        close,
    ) = server.join().unwrap();
    assert!(request_line && upgrade && version);
    assert_eq!(pong_head, 0x8a);
    assert_eq!(pong, b"control");
    assert_eq!(text_head, 0x81);
    assert_eq!(text, b"client");
    assert_eq!(close_head, 0x88);
    assert_eq!(close, [0x03, 0xe8, b'd', b'o', b'n', b'e']);
    assert_ne!(pong_mask, text_mask, "every frame needs fresh mask entropy");
    assert_ne!(
        text_mask, close_mask,
        "every frame needs fresh mask entropy"
    );
}

#[test]
fn websocket_client_rejects_an_unproven_protocol_switch() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept");
        read_request_head(&mut stream);
        stream
            .write_all(
                b"HTTP/1.1 101 Switching Protocols\r\n\
                  Upgrade: websocket\r\n\
                  Connection: Upgrade\r\n\
                  Sec-WebSocket-Accept: definitely-not-the-proof\r\n\r\n",
            )
            .unwrap();
    });

    let url = format!("ws://{address}/chat");
    let rejected = Rc::new(Cell::new(false));
    let result = rejected.clone();
    Runtime::new()
        .unwrap()
        .block_on(256 * 1024, move |system: &dyn System| {
            result.set(matches!(
                new_client_for_url(&url)
                    .websocket(&url)
                    .unwrap()
                    .upgrade_websocket(system, Deadline::NEVER, SequenceEntropy(0)),
                Err(HttpError::WebSocket(crate::WebSocketError::InvalidAccept))
            ));
        });
    server.join().unwrap();
    assert!(rejected.get());
}

#[test]
fn websocket_owned_read_allocation_failure_before_payload_io_is_retryable() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept");
        let request = read_request_head_bytes(&mut stream);
        let head = std::str::from_utf8(&request).unwrap();
        let key = websocket_header(head, "sec-websocket-key").unwrap();
        let (accept, accept_len) = crate::websocket::accept_value(key).unwrap();
        let mut response = format!(
            "HTTP/1.1 101 Switching Protocols\r\n\
             Upgrade: websocket\r\n\
             Connection: Upgrade\r\n\
             Sec-WebSocket-Accept: {}\r\n\r\n",
            std::str::from_utf8(&accept[..accept_len]).unwrap()
        )
        .into_bytes();
        response.extend_from_slice(&small_server_frame(0x81, b"retry"));
        stream.write_all(&response).unwrap();
    });

    let url = format!("ws://{address}/allocation");
    Runtime::new()
        .unwrap()
        .block_on(256 * 1024, move |system: &dyn System| {
            let mut socket = new_client_for_url(&url)
                .websocket(&url)
                .unwrap()
                .upgrade_websocket(system, Deadline::NEVER, SequenceEntropy(0))
                .unwrap();
            let failing = ToggleAllocator(Rc::new(Cell::new(true)));
            assert!(matches!(
                socket.read_message_in(system, Deadline::NEVER, 5, failing),
                Err(HttpError::AllocationFailed)
            ));
            assert!(socket.terminal_state().is_active());
            let message = socket.read_message_in(system, Deadline::NEVER, 5, Gpa::process()).unwrap();
            assert_eq!(message.text(), Some("retry"));
        });
    server.join().unwrap();
}

#[test]
fn websocket_owned_read_poisoned_when_consumed_fragments_cannot_be_retained() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept");
        let request = read_request_head_bytes(&mut stream);
        let head = std::str::from_utf8(&request).unwrap();
        let key = websocket_header(head, "sec-websocket-key").unwrap();
        let (accept, accept_len) = crate::websocket::accept_value(key).unwrap();
        let mut response = format!(
            "HTTP/1.1 101 Switching Protocols\r\n\
             Upgrade: websocket\r\n\
             Connection: Upgrade\r\n\
             Sec-WebSocket-Accept: {}\r\n\r\n",
            std::str::from_utf8(&accept[..accept_len]).unwrap()
        )
        .into_bytes();
        response.extend_from_slice(&server_frame(0x81, &vec![b'x'; 9000]));
        stream.write_all(&response).unwrap();
    });

    let url = format!("ws://{address}/allocation");
    Runtime::new()
        .unwrap()
        .block_on(256 * 1024, move |system: &dyn System| {
            let mut socket = new_client_for_url(&url)
                .websocket(&url)
                .unwrap()
                .upgrade_websocket(system, Deadline::NEVER, SequenceEntropy(0))
                .unwrap();
            let allocator = AllocationBudget {
                remaining: Rc::new(Cell::new(1)),
            };
            assert!(matches!(
                socket.read_message_in(system, Deadline::NEVER, 9000, allocator),
                Err(HttpError::AllocationFailed)
            ));
            assert!(socket.terminal_state().is_failed());
        });
    server.join().unwrap();
}

#[test]
fn get_reads_a_content_length_body_and_pools_the_connection() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let server = serve_once(
        listener,
        "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 10\r\n\r\nhello body",
    );

    let url = format!("http://{addr}/path?q=1");
    let result: Rc<RefCell<(u16, String, String, usize)>> =
        Rc::new(RefCell::new((0, String::new(), String::new(), 0)));
    let out = result.clone();

    let runtime = Runtime::new().unwrap();
    runtime.block_on(256 * 1024, move |system: &dyn System| {
        let client = new_client_for_url(&url);
        let mut response = client
            .get(&url)
            .unwrap()
            .header("Accept", "*/*")
            .unwrap()
            .send(system, Deadline::NEVER)
            .unwrap();
        let status = response.status();
        let content_type = response
            .headers()
            .get("content-type")
            .unwrap_or("")
            .to_string();
        assert_eq!(response.read(system, &mut []).unwrap(), 0);
        assert_eq!(
            client.pooled_total(),
            0,
            "an empty destination is not a body synchronization event"
        );
        let text = response
            .text_in(system, Gpa::process())
            .unwrap()
            .as_str()
            .to_owned();
        // The body is drained, so the keep-alive connection is back in the pool.
        *out.borrow_mut() = (status, content_type, text, client.pooled_total());
    });

    server.join().unwrap();
    let (status, content_type, text, pooled) = &*result.borrow();
    assert_eq!(*status, 200);
    assert_eq!(content_type, "text/plain");
    assert_eq!(text, "hello body");
    assert_eq!(*pooled, 1, "the keep-alive connection was pooled for reuse");
}

#[test]
fn response_lifecycle_reports_fixed_remaining_and_completes_on_the_final_read() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let server = serve_once(
        listener,
        "HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello",
    );

    let url = format!("http://{addr}/");
    Runtime::new()
        .unwrap()
        .block_on(256 * 1024, move |system: &dyn System| {
            let client = new_client_for_url(&url);
            let mut response = client.get(&url).unwrap().send(system, Deadline::NEVER).unwrap();
            assert!(!response.is_complete());
            assert_eq!(response.remaining(), Some(5));
            assert_eq!(response.read(system, &mut []).unwrap(), 0);
            assert!(
                !response.is_complete(),
                "an empty output does not advance framing"
            );

            let mut first = [0u8; 2];
            assert_eq!(response.read(system, &mut first).unwrap(), 2);
            assert_eq!(&first, b"he");
            assert_eq!(response.remaining(), Some(3));

            let mut last = [0u8; 3];
            assert_eq!(response.read(system, &mut last).unwrap(), 3);
            assert_eq!(&last, b"llo");
            assert!(response.is_complete());
            assert_eq!(response.remaining(), Some(0));
            assert_eq!(client.pooled_total(), 1, "no extra EOF probe is required");
        });

    server.join().unwrap();
}

#[test]
fn response_discard_drains_a_partial_body_and_reuses_the_connection() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept");
        read_request_head(&mut stream);
        stream
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello")
            .unwrap();
        stream.flush().unwrap();

        read_request_head(&mut stream);
        stream
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 1\r\n\r\n2")
            .unwrap();
        stream.flush().unwrap();
    });

    let url = format!("http://{addr}/");
    Runtime::new()
        .unwrap()
        .block_on(256 * 1024, move |system: &dyn System| {
            let client = new_client_for_url(&url);
            let mut first = client.get(&url).unwrap().send(system, Deadline::NEVER).unwrap();
            let mut prefix = [0u8; 2];
            assert_eq!(first.read(system, &mut prefix).unwrap(), 2);
            assert_eq!(first.remaining(), Some(3));
            first.discard(system).unwrap();
            assert_eq!(client.pooled_total(), 1);

            let mut second = client.get(&url).unwrap().send(system, Deadline::NEVER).unwrap();
            assert_eq!(
                second.text_in(system, Gpa::process()).unwrap().as_str(),
                "2"
            );
        });

    server.join().unwrap();
}

#[test]
fn response_abort_performs_no_body_io_and_forces_a_fresh_connection() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let server = thread::spawn(move || {
        let (mut first, _) = listener.accept().expect("accept first");
        first
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        read_request_head(&mut first);
        first
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhe")
            .unwrap();
        first.flush().unwrap();
        let mut probe = [0u8; 1];
        assert_eq!(
            first
                .read(&mut probe)
                .expect("abort should close the socket"),
            0,
            "abort must not send protocol cleanup bytes"
        );

        let (mut second, _) = listener.accept().expect("accept second");
        read_request_head(&mut second);
        second
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
            .unwrap();
        second.flush().unwrap();
    });

    let url = format!("http://{addr}/");
    Runtime::new()
        .unwrap()
        .block_on(256 * 1024, move |system: &dyn System| {
            let client = new_client_for_url(&url);
            let mut first = client.get(&url).unwrap().send(system, Deadline::NEVER).unwrap();
            let mut byte = [0u8; 1];
            assert_eq!(first.read(system, &mut byte).unwrap(), 1);
            first.abort();
            assert_eq!(client.pooled_total(), 0);

            let mut second = client.get(&url).unwrap().send(system, Deadline::NEVER).unwrap();
            assert_eq!(
                second.text_in(system, Gpa::process()).unwrap().as_str(),
                "ok"
            );
        });

    server.join().unwrap();
}

#[test]
fn buffered_body_helper_enforces_the_client_memory_budget() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let server = serve_once(
        listener,
        "HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello",
    );

    let url = format!("http://{addr}/");
    let rejected = Rc::new(RefCell::new(false));
    let out = rejected.clone();
    let runtime = Runtime::new().unwrap();
    runtime.block_on(256 * 1024, move |system: &dyn System| {
        let client = client_with_config_for_url(&url, crate::Config::default().with_max_response_body(4));
        let mut response = client.get(&url).unwrap().send(system, Deadline::NEVER).unwrap();
        *out.borrow_mut() = matches!(
            response.text_in(system, Gpa::process()),
            Err(HttpError::BodyTooLarge)
        );
    });

    server.join().unwrap();
    assert!(*rejected.borrow());
}

#[test]
fn response_output_allocation_fails_before_fixed_body_io() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let server = serve_once(
        listener,
        "HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello",
    );

    let url = format!("http://{addr}/");
    let body = Rc::new(RefCell::new(String::new()));
    let out = body.clone();
    Runtime::new()
        .unwrap()
        .block_on(256 * 1024, move |system: &dyn System| {
            let mut response = new_client_for_url(&url).get(&url).unwrap().send(system, Deadline::NEVER).unwrap();
            let failing = ToggleAllocator(Rc::new(Cell::new(true)));
            assert!(matches!(
                response.bytes_in(system, failing),
                Err(HttpError::AllocationFailed)
            ));
            *out.borrow_mut() = response
                .text_in(system, Gpa::process())
                .unwrap()
                .as_str()
                .to_owned();
        });

    server.join().unwrap();
    assert_eq!(&*body.borrow(), "hello");
}

#[test]
fn get_reads_a_chunked_body() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let server = serve_once(
        listener,
        "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n",
    );

    let url = format!("http://{addr}/");
    let got = Rc::new(RefCell::new(String::new()));
    let out = got.clone();

    let runtime = Runtime::new().unwrap();
    runtime.block_on(256 * 1024, move |system: &dyn System| {
        let client = new_client_for_url(&url);
        let mut response = client.get(&url).unwrap().send(system, Deadline::NEVER).unwrap();
        *out.borrow_mut() = response
            .text_in(system, Gpa::process())
            .unwrap()
            .as_str()
            .to_owned();
    });

    server.join().unwrap();
    assert_eq!(&*got.borrow(), "hello world", "chunked body reassembled");
}

#[test]
fn streaming_read_yields_the_body_incrementally() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let server = serve_once(
        listener,
        "HTTP/1.1 200 OK\r\nContent-Length: 11\r\n\r\nstream-this",
    );

    let url = format!("http://{addr}/");
    let got = Rc::new(RefCell::new((0usize, String::new())));
    let out = got.clone();

    let runtime = Runtime::new().unwrap();
    runtime.block_on(256 * 1024, move |system: &dyn System| {
        let client = new_client_for_url(&url);
        let mut response = client.get(&url).unwrap().send(system, Deadline::NEVER).unwrap();
        // Read the body a few bytes at a time, as an SSE consumer would.
        let mut reads = 0;
        let mut text = String::new();
        let mut chunk = [0u8; 4];
        loop {
            let n = response.read(system, &mut chunk).unwrap();
            if n == 0 {
                break;
            }
            reads += 1;
            text.push_str(&String::from_utf8_lossy(&chunk[..n]));
        }
        *out.borrow_mut() = (reads, text);
    });

    server.join().unwrap();
    let (reads, text) = &*got.borrow();
    assert_eq!(text, "stream-this");
    assert_eq!(*reads, 3, "an 11-byte body read through a 4-byte buffer");
}

#[test]
fn https_get_streams_over_tls() {
    // Live test: fetches https://example.com over rustls and streams the body in small
    // reads. Outbound network access is part of this test's environment contract.
    let runtime = Runtime::new().unwrap();
    let got: Rc<RefCell<Option<(u16, usize, bool)>>> = Rc::new(RefCell::new(None));
    let out = got.clone();

    runtime.block_on(512 * 1024, move |system: &dyn System| {
        let client = client_with_config(
            "https://example.com",
            crate::Config::default().with_tls_config(Some(crate::default_tls_config())),
        );
        let built = client
            .get("/")
            .expect("build the HTTPS request");
        let mut response = built
            .send(system, Deadline::NEVER)
            .expect("send the HTTPS request");
        let status = response.status();
        let mut body = Vec::new();
        let mut reads = 0;
        let mut chunk = [0u8; 64];
        loop {
            match response.read(system, &mut chunk) {
                Ok(0) => break,
                Ok(n) => {
                    reads += 1;
                    body.extend_from_slice(&chunk[..n]);
                }
                Err(error) => panic!("read the HTTPS response body: {error}"),
            }
        }
        let text = String::from_utf8_lossy(&body);
        *out.borrow_mut() = Some((status, reads, text.contains("Example Domain")));
    });

    let Some((status, reads, has_marker)) = &*got.borrow() else {
        panic!("https_get_streams_over_tls: got is None!");
    };
    assert_eq!(
        *status, 200,
        "https GET to example.com returned 200 over TLS"
    );
    assert!(*reads >= 1, "the TLS body streamed in at least one read");
    assert!(
        *has_marker,
        "the decoded TLS body contained the expected marker"
    );
}

#[test]
fn https_requires_an_explicit_tls_configuration() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    listener.set_nonblocking(true).unwrap();
    let runtime = Runtime::new().unwrap();
    runtime.block_on(256 * 1024, move |system: &dyn System| {
        let client = new_client(&format!("https://{addr}"));
        let result = client
            .get("/")
            .unwrap()
            .send(system, Deadline::NEVER);
        assert!(matches!(
            result,
            Err(HttpError::Tls(crate::TlsError::Disabled))
        ));
    });
    assert!(matches!(
        listener.accept(),
        Err(error) if error.kind() == std::io::ErrorKind::WouldBlock
    ));
}

#[test]
fn pool_allocation_failure_drops_the_idle_connection() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let server = serve_once(
        listener,
        "HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n",
    );

    let runtime = Runtime::new().unwrap();
    runtime.block_on(256 * 1024, move |system: &dyn System| {
        let fail = Rc::new(Cell::new(false));
        let allocator = ToggleAllocator(fail.clone());
        let resolver = Rc::new_in(GaiResolver, allocator.clone());
        let client =
            Client::with_resolver_and_config_in(&format!("http://{addr}"), resolver, crate::Config::default(), allocator)
                .unwrap();
        let mut response = client
            .get(&format!("http://{addr}/"))
            .unwrap()
            .send(system, Deadline::NEVER)
            .unwrap();

        fail.set(true);
        assert_eq!(response.read(system, &mut [0u8; 1]).unwrap(), 0);
        assert_eq!(client.pooled_total(), 0);
    });
    server.join().unwrap();
}

#[test]
fn client_construction_reports_allocator_exhaustion() {
    let mut storage = [];
    let allocator = FixedBufferAllocator::new(&mut storage);

    assert!(matches!(
        Client::new_in("http://example.test", &allocator),
        Err(HttpError::AllocationFailed)
    ));
}

#[test]
fn headers_and_response_report_allocator_exhaustion() {
    let mut storage = [];
    let fixed = FixedBufferAllocator::new(&mut storage);
    let mut headers = crate::Headers::new_in(&fixed);
    assert!(headers.set("content-type", "text/plain").is_err());
    assert!(crate::server::Response::text_in("body", &fixed).is_err());
}

#[test]
fn outgoing_headers_reject_crlf_in_names_and_values() {
    let mut headers = crate::Headers::new_in(Gpa::process());

    assert_eq!(
        headers.set("x-safe\r\nx-injected", "value"),
        Err(crate::HeaderError::InvalidName)
    );
    assert_eq!(
        headers.set("x-safe", "value\r\nx-injected: true"),
        Err(crate::HeaderError::InvalidValue)
    );
    assert_eq!(
        headers.append("bad:name", "value"),
        Err(crate::HeaderError::InvalidName)
    );
    assert_eq!(
        headers.append_bytes(b"x-safe", b"bad\0value"),
        Err(crate::HeaderError::InvalidValue)
    );
    assert!(
        headers.is_empty(),
        "rejected fields must not mutate storage"
    );

    headers.set("x-token!#$%&'*+-.^_`|~", "ok\tvalue").unwrap();
    assert_eq!(headers.get("x-token!#$%&'*+-.^_`|~"), Some("ok\tvalue"));

    let fail = Rc::new(Cell::new(true));
    let mut failing = crate::Headers::new_in(ToggleAllocator(fail));
    assert_eq!(
        failing.set("bad\r\nname", "value"),
        Err(crate::HeaderError::InvalidName),
        "validation must run before allocation"
    );
    assert_eq!(
        failing.set("valid", "value"),
        Err(crate::HeaderError::AllocationFailed)
    );
}

#[test]
fn client_skips_interim_responses_before_returning_the_final_response() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let server = serve_once(
        listener,
        "HTTP/1.1 103 Early Hints\r\nLink: </style.css>; rel=preload\r\n\r\nHTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nfinal",
    );
    let url = format!("http://{addr}/");
    let result = Rc::new(RefCell::new((0, String::new())));
    let out = result.clone();

    let runtime = Runtime::new().unwrap();
    runtime.block_on(256 * 1024, move |system: &dyn System| {
        let mut response = new_client_for_url(&url).get(&url).unwrap().send(system, Deadline::NEVER).unwrap();
        let status = response.status();
        let body = response
            .text_in(system, Gpa::process())
            .unwrap()
            .as_str()
            .to_owned();
        *out.borrow_mut() = (status, body);
    });

    server.join().unwrap();
    assert_eq!(&*result.borrow(), &(200, String::from("final")));
}

#[test]
fn informational_response_chain_is_bounded() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept");
        read_request_head(&mut stream);
        for _ in 0..17 {
            stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n").unwrap();
        }
        stream
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n")
            .ok();
    });

    let url = format!("http://{addr}/");
    let rejected = Rc::new(Cell::new(false));
    let out = rejected.clone();
    Runtime::new()
        .unwrap()
        .block_on(256 * 1024, move |system: &dyn System| {
            out.set(matches!(
                new_client_for_url(&url).get(&url).unwrap().send(system, Deadline::NEVER),
                Err(HttpError::Parse(crate::ParseError::TooManyInformational))
            ));
        });

    server.join().unwrap();
    assert!(rejected.get());
}

#[test]
fn fixed_request_writer_streams_exactly_the_declared_body() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept");
        let request = read_complete_request(&mut stream);
        stream
            .write_all(b"HTTP/1.1 201 Created\r\nContent-Length: 0\r\n\r\n")
            .unwrap();
        request
    });

    let url = format!("http://{addr}/upload");
    let status = Rc::new(Cell::new(0u16));
    let out = status.clone();
    Runtime::new()
        .unwrap()
        .block_on(256 * 1024, move |system: &dyn System| {
            let mut writer = new_client_for_url(&url)
                .post(&url)
                .unwrap()
                .header("Content-Type", "text/plain")
                .unwrap()
                .start_fixed(system, 11, Deadline::NEVER)
                .unwrap();
            assert!(writer.terminal_state().is_active());
            assert_eq!(writer.kind(), crate::RequestWriterKind::Fixed);
            assert_eq!(writer.remaining(), Some(11));
            writer.write(system, b"hello ").unwrap();
            assert_eq!(writer.remaining(), Some(5));
            writer.write(system, b"world").unwrap();
            let response = writer.finish(system).unwrap();
            out.set(response.status());
        });

    let request = server.join().unwrap();
    assert_eq!(status.get(), 201);
    let head_end = request
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .unwrap()
        + 4;
    assert!(
        request[..head_end]
            .windows(b"Content-Length: 11\r\n".len())
            .any(|window| window == b"Content-Length: 11\r\n")
    );
    assert_eq!(&request[head_end..], b"hello world");
}

#[test]
fn chunked_request_writer_owns_every_wire_boundary() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept");
        let request = read_complete_request(&mut stream);
        stream
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n")
            .unwrap();
        request
    });

    let url = format!("http://{addr}/stream");
    Runtime::new()
        .unwrap()
        .block_on(256 * 1024, move |system: &dyn System| {
            let mut writer = new_client_for_url(&url)
                .post(&url)
                .unwrap()
                .start_chunked(system, Deadline::NEVER)
                .unwrap();
            assert!(writer.terminal_state().is_active());
            assert_eq!(writer.kind(), crate::RequestWriterKind::Chunked);
            assert_eq!(writer.remaining(), None);
            writer.write(system, b"hello").unwrap();
            writer.write(system, b"").unwrap();
            writer.write(system, b" world").unwrap();
            assert_eq!(writer.finish(system).unwrap().status(), 200);
        });

    let request = server.join().unwrap();
    let head_end = request
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .unwrap()
        + 4;
    assert!(
        request[..head_end]
            .windows(b"Transfer-Encoding: chunked\r\n".len())
            .any(|window| window == b"Transfer-Encoding: chunked\r\n")
    );
    assert_eq!(
        &request[head_end..],
        b"5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n"
    );
}

#[test]
fn dropped_request_writer_performs_no_terminating_io() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept");
        read_complete_request(&mut stream)
    });

    let url = format!("http://{addr}/aborted");
    Runtime::new()
        .unwrap()
        .block_on(256 * 1024, move |system: &dyn System| {
            let mut writer = new_client_for_url(&url)
                .post(&url)
                .unwrap()
                .start_chunked(system, Deadline::NEVER)
                .unwrap();
            writer.write(system, b"partial").unwrap();
            drop(writer);
        });

    let request = server.join().unwrap();
    let head_end = request
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .unwrap()
        + 4;
    assert_eq!(&request[head_end..], b"7\r\npartial\r\n");
    assert!(!request.ends_with(b"0\r\n\r\n"));
}

#[test]
fn fixed_request_writer_rejects_an_overrun_before_body_io() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept");
        read_complete_request(&mut stream)
    });

    let url = format!("http://{addr}/overrun");
    let rejected = Rc::new(Cell::new(false));
    let out = rejected.clone();
    Runtime::new()
        .unwrap()
        .block_on(256 * 1024, move |system: &dyn System| {
            let mut writer = new_client_for_url(&url)
                .post(&url)
                .unwrap()
                .start_fixed(system, 3, Deadline::NEVER)
                .unwrap();
            out.set(matches!(
                writer.write(system, b"four"),
                Err(HttpError::Request(
                    crate::RequestError::ContentLengthMismatch
                ))
            ));
        });

    let request = server.join().unwrap();
    assert!(rejected.get());
    let head_end = request
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .unwrap()
        + 4;
    assert_eq!(&request[head_end..], b"");
}

#[test]
fn unsupported_scheme_is_rejected() {
    let client = new_client("http://example.com");
    assert!(client.get("ftp://example.com/").is_err());
    assert!(client.get("http://[::bad").is_err());
    assert!(Client::new_in("ftp://example.com", Gpa::process()).is_err());
    assert!(client.get("https://example.com/").is_err());
}

#[test]
fn sse_decoder_recognizes_crlf_boundaries() {
    let mut decoder = SseDecoder::new_in(Gpa::process());
    decoder
        .push(b"event: message\r\ndata: hello\r\n\r\n")
        .unwrap();
    let event = decoder.next_event().unwrap().unwrap();
    assert_eq!(event.event(), "message");
    assert_eq!(event.data(), "hello");
    assert!(decoder.next_event().unwrap().is_none());
}

#[test]
fn sse_decoder_still_handles_lf_boundaries() {
    let mut decoder = SseDecoder::new_in(Gpa::process());
    decoder.push(b"data: a\n\ndata: b\n\n").unwrap();
    assert_eq!(decoder.next_event().unwrap().unwrap().data(), "a");
    assert_eq!(decoder.next_event().unwrap().unwrap().data(), "b");
    assert!(decoder.next_event().unwrap().is_none());
}

#[test]
fn sse_decoder_requires_complete_events_to_be_pulled_within_its_buffer_budget() {
    let mut decoder = SseDecoder::with_max_event_size_in(8, Gpa::process());
    decoder.push(b"data:a\n\n").unwrap();
    assert!(matches!(
        decoder.push(b"data:b\n\n"),
        Err(HttpError::BodyTooLarge)
    ));
    assert_eq!(decoder.next_event().unwrap().unwrap().data(), "a");
    decoder.push(b"data:b\n\n").unwrap();
    assert_eq!(decoder.next_event().unwrap().unwrap().data(), "b");
    assert!(decoder.next_event().unwrap().is_none());
}

#[test]
fn sse_decoder_frames_an_event_split_across_pushes() {
    // The bytes of one event arrive in two chunks (as from two `recv`s): the event frames
    // only once the blank-line boundary has fully arrived.
    let mut decoder = SseDecoder::new_in(Gpa::process());
    decoder.push(b"data: split\r\n").unwrap();
    assert!(decoder.next_event().unwrap().is_none(), "no boundary yet");
    decoder.push(b"\r\n").unwrap();
    assert_eq!(decoder.next_event().unwrap().unwrap().data(), "split");
    assert!(decoder.next_event().unwrap().is_none());
}

#[test]
fn sse_decoder_rejects_an_event_past_its_memory_budget() {
    let mut decoder = SseDecoder::with_max_event_size_in(8, Gpa::process());
    let error = decoder.push(b"123456789").unwrap_err();
    assert!(matches!(error, HttpError::BodyTooLarge));
    assert!(decoder.next_event().unwrap().is_none());
}

#[test]
fn sse_decoder_tracks_bom_id_retry_and_mixed_line_endings() {
    let mut decoder = SseDecoder::new_in(Gpa::process());
    decoder.push(b"\xef").unwrap();
    decoder.push(b"\xbb").unwrap();
    decoder
        .push(b"\xbfid: cursor-7\rretry: 2500\n: heartbeat\n\n")
        .unwrap();
    assert!(decoder.next_event().unwrap().is_none());
    assert_eq!(decoder.last_event_id(), "cursor-7");
    assert_eq!(decoder.retry_millis(), Some(2500));

    decoder
        .push(b"event: update\rdata: first\r\ndata: second\xff\n\r")
        .unwrap();
    let event = decoder.next_event().unwrap().unwrap();
    assert_eq!(event.event(), "update");
    assert_eq!(event.data(), "first\nsecond\u{fffd}");
}

#[test]
fn typed_sse_stream_validates_content_type_and_owns_decoder_state() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let server = serve_once(
        listener,
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\n\
         Connection: close\r\n\r\nid: 9\ndata: typed\r\n\r\n",
    );
    let url = format!("http://{address}/events");
    Runtime::new()
        .unwrap()
        .block_on(256 * 1024, move |system: &dyn System| {
            let response = client_get(system, &url);
            let mut stream = response.into_sse_in(Gpa::process()).unwrap();
            assert_eq!(
                stream.terminal_state(),
                default_contract::TerminalState::Active
            );
            assert_eq!(stream.remaining(), None);
            let event = stream.read_event(system, Deadline::NEVER).unwrap().unwrap();
            assert_eq!(event.data(), "typed");
            assert_eq!(stream.decoder().last_event_id(), "9");
            assert!(stream.read_event(system, Deadline::NEVER).unwrap().is_none());
            assert!(stream.is_complete());
            assert_eq!(
                stream.terminal_state(),
                default_contract::TerminalState::Complete
            );
        });
    server.join().unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let server = serve_once(
        listener,
        "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 0\r\n\r\n",
    );
    let url = format!("http://{address}/not-events");
    Runtime::new()
        .unwrap()
        .block_on(256 * 1024, move |system: &dyn System| {
            assert!(matches!(
                client_get(system, &url).into_sse_in(Gpa::process()),
                Err(HttpError::Sse(crate::SseError::InvalidContentType))
            ));
        });
    server.join().unwrap();
}

#[test]
fn response_into_sse_streams_an_event_stream_body() {
    // A close-delimited `text/event-stream` response, read event by event through SseStream.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    // No Content-Length / chunking: the event-stream body runs until the socket closes.
    let server = serve_once(
        listener,
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n\
         event: a\r\ndata: first\r\n\r\n\
         event: b\r\ndata: second\r\n\r\n",
    );

    let url = format!("http://{addr}/");
    let got = Rc::new(RefCell::new(Vec::new()));
    let out = got.clone();

    let runtime = Runtime::new().unwrap();
    runtime.block_on(256 * 1024, move |system: &dyn System| {
        // Each event fits, but both do not: `read_event` must apply decoder backpressure
        // instead of reading the whole transport chunk into its accumulator.
        let mut stream = client_get(system, &url)
            .into_sse_with_max_event_size_in(32, Gpa::process())
            .unwrap();
        let mut events = Vec::new();
        while let Some(event) = stream.read_event(system, Deadline::NEVER).unwrap() {
            events.push((event.event().to_owned(), event.data().to_owned()));
        }
        *out.borrow_mut() = events;
    });

    server.join().unwrap();
    assert_eq!(
        &*got.borrow(),
        &[
            ("a".to_string(), "first".to_string()),
            ("b".to_string(), "second".to_string()),
        ]
    );
}

fn client_get(system: &dyn System, url: &str) -> crate::Response<Gpa<'static>> {
    new_client_for_url(&url).get(url).unwrap().send(system, Deadline::NEVER).unwrap()
}

#[test]
fn connection_is_evicted_after_idle_timeout_or_max_lifetime() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();

    // We serve twice: since we will trigger eviction, the client will connect twice.
    let server = thread::spawn(move || {
        let (mut stream1, _) = listener.accept().expect("accept 1");
        read_request_head(&mut stream1);
        stream1
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello")
            .unwrap();
        stream1.flush().ok();

        let (mut stream2, _) = listener.accept().expect("accept 2");
        read_request_head(&mut stream2);
        stream2
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nworld")
            .unwrap();
        stream2.flush().ok();
    });

    let url = format!("http://{addr}/");
    let result = Rc::new(RefCell::new(Vec::new()));
    let out = result.clone();

    let runtime = Runtime::new().unwrap();
    runtime.block_on(256 * 1024, move |system: &dyn System| {
        let client = client_with_config_for_url(
            &url,
            crate::Config::default()
                .with_max_idle_duration(Duration::from_millis(10))
                .with_max_conn_lifetime(Duration::from_millis(50)),
        );

        // 1. First request
        let mut response1 = client.get(&url).unwrap().send(system, Deadline::NEVER).unwrap();
        out.borrow_mut()
            .push(response1.text_in(system, Gpa::process()).unwrap());

        // Let it sit in the pool for 20ms (exceeds max_idle_duration of 10ms)
        system.sleep(Duration::from_millis(20));

        // 2. Second request: should not reuse the pooled connection, connecting fresh
        let mut response2 = client.get(&url).unwrap().send(system, Deadline::NEVER).unwrap();
        out.borrow_mut()
            .push(response2.text_in(system, Gpa::process()).unwrap());
    });

    server.join().unwrap();
    let got = result.borrow();
    assert_eq!(got.len(), 2);
    assert_eq!(got[0], "hello");
    assert_eq!(got[1], "world");
}

#[test]
fn expired_idle_connection_is_pruned_on_acquire() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let server = thread::spawn(move || {
        for body in [b"hello" as &[u8], b"world"] {
            let (mut stream, _) = listener.accept().unwrap();
            read_request_head(&mut stream);
            let head = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n",
                body.len()
            );
            stream.write_all(head.as_bytes()).unwrap();
            stream.write_all(body).unwrap();
            stream.flush().ok();
        }
    });

    let url = format!("http://127.0.0.1:{}/", addr.port());
    let result = Rc::new(RefCell::new(Vec::new()));
    let out = result.clone();
    let client_ref = Rc::new(RefCell::new(None));
    let client_ref_clone = client_ref.clone();

    let runtime = Runtime::new().unwrap();
    runtime.block_on(256 * 1024, move |system: &dyn System| {
        let client = client_with_config_for_url(
            &url,
            crate::Config::default()
                .with_max_idle_duration(Duration::from_millis(10))
                .with_max_conn_lifetime(Duration::from_millis(50)),
        );
        *client_ref_clone.borrow_mut() = Some(client.clone());

        let mut response1 = client
            .get(&url)
            .unwrap()
            .send(system, Deadline::NEVER)
            .unwrap();
        out.borrow_mut()
            .push(response1.text_in(system, Gpa::process()).unwrap());
        assert_eq!(client.pooled_total(), 1);

        system.sleep(Duration::from_millis(20));

        let mut response2 = client
            .get(&url)
            .unwrap()
            .send(system, Deadline::NEVER)
            .unwrap();
        out.borrow_mut()
            .push(response2.text_in(system, Gpa::process()).unwrap());
    });

    server.join().unwrap();
    let got = result.borrow();
    assert_eq!(got.len(), 2);
    assert_eq!(got[0], "hello");
    assert_eq!(got[1], "world");

    let client = client_ref.borrow().clone().unwrap();
    assert_eq!(client.pooled_total(), 1);
}

#[test]
fn response_head_too_large_is_rejected() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept");
        read_request_head(&mut stream);

        // Write status line followed by a header exceeding 16 KiB
        stream.write_all(b"HTTP/1.1 200 OK\r\n").unwrap();
        let large_header = vec![b'a'; 17 * 1024];
        stream.write_all(b"X-Dummy: ").unwrap();
        stream.write_all(&large_header).unwrap();
        stream.write_all(b"\r\n").unwrap();
        stream.flush().ok();
        thread::sleep(Duration::from_millis(50));
    });

    let url = format!("http://{addr}/");
    let result = Rc::new(RefCell::new(None));
    let out = result.clone();

    let runtime = Runtime::new().unwrap();
    runtime.block_on(256 * 1024, move |system: &dyn System| {
        let client = new_client_for_url(&url);
        let res = client.get(&url).unwrap().send(system, Deadline::NEVER);
        *out.borrow_mut() = Some(res);
    });

    server.join().unwrap();
    let res = result.borrow_mut().take().unwrap();
    assert!(
        matches!(res, Err(HttpError::Parse(_))),
        "expected Parse error, got {:?}",
        res.as_ref().err()
    );
}

#[test]
fn line_too_large_is_rejected() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept");
        read_request_head(&mut stream);
        stream
            .write_all(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n")
            .unwrap();
        // Serve a chunk size line that exceeds 16 KiB (e.g. 17 KiB of 'a's)
        let large_line = vec![b'a'; 17 * 1024];
        stream.write_all(&large_line).unwrap();
        stream.write_all(b"\r\n").unwrap();
        stream.flush().ok();
        thread::sleep(Duration::from_millis(50));
    });

    let url = format!("http://{addr}/");
    let result = Rc::new(RefCell::new(None));
    let out = result.clone();

    let runtime = Runtime::new().unwrap();
    runtime.block_on(256 * 1024, move |system: &dyn System| {
        let client = new_client_for_url(&url);
        let mut response = client.get(&url).unwrap().send(system, Deadline::NEVER).unwrap();
        let res = response.text_in(system, Gpa::process());
        *out.borrow_mut() = Some(res);
    });

    server.join().unwrap();
    let res = result.borrow_mut().take().unwrap();
    assert!(
        matches!(res, Err(HttpError::Parse(_))),
        "expected Parse error, got {:?}",
        res
    );
}

#[test]
fn connection_pool_reuses_most_recent_connection() {
    // LIFO is the fixed pool strategy.
    {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let (mut stream1, _) = listener.accept().expect("accept 1");
            let h1 = thread::spawn(move || {
                read_request_head(&mut stream1);
                stream1
                    .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nconn1")
                    .ok();
                stream1.flush().ok();

                read_request_head(&mut stream1);
                stream1
                    .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 6\r\n\r\nreuse1")
                    .ok();
                stream1.flush().ok();
            });

            let (mut stream2, _) = listener.accept().expect("accept 2");
            let h2 = thread::spawn(move || {
                read_request_head(&mut stream2);
                stream2
                    .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nconn2")
                    .ok();
                stream2.flush().ok();

                read_request_head(&mut stream2);
                stream2
                    .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 6\r\n\r\nreuse2")
                    .ok();
                stream2.flush().ok();
            });

            h1.join().ok();
            h2.join().ok();
        });

        let url = format!("http://{addr}/");
        let result = Rc::new(RefCell::new(Vec::new()));
        let out = result.clone();

        let runtime = Runtime::new().unwrap();
        runtime.block_on(256 * 1024, move |system: &dyn System| {
            let client = new_client_for_url(&url);

            // Establish Connection 1
            let mut response1 = client.get(&url).unwrap().send(system, Deadline::NEVER).unwrap();
            // Establish Connection 2
            let mut response2 = client.get(&url).unwrap().send(system, Deadline::NEVER).unwrap();

            // Release Connection 1 to pool
            let text1 = response1.text_in(system, Gpa::process()).unwrap();
            assert_eq!(text1, "conn1");

            // Release Connection 2 to pool
            let text2 = response2.text_in(system, Gpa::process()).unwrap();
            assert_eq!(text2, "conn2");

            assert_eq!(client.pooled_total(), 2);

            // Third request: under LIFO, it should pop_back(), getting Connection 2
            let mut response3 = client.get(&url).unwrap().send(system, Deadline::NEVER).unwrap();
            let text3 = response3.text_in(system, Gpa::process()).unwrap();
            out.borrow_mut().push(text3);
        });

        server.join().unwrap();
        let got = result.borrow();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0], "reuse2");
    }

    // Repeat the scenario to ensure LIFO is stable across fresh clients.
    {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let (mut stream1, _) = listener.accept().expect("accept 1");
            let h1 = thread::spawn(move || {
                read_request_head(&mut stream1);
                stream1
                    .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nconn1")
                    .ok();
                stream1.flush().ok();

                read_request_head(&mut stream1);
                stream1
                    .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 6\r\n\r\nreuse1")
                    .ok();
                stream1.flush().ok();
            });

            let (mut stream2, _) = listener.accept().expect("accept 2");
            let h2 = thread::spawn(move || {
                read_request_head(&mut stream2);
                stream2
                    .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nconn2")
                    .ok();
                stream2.flush().ok();

                read_request_head(&mut stream2);
                stream2
                    .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 6\r\n\r\nreuse2")
                    .ok();
                stream2.flush().ok();
            });

            h1.join().ok();
            h2.join().ok();
        });

        let url = format!("http://{addr}/");
        let result = Rc::new(RefCell::new(Vec::new()));
        let out = result.clone();

        let runtime = Runtime::new().unwrap();
        runtime.block_on(256 * 1024, move |system: &dyn System| {
            let client = new_client_for_url(&url);

            // Establish Connection 1
            let mut response1 = client.get(&url).unwrap().send(system, Deadline::NEVER).unwrap();
            // Establish Connection 2
            let mut response2 = client.get(&url).unwrap().send(system, Deadline::NEVER).unwrap();

            // Release Connection 1 to pool
            let text1 = response1.text_in(system, Gpa::process()).unwrap();
            assert_eq!(text1, "conn1");

            // Release Connection 2 to pool
            let text2 = response2.text_in(system, Gpa::process()).unwrap();
            assert_eq!(text2, "conn2");

            assert_eq!(client.pooled_total(), 2);

            // Third request: LIFO gets Connection 2.
            let mut response3 = client.get(&url).unwrap().send(system, Deadline::NEVER).unwrap();
            let text3 = response3.text_in(system, Gpa::process()).unwrap();
            out.borrow_mut().push(text3);
        });

        server.join().unwrap();
        let got = result.borrow();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0], "reuse2");
    }
}

#[test]
fn doh_resolver_resolves_hostname() {
    use crate::Resolve;

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept");
        read_request_head(&mut stream);

        let body = r#"{"Status":0,"Answer":[{"type":1,"data":"1.1.1.1"}]}"#;
        let response = format!(
            "HTTP/1.1 200 OK\r\n\
             Content-Type: application/dns-json\r\n\
             Content-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        stream.write_all(response.as_bytes()).unwrap();
        stream.flush().ok();
    });

    let url_pattern = format!("http://{}/dns-query?name={{host}}&type=A", addr);
    let resolved = Rc::new(RefCell::new(Vec::new()));
    let out = resolved.clone();

    let runtime = Runtime::new().unwrap();
    runtime.block_on(256 * 1024, move |system: &dyn System| {
        let resolver = doh_resolver_with_url(url_pattern);
        let addrs = resolver
            .resolve(system, "one.one.one.one", 80, Deadline::NEVER, Gpa::process())
            .unwrap();
        *out.borrow_mut() = addrs.into_iter().collect();
    });

    server.join().unwrap();
    let addrs = resolved.borrow();
    let expected_ip = "1.1.1.1".parse::<std::net::IpAddr>().unwrap();
    let found = addrs.iter().any(|addr| addr.ip() == expected_ip);
    assert!(found, "Expected 1.1.1.1 in resolved addresses: {:?}", addrs);
}
