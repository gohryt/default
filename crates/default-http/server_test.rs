//! Server integration tests: our `default-http` server runs as a frame on the
//! `default-runner-linux` io_uring runtime; a std-thread client drives it over a real TCP
//! socket (the inverse of `http_test`, where the client is under test).

use std::{
    alloc::{AllocError, Allocator, Global, Layout},
    cell::Cell,
    io::{Read, Write},
    net::TcpStream,
    ptr::NonNull,
    rc::Rc,
    time::Duration,
};

use default_memory::TrackingAllocator;
use default_runner_linux::Runtime;
use default_system::{Socket, System};

use crate::{
    Headers, Server, SseMessage, WebSocketAccept, WebSocketMessageKind,
    server::{Request, Response},
};

mod server {
    use std::alloc::Global;

    use default_system::{Socket, System};

    pub use crate::server::ServerConfig;
    use crate::{
        Result,
        server::{Request, ResponseWriter, Server},
    };

    pub fn serve_connection<H>(system: &dyn System, socket: &Socket, handler: H) -> Result<()>
    where
        H: for<'exchange, 'request, 'writer> FnMut(
            &'exchange dyn System,
            &'request mut Request<'exchange>,
            &'writer mut ResponseWriter<'exchange>,
        ) -> Result<()>,
    {
        Server::new_in(Global).serve_connection(system, socket, handler)
    }

    pub fn serve_connection_with<H>(
        system: &dyn System,
        socket: &Socket,
        config: ServerConfig,
        handler: H,
    ) -> Result<()>
    where
        H: for<'exchange, 'request, 'writer> FnMut(
            &'exchange dyn System,
            &'request mut Request<'exchange>,
            &'writer mut ResponseWriter<'exchange>,
        ) -> Result<()>,
    {
        Server::with_config_in(config, Global).serve_connection(system, socket, handler)
    }
}

#[derive(Clone)]
struct SharedTrackingAllocator(Rc<TrackingAllocator<Global>>);

unsafe impl Allocator for SharedTrackingAllocator {
    fn allocate(&self, layout: Layout) -> std::result::Result<NonNull<[u8]>, AllocError> {
        self.0.allocate(layout)
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        unsafe { self.0.deallocate(ptr, layout) }
    }
}

#[derive(Clone)]
struct FailOnAllocation {
    calls: Rc<Cell<usize>>,
    fail_on: usize,
}

unsafe impl Allocator for FailOnAllocation {
    fn allocate(&self, layout: Layout) -> std::result::Result<NonNull<[u8]>, AllocError> {
        let call = self.calls.get() + 1;
        self.calls.set(call);
        if call == self.fail_on {
            Err(AllocError)
        } else {
            Global.allocate(layout)
        }
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        unsafe { Global.deallocate(ptr, layout) }
    }
}

fn masked_small_frame(first: u8, payload: &[u8], mask: [u8; 4]) -> Vec<u8> {
    assert!(payload.len() <= 125);
    let mut frame = Vec::with_capacity(payload.len() + 6);
    frame.push(first);
    frame.push(0x80 | u8::try_from(payload.len()).unwrap());
    frame.extend_from_slice(&mask);
    frame.extend(
        payload
            .iter()
            .enumerate()
            .map(|(index, byte)| *byte ^ mask[index % mask.len()]),
    );
    frame
}

/// Sends `raw` on `stream`, then reads until the response's `Content-Length` body is
/// fully received, returning the whole response bytes (head + body).
fn send_and_read(stream: &mut TcpStream, raw: &str) -> String {
    stream.write_all(raw.as_bytes()).expect("client write");
    stream.flush().ok();
    let mut buf = Vec::new();
    let mut tmp = [0u8; 1024];
    loop {
        let n = stream.read(&mut tmp).expect("client read");
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&tmp[..n]);
        // Stop once we have a full head + the declared body.
        if let Some(head_end) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            let head = String::from_utf8_lossy(&buf[..head_end]).to_ascii_lowercase();
            let body_len = head
                .lines()
                .find_map(|line| line.strip_prefix("content-length:"))
                .and_then(|value| value.trim().parse::<usize>().ok())
                .unwrap_or(0);
            if buf.len() >= head_end + 4 + body_len {
                break;
            }
        }
    }
    String::from_utf8_lossy(&buf).into_owned()
}

fn send_and_read_chunked(stream: &mut TcpStream, raw: &str) -> String {
    stream.write_all(raw.as_bytes()).expect("client write");
    stream.flush().ok();
    let mut buf = Vec::new();
    let mut tmp = [0u8; 1024];
    loop {
        let n = stream.read(&mut tmp).expect("client read");
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&tmp[..n]);
        if buf.windows(7).any(|window| window == b"\r\n0\r\n\r\n") {
            break;
        }
    }
    String::from_utf8_lossy(&buf).into_owned()
}

fn send_and_read_until_eof(stream: &mut TcpStream, raw: &str) -> String {
    stream.write_all(raw.as_bytes()).expect("client write");
    stream.flush().ok();
    let mut buf = Vec::new();
    let mut tmp = [0u8; 1024];
    loop {
        match stream.read(&mut tmp) {
            Ok(0) => break,
            Ok(n) => buf.extend_from_slice(&tmp[..n]),
            Err(_) => break,
        }
    }
    String::from_utf8_lossy(&buf).into_owned()
}

#[test]
fn successful_handler_must_commit_or_receives_a_500_fallback() {
    let (listener, address) = Socket::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let address = address.to_string();
    let client = std::thread::spawn(move || {
        let mut stream = loop {
            if let Ok(stream) = TcpStream::connect(&address) {
                break stream;
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        send_and_read_until_eof(&mut stream, "GET / HTTP/1.1\r\nHost: x\r\n\r\n")
    });

    Runtime::new()
        .unwrap()
        .block_on(256 * 1024, move |system: &dyn System| {
            let connection = system.accept(&listener).unwrap();
            let result = Server::new_in(Global).serve_connection(
                system,
                &connection,
                |_system, _request, writer| {
                    assert!(writer.terminal_state().is_active());
                    Ok(())
                },
            );
            assert!(matches!(
                result,
                Err(crate::HttpError::Response(
                    crate::ResponseError::NotCommitted
                ))
            ));
        });

    let response = client.join().unwrap();
    assert!(response.starts_with("HTTP/1.1 500 Internal Server Error\r\n"));
    assert!(response.contains("500 Internal Server Error"));
    assert!(response.to_ascii_lowercase().contains("connection: close"));
}

#[test]
fn response_writer_abort_closes_locally_without_a_fallback() {
    let (listener, address) = Socket::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let address = address.to_string();
    let client = std::thread::spawn(move || {
        let mut stream = loop {
            if let Ok(stream) = TcpStream::connect(&address) {
                break stream;
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        send_and_read_until_eof(&mut stream, "GET / HTTP/1.1\r\nHost: x\r\n\r\n")
    });

    Runtime::new()
        .unwrap()
        .block_on(256 * 1024, move |system: &dyn System| {
            let connection = system.accept(&listener).unwrap();
            Server::new_in(Global)
                .serve_connection(system, &connection, |_system, _request, writer| {
                    assert!(writer.terminal_state().is_active());
                    writer.abort();
                    assert!(writer.terminal_state().is_failed());
                    Ok(())
                })
                .unwrap();
        });

    assert_eq!(client.join().unwrap(), "");
}

#[test]
fn static_send_text_never_maps_the_lazy_request_arena() {
    let (listener, address) = Socket::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let address = address.to_string();
    let client = std::thread::spawn(move || {
        let mut stream = loop {
            if let Ok(stream) = TcpStream::connect(&address) {
                break stream;
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        send_and_read(
            &mut stream,
            "GET /health HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n",
        )
    });

    let tracker = Rc::new(TrackingAllocator::new(Global));
    let allocator = SharedTrackingAllocator(tracker.clone());
    let observed = tracker.clone();
    Runtime::new()
        .unwrap()
        .block_on(256 * 1024, move |system: &dyn System| {
            let connection = system.accept(&listener).unwrap();
            let server = Server::new_in(allocator);
            server
                .serve_connection(system, &connection, move |_system, _request, writer| {
                    assert_eq!(observed.stats().1, 4 * 1024);
                    writer.send_text("healthy")?;
                    assert_eq!(observed.stats().1, 4 * 1024);
                    Ok(())
                })
                .unwrap();
        });

    let response = client.join().unwrap();
    assert!(response.ends_with("healthy"));
    assert_eq!(tracker.stats().1, 0);
}

#[test]
fn dynamic_request_arena_maps_once_and_is_reused_on_keep_alive() {
    let (listener, address) = Socket::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let address = address.to_string();
    let client = std::thread::spawn(move || {
        let mut stream = loop {
            if let Ok(stream) = TcpStream::connect(&address) {
                break stream;
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        let first = send_and_read(&mut stream, "GET /first HTTP/1.1\r\nHost: x\r\n\r\n");
        let second = send_and_read(
            &mut stream,
            "GET /second HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n",
        );
        (first, second)
    });

    let tracker = Rc::new(TrackingAllocator::new(Global));
    let allocator = SharedTrackingAllocator(tracker.clone());
    let observed = tracker.clone();
    let calls = Rc::new(Cell::new(0));
    let observed_calls = calls.clone();
    Runtime::new()
        .unwrap()
        .block_on(256 * 1024, move |system: &dyn System| {
            let connection = system.accept(&listener).unwrap();
            let server = Server::new_in(allocator);
            server
                .serve_connection(system, &connection, move |_system, _request, writer| {
                    let call = observed_calls.get();
                    observed_calls.set(call + 1);
                    if call == 0 {
                        assert_eq!(observed.stats().1, 4 * 1024);
                        let response = writer.text("first dynamic response")?;
                        assert!(observed.stats().1 >= 4 * 1024 + 8 * 1024);
                        writer.send(response)
                    } else {
                        let total_before = observed.stats().0;
                        let response = writer.text("second dynamic response")?;
                        assert_eq!(observed.stats().0, total_before);
                        writer.send(response)
                    }
                })
                .unwrap();
        });

    let (first, second) = client.join().unwrap();
    assert!(first.ends_with("first dynamic response"));
    assert!(second.ends_with("second dynamic response"));
    assert_eq!(calls.get(), 2);
    assert_eq!(tracker.stats().1, 0);
}

#[test]
fn streaming_head_arena_oom_after_socket_io_is_terminal_and_sends_no_fallback() {
    let (listener, address) = Socket::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let address = address.to_string();
    let client = std::thread::spawn(move || {
        let mut stream = loop {
            if let Ok(stream) = TcpStream::connect(&address) {
                break stream;
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        send_and_read_until_eof(
            &mut stream,
            "POST /ingest HTTP/1.1\r\nHost: x\r\nContent-Length: 1\r\nConnection: close\r\n\r\nx",
        )
    });

    let calls = Rc::new(Cell::new(0));
    let allocator = FailOnAllocation {
        calls: calls.clone(),
        fail_on: 2,
    };
    Runtime::new()
        .unwrap()
        .block_on(256 * 1024, move |system: &dyn System| {
            let connection = system.accept(&listener).unwrap();
            let server = Server::new_in(allocator);
            let result =
                server.serve_connection(system, &connection, |_system, _request, _writer| {
                    panic!("arena OOM reached the handler")
                });
            assert!(matches!(result, Err(crate::HttpError::AllocationFailed)));
        });

    assert!(client.join().unwrap().is_empty());
    assert_eq!(calls.get(), 2);
}

#[test]
fn websocket_server_validates_handshake_and_reads_frame_from_http_read_ahead() {
    let (listener, address) = Socket::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let address = address.to_string();
    let client = std::thread::spawn(move || {
        let mut stream = loop {
            if let Ok(stream) = TcpStream::connect(&address) {
                break stream;
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let mut request = b"GET /chat HTTP/1.1\r\n\
            Host: example.test\r\n\
            Upgrade: websocket\r\n\
            Connection: keep-alive, Upgrade\r\n\
            Sec-WebSocket-Version: 13\r\n\
            Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\
            Sec-WebSocket-Protocol: chat, superchat\r\n\r\n"
            .to_vec();
        // The first frame shares one TCP write with the HTTP head. This specifically exercises
        // ownership transfer of the server parser's read-ahead.
        request.extend_from_slice(&masked_small_frame(0x81, b"hello", [1, 2, 3, 4]));
        stream.write_all(&request).expect("handshake and frame");
        stream.flush().unwrap();

        let mut response = Vec::new();
        stream.read_to_end(&mut response).expect("upgrade response");
        response
    });

    Runtime::new()
        .unwrap()
        .block_on(256 * 1024, move |system: &dyn System| {
            let connection = system.accept(&listener).unwrap();
            server::serve_connection(system, &connection, |system, request, writer| {
                assert_eq!(request.version(), 1);
                assert!(request.body().is_empty());
                let arena = writer.arena();
                let mut socket = writer
                    .accept_websocket(request, WebSocketAccept::new().with_protocol("superchat"))?;
                assert_eq!(socket.protocol(), Some("superchat"));
                let message = socket.read_message_in(system, 5, arena)?;
                assert_eq!(message.kind(), WebSocketMessageKind::Text);
                assert_eq!(message.text(), Some("hello"));
                socket.send_text(system, "world")?;
                socket.send_close(system, 1000, "done")
            })
            .unwrap();
        });

    let response = client.join().unwrap();
    let head_end = response
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .expect("complete 101 head")
        + 4;
    let head = std::str::from_utf8(&response[..head_end]).unwrap();
    assert!(head.starts_with("HTTP/1.1 101 Switching Protocols\r\n"));
    assert!(head.contains("Upgrade: websocket\r\n"));
    assert!(head.contains("Connection: Upgrade\r\n"));
    assert!(head.contains("Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=\r\n"));
    assert!(head.contains("Sec-WebSocket-Protocol: superchat\r\n"));
    assert_eq!(
        &response[head_end..],
        &[
            0x81, 5, b'w', b'o', b'r', b'l', b'd', 0x88, 6, 3, 232, b'd', b'o', b'n', b'e'
        ]
    );
}

#[test]
fn typed_sse_writer_owns_event_and_http_framing_then_earns_reuse() {
    let (listener, address) = Socket::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let address = address.to_string();
    let client = std::thread::spawn(move || {
        let mut stream = loop {
            if let Ok(stream) = TcpStream::connect(&address) {
                break stream;
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        let first = send_and_read_chunked(&mut stream, "GET /events HTTP/1.1\r\nHost: x\r\n\r\n");
        let second = send_and_read(&mut stream, "GET /next HTTP/1.1\r\nHost: x\r\n\r\n");
        (first, second)
    });

    Runtime::new()
        .unwrap()
        .block_on(256 * 1024, move |system: &dyn System| {
            let connection = system.accept(&listener).unwrap();
            server::serve_connection(system, &connection, |_system, request, writer| {
                if request.path() == "/events" {
                    let headers = Headers::new_in(writer.arena());
                    let mut events = writer.start_sse(&headers)?;
                    events.send(
                        SseMessage::new("hello\nworld")
                            .with_comment("heartbeat")
                            .with_id("7")
                            .with_event("update")
                            .with_retry_millis(1500),
                    )?;
                    events.finish()
                } else {
                    writer.send_text("next")
                }
            })
            .unwrap();
        });

    let (first, second) = client.join().unwrap();
    assert!(first.contains("Content-Type: text/event-stream\r\n"));
    assert!(first.contains(": heartbeat\n"));
    assert!(first.contains("id: 7\n"));
    assert!(first.contains("event: update\n"));
    assert!(first.contains("retry: 1500\n"));
    assert!(first.contains("data: hello\ndata: world\n\n"));
    assert!(first.ends_with("0\r\n\r\n"));
    assert!(
        second.contains("next"),
        "SSE completion lost reuse: {second:?}"
    );
}

#[test]
fn dropping_sse_writer_performs_no_terminating_io_or_fallback() {
    let (listener, address) = Socket::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let address = address.to_string();
    let client = std::thread::spawn(move || {
        let mut stream = loop {
            if let Ok(stream) = TcpStream::connect(&address) {
                break stream;
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        send_and_read_until_eof(&mut stream, "GET /events HTTP/1.1\r\nHost: x\r\n\r\n")
    });

    Runtime::new()
        .unwrap()
        .block_on(256 * 1024, move |system: &dyn System| {
            let connection = system.accept(&listener).unwrap();
            server::serve_connection(system, &connection, |_system, _request, writer| {
                let headers = Headers::new_in(writer.arena());
                let mut events = writer.start_sse(&headers)?;
                events.send(SseMessage::comment("still alive"))?;
                drop(events);
                Ok(())
            })
            .unwrap();
        });

    let response = client.join().unwrap();
    assert_eq!(response.matches("HTTP/1.1").count(), 1);
    assert!(response.contains(": still alive\n\n"));
    assert!(!response.ends_with("0\r\n\r\n"));
}

#[test]
fn completed_chunked_writer_earns_keep_alive_reuse() {
    let (listener, addr) = Socket::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let addr = addr.to_string();
    let client = std::thread::spawn(move || {
        let mut stream = loop {
            if let Ok(stream) = TcpStream::connect(&addr) {
                break stream;
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        let first = send_and_read_chunked(&mut stream, "GET /chunks HTTP/1.1\r\nHost: x\r\n\r\n");
        let second = send_and_read(&mut stream, "GET /next HTTP/1.1\r\nHost: x\r\n\r\n");
        (first, second)
    });

    let runtime = Runtime::new().unwrap();
    runtime.block_on(256 * 1024, move |system: &dyn System| {
        let conn = system.accept(&listener).unwrap();
        server::serve_connection(system, &conn, |_system, request, w| {
            if request.path() == "/chunks" {
                let mut headers = Headers::new_in(w.arena());
                headers.set("content-type", "text/plain")?;
                let mut body = w.start_chunked(200, &headers)?;
                body.write_chunk(b"hello")?;
                body.write_chunk(b" world")?;
                body.finish()
            } else {
                w.send_text("next")
            }
        })
        .unwrap();
    });

    let (first, second) = client.join().unwrap();
    assert!(first.contains("Transfer-Encoding: chunked\r\n"));
    assert!(first.ends_with("5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n"));
    assert!(
        second.contains("next"),
        "connection was not reused: {second:?}"
    );
}

#[test]
fn completed_fixed_writer_earns_keep_alive_reuse() {
    let (listener, addr) = Socket::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let addr = addr.to_string();
    let client = std::thread::spawn(move || {
        let mut stream = loop {
            if let Ok(stream) = TcpStream::connect(&addr) {
                break stream;
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        let first = send_and_read(&mut stream, "GET /fixed HTTP/1.1\r\nHost: x\r\n\r\n");
        let second = send_and_read(&mut stream, "GET /next HTTP/1.1\r\nHost: x\r\n\r\n");
        (first, second)
    });

    let runtime = Runtime::new().unwrap();
    runtime.block_on(256 * 1024, move |system: &dyn System| {
        let conn = system.accept(&listener).unwrap();
        server::serve_connection(system, &conn, |_system, request, w| {
            if request.path() == "/fixed" {
                let headers = Headers::new_in(w.arena());
                let mut body = w.start_fixed(200, &headers, 11)?;
                body.write(b"hello")?;
                body.write(b" world")?;
                assert_eq!(body.remaining(), 0);
                body.finish()
            } else {
                w.send_text("next")
            }
        })
        .unwrap();
    });

    let (first, second) = client.join().unwrap();
    assert!(first.contains("Content-Length: 11\r\n"));
    assert!(first.ends_with("hello world"));
    assert!(
        second.contains("next"),
        "connection was not reused: {second:?}"
    );
}

#[test]
fn dropping_chunked_writer_closes_without_terminator_or_fallback() {
    let (listener, addr) = Socket::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let addr = addr.to_string();
    let client = std::thread::spawn(move || {
        let mut stream = loop {
            if let Ok(stream) = TcpStream::connect(&addr) {
                break stream;
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        send_and_read_until_eof(&mut stream, "GET /drop HTTP/1.1\r\nHost: x\r\n\r\n")
    });

    let runtime = Runtime::new().unwrap();
    runtime.block_on(256 * 1024, move |system: &dyn System| {
        let conn = system.accept(&listener).unwrap();
        server::serve_connection(system, &conn, |_system, _request, w| {
            let headers = Headers::new_in(w.arena());
            let mut body = w.start_chunked(200, &headers)?;
            body.write_chunk(b"partial")?;
            drop(body);
            Ok(())
        })
        .unwrap();
    });

    let response = client.join().unwrap();
    assert_eq!(
        response.matches("HTTP/1.1").count(),
        1,
        "fallback leaked: {response:?}"
    );
    assert!(response.contains("7\r\npartial\r\n"));
    assert!(!response.ends_with("0\r\n\r\n"));
}

#[test]
fn serves_a_get_and_echoes_path_then_keeps_alive_for_a_post() {
    // Bind the listener up front so the client thread has an address to hit.
    let (listener, addr) = Socket::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let addr = addr.to_string();

    // Client thread: two requests on ONE keep-alive connection, then close.
    let client = {
        let addr = addr.clone();
        std::thread::spawn(move || {
            // Retry connect until the server frame has reached `accept`.
            let mut stream = loop {
                if let Ok(stream) = TcpStream::connect(&addr) {
                    break stream;
                }
                std::thread::sleep(Duration::from_millis(5));
            };
            let first = send_and_read(
                &mut stream,
                "GET /hello?name=ada HTTP/1.1\r\nHost: x\r\n\r\n",
            );
            let second = send_and_read(
                &mut stream,
                "POST /stats HTTP/1.1\r\nHost: x\r\nContent-Length: 5\r\n\r\nhi=ok",
            );
            (first, second)
        })
    };

    let runtime = Runtime::new().unwrap();
    runtime.block_on(256 * 1024, move |system: &dyn System| {
        let conn = system.accept(&listener).expect("accept");
        // Handler: echo the path for GET, echo the body length for POST.
        server::serve_connection(system, &conn, |_system, request: &mut Request, w| {
            let resp = match request.method() {
                crate::Method::Get => w.text(&format!("path={}", request.path())),
                crate::Method::Post => {
                    let path = request.path();
                    let body = request.body().read_to_end_in(w.arena())?;
                    w.text(&format!("got {} bytes on {}", body.len(), path))
                }
                _ => Ok(w.status_response(405)),
            };
            w.send(resp?)
        })
        .expect("serve");
    });

    let (first, second) = client.join().expect("client thread");
    // First (GET): keep-alive 200 echoing the path (query stripped by `path()`).
    assert!(
        first.starts_with("HTTP/1.1 200 OK\r\n"),
        "GET status: {first:?}"
    );
    assert!(first.contains("path=/hello"), "GET body: {first:?}");
    assert!(
        first
            .to_ascii_lowercase()
            .contains("connection: keep-alive"),
        "GET keep-alive: {first:?}"
    );
    // Second (POST) on the SAME connection: proves keep-alive reuse + body read.
    assert!(
        second.starts_with("HTTP/1.1 200 OK\r\n"),
        "POST status: {second:?}"
    );
    assert!(
        second.contains("got 5 bytes on /stats"),
        "POST body: {second:?}"
    );
}

#[test]
fn closes_the_connection_when_the_client_asks() {
    let (listener, addr) = Socket::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let addr = addr.to_string();

    let client = std::thread::spawn(move || {
        let mut stream = loop {
            if let Ok(stream) = TcpStream::connect(&addr) {
                break stream;
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        let response = send_and_read(
            &mut stream,
            "GET /ping HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n",
        );
        // After a Connection: close response the server hangs up: a follow-up read is EOF.
        let mut tmp = [0u8; 16];
        let eof = stream.read(&mut tmp).unwrap_or(0) == 0;
        (response, eof)
    });

    let runtime = Runtime::new().unwrap();
    runtime.block_on(256 * 1024, move |system: &dyn System| {
        let conn = system.accept(&listener).expect("accept");
        server::serve_connection(system, &conn, |_system, _request, w| {
            w.send(Response::text_in("pong", w.arena())?)
        })
        .expect("serve");
    });

    let (response, eof) = client.join().expect("client thread");
    assert!(response.contains("pong"), "body: {response:?}");
    assert!(
        response.to_ascii_lowercase().contains("connection: close"),
        "close header: {response:?}"
    );
    assert!(eof, "server closed the connection after Connection: close");
}

/// Builds a `len`-byte body of a repeating printable ASCII pattern (`A`..`Z`), so the whole
/// request stays valid UTF-8 and can ride `send_and_read`'s `&str` while still exercising the
/// large-body spill path with a byte pattern the client can verify exactly.
fn ascii_pattern(len: usize) -> String {
    (0..len).map(|i| (b'A' + (i % 26) as u8) as char).collect()
}

#[test]
fn headers_lookup_is_case_insensitive_and_borrowed() {
    let (listener, addr) = Socket::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let addr = addr.to_string();

    let client = std::thread::spawn(move || {
        let mut stream = loop {
            if let Ok(stream) = TcpStream::connect(&addr) {
                break stream;
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        // A mixed-case custom header plus a repeated `Cookie` field.
        send_and_read(
            &mut stream,
            "GET /hdr HTTP/1.1\r\nHost: x\r\nX-Auth: tok123\r\nCookie: a=1\r\nCookie: b=2\r\n\r\n",
        )
    });

    let runtime = Runtime::new().unwrap();
    runtime.block_on(256 * 1024, move |system: &dyn System| {
        let conn = system.accept(&listener).expect("accept");
        // The borrow into the read buffer only lives for the handler call, so we encode every
        // observation into the response body and assert on the client thread.
        server::serve_connection(system, &conn, |_system, request: &mut Request, w| {
            let headers = request.headers();
            let raw_ok = headers.get_bytes("X-Auth") == Some(b"tok123".as_slice());
            let iter_dump: Vec<String> = headers
                .iter()
                .map(|(name, value)| format!("{}:{}", name, String::from_utf8_lossy(value)))
                .collect();
            let resp = Response::text_in(
                &format!(
                    "xauth={} raw_ok={} c_xauth={} c_absent={} empty={} cookie={} iter={}",
                    headers.get("x-auth").unwrap_or("<none>"),
                    raw_ok,
                    headers.contains("X-AUTH"),
                    headers.contains("absent"),
                    headers.is_empty(),
                    headers.get("cookie").unwrap_or("<none>"),
                    iter_dump.join(","),
                ),
                w.arena(),
            );
            w.send(resp?)
        })
        .expect("serve");
    });

    let response = client.join().expect("client thread");
    assert!(
        response.starts_with("HTTP/1.1 200 OK\r\n"),
        "status: {response:?}"
    );
    // `get` matches the name case-insensitively and decodes the first value as UTF-8.
    assert!(
        response.contains("xauth=tok123"),
        "case-insensitive get: {response:?}"
    );
    // `get_bytes` handed back the raw wire bytes unchanged.
    assert!(
        response.contains("raw_ok=true"),
        "get_bytes raw: {response:?}"
    );
    // `contains` is case-insensitive; absent name is false; the set is non-empty.
    assert!(
        response.contains("c_xauth=true"),
        "contains upper: {response:?}"
    );
    assert!(
        response.contains("c_absent=false"),
        "contains absent: {response:?}"
    );
    assert!(response.contains("empty=false"), "is_empty: {response:?}");
    // First value wins for a repeated field.
    assert!(
        response.contains("cookie=a=1"),
        "first cookie value: {response:?}"
    );
    // `iter` yields exactly the sent fields, in wire order, names preserved as sent.
    assert!(
        response.contains("iter=Host:x,X-Auth:tok123,Cookie:a=1,Cookie:b=2"),
        "iter order/values: {response:?}"
    );
}

#[test]
fn body_larger_than_read_ahead_streams_without_connection_overflow() {
    let (listener, addr) = Socket::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let addr = addr.to_string();

    // 40_000 bytes > the 16 KiB read-ahead buffer, so several lending reads are required.
    let pattern = ascii_pattern(40_000);
    let expected_sum: u64 = pattern.as_bytes().iter().map(|&b| b as u64).sum();
    let expected_first = pattern.as_bytes()[0];
    let expected_last = *pattern.as_bytes().last().unwrap();

    let client = {
        let pattern = pattern.clone();
        std::thread::spawn(move || {
            let mut stream = loop {
                if let Ok(stream) = TcpStream::connect(&addr) {
                    break stream;
                }
                std::thread::sleep(Duration::from_millis(5));
            };
            send_and_read(
                &mut stream,
                &format!(
                    "POST /big HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n{}",
                    pattern.len(),
                    pattern
                ),
            )
        })
    };

    let runtime = Runtime::new().unwrap();
    runtime.block_on(256 * 1024, move |system: &dyn System| {
        let conn = system.accept(&listener).expect("accept");
        server::serve_connection(system, &conn, |_system, request: &mut Request, w| {
            let body = request.body().read_to_end_in(w.arena())?;
            let sum: u64 = body.iter().map(|&b| b as u64).sum();
            let resp = Response::text_in(
                &format!(
                    "len={} first={} last={} sum={}",
                    body.len(),
                    body.first().copied().unwrap_or(0),
                    body.last().copied().unwrap_or(0),
                    sum,
                ),
                w.arena(),
            );
            w.send(resp?)
        })
        .expect("serve");
    });

    let response = client.join().expect("client thread");
    assert!(
        response.starts_with("HTTP/1.1 200 OK\r\n"),
        "status: {response:?}"
    );
    // Full length, boundary bytes, and checksum prove the streamed body decodes correctly.
    assert!(
        response.contains("len=40000"),
        "spilled body length: {response:?}"
    );
    assert!(
        response.contains(&format!("first={expected_first}")),
        "first byte: {response:?}"
    );
    assert!(
        response.contains(&format!("last={expected_last}")),
        "last byte: {response:?}"
    );
    assert!(
        response.contains(&format!("sum={expected_sum}")),
        "body checksum: {response:?}"
    );
}

#[test]
fn small_keep_alive_request_after_large_body_on_same_connection() {
    let (listener, addr) = Socket::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let addr = addr.to_string();

    // The first request spans multiple reads; the second must see the clean pipelined boundary.
    let pattern = ascii_pattern(20_000);
    let expected_sum: u64 = pattern.as_bytes().iter().map(|&b| b as u64).sum();

    let client = {
        let pattern = pattern.clone();
        std::thread::spawn(move || {
            let mut stream = loop {
                if let Ok(stream) = TcpStream::connect(&addr) {
                    break stream;
                }
                std::thread::sleep(Duration::from_millis(5));
            };
            let first = send_and_read(
                &mut stream,
                &format!(
                    "POST /big2 HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n{}",
                    pattern.len(),
                    pattern
                ),
            );
            let second = send_and_read(&mut stream, "GET /small HTTP/1.1\r\nHost: x\r\n\r\n");
            (first, second)
        })
    };

    let runtime = Runtime::new().unwrap();
    runtime.block_on(256 * 1024, move |system: &dyn System| {
        let conn = system.accept(&listener).expect("accept");
        server::serve_connection(system, &conn, |_system, request: &mut Request, w| {
            let resp = match request.path() {
                "/big2" => {
                    let body = request.body().read_to_end_in(w.arena())?;
                    let sum: u64 = body.iter().map(|&b| b as u64).sum();
                    Response::text_in(&format!("big len={} sum={}", body.len(), sum), w.arena())
                }
                "/small" => Response::text_in(
                    &format!(
                        "small path={} body_empty={}",
                        request.path(),
                        request.body().is_empty()
                    ),
                    w.arena(),
                ),
                other => Response::text_in(&format!("other={other}"), w.arena()),
            };
            w.send(resp?)
        })
        .expect("serve");
    });

    let (first, second) = client.join().expect("client thread");
    // Large-body turn: full length + checksum survived streaming.
    assert!(
        first.starts_with("HTTP/1.1 200 OK\r\n"),
        "big status: {first:?}"
    );
    assert!(first.contains("big len=20000"), "big length: {first:?}");
    assert!(
        first.contains(&format!("sum={expected_sum}")),
        "big checksum: {first:?}"
    );
    // Follow-up small turn on the SAME connection: read-ahead state reset cleanly.
    assert!(
        second.starts_with("HTTP/1.1 200 OK\r\n"),
        "small status: {second:?}"
    );
    assert!(
        second.contains("small path=/small body_empty=true"),
        "small body: {second:?}"
    );
}

#[test]
fn bodyless_get_exposes_path_query_and_empty_body() {
    let (listener, addr) = Socket::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let addr = addr.to_string();

    let client = std::thread::spawn(move || {
        let mut stream = loop {
            if let Ok(stream) = TcpStream::connect(&addr) {
                break stream;
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        let with_query = send_and_read(&mut stream, "GET /q?x=1&y=2 HTTP/1.1\r\nHost: x\r\n\r\n");
        let no_query = send_and_read(&mut stream, "GET /q HTTP/1.1\r\nHost: x\r\n\r\n");
        (with_query, no_query)
    });

    let runtime = Runtime::new().unwrap();
    runtime.block_on(256 * 1024, move |system: &dyn System| {
        let conn = system.accept(&listener).expect("accept");
        server::serve_connection(system, &conn, |_system, request: &mut Request, w| {
            let resp = Response::text_in(
                &format!(
                    "path={} query={} body_empty={}",
                    request.path(),
                    request.query().unwrap_or("<none>"),
                    request.body().is_empty(),
                ),
                w.arena(),
            );
            w.send(resp?)
        })
        .expect("serve");
    });

    let (with_query, no_query) = client.join().expect("client thread");
    // Query stripped from `path()`, exposed intact via `query()`, and a GET has no body.
    assert!(
        with_query.contains("path=/q query=x=1&y=2 body_empty=true"),
        "with query: {with_query:?}"
    );
    // No `?` means `query()` is None and `path()` is the whole target.
    assert!(
        no_query.contains("path=/q query=<none> body_empty=true"),
        "no query: {no_query:?}"
    );
}

#[test]
fn head_larger_than_initial_read_ahead_grows_to_the_protocol_limit() {
    let (listener, addr) = Socket::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let addr = addr.to_string();

    let client = std::thread::spawn(move || {
        let mut stream = loop {
            if let Ok(stream) = TcpStream::connect(&addr) {
                break stream;
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        let big_value = "v".repeat(6 * 1024);
        let raw = format!("GET /large-head HTTP/1.1\r\nHost: x\r\nX-Big: {big_value}\r\n\r\n");
        send_and_read(&mut stream, &raw)
    });

    let runtime = Runtime::new().unwrap();
    runtime.block_on(256 * 1024, move |system: &dyn System| {
        let conn = system.accept(&listener).expect("accept");
        let server = Server::new_in(Global);
        server
            .serve_connection(system, &conn, |_system, request, writer| {
                assert_eq!(request.headers().get("x-big").unwrap().len(), 6 * 1024);
                writer.send_text("grown")
            })
            .expect("serve a request head larger than the initial read-ahead");
    });

    let response = client.join().expect("client thread");
    assert!(response.starts_with("HTTP/1.1 200 OK\r\n"));
    assert!(response.ends_with("grown"));
}

#[test]
fn head_larger_than_buffer_is_rejected_without_a_response() {
    let (listener, addr) = Socket::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let addr = addr.to_string();

    let client = std::thread::spawn(move || {
        let mut stream = loop {
            if let Ok(stream) = TcpStream::connect(&addr) {
                break stream;
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        // One ~20 KiB header value blows past the 16 KiB head buffer with no complete head.
        let big_value = "v".repeat(20 * 1024);
        let raw = format!("GET /toobig HTTP/1.1\r\nHost: x\r\nX-Big: {big_value}\r\n\r\n");
        // The server may reject and close mid-write; tolerate a broken pipe.
        let _ = stream.write_all(raw.as_bytes());
        stream.flush().ok();
        // Read whatever the server sends back — tolerate a clean EOF or a connection reset.
        let mut buf = Vec::new();
        let mut tmp = [0u8; 1024];
        loop {
            match stream.read(&mut tmp) {
                Ok(0) => break,
                Ok(n) => buf.extend_from_slice(&tmp[..n]),
                Err(_) => break,
            }
        }
        String::from_utf8_lossy(&buf).into_owned()
    });

    let runtime = Runtime::new().unwrap();
    runtime.block_on(256 * 1024, move |system: &dyn System| {
        let conn = system.accept(&listener).expect("accept");
        // The oversized head is rejected inside `serve_connection` (an `Err`); the handler is
        // never reached, so it cannot produce a `200`. Ignore the error and let the frame end.
        let _ = server::serve_connection(system, &conn, |_system, _request: &mut Request, w| {
            w.send(Response::text_in("should-not-happen", w.arena())?)
        });
    });

    let response = client.join().expect("client thread");
    // The contract: no normal response. Tolerant of error-close vs reset (often an empty read).
    assert!(
        !response.contains("200 OK"),
        "oversized head must not get a 200: {response:?}"
    );
    assert!(
        !response.contains("should-not-happen"),
        "handler must never run for an oversized head: {response:?}"
    );
}

#[test]
fn multiple_content_length_headers_are_rejected() {
    let (listener, addr) = Socket::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let addr = addr.to_string();

    let client = std::thread::spawn(move || {
        let mut stream = loop {
            if let Ok(stream) = TcpStream::connect(&addr) {
                break stream;
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        let raw =
            "POST / HTTP/1.1\r\nHost: x\r\nContent-Length: 5\r\nContent-Length: 10\r\n\r\n12345";
        let _ = stream.write_all(raw.as_bytes());
        stream.flush().ok();

        let mut buf = Vec::new();
        let mut tmp = [0u8; 1024];
        loop {
            match stream.read(&mut tmp) {
                Ok(0) => break,
                Ok(n) => buf.extend_from_slice(&tmp[..n]),
                Err(_) => break,
            }
        }
        String::from_utf8_lossy(&buf).into_owned()
    });

    let handler_run = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let handler_run_clone = handler_run.clone();

    let runtime = Runtime::new().unwrap();
    runtime.block_on(256 * 1024, move |system: &dyn System| {
        let conn = system.accept(&listener).expect("accept");
        let res = server::serve_connection(system, &conn, |_system, _request: &mut Request, w| {
            handler_run_clone.store(true, std::sync::atomic::Ordering::SeqCst);
            w.send(Response::text_in("should-not-happen", w.arena())?)
        });
        match res {
            Err(crate::HttpError::Parse(crate::error::ParseError::MultipleContentLength)) => {}
            other => panic!(
                "expected Err(HttpError::Parse(MultipleContentLength)), got {:?}",
                other
            ),
        }
    });

    let response = client.join().expect("client thread");
    assert!(
        !handler_run.load(std::sync::atomic::Ordering::SeqCst),
        "handler should not have run"
    );
    assert!(
        !response.contains("200 OK"),
        "should not have succeeded: {response:?}"
    );
    assert!(
        !response.contains("should-not-happen"),
        "handler output should not be in response: {response:?}"
    );
}

#[test]
fn chunked_request_body_with_trailers_earns_keep_alive_reuse() {
    let (listener, addr) = Socket::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let addr = addr.to_string();

    let client = std::thread::spawn(move || {
        let mut stream = loop {
            if let Ok(stream) = TcpStream::connect(&addr) {
                break stream;
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        let first = send_and_read(
            &mut stream,
            "POST /chunk HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n6\r\n world\r\n0\r\nX-Trace: yes\r\n\r\n",
        );
        let second = send_and_read(&mut stream, "GET /next HTTP/1.1\r\nHost: x\r\n\r\n");
        (first, second)
    });

    let runtime = Runtime::new().unwrap();
    runtime.block_on(256 * 1024, move |system: &dyn System| {
        let conn = system.accept(&listener).expect("accept");
        server::serve_connection(system, &conn, |_system, request, w| {
            if request.path() == "/chunk" {
                assert_eq!(request.body().kind(), crate::RequestBodyKind::Chunked);
                let body = request.body().read_to_end_in(w.arena())?;
                w.send_text(std::str::from_utf8(&body).unwrap())
            } else {
                w.send_text("next")
            }
        })
        .unwrap();
    });

    let (first, second) = client.join().expect("client thread");
    assert!(
        first.contains("hello world"),
        "decoded chunk body: {first:?}"
    );
    assert!(
        second.contains("next"),
        "connection was not reused: {second:?}"
    );
}

#[test]
fn unread_request_body_forces_connection_close_without_drop_io() {
    let (listener, addr) = Socket::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let addr = addr.to_string();
    let client = std::thread::spawn(move || {
        let mut stream = loop {
            if let Ok(stream) = TcpStream::connect(&addr) {
                break stream;
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        let response = send_and_read(
            &mut stream,
            "POST /early HTTP/1.1\r\nHost: x\r\nContent-Length: 7\r\n\r\npayload",
        );
        stream
            .set_read_timeout(Some(Duration::from_secs(1)))
            .unwrap();
        let mut byte = [0u8; 1];
        let eof = stream.read(&mut byte).is_ok_and(|count| count == 0);
        (response, eof)
    });

    let runtime = Runtime::new().unwrap();
    runtime.block_on(256 * 1024, move |system: &dyn System| {
        let conn = system.accept(&listener).unwrap();
        server::serve_connection(system, &conn, |_system, _request, w| {
            w.send_text("accepted early")
        })
        .unwrap();
    });

    let (response, eof) = client.join().unwrap();
    assert!(response.contains("accepted early"));
    assert!(
        response.to_ascii_lowercase().contains("connection: close"),
        "response promised reuse despite an unread request: {response:?}"
    );
    assert!(
        eof,
        "server retained a connection with an unread request body"
    );
}

#[test]
fn explicit_request_body_discard_earns_keep_alive_reuse() {
    let (listener, addr) = Socket::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let addr = addr.to_string();
    let client = std::thread::spawn(move || {
        let mut stream = loop {
            if let Ok(stream) = TcpStream::connect(&addr) {
                break stream;
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        let first = send_and_read(
            &mut stream,
            "POST /discard HTTP/1.1\r\nHost: x\r\nContent-Length: 7\r\n\r\npayload",
        );
        let second = send_and_read(&mut stream, "GET /next HTTP/1.1\r\nHost: x\r\n\r\n");
        (first, second)
    });

    let runtime = Runtime::new().unwrap();
    runtime.block_on(256 * 1024, move |system: &dyn System| {
        let conn = system.accept(&listener).unwrap();
        server::serve_connection(system, &conn, |_system, request, w| {
            if request.path() == "/discard" {
                request.body().discard()?;
                w.send_text("discarded")
            } else {
                w.send_text("next")
            }
        })
        .unwrap();
    });

    let (first, second) = client.join().unwrap();
    assert!(first.contains("discarded"));
    assert!(
        second.contains("next"),
        "connection was not reused: {second:?}"
    );
}

#[test]
fn unsupported_transfer_encoding_is_rejected() {
    let (listener, addr) = Socket::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let addr = addr.to_string();
    let client = std::thread::spawn(move || {
        let mut stream = loop {
            if let Ok(stream) = TcpStream::connect(&addr) {
                break stream;
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        send_and_read_until_eof(
            &mut stream,
            "POST / HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: gzip\r\n\r\nbody",
        )
    });

    let runtime = Runtime::new().unwrap();
    runtime.block_on(256 * 1024, move |system: &dyn System| {
        let conn = system.accept(&listener).expect("accept");
        assert!(matches!(
            server::serve_connection(system, &conn, |_system, _request, w| {
                w.send_text("should-not-happen")
            }),
            Err(crate::HttpError::Parse(
                crate::error::ParseError::TransferEncoding
            ))
        ));
    });

    let response = client.join().expect("client thread");
    assert!(!response.contains("should-not-happen"));
}

#[test]
fn http11_missing_host_is_rejected_before_the_handler() {
    let (listener, addr) = Socket::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let addr = addr.to_string();
    let client = std::thread::spawn(move || {
        let mut stream = loop {
            if let Ok(stream) = TcpStream::connect(&addr) {
                break stream;
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        send_and_read_until_eof(&mut stream, "GET / HTTP/1.1\r\n\r\n")
    });

    let runtime = Runtime::new().unwrap();
    runtime.block_on(256 * 1024, move |system: &dyn System| {
        let conn = system.accept(&listener).expect("accept");
        assert!(matches!(
            server::serve_connection(system, &conn, |_system, _request, w| {
                w.send_text("should-not-happen")
            }),
            Err(crate::HttpError::Parse(
                crate::error::ParseError::MissingHost
            ))
        ));
    });

    let response = client.join().expect("client thread");
    assert!(!response.contains("should-not-happen"));
}

#[test]
fn request_head_deadline_is_absolute_across_slow_partial_progress() {
    let (listener, addr) = Socket::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let addr = addr.to_string();
    let client = std::thread::spawn(move || {
        let mut stream = loop {
            if let Ok(stream) = TcpStream::connect(&addr) {
                break stream;
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();

        // Each byte is progress, but the incomplete head never receives a fresh budget.
        for byte in b"GET /" {
            if stream.write_all(std::slice::from_ref(byte)).is_err() {
                break;
            }
            stream.flush().ok();
            std::thread::sleep(Duration::from_millis(25));
        }
        let mut response = Vec::new();
        let _ = stream.read_to_end(&mut response);
        response
    });

    Runtime::new()
        .unwrap()
        .block_on(256 * 1024, move |system: &dyn System| {
            let connection = system.accept(&listener).unwrap();
            let result = server::serve_connection_with(
                system,
                &connection,
                server::ServerConfig::default()
                    .with_request_head_timeout(Some(Duration::from_millis(70)))
                    .with_handler_timeout(None),
                |_system, _request, _writer| panic!("partial request reached the handler"),
            );
            assert!(matches!(
                result,
                Err(crate::HttpError::Timeout(crate::TimeoutPhase::RequestHead))
            ));
        });

    let response = client.join().unwrap();
    assert!(response.is_empty());
}

#[test]
fn idle_keep_alive_timeout_closes_normally_after_a_complete_exchange() {
    let (listener, addr) = Socket::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let addr = addr.to_string();
    let client = std::thread::spawn(move || {
        let mut stream = loop {
            if let Ok(stream) = TcpStream::connect(&addr) {
                break stream;
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let response = send_and_read(&mut stream, "GET / HTTP/1.1\r\nHost: x\r\n\r\n");
        let mut byte = [0u8; 1];
        let eof = stream.read(&mut byte).is_ok_and(|count| count == 0);
        (response, eof)
    });

    Runtime::new()
        .unwrap()
        .block_on(256 * 1024, move |system: &dyn System| {
            let connection = system.accept(&listener).unwrap();
            server::serve_connection_with(
                system,
                &connection,
                server::ServerConfig::default()
                    .with_keep_alive_timeout(Some(Duration::from_millis(40)))
                    .with_handler_timeout(None),
                |_system, _request, writer| writer.send_text("ok"),
            )
            .unwrap();
        });

    let (response, eof) = client.join().unwrap();
    assert!(response.contains("ok"));
    assert!(response.contains("Connection: keep-alive\r\n"));
    assert!(eof, "idle reusable connection was not closed at its budget");
}

#[test]
fn stalled_request_body_reports_the_request_body_phase() {
    let (listener, addr) = Socket::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let addr = addr.to_string();
    let client = std::thread::spawn(move || {
        let mut stream = loop {
            if let Ok(stream) = TcpStream::connect(&addr) {
                break stream;
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        send_and_read_until_eof(
            &mut stream,
            "POST /upload HTTP/1.1\r\nHost: x\r\nContent-Length: 5\r\n\r\nx",
        )
    });

    Runtime::new()
        .unwrap()
        .block_on(256 * 1024, move |system: &dyn System| {
            let connection = system.accept(&listener).unwrap();
            let result = server::serve_connection_with(
                system,
                &connection,
                server::ServerConfig::default()
                    .with_request_body_timeout(Some(Duration::from_millis(40)))
                    .with_handler_timeout(None),
                |_system, request, _writer| {
                    let mut body = [0u8; 5];
                    request.body().read_exact(&mut body)
                },
            );
            assert!(matches!(
                result,
                Err(crate::HttpError::Timeout(crate::TimeoutPhase::RequestBody))
            ));
        });

    let response = client.join().unwrap();
    assert!(response.starts_with("HTTP/1.1 408 Request Timeout\r\n"));
    assert!(response.contains("408 Request Timeout"));
    assert!(response.contains("Connection: close\r\n"));
}

#[test]
fn handler_budget_is_checked_before_late_response_output() {
    let (listener, addr) = Socket::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let addr = addr.to_string();
    let client = std::thread::spawn(move || {
        let mut stream = loop {
            if let Ok(stream) = TcpStream::connect(&addr) {
                break stream;
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        send_and_read_until_eof(&mut stream, "GET /slow HTTP/1.1\r\nHost: x\r\n\r\n")
    });

    Runtime::new()
        .unwrap()
        .block_on(256 * 1024, move |system: &dyn System| {
            let connection = system.accept(&listener).unwrap();
            let result = server::serve_connection_with(
                system,
                &connection,
                server::ServerConfig::default()
                    .with_handler_timeout(Some(Duration::from_millis(30))),
                |system, _request, writer| {
                    assert!(writer.handler_deadline().instant().is_some());
                    system.sleep(Duration::from_millis(70));
                    writer.send_text("too late")
                },
            );
            assert!(matches!(
                result,
                Err(crate::HttpError::Timeout(crate::TimeoutPhase::Handler))
            ));
        });

    let response = client.join().unwrap();
    assert!(!response.contains("too late"));
    assert!(!response.contains("500 Internal Server Error"));
}

#[test]
fn request_cap_closes_after_one_exchange_even_with_pipelined_input() {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    let (listener, addr) = Socket::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let addr = addr.to_string();
    let client = std::thread::spawn(move || {
        let mut stream = loop {
            if let Ok(stream) = TcpStream::connect(&addr) {
                break stream;
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        send_and_read_until_eof(
            &mut stream,
            "GET /first HTTP/1.1\r\nHost: x\r\n\r\nGET /second HTTP/1.1\r\nHost: x\r\n\r\n",
        )
    });

    let calls = Arc::new(AtomicUsize::new(0));
    let observed = calls.clone();
    Runtime::new()
        .unwrap()
        .block_on(256 * 1024, move |system: &dyn System| {
            let connection = system.accept(&listener).unwrap();
            server::serve_connection_with(
                system,
                &connection,
                server::ServerConfig::default()
                    .with_max_requests_per_connection(1)
                    .with_handler_timeout(None),
                move |_system, request, writer| {
                    observed.fetch_add(1, Ordering::SeqCst);
                    writer.send_text(request.path())
                },
            )
            .unwrap();
        });

    let response = client.join().unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(response.matches("HTTP/1.1").count(), 1);
    assert!(response.contains("/first"));
    assert!(!response.contains("/second"));
    assert!(response.contains("Connection: close\r\n"));
}

#[test]
fn stalled_response_write_is_cancelled_by_its_absolute_deadline() {
    let (listener, addr) = Socket::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let addr = addr.to_string();
    let client = std::thread::spawn(move || {
        let mut stream = loop {
            if let Ok(stream) = TcpStream::connect(&addr) {
                break stream;
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        stream
            .write_all(b"GET /large HTTP/1.1\r\nHost: x\r\n\r\n")
            .unwrap();
        stream.flush().unwrap();
        // Never consume the response while the server's bounded send buffer fills.
        std::thread::sleep(Duration::from_millis(250));
    });

    let body = vec![b'x'; 16 * 1024 * 1024];
    Runtime::new()
        .unwrap()
        .block_on(256 * 1024, move |system: &dyn System| {
            let connection = system.accept(&listener).unwrap();
            system
                .set_tcp_options(&connection, true, Some(4 * 1024), None)
                .unwrap();
            let result = server::serve_connection_with(
                system,
                &connection,
                server::ServerConfig::default()
                    .with_response_write_timeout(Some(Duration::from_millis(40)))
                    .with_handler_timeout(None),
                |_system, _request, writer| {
                    writer.send_bytes(200, "application/octet-stream", &body)
                },
            );
            assert!(matches!(
                result,
                Err(crate::HttpError::Timeout(
                    crate::TimeoutPhase::ResponseWrite
                ))
            ));
        });

    client.join().unwrap();
}

#[test]
fn earlier_handler_deadline_also_cancels_an_in_progress_response_write() {
    let (listener, addr) = Socket::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let addr = addr.to_string();
    let client = std::thread::spawn(move || {
        let mut stream = loop {
            if let Ok(stream) = TcpStream::connect(&addr) {
                break stream;
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        stream
            .write_all(b"GET /handler-bound-write HTTP/1.1\r\nHost: x\r\n\r\n")
            .unwrap();
        stream.flush().unwrap();
        std::thread::sleep(Duration::from_millis(250));
    });

    let body = vec![b'y'; 16 * 1024 * 1024];
    Runtime::new()
        .unwrap()
        .block_on(256 * 1024, move |system: &dyn System| {
            let connection = system.accept(&listener).unwrap();
            system
                .set_tcp_options(&connection, true, Some(4 * 1024), None)
                .unwrap();
            let result = server::serve_connection_with(
                system,
                &connection,
                server::ServerConfig::default()
                    .with_handler_timeout(Some(Duration::from_millis(40)))
                    .with_response_write_timeout(Some(Duration::from_secs(2))),
                |_system, _request, writer| {
                    writer.send_bytes(200, "application/octet-stream", &body)
                },
            );
            assert!(matches!(
                result,
                Err(crate::HttpError::Timeout(crate::TimeoutPhase::Handler))
            ));
        });

    client.join().unwrap();
}
