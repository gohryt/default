//! Platform-neutral server-output tests over the scripted transport seam.

use std::{
    alloc::{AllocError, Allocator, Global, Layout},
    cell::Cell,
    io::ErrorKind,
    ptr::NonNull,
    rc::Rc,
};

use default_memory::TrackingAllocator;
use default_test_support::{ScriptedNetwork, ScriptedSocket, ScriptedTransport, WriteStep};

use super::*;

#[derive(Clone, Copy)]
struct FailingAllocator;

unsafe impl Allocator for FailingAllocator {
    fn allocate(&self, _layout: Layout) -> std::result::Result<NonNull<[u8]>, AllocError> {
        Err(AllocError)
    }

    unsafe fn deallocate(&self, _ptr: NonNull<u8>, _layout: Layout) {}
}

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

#[test]
fn partial_final_head_failure_forbids_a_fallback_status_line() {
    let transport = ScriptedTransport::new(
        std::iter::empty(),
        [
            WriteStep::Accept(11),
            WriteStep::Error(ErrorKind::BrokenPipe),
        ],
    );
    let network = ScriptedNetwork::new(transport.clone());
    let socket = ScriptedSocket::new(transport.clone());
    let machine = Cell::new(ResponseMachine::new(true));

    let mut state = machine.get();
    state.begin_final().unwrap();
    machine.set(state);
    let failure = match write_buffered(
        &network,
        &socket,
        &[b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello"],
    ) {
        Ok(_) => panic!("scripted partial write unexpectedly completed"),
        Err(failure) => failure,
    };
    fail_machine(&machine, failure.progress);

    assert_eq!(machine.get().phase(), ResponsePhase::Failed);
    assert!(!machine.get().fallback_allowed());
    assert!(machine.get().disposition().must_close());
    assert_eq!(transport.written(), b"HTTP/1.1 20");

    // This is dispatch's exact gate: no second status line is attempted.
    if machine.get().fallback_allowed() {
        let _ = write_direct(
            &network,
            &socket,
            b"HTTP/1.1 500 Internal Server Error\r\n\r\n",
        )
        .unwrap();
    }
    assert_eq!(transport.write_calls(), 2);
    assert_eq!(transport.written(), b"HTTP/1.1 20");
}

#[test]
fn direct_output_tracks_short_writes_to_completion() {
    let transport = ScriptedTransport::new(
        std::iter::empty(),
        [
            WriteStep::Accept(2),
            WriteStep::Accept(1),
            WriteStep::Accept(usize::MAX),
        ],
    );
    let network = ScriptedNetwork::new(transport.clone());
    let socket = ScriptedSocket::new(transport.clone());

    let progress = write_direct(&network, &socket, b"response").unwrap();
    assert!(progress.delivery().is_complete());
    assert!(progress.terminal_state().is_complete());
    assert_eq!(transport.written(), b"response");
}

#[test]
fn chunk_payload_and_terminator_are_always_http_framed() {
    let transport = ScriptedTransport::default();
    let network = ScriptedNetwork::new(transport.clone());
    let socket = ScriptedSocket::new(transport.clone());

    let _ = write_buffered(&network, &socket, &[b"5\r\n", b"hello", b"\r\n"]).unwrap();
    let _ = write_direct(&network, &socket, b"0\r\n\r\n").unwrap();
    assert_eq!(transport.written(), b"5\r\nhello\r\n0\r\n\r\n");
}

#[test]
fn framing_headers_are_rejected_before_output() {
    let mut headers = Headers::new_in(Global);
    headers.set("Content-Length", "99").unwrap();
    let mut head = [0; RESPONSE_HEAD_MAX];

    assert!(matches!(
        build_response_head(
            &mut head,
            &headers,
            HeadSpec {
                status: 200,
                framing: Framing::ContentLength(0),
                keep_alive: true,
                head_only: false,
                body_present: false,
                streaming: false,
            },
        ),
        Err(HttpError::Response(ResponseError::FramingHeader))
    ));
}

#[test]
fn head_and_bodyless_status_rules_precede_io() {
    let headers = Headers::new_in(Global);
    let mut head = [0; RESPONSE_HEAD_MAX];

    let (len, send_body) = build_response_head(
        &mut head,
        &headers,
        HeadSpec {
            status: 200,
            framing: Framing::ContentLength(5),
            keep_alive: true,
            head_only: true,
            body_present: true,
            streaming: false,
        },
    )
    .unwrap();
    assert!(!send_body);
    assert!(
        std::str::from_utf8(&head[..len])
            .unwrap()
            .contains("Content-Length: 5\r\n")
    );

    assert!(matches!(
        build_response_head(
            &mut head,
            &headers,
            HeadSpec {
                status: 200,
                framing: Framing::Chunked,
                keep_alive: true,
                head_only: true,
                body_present: true,
                streaming: true,
            },
        ),
        Err(HttpError::Response(ResponseError::BodyNotAllowed))
    ));
    assert!(matches!(
        build_response_head(
            &mut head,
            &headers,
            HeadSpec {
                status: 204,
                framing: Framing::ContentLength(1),
                keep_alive: true,
                head_only: false,
                body_present: true,
                streaming: false,
            },
        ),
        Err(HttpError::Response(ResponseError::BodyNotAllowed))
    ));
}

#[test]
fn informational_head_has_no_body_framing() {
    let headers = Headers::new_in(Global);
    let mut head = [0; RESPONSE_HEAD_MAX];
    let len = build_informational_head(&mut head, 103, &headers).unwrap();
    let text = std::str::from_utf8(&head[..len]).unwrap();
    assert_eq!(text, "HTTP/1.1 103 Informational\r\n\r\n");
    assert!(!text.contains("Content-Length"));
    assert!(!text.contains("Transfer-Encoding"));
}

#[test]
fn response_timeout_keeps_its_protocol_phase() {
    let error = write_failure_error(
        WriteFailure {
            error: std::io::Error::from(ErrorKind::TimedOut),
            progress: Some(WriteProgress::new()),
        },
        TimeoutPhase::ResponseWrite,
    );

    assert!(matches!(
        error,
        HttpError::Timeout(TimeoutPhase::ResponseWrite)
    ));
}

#[test]
fn connection_admission_is_worker_local_bounded_and_reusable() {
    let admission = ConnectionAdmission::new_in(2, Global).unwrap();
    assert_eq!(admission.limit(), 2);
    assert_eq!(admission.active(), 0);
    assert_eq!(admission.available(), 2);

    let first = admission.try_acquire().expect("first connection admitted");
    let second = admission.try_acquire().expect("second connection admitted");
    assert_eq!(admission.active(), 2);
    assert_eq!(admission.available(), 0);
    assert!(admission.try_acquire().is_none());

    drop(first);
    assert_eq!(admission.active(), 1);
    let replacement = admission
        .try_acquire()
        .expect("released capacity is immediately reusable");
    assert_eq!(admission.active(), 2);

    drop(second);
    drop(replacement);
    assert_eq!(admission.active(), 0);
    assert_eq!(admission.available(), 2);
}

#[test]
fn zero_connection_admission_limit_sheds_every_connection() {
    let admission = ConnectionAdmission::new_in(0, Global).unwrap();
    assert_eq!(admission.available(), 0);
    assert!(admission.try_acquire().is_none());
}

#[test]
fn connection_admission_reports_its_explicit_allocator_failure() {
    assert!(matches!(
        ConnectionAdmission::new_in(1, FailingAllocator),
        Err(HttpError::AllocationFailed)
    ));
}

#[test]
fn server_construction_is_allocation_free_and_read_ahead_oom_is_explicit() {
    let config = ServerConfig::default().with_request_arena_retain(4096);
    let server = Server::with_config_in(config, FailingAllocator);

    assert_eq!(server.config().request_arena_retain(), 4096);
    assert!(matches!(
        server.allocate_connection_storage(),
        Err(HttpError::AllocationFailed)
    ));
}

#[test]
fn connection_storage_uses_and_releases_only_the_server_allocator() {
    let tracker = TrackingAllocator::new(Global);
    let server = Server::new_in(&tracker);
    assert_eq!(tracker.stats(), (0, 0, 0));

    {
        let mut storage = server.allocate_connection_storage().unwrap();
        assert_eq!(storage.read_ahead.len(), INITIAL_HEAD_BUFFER);
        assert_eq!(storage.request_arena.reserved_bytes(), 0);
        let (total, current, peak) = tracker.stats();
        assert!(total >= INITIAL_HEAD_BUFFER);
        assert!(current >= INITIAL_HEAD_BUFFER);
        assert!(peak >= current);

        let mut incoming = vec![b'x'; HEAD_BUFFER + 3];
        incoming[HEAD_BUFFER..].copy_from_slice(b"end");
        let transport = ScriptedTransport::from_bytes(incoming);
        let network = ScriptedNetwork::new(transport.clone());
        let socket = ScriptedSocket::new(transport);
        {
            let mut reader = AdaptiveSocketReader::new(&network, &socket, &mut storage.read_ahead);

            assert_eq!(reader.fill().unwrap(), INITIAL_HEAD_BUFFER);
            assert!(reader.is_full());
            assert!(reader.grow_head_buffer().unwrap());
            assert_eq!(reader.fill().unwrap(), INITIAL_HEAD_BUFFER);
            assert!(reader.is_full());
            assert!(reader.grow_head_buffer().unwrap());
            assert_eq!(reader.fill().unwrap(), HEAD_BUFFER / 2);
            assert_eq!(reader.buffered().len(), HEAD_BUFFER);
            assert!(reader.buffered().iter().all(|byte| *byte == b'x'));
            reader.consume(HEAD_BUFFER);
            assert_eq!(reader.fill().unwrap(), 3);
            assert_eq!(reader.buffered(), b"end");
            assert!(!reader.grow_head_buffer().unwrap());
        }

        let (_, grown_current, grown_peak) = tracker.stats();
        assert!(grown_current >= HEAD_BUFFER);
        assert!(grown_peak >= grown_current);

        storage
            .request_arena
            .allocate(Layout::from_size_align(16, 8).unwrap())
            .unwrap();
        assert_eq!(
            storage.request_arena.reserved_bytes(),
            DEFAULT_REQUEST_ARENA_RETAIN
        );
        let total_after_first_arena_use = tracker.stats().0;
        storage
            .request_arena
            .reset_retain(DEFAULT_REQUEST_ARENA_RETAIN);
        storage
            .request_arena
            .allocate(Layout::from_size_align(16, 8).unwrap())
            .unwrap();
        assert_eq!(
            tracker.stats().0,
            total_after_first_arena_use,
            "retained request block should serve the next keep-alive request"
        );
    }

    assert_eq!(tracker.stats().1, 0);
}

#[test]
fn request_arena_oom_is_deferred_until_first_use() {
    let failing = Rc::new(Cell::new(false));
    let allocator = ToggleAllocator(failing.clone());
    let server = Server::new_in(allocator);
    let storage = server.allocate_connection_storage().unwrap();
    assert_eq!(storage.request_arena.reserved_bytes(), 0);
    assert_eq!(storage.read_ahead.len(), INITIAL_HEAD_BUFFER);

    failing.set(true);
    assert!(
        storage
            .request_arena
            .allocate(Layout::from_size_align(1, 1).unwrap())
            .is_err()
    );
    assert_eq!(storage.request_arena.reserved_bytes(), 0);
    assert_eq!(storage.read_ahead.len(), INITIAL_HEAD_BUFFER);
}

#[test]
fn adaptive_read_ahead_growth_oom_preserves_the_initial_buffer() {
    let failing = Rc::new(Cell::new(false));
    let allocator = ToggleAllocator(failing.clone());
    let mut buffer = Vec::new_in(allocator);
    buffer.try_reserve_exact(INITIAL_HEAD_BUFFER).unwrap();
    buffer.resize(INITIAL_HEAD_BUFFER, b'x');
    assert!(buffer.capacity() < HEAD_BUFFER);

    let transport = ScriptedTransport::default();
    let network = ScriptedNetwork::new(transport.clone());
    let socket = ScriptedSocket::new(transport);
    let mut reader = AdaptiveSocketReader::new(&network, &socket, &mut buffer);
    failing.set(true);

    assert!(matches!(
        reader.grow_head_buffer(),
        Err(HttpError::AllocationFailed)
    ));
    assert!(reader.buffered().is_empty());
    assert_eq!(reader.buffer.len(), INITIAL_HEAD_BUFFER);
    assert!(reader.buffer.iter().all(|byte| *byte == b'x'));
}

#[test]
fn server_config_builders_round_trip_all_production_budgets() {
    let head = Some(std::time::Duration::from_secs(1));
    let idle = Some(std::time::Duration::from_secs(2));
    let body = Some(std::time::Duration::from_secs(3));
    let write = Some(std::time::Duration::from_secs(4));
    let handler = Some(std::time::Duration::from_secs(5));
    let config = ServerConfig::default()
        .with_max_body(123)
        .with_request_arena_retain(456)
        .with_request_head_timeout(head)
        .with_keep_alive_timeout(idle)
        .with_request_body_timeout(body)
        .with_response_write_timeout(write)
        .with_handler_timeout(handler)
        .with_max_requests_per_connection(7);

    assert_eq!(config.max_body(), 123);
    assert_eq!(config.request_arena_retain(), 456);
    assert_eq!(config.request_head_timeout(), head);
    assert_eq!(config.keep_alive_timeout(), idle);
    assert_eq!(config.request_body_timeout(), body);
    assert_eq!(config.response_write_timeout(), write);
    assert_eq!(config.handler_timeout(), handler);
    assert_eq!(config.max_requests_per_connection(), 7);
}

#[test]
fn server_default_request_cap_avoids_high_throughput_connection_churn() {
    assert_eq!(
        ServerConfig::default().max_requests_per_connection(),
        100_000
    );
}
