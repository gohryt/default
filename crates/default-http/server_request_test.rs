//! Platform-neutral server-request body tests over the scripted transport seam.

use std::{alloc::Global, cell::Cell};

use default_contract::SocketReader;
use default_test_support::{ReadStep, ScriptedNetwork, ScriptedSocket, ScriptedTransport};

use super::*;

fn request_body<'a>(
    reader: &'a mut SocketReader<'_, ScriptedSocket>,
    machine: &'a Cell<InboundBodyMachine>,
    kind: RequestBodyKind,
    content_length: Option<u64>,
) -> RequestBody<'a> {
    RequestBody {
        source: reader,
        machine,
        kind,
        content_length,
        timeout_phase: TimeoutPhase::RequestBody,
        trailer_bytes: 0,
        trailer_fields: 0,
    }
}

#[test]
fn fixed_body_stops_before_pipelined_read_ahead() {
    let transport = ScriptedTransport::from_bytes(b"helloNEXT".to_vec());
    let network = ScriptedNetwork::new(transport.clone());
    let socket = ScriptedSocket::new(transport);
    let mut storage = [0u8; 32];
    let mut reader = SocketReader::new(&network, &socket, &mut storage);
    assert_eq!(reader.fill().unwrap(), 9);

    let machine = Cell::new(InboundBodyMachine::fixed(5));
    let mut body = request_body(&mut reader, &machine, RequestBodyKind::Fixed, Some(5));
    let mut output = [0u8; 8];
    assert_eq!(body.read(&mut output).unwrap(), 5);
    assert_eq!(&output[..5], b"hello");
    assert_eq!(body.read(&mut output).unwrap(), 0);
    assert!(body.is_complete());
    drop(body);

    assert_eq!(reader.buffered(), b"NEXT");
}

#[test]
fn chunked_body_decodes_fragmentation_and_drains_trailers() {
    let transport = ScriptedTransport::new(
        [
            ReadStep::from(b"4\r"),
            ReadStep::from(b"\nWiki\r\n5\r\npe"),
            ReadStep::from(b"dia\r\n0\r\nX-Trace: yes\r\n\r\nNEXT"),
        ],
        std::iter::empty(),
    );
    let network = ScriptedNetwork::new(transport.clone());
    let socket = ScriptedSocket::new(transport);
    let mut storage = [0u8; 16];
    let mut reader = SocketReader::new(&network, &socket, &mut storage);
    let machine = Cell::new(InboundBodyMachine::chunked(64));
    let mut body = request_body(&mut reader, &machine, RequestBodyKind::Chunked, None);

    let decoded = body.read_to_end_in(Global).unwrap();
    assert_eq!(decoded, b"Wikipedia");
    assert!(body.is_complete());
    drop(body);

    let mut next = [0u8; 4];
    assert_eq!(reader.read(&mut next).unwrap(), 4);
    assert_eq!(&next, b"NEXT");
}

#[test]
fn chunked_body_enforces_the_decoded_budget_before_payload_io() {
    let transport = ScriptedTransport::from_bytes(b"6\r\nabcdef\r\n0\r\n\r\n".to_vec());
    let network = ScriptedNetwork::new(transport.clone());
    let socket = ScriptedSocket::new(transport);
    let mut storage = [0u8; 32];
    let mut reader = SocketReader::new(&network, &socket, &mut storage);
    let machine = Cell::new(InboundBodyMachine::chunked(5));
    let mut body = request_body(&mut reader, &machine, RequestBodyKind::Chunked, None);

    let error = body.read(&mut [0u8; 8]).unwrap_err();
    assert!(matches!(error, HttpError::Parse(ParseError::BodyTooLarge)));
    assert!(machine.get().is_failed());
}

#[test]
fn malformed_chunk_framing_is_terminal() {
    let transport = ScriptedTransport::from_bytes(b"nope\r\n".to_vec());
    let network = ScriptedNetwork::new(transport.clone());
    let socket = ScriptedSocket::new(transport);
    let mut storage = [0u8; 16];
    let mut reader = SocketReader::new(&network, &socket, &mut storage);
    let machine = Cell::new(InboundBodyMachine::chunked(32));
    let mut body = request_body(&mut reader, &machine, RequestBodyKind::Chunked, None);

    assert!(matches!(
        body.read(&mut [0u8; 8]),
        Err(HttpError::Parse(ParseError::InvalidChunk))
    ));
    assert!(machine.get().is_failed());
}

#[test]
fn dropping_an_unread_body_never_reads_from_the_transport() {
    let transport = ScriptedTransport::from_bytes(b"payload".to_vec());
    let network = ScriptedNetwork::new(transport.clone());
    let socket = ScriptedSocket::new(transport.clone());
    let mut storage = [0u8; 16];
    let mut reader = SocketReader::new(&network, &socket, &mut storage);
    let machine = Cell::new(InboundBodyMachine::fixed(7));

    drop(request_body(
        &mut reader,
        &machine,
        RequestBodyKind::Fixed,
        Some(7),
    ));

    assert_eq!(transport.read_calls(), 0);
    assert!(machine.get().is_failed());
}

#[test]
fn request_body_abort_is_local_and_terminal() {
    let transport = ScriptedTransport::from_bytes(b"payload".to_vec());
    let network = ScriptedNetwork::new(transport.clone());
    let socket = ScriptedSocket::new(transport.clone());
    let mut storage = [0u8; 16];
    let mut reader = SocketReader::new(&network, &socket, &mut storage);
    let machine = Cell::new(InboundBodyMachine::fixed(7));
    let mut body = request_body(&mut reader, &machine, RequestBodyKind::Fixed, Some(7));

    assert!(body.terminal_state().is_active());
    body.abort();
    assert!(body.terminal_state().is_failed());
    drop(body);

    assert_eq!(transport.read_calls(), 0);
}

#[test]
fn explicit_discard_reaches_the_request_synchronization_boundary() {
    let transport = ScriptedTransport::from_bytes(b"discardNEXT".to_vec());
    let network = ScriptedNetwork::new(transport.clone());
    let socket = ScriptedSocket::new(transport);
    let mut storage = [0u8; 32];
    let mut reader = SocketReader::new(&network, &socket, &mut storage);
    assert_eq!(reader.fill().unwrap(), 11);
    let machine = Cell::new(InboundBodyMachine::fixed(7));
    let mut body = request_body(&mut reader, &machine, RequestBodyKind::Fixed, Some(7));

    body.discard().unwrap();
    assert!(body.is_complete());
    drop(body);
    assert_eq!(reader.buffered(), b"NEXT");
}

#[test]
fn request_framing_numbers_and_metadata_are_strict() {
    assert_eq!(parse_content_length(b"\t42 "), Some(42));
    assert_eq!(parse_content_length(b"+42"), None);
    assert_eq!(parse_content_length(b"4 2"), None);

    assert_eq!(parse_chunk_size(b"a;name=value").unwrap(), 10);
    assert!(matches!(
        parse_chunk_size(b"a;bad\0=value"),
        Err(ParseError::InvalidChunk)
    ));
    assert!(matches!(
        validate_trailer(b"Content-Length: 1"),
        Err(ParseError::InvalidChunk)
    ));
}

#[test]
fn request_head_search_rechecks_only_the_split_delimiter_overlap() {
    let first = b"GET / HTTP/1.1\r\nHost: example.test\r\n\r";
    let search_from = first.len().saturating_sub(3);
    assert_eq!(request_head_end(first, 0), None);

    let mut buffered = first.to_vec();
    buffered.extend_from_slice(b"\nNEXT");
    assert_eq!(
        request_head_end(&buffered, search_from),
        Some(first.len() + 1)
    );
}

#[test]
fn request_classification_combines_framing_upgrade_and_keep_alive_scan() {
    let head = b"POST /chat HTTP/1.0\r\nHost: example.test\r\nConnection: keep-alive\r\nContent-Length: 4\r\nUpgrade: websocket\r\n\r\n";
    let mut storage = [httparse::EMPTY_HEADER; MAX_HEADERS];
    let parsed = parse_request(&mut storage, head).unwrap();
    let classification = classify_request(&parsed, &ServerConfig::default()).unwrap();

    assert_eq!(classification.framing, RequestFraming::Fixed(4));
    assert!(classification.upgrade_candidate);
    assert!(classification.request_keep_alive);
}
