use super::*;

#[test]
fn read_data_survives_smaller_consumer_buffers() {
    let mut transport = ScriptedTransport::from_bytes(b"abcdef".to_vec());
    let mut chunk = [0; 2];

    assert_eq!(transport.read(&mut chunk).unwrap(), 2);
    assert_eq!(&chunk, b"ab");
    assert_eq!(transport.read(&mut chunk).unwrap(), 2);
    assert_eq!(&chunk, b"cd");
    assert_eq!(transport.read(&mut chunk).unwrap(), 2);
    assert_eq!(&chunk, b"ef");
    assert_eq!(transport.read(&mut chunk).unwrap(), 0);
    assert_eq!(transport.read_calls(), 4);
}

#[test]
fn write_script_models_short_write_zero_and_error() {
    let transport = ScriptedTransport::new(
        std::iter::empty(),
        [
            WriteStep::Accept(2),
            WriteStep::Zero,
            WriteStep::Error(ErrorKind::BrokenPipe),
        ],
    );
    let mut writer = transport.clone();

    assert_eq!(writer.write(b"abcd").unwrap(), 2);
    assert_eq!(writer.write(b"cd").unwrap(), 0);
    assert_eq!(
        writer.write(b"cd").unwrap_err().kind(),
        ErrorKind::BrokenPipe
    );
    assert_eq!(transport.written(), b"ab");
}

#[test]
fn generic_socket_writer_exposes_partial_delivery_and_stays_failed() {
    let transport = ScriptedTransport::new(
        std::iter::empty(),
        [
            WriteStep::Accept(2),
            WriteStep::Error(ErrorKind::BrokenPipe),
        ],
    );
    let network = ScriptedNetwork::new(transport.clone());
    let socket = ScriptedSocket::new(transport.clone());
    let mut storage = [0; 8];
    let mut writer = default_contract::SocketWriter::new(&network, &socket, &mut storage);

    assert_eq!(writer.write(b"abcdef").unwrap(), 6);
    assert_eq!(
        writer.progress().delivery(),
        default_contract::DeliveryState::NotStarted
    );
    assert_eq!(writer.buffered_len(), 6);

    assert_eq!(writer.flush().unwrap_err().kind(), ErrorKind::BrokenPipe);
    assert_eq!(transport.written(), b"ab");
    assert_eq!(writer.buffered_len(), 4);
    assert_eq!(
        writer.progress().delivery(),
        default_contract::DeliveryState::Started
    );
    assert_eq!(
        writer.progress().terminal_state(),
        default_contract::TerminalState::Failed
    );

    let calls = transport.write_calls();
    assert_eq!(writer.flush().unwrap_err().kind(), ErrorKind::BrokenPipe);
    assert_eq!(
        writer.write(b"later").unwrap_err().kind(),
        ErrorKind::BrokenPipe
    );
    assert_eq!(
        transport.write_calls(),
        calls,
        "failed writers perform no more I/O"
    );
}

#[test]
fn generic_socket_writer_treats_zero_as_started_terminal_failure() {
    let transport = ScriptedTransport::new(std::iter::empty(), [WriteStep::Zero]);
    let network = ScriptedNetwork::new(transport.clone());
    let socket = ScriptedSocket::new(transport.clone());
    let mut storage = [0; 8];
    let mut writer = default_contract::SocketWriter::new(&network, &socket, &mut storage);

    writer.write(b"abc").unwrap();
    assert_eq!(writer.flush().unwrap_err().kind(), ErrorKind::WriteZero);
    assert_eq!(writer.buffered_len(), 3);
    assert_eq!(
        writer.progress().delivery(),
        default_contract::DeliveryState::Started
    );
    assert_eq!(
        writer.progress().terminal_state(),
        default_contract::TerminalState::Failed
    );
    assert!(transport.written().is_empty());
}

#[test]
fn generic_socket_writer_handles_short_writes_and_starts_a_fresh_batch() {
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
    let mut storage = [0; 4];
    let mut writer = default_contract::SocketWriter::new(&network, &socket, &mut storage);

    assert_eq!(writer.write(b"abcdef").unwrap(), 6);
    assert_eq!(transport.written(), b"abcdef");
    assert_eq!(
        writer.progress().delivery(),
        default_contract::DeliveryState::Started
    );
    assert_eq!(
        writer.progress().terminal_state(),
        default_contract::TerminalState::Active
    );
    writer.flush().unwrap();
    assert_eq!(
        writer.progress().terminal_state(),
        default_contract::TerminalState::Complete
    );

    writer.write(b"next").unwrap();
    assert_eq!(
        writer.progress().delivery(),
        default_contract::DeliveryState::Started,
        "a buffer-sized write is sent immediately"
    );
    writer.flush().unwrap();
    assert_eq!(transport.written(), b"abcdefnext");
}

#[test]
fn dropping_a_generic_socket_writer_never_flushes() {
    let transport = ScriptedTransport::default();
    let network = ScriptedNetwork::new(transport.clone());
    let socket = ScriptedSocket::new(transport.clone());
    let mut storage = [0; 16];
    {
        let mut writer = default_contract::SocketWriter::new(&network, &socket, &mut storage);
        writer.write(b"buffered only").unwrap();
        assert_eq!(
            writer.progress().delivery(),
            default_contract::DeliveryState::NotStarted
        );
    }

    assert!(transport.written().is_empty());
    assert_eq!(transport.write_calls(), 0);
}

#[test]
fn generic_socket_reader_preserves_fragmented_read_ahead() {
    let transport = ScriptedTransport::from_bytes(b"abcdef".to_vec());
    let network = ScriptedNetwork::new(transport.clone());
    let socket = ScriptedSocket::new(transport);
    let mut storage = [0; 4];
    let mut reader = default_contract::SocketReader::new(&network, &socket, &mut storage);

    assert_eq!(reader.fill().unwrap(), 4);
    assert_eq!(reader.buffered(), b"abcd");
    reader.consume(2);
    assert_eq!(reader.fill().unwrap(), 2);
    assert_eq!(reader.buffered(), b"cdef");

    let mut out = [0; 4];
    reader.read_exact(&mut out).unwrap();
    assert_eq!(&out, b"cdef");
}

#[test]
fn network_and_retained_transport_share_state() {
    let transport = ScriptedTransport::from_bytes(b"response".to_vec());
    let network = ScriptedNetwork::new(transport.clone());
    let socket = network.connect("127.0.0.1:80".parse().unwrap()).unwrap();
    let mut buf = [0; 8];

    assert_eq!(network.send(&socket, b"request").unwrap(), 7);
    assert_eq!(network.recv(&socket, &mut buf).unwrap(), 8);
    assert_eq!(&buf, b"response");
    assert_eq!(transport.written(), b"request");
    assert_eq!(network.connect_calls(), 1);
    assert_eq!(network.pending_connections(), 0);
}

#[test]
fn timeout_operations_reject_zero_without_consuming_the_script_and_forward_otherwise() {
    let transport = ScriptedTransport::from_bytes(b"response".to_vec());
    let network = ScriptedNetwork::new(transport.clone());
    let socket = network.connect("127.0.0.1:80".parse().unwrap()).unwrap();
    let mut buf = [0; 8];

    assert_eq!(
        network
            .send_timeout(&socket, b"request", std::time::Duration::ZERO)
            .unwrap_err()
            .kind(),
        ErrorKind::TimedOut
    );
    assert_eq!(
        network
            .recv_timeout(&socket, &mut buf, std::time::Duration::ZERO)
            .unwrap_err()
            .kind(),
        ErrorKind::TimedOut
    );
    assert_eq!(transport.write_calls(), 0);
    assert_eq!(transport.read_calls(), 0);

    let timeout = std::time::Duration::from_secs(1);
    assert_eq!(
        network.send_timeout(&socket, b"request", timeout).unwrap(),
        7
    );
    assert_eq!(network.recv_timeout(&socket, &mut buf, timeout).unwrap(), 8);
    assert_eq!(&buf, b"response");
    assert_eq!(transport.written(), b"request");
    assert_eq!(transport.write_calls(), 1);
    assert_eq!(transport.read_calls(), 1);
}

#[test]
fn timed_connect_and_resolve_reject_zero_without_starting_or_consuming_operations() {
    let transport = ScriptedTransport::default();
    let address: SocketAddr = "192.0.2.1:5544".parse().unwrap();
    let network = ScriptedNetwork::new(transport).with_resolved_addresses([address]);

    assert_eq!(
        network
            .connect_timeout(address, Duration::ZERO)
            .unwrap_err()
            .kind(),
        ErrorKind::TimedOut
    );
    assert_eq!(network.connect_calls(), 0);
    assert_eq!(network.pending_connections(), 1);

    let mut resolved = Vec::new();
    assert_eq!(
        network
            .resolve_timeout(
                "db.example",
                5432,
                &mut |addr| resolved.push(addr),
                Duration::ZERO
            )
            .unwrap_err()
            .kind(),
        ErrorKind::TimedOut
    );
    assert_eq!(network.resolve_calls(), 0);
    assert!(resolved.is_empty());

    let timeout = Duration::from_secs(1);
    let _socket = network.connect_timeout(address, timeout).unwrap();
    network
        .resolve_timeout("db.example", 5432, &mut |addr| resolved.push(addr), timeout)
        .unwrap();
    assert_eq!(network.connect_calls(), 1);
    assert_eq!(network.pending_connections(), 0);
    assert_eq!(network.resolve_calls(), 1);
    assert_eq!(resolved, [address]);
}
