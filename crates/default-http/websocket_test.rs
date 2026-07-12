use super::*;

fn masked_frame(first: u8, payload: &[u8], mask: [u8; 4]) -> Vec<u8> {
    assert!(payload.len() <= 125);
    let mut frame = vec![first, 0x80 | u8::try_from(payload.len()).unwrap()];
    frame.extend_from_slice(&mask);
    frame.extend(
        payload
            .iter()
            .enumerate()
            .map(|(index, byte)| *byte ^ mask[index % mask.len()]),
    );
    frame
}

#[test]
fn rfc_handshake_accept_vector_matches() {
    validate_client_key("dGhlIHNhbXBsZSBub25jZQ==").unwrap();
    let (accept, length) = accept_value("dGhlIHNhbXBsZSBub25jZQ==").unwrap();
    assert_eq!(&accept[..length], b"s3pPLMBiTxaQ9kYGzzhZRbK+xOo=");
}

#[test]
fn frame_headers_use_minimal_lengths_and_client_masks() {
    let mut header = [0u8; 14];
    let length = encode_frame_header(
        WebSocketMessageKind::Binary,
        126,
        Some([1, 2, 3, 4]),
        &mut header,
    );
    assert_eq!(&header[..length], &[0x82, 0xfe, 0, 126, 1, 2, 3, 4]);
}

#[test]
fn close_payload_validates_codes_and_utf8() {
    assert!(validate_close_payload(&[0x03, 0xe8, b'o', b'k']).is_ok());
    assert_eq!(
        validate_close_payload(&[0x03]),
        Err(WebSocketError::InvalidClose)
    );
    assert_eq!(
        validate_close_payload(&[0x03, 0xed]),
        Err(WebSocketError::InvalidClose)
    );
}

#[test]
fn lending_reader_handles_fragmented_utf8_and_interleaved_control_frames() {
    let mut wire = masked_frame(0x01, &[0xe2, 0x82], [1, 2, 3, 4]);
    wire.extend_from_slice(&masked_frame(0x89, b"p", [5, 6, 7, 8]));
    wire.extend_from_slice(&masked_frame(0x80, &[0xac], [9, 10, 11, 12]));
    let mut position = 0usize;
    let mut read = |output: &mut [u8]| -> Result<usize> {
        if position == wire.len() {
            return Ok(0);
        }
        let count = output.len().min(1).min(wire.len() - position);
        output[..count].copy_from_slice(&wire[position..position + count]);
        position += count;
        Ok(count)
    };
    let mut machine = WebSocketMachine::new(WebSocketRole::Server);
    let mut reader = WebSocketReader::default();

    let mut output = [0u8; 2];
    let first = read_chunk(&mut machine, &mut reader, &mut output, &mut read).unwrap();
    assert_eq!(first.kind(), WebSocketMessageKind::Text);
    assert_eq!(first.payload(), &[0xe2, 0x82]);
    assert!(first.end_of_frame());
    assert!(!first.end_of_message());

    let ping = read_chunk(&mut machine, &mut reader, &mut output, &mut read).unwrap();
    assert_eq!(ping.kind(), WebSocketMessageKind::Ping);
    assert_eq!(ping.payload(), b"p");
    assert!(ping.end_of_message());

    let last = read_chunk(&mut machine, &mut reader, &mut output, &mut read).unwrap();
    assert_eq!(last.kind(), WebSocketMessageKind::Text);
    assert_eq!(last.payload(), &[0xac]);
    assert!(last.end_of_message());
    assert_eq!(position, wire.len());
}

#[test]
fn control_output_too_small_is_recoverable_without_reparsing_the_head() {
    let wire = masked_frame(0x89, b"abc", [1, 2, 3, 4]);
    let position = std::cell::Cell::new(0usize);
    let mut read = |output: &mut [u8]| -> Result<usize> {
        let start = position.get();
        let count = output.len().min(wire.len() - start);
        output[..count].copy_from_slice(&wire[start..start + count]);
        position.set(start + count);
        Ok(count)
    };
    let mut machine = WebSocketMachine::new(WebSocketRole::Server);
    let mut reader = WebSocketReader::default();
    assert!(matches!(
        read_chunk(&mut machine, &mut reader, &mut [0u8; 2], &mut read),
        Err(HttpError::WebSocket(WebSocketError::OutputTooSmall))
    ));
    assert_eq!(
        position.get(),
        6,
        "only the frame head and mask were consumed"
    );

    let mut output = [0u8; 3];
    let ping = read_chunk(&mut machine, &mut reader, &mut output, &mut read).unwrap();
    assert_eq!(ping.payload(), b"abc");
    assert_eq!(position.get(), wire.len());
}

#[test]
fn non_minimal_frame_length_is_terminal() {
    let wire = [0x82, 0xfe, 0, 125];
    let mut position = 0usize;
    let mut read = |output: &mut [u8]| -> Result<usize> {
        let count = output.len().min(wire.len() - position);
        output[..count].copy_from_slice(&wire[position..position + count]);
        position += count;
        Ok(count)
    };
    let mut machine = WebSocketMachine::new(WebSocketRole::Server);
    let mut reader = WebSocketReader::default();
    assert!(matches!(
        read_chunk(&mut machine, &mut reader, &mut [0u8; 125], &mut read),
        Err(HttpError::WebSocket(WebSocketError::InvalidFrame))
    ));
    assert!(machine.is_closed());
}
