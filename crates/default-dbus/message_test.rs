use crate::{
    message::{Message, MessageType, field},
    wire::{Endian, Value},
};

#[test]
fn round_trips_a_method_call_with_a_body() {
    let a = default_memory::Gpa::process();
    let mut call = Message::method_call_in(
        Some("org.freedesktop.portal.Desktop"),
        "/org/freedesktop/portal/desktop",
        Some("org.freedesktop.portal.FileChooser"),
        "OpenFile",
        a.clone(),
    )
    .with_body([
        Value::str_in("", a.clone()),
        Value::str_in("Open File", a.clone()),
        Value::dict_in([("multiple", Value::Bool(true))], a),
    ]);
    call.serial = 7;
    let bytes = call.serialize(Endian::Little);

    let (parsed, consumed) = Message::parse(&bytes, default_memory::Gpa::process())
        .unwrap()
        .expect("a complete message");
    assert_eq!(consumed, bytes.len());
    assert_eq!(parsed.kind, MessageType::MethodCall);
    assert_eq!(parsed.serial, 7);
    assert_eq!(parsed.member(), Some("OpenFile"));
    assert_eq!(parsed.path(), Some("/org/freedesktop/portal/desktop"));
    assert_eq!(
        parsed.interface(),
        Some("org.freedesktop.portal.FileChooser")
    );
    assert_eq!(
        parsed.field(field::DESTINATION).and_then(Value::as_str),
        Some("org.freedesktop.portal.Desktop")
    );
    assert_eq!(parsed.body, call.body);
}

#[test]
fn parse_reports_an_incomplete_message() {
    let mut call = Message::method_call_in(None, "/x", None, "M", default_memory::Gpa::process());
    call.serial = 1;
    let bytes = call.serialize(Endian::Little);
    // One byte short of the full frame → not yet a message.
    assert!(
        Message::parse(&bytes[..bytes.len() - 1], default_memory::Gpa::process())
            .unwrap()
            .is_none()
    );
    // Too short even for the fixed header.
    assert!(
        Message::parse(&[], default_memory::Gpa::process())
            .unwrap()
            .is_none()
    );
    assert!(
        Message::parse(&bytes[..10], default_memory::Gpa::process())
            .unwrap()
            .is_none()
    );
}

#[test]
fn header_is_padded_to_an_eight_byte_boundary() {
    // A bodyless call: the whole message is just the padded header.
    let mut call = Message::method_call_in(None, "/", None, "M", default_memory::Gpa::process());
    call.serial = 1;
    let bytes = call.serialize(Endian::Little);
    assert_eq!(bytes.len() % 8, 0, "the header ends on an 8-byte boundary");
    let (parsed, consumed) = Message::parse(&bytes, default_memory::Gpa::process())
        .unwrap()
        .unwrap();
    assert_eq!(consumed, bytes.len());
    assert!(parsed.body.is_empty());
}
