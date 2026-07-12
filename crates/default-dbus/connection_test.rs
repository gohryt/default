use crate::{
    Event,
    connection::Connection,
    message::{Message, MessageType, field},
    wire::{Endian, Value},
};

/// A server `METHOD_RETURN` replying to `reply_serial` with `body`.
fn reply(
    reply_serial: u32,
    body: impl IntoIterator<Item = Value<default_memory::Gpa<'static>>>,
) -> Vec<u8> {
    let gpa = default_memory::Gpa::process();
    let mut fields = Vec::new_in(gpa.clone());
    fields.push((field::REPLY_SERIAL, Value::U32(reply_serial)));
    let mut body_vec = Vec::new_in(gpa);
    body_vec.extend(body);
    Message {
        kind: MessageType::MethodReturn,
        flags: 0,
        fields,
        serial: reply_serial.max(1),
        body: body_vec,
    }
    .serialize(Endian::Little)
    .to_vec()
}

#[test]
fn opens_with_external_auth_then_hello() {
    let mut conn = Connection::new_in(1000, default_memory::Gpa::process());
    let opening = conn.outgoing();
    assert_eq!(opening[0], 0, "the stream opens with a NUL byte");
    assert!(
        opening
            .windows(b"AUTH EXTERNAL".len())
            .any(|w| w == b"AUTH EXTERNAL"),
        "the opening line is AUTH EXTERNAL"
    );

    let events = conn
        .feed(b"OK 0123456789abcdef0123456789abcdef\r\n")
        .unwrap();
    assert!(events.is_empty(), "no events until Hello is answered");
    let after_ok = conn.outgoing();
    assert!(
        after_ok.starts_with(b"BEGIN\r\n"),
        "BEGIN precedes the Hello call"
    );
    assert!(
        after_ok.len() > b"BEGIN\r\n".len(),
        "the Hello message follows BEGIN"
    );
}

#[test]
fn hello_reply_connects_and_captures_the_unique_name() {
    let mut conn = Connection::new_in(1000, default_memory::Gpa::process());
    let _ = conn.feed(b"OK deadbeef\r\n").unwrap();
    let _ = conn.outgoing(); // drain BEGIN + Hello (Hello took serial 1)

    let events = conn
        .feed(&reply(
            1,
            vec![Value::str_in(":1.42", default_memory::Gpa::process())],
        ))
        .unwrap();
    match events.as_slice() {
        [Event::Connected { unique_name }] => assert_eq!(unique_name.as_str(), ":1.42"),
        other => panic!("expected one Connected event, got {other:?}"),
    }
    assert_eq!(conn.unique_name(), Some(":1.42"));
}

#[test]
fn a_call_reply_routes_by_serial() {
    let mut conn = Connection::new_in(1000, default_memory::Gpa::process());
    let _ = conn.feed(b"OK x\r\n").unwrap();
    let _ = conn
        .feed(&reply(
            1,
            vec![Value::str_in(":1.1", default_memory::Gpa::process())],
        ))
        .unwrap(); // Hello → Connected
    let _ = conn.outgoing();

    let serial = conn.call(Message::method_call_in(
        Some("a.b"),
        "/a",
        Some("a.b"),
        "Ping",
        default_memory::Gpa::process(),
    ));
    assert_eq!(serial, 2, "Hello took serial 1, this call takes 2");

    let events = conn.feed(&reply(serial, vec![Value::U32(99)])).unwrap();
    match events.as_slice() {
        [Event::Reply { reply_serial, body }] => {
            assert_eq!(*reply_serial, 2);
            assert_eq!(
                body.as_slice(),
                &[Value::<default_memory::Gpa<'static>>::U32(99)]
            );
        }
        other => panic!("expected one Reply event, got {other:?}"),
    }
}

#[test]
fn a_message_split_across_feeds_is_framed() {
    let mut conn = Connection::new_in(1000, default_memory::Gpa::process());
    let _ = conn.feed(b"OK x\r\n").unwrap();
    let _ = conn.outgoing();

    let bytes = reply(
        1,
        vec![Value::str_in(":1.7", default_memory::Gpa::process())],
    );
    let (head, tail) = bytes.split_at(bytes.len() / 2);
    assert!(
        conn.feed(head).unwrap().is_empty(),
        "half a message yields nothing yet"
    );
    let events = conn.feed(tail).unwrap();
    assert!(
        matches!(events.as_slice(), [Event::Connected { .. }]),
        "the second half completes the message"
    );
}
