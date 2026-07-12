use default_memory::Gpa;

use crate::auth::Auth;

#[test]
fn external_opens_with_nul_then_hex_uid() {
    let (_auth, bytes) = Auth::external_in(1000, Gpa::process());
    assert_eq!(bytes[0], 0, "the handshake opens with a single NUL byte");
    // uid 1000 → decimal "1000" → ASCII-hex of its bytes.
    assert_eq!(&bytes[1..], b"AUTH EXTERNAL 31303030\r\n");
}

#[test]
fn an_ok_reply_completes_with_begin() {
    let (mut auth, _) = Auth::external_in(1000, Gpa::process());
    let progress = auth.feed(b"OK 1a2b3c4d5e6f\r\n").unwrap();
    assert!(progress.authenticated);
    assert_eq!(progress.send, b"BEGIN\r\n");
    assert!(auth.is_done());
}

#[test]
fn a_partial_line_waits_for_more() {
    let (mut auth, _) = Auth::external_in(1000, Gpa::process());
    let progress = auth.feed(b"OK 1a2b").unwrap();
    assert!(
        !progress.authenticated,
        "an incomplete line authenticates nothing"
    );
    assert!(progress.send.is_empty());
    let progress = auth.feed(b"3c\r\n").unwrap();
    assert!(
        progress.authenticated,
        "the completed line finishes the handshake"
    );
    assert_eq!(progress.send, b"BEGIN\r\n");
}

#[test]
fn a_rejection_is_an_error() {
    let (mut auth, _) = Auth::external_in(1000, Gpa::process());
    assert!(auth.feed(b"REJECTED EXTERNAL\r\n").is_err());
}
