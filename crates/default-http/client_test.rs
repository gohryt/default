use default_memory::{Gpa, ProcessHeap};

use super::*;

fn test_gpa() -> Gpa<'static> {
    Gpa::process()
}

#[test]
fn request_head_is_fully_framed_before_transport_io() {
    let gpa = test_gpa();
    let mut headers = Headers::new_in(gpa.clone());
    headers.set("Accept", "application/json").unwrap();
    let head = build_request_head(
        Method::Post,
        b"/items?q=1",
        b"example.test",
        &headers,
        RequestFraming::Fixed(12),
        gpa,
    )
    .unwrap();

    assert_eq!(
        &head,
        b"POST /items?q=1 HTTP/1.1\r\nHost: example.test\r\nContent-Length: 12\r\nAccept: application/json\r\n\r\n"
    );
}

#[test]
fn application_cannot_override_request_framing() {
    let gpa = test_gpa();
    let client = Client::new_in("http://example.test", gpa.clone()).unwrap();
    for name in ["Host", "content-length", "Transfer-Encoding", "CONNECTION"] {
        let error = client
            .get("/")
            .unwrap()
            .header(name, "value")
            .err()
            .expect("framing header must be rejected");
        assert!(matches!(
            error,
            HttpError::Request(RequestError::FramingHeader)
        ));
    }
}

#[test]
fn target_cannot_inject_a_request_line() {
    let client = Client::new_in("http://example.test", test_gpa()).unwrap();
    assert!(matches!(
        client.get("/path\r\nX-Injected: yes"),
        Err(HttpError::InvalidUrl)
    ));
    assert!(matches!(
        client.get("http://other.test/path"),
        Err(HttpError::InvalidUrl)
    ));
    assert!(matches!(
        Client::new_in("http://bad host", test_gpa()),
        Err(HttpError::InvalidUrl)
    ));
}

#[test]
fn path_and_matching_absolute_url_are_accepted() {
    let client = Client::new_in("http://example.test", test_gpa()).unwrap();
    assert!(client.get("/chat").is_ok());
    assert!(client.get("http://example.test/chat").is_ok());
    assert!(client.websocket("ws://example.test/chat").is_ok());
}

#[test]
fn secure_base_binds_https_origin() {
    let client = Client::new_in("https://example.test", test_gpa()).unwrap();
    assert!(client.origin().secure);
    assert_eq!(client.origin().port, 443);
    assert!(client.get("/").is_ok());
    assert!(client.websocket("wss://example.test/chat").is_ok());
    assert!(matches!(
        client.get("http://example.test/"),
        Err(HttpError::InvalidUrl)
    ));
}

#[test]
fn worker_and_shared_constructors_exist() {
    let worker = Client::worker_in("http://example.test", test_gpa()).unwrap();
    let _ = worker.clone();
    let shared = Client::shared_in("http://example.test", ProcessHeap::new()).unwrap();
    let _ = shared.clone();
    fn assert_send_sync<T: Send + Sync>(_: &T) {}
    assert_send_sync(&shared);
}

#[test]
fn worker_client_is_not_send() {
    let worker = Client::worker_in("http://example.test", test_gpa()).unwrap();
    let _ = worker.get("/");
}

#[test]
fn base_url_must_not_carry_path_or_query() {
    assert!(matches!(
        Client::new_in("http://example.test/v1", test_gpa()),
        Err(HttpError::InvalidUrl)
    ));
    assert!(matches!(
        Client::new_in("http://example.test/?q=1", test_gpa()),
        Err(HttpError::InvalidUrl)
    ));
}
