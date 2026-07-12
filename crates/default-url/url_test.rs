//! Tests for `url`.

use std::{
    alloc::{AllocError, Allocator, Layout},
    ptr::NonNull,
};

use crate::*;

#[derive(Clone, Copy)]
struct FailingAllocator;

unsafe impl Allocator for FailingAllocator {
    fn allocate(&self, _layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        Err(AllocError)
    }

    unsafe fn deallocate(&self, _ptr: NonNull<u8>, _layout: Layout) {}
}

#[test]
fn parses_a_complete_http_url() {
    let u = Url::parse("http://user:pass@example.com:8080/path/to/resource?query=1#frag").unwrap();
    assert_eq!(u.scheme(), "http");
    assert_eq!(u.username(), "user");
    assert_eq!(u.password(), Some("pass"));
    assert_eq!(u.host_str(), Some("example.com"));
    assert_eq!(u.port(), Some(8080));
    assert_eq!(u.port_or_known_default(), Some(8080));
    assert_eq!(u.path(), "/path/to/resource");
    assert_eq!(u.query(), Some("query=1"));
    assert_eq!(u.fragment(), Some("frag"));
}

#[test]
fn parses_postgres_and_supplies_its_default_port() {
    let u = Url::parse("postgresql://postgres:secret@localhost/my_db").unwrap();
    assert_eq!(u.scheme(), "postgresql");
    assert_eq!(u.username(), "postgres");
    assert_eq!(u.password(), Some("secret"));
    assert_eq!(u.host_str(), Some("localhost"));
    assert_eq!(u.port(), None);
    assert_eq!(u.port_or_known_default(), Some(5432));
    assert_eq!(u.path(), "/my_db");
}

#[test]
fn parses_a_bracketed_ipv6_authority() {
    let u = Url::parse("http://[::1]:8080/").unwrap();
    assert_eq!(u.scheme(), "http");
    assert_eq!(u.host_str(), Some("[::1]"));
    assert_eq!(u.port(), Some(8080));
    assert_eq!(u.path(), "/");
}

#[test]
fn parses_a_relative_reference_without_an_authority() {
    let u = Url::parse("/just/a/path?q=2").unwrap();
    assert_eq!(u.scheme(), "");
    assert_eq!(u.host_str(), None);
    assert_eq!(u.path(), "/just/a/path");
    assert_eq!(u.query(), Some("q=2"));
}

#[test]
fn percent_decode_handles_hex_plus_and_malformed_escapes() {
    assert_eq!(
        String::from_utf8(percent_decode_in("hello%20world", false, std::alloc::Global).unwrap())
            .unwrap(),
        "hello world"
    );
    assert_eq!(
        String::from_utf8(percent_decode_in("hello+world", true, std::alloc::Global).unwrap())
            .unwrap(),
        "hello world"
    );
    assert_eq!(
        String::from_utf8(percent_decode_in("hello+world", false, std::alloc::Global).unwrap())
            .unwrap(),
        "hello+world"
    );
    assert_eq!(
        percent_decode_in("%2f%2F%zz%", false, std::alloc::Global)
            .unwrap()
            .as_slice(),
        b"//%zz%"
    );
}

#[test]
fn percent_encode_preserves_unreserved_bytes_and_uses_uppercase_hex() {
    assert_eq!(
        String::from_utf8(percent_encode_in(b"hello world", std::alloc::Global).unwrap()).unwrap(),
        "hello%20world"
    );
    assert_eq!(
        String::from_utf8(percent_encode_in(b"a-z_~", std::alloc::Global).unwrap()).unwrap(),
        "a-z_~"
    );
    assert_eq!(
        percent_encode_in(&[0, 0xab, 0xff], std::alloc::Global)
            .unwrap()
            .as_slice(),
        b"%00%AB%FF"
    );
}

#[test]
fn percent_encoding_reports_allocator_exhaustion() {
    assert!(percent_encode_in(b"needs space", FailingAllocator).is_err());
}

#[test]
fn rejects_invalid_ports_and_ipv6_authorities() {
    // Invalid ports
    assert_eq!(
        Url::parse("http://example.com:999999/"),
        Err(UrlError::InvalidPort)
    );
    assert_eq!(
        Url::parse("http://example.com:abc/"),
        Err(UrlError::InvalidPort)
    );

    // Invalid IPv6
    assert_eq!(Url::parse("http://[::1/"), Err(UrlError::InvalidIPv6));
    assert_eq!(Url::parse("http://[::1]:/"), Err(UrlError::InvalidPort));
    assert_eq!(Url::parse("http://[::1]abc/"), Err(UrlError::InvalidIPv6));
}

#[test]
fn preserves_empty_components_and_network_path_references() {
    // Mixed-case scheme
    let u = Url::parse("hTtP://example.com").unwrap();
    assert_eq!(u.scheme(), "hTtP");
    assert_eq!(u.host_str(), Some("example.com"));

    // No path/query/fragment
    let u = Url::parse("http://example.com").unwrap();
    assert_eq!(u.path(), "");
    assert_eq!(u.query(), None);
    assert_eq!(u.fragment(), None);

    // Empty query and fragment
    let u = Url::parse("http://example.com/path?#").unwrap();
    assert_eq!(u.path(), "/path");
    assert_eq!(u.query(), Some(""));
    assert_eq!(u.fragment(), Some(""));

    // Hierarchical without scheme (network-path reference)
    let u = Url::parse("//example.com/foo").unwrap();
    assert_eq!(u.scheme(), "");
    assert_eq!(u.host_str(), Some("example.com"));
    assert_eq!(u.path(), "/foo");
}

#[test]
fn display_and_as_str_preserve_the_original_input() {
    let input = "http://user:pass@example.com:8080/path?q=1#f";
    let u = Url::parse(input).unwrap();
    assert_eq!(u.as_str(), input);

    let mut s = String::new();
    use std::fmt::Write;
    write!(&mut s, "{}", u).unwrap();
    assert_eq!(s, input);
}
