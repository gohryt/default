use std::path::PathBuf;

use crate::address::Address;

#[test]
fn parses_a_path_transport() {
    assert_eq!(
        Address::parse("unix:path=/run/user/1000/bus").unwrap(),
        Address::Path(PathBuf::from("/run/user/1000/bus"))
    );
}

#[test]
fn parses_an_abstract_transport() {
    assert_eq!(
        Address::parse("unix:abstract=/tmp/dbus-AbCdEf").unwrap(),
        Address::Abstract(b"/tmp/dbus-AbCdEf".to_vec())
    );
}

#[test]
fn takes_the_first_usable_unix_transport() {
    // A leading non-unix transport is skipped; the unix one is used.
    let address = Address::parse("tcp:host=localhost,port=1;unix:path=/run/user/1000/bus").unwrap();
    assert_eq!(address, Address::Path(PathBuf::from("/run/user/1000/bus")));
}

#[test]
fn unescapes_percent_encoded_values() {
    // `%2f` is `/`.
    assert_eq!(
        Address::parse("unix:path=%2frun%2fbus").unwrap(),
        Address::Path(PathBuf::from("/run/bus"))
    );
}

#[test]
fn rejects_an_address_with_no_unix_transport() {
    assert!(Address::parse("tcp:host=localhost,port=1").is_err());
}
