use default_memory::Gpa;

use crate::{
    Demarshaller, Endian, Marshaller, Value,
    wire::{validate_object_path, validate_signature},
};

type V = Value<Gpa<'static>>;

fn a() -> Gpa<'static> {
    Gpa::process()
}

/// Marshals `value` alone, reads it back by its own signature, and asserts the
/// decode is identical and consumes every byte (no trailing padding for a lone
/// value).
fn round_trip(value: V) {
    let signature = value.signature(a());
    let mut marshaller = Marshaller::new_in(Endian::Little, a());
    marshaller.value(&value);
    let bytes = marshaller.into_bytes();

    let mut demarshaller = Demarshaller::new_in(&bytes, Endian::Little, a());
    let mut pos = 0;
    let decoded = demarshaller.value(signature.as_bytes(), &mut pos).unwrap();
    assert_eq!(decoded, value, "round-trip of signature `{signature}`");
    assert_eq!(
        demarshaller.position(),
        bytes.len(),
        "the decode consumed every byte of `{signature}`"
    );
}

#[test]
fn string_marshals_with_length_and_nul() {
    let mut marshaller = Marshaller::new_in(Endian::Little, a());
    marshaller.string("foo");
    // u32 length 3, the three bytes, a trailing nul.
    assert_eq!(marshaller.into_bytes(), [3, 0, 0, 0, b'f', b'o', b'o', 0]);
}

#[test]
fn struct_aligns_fields_to_eight_byte_layout() {
    // (yu): a byte at offset 0, three pad bytes, then the u32 at offset 4.
    let mut marshaller = Marshaller::new_in(Endian::Little, a());
    marshaller.value(&Value::structure_in(
        [Value::Byte(0x11), Value::U32(0x2233_4455)],
        a(),
    ));
    assert_eq!(
        marshaller.into_bytes(),
        [0x11, 0, 0, 0, 0x55, 0x44, 0x33, 0x22]
    );
}

#[test]
fn array_length_prefixes_the_element_bytes() {
    // `au` of [1, 2]: a u32 byte-length of 8, then the two little-endian u32s.
    let mut marshaller = Marshaller::new_in(Endian::Little, a());
    marshaller.value(&Value::array_in("u", [Value::U32(1), Value::U32(2)], a()));
    assert_eq!(
        marshaller.into_bytes(),
        [8, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0]
    );
}

#[test]
fn round_trips_basic_types() {
    for value in [
        Value::Byte(0xAB),
        Value::Bool(true),
        Value::I16(-3),
        Value::U16(40000),
        Value::I32(-100_000),
        Value::U32(0xDEAD_BEEF),
        Value::I64(-1),
        Value::U64(0x0102_0304_0506_0708),
        Value::F64(3.5),
        Value::str_in("hello", a()),
        Value::Path(default_contract::String::from_str_in(
            "/org/freedesktop/portal/desktop",
            a(),
        )),
        Value::Signature(default_contract::String::from_str_in("a{sv}", a())),
    ] {
        round_trip(value);
    }
}

#[test]
fn round_trips_containers() {
    round_trip(Value::array_in(
        "s",
        [Value::str_in("a", a()), Value::str_in("bb", a())],
        a(),
    ));
    round_trip(Value::structure_in(
        [Value::U32(7), Value::str_in("x", a())],
        a(),
    ));
    round_trip(Value::variant_in(Value::U32(42), a()));
    // The FileChooser `filters` value: `a(sa(us))` — deeply nested structs and
    // arrays, the hardest alignment case the portal needs.
    round_trip(Value::array_in(
        "(sa(us))",
        [Value::structure_in(
            [
                Value::str_in("Images", a()),
                Value::array_in(
                    "(us)",
                    [
                        Value::structure_in([Value::U32(0), Value::str_in("*.png", a())], a()),
                        Value::structure_in([Value::U32(0), Value::str_in("*.jpg", a())], a()),
                    ],
                    a(),
                ),
            ],
            a(),
        )],
        a(),
    ));
    // The portal's `a{sv}` shape: mixed-typed variant values, including a
    // nested `as`.
    round_trip(Value::dict_in(
        [
            ("directory", Value::Bool(true)),
            ("handle_token", Value::str_in("tok123", a())),
            (
                "uris",
                Value::array_in("s", [Value::str_in("file:///tmp/x", a())], a()),
            ),
        ],
        a(),
    ));
}

#[test]
fn big_endian_round_trips() {
    let value = Value::structure_in([Value::U32(0x1122_3344), Value::str_in("be", a())], a());
    let signature = value.signature(a());
    let mut marshaller = Marshaller::new_in(Endian::Big, a());
    marshaller.value(&value);
    let bytes = marshaller.into_bytes();

    let mut demarshaller = Demarshaller::new_in(&bytes, Endian::Big, a());
    let mut pos = 0;
    assert_eq!(
        demarshaller.value(signature.as_bytes(), &mut pos).unwrap(),
        value
    );
}

#[test]
fn body_marshals_and_reads_back_a_multi_value_signature() {
    // A method body like FileChooser.OpenFile's `ssa{sv}`.
    let values = vec![
        Value::str_in("", a()),
        Value::str_in("Open File", a()),
        Value::dict_in([("multiple", Value::Bool(true))], a()),
    ];
    let mut marshaller = Marshaller::new_in(Endian::Little, a());
    let signature = marshaller.body(&values);
    assert_eq!(signature, "ssa{sv}");
    let bytes = marshaller.into_bytes();

    let mut demarshaller = Demarshaller::new_in(&bytes, Endian::Little, a());
    assert_eq!(demarshaller.body(&signature).unwrap(), values);
}

#[test]
fn object_path_validation() {
    assert!(validate_object_path("/").is_ok());
    assert!(validate_object_path("/org/freedesktop/DBus").is_ok());
    assert!(validate_object_path("/org/freedesktop_1/DBus_2").is_ok());

    assert!(validate_object_path("").is_err());
    assert!(validate_object_path("org/freedesktop").is_err());
    assert!(validate_object_path("/org/freedesktop/").is_err());
    assert!(validate_object_path("/org//freedesktop").is_err());
    assert!(validate_object_path("/org/free-desktop").is_err());
}

#[test]
fn signature_validation() {
    assert!(validate_signature("y").is_ok());
    assert!(validate_signature("a{sv}").is_ok());
    assert!(validate_signature("(ys)").is_ok());

    assert!(validate_signature("").is_ok()); // empty is allowed (void signature)
    assert!(validate_signature("z").is_err()); // invalid code
    assert!(validate_signature("a").is_err()); // missing element type
    assert!(validate_signature("a{v}").is_err()); // dict entry missing members
    assert!(validate_signature("a{vv}").is_err()); // dict entry key not basic
    assert!(validate_signature("{sv}").is_err()); // dict entry not in array
    assert!(validate_signature("(ys").is_err()); // unterminated struct
}

#[test]
fn signature_depth_limits_recursion_stack_overflow() {
    // 65 nested arrays: `a` repeated 65 times followed by `y`
    let deep_sig = "a".repeat(65) + "y";
    let bytes = [1, b'y', 0]; // signature length 1, type 'y', nul
    let mut demarshaller = Demarshaller::new_in(&bytes, Endian::Little, a());
    assert!(demarshaller.signature().is_ok());

    let deep_bytes = {
        let mut b = vec![66];
        b.extend(deep_sig.as_bytes());
        b.push(0);
        b
    };
    let mut demarshaller2 = Demarshaller::new_in(&deep_bytes, Endian::Little, a());
    assert!(demarshaller2.signature().is_err());
}

#[test]
fn string_validation_checks_null_termination_and_embedded_null() {
    // Correct string "foo"
    let correct_bytes = [3, 0, 0, 0, b'f', b'o', b'o', 0];
    let mut demar = Demarshaller::new_in(&correct_bytes, Endian::Little, a());
    assert_eq!(demar.string().unwrap(), "foo");

    // Missing null terminator
    let bad_terminator = [3, 0, 0, 0, b'f', b'o', b'o', b'x'];
    let mut demar = Demarshaller::new_in(&bad_terminator, Endian::Little, a());
    assert!(demar.string().is_err());

    // Embedded null
    let embedded_null = [3, 0, 0, 0, b'f', 0, b'o', 0];
    let mut demar = Demarshaller::new_in(&embedded_null, Endian::Little, a());
    assert!(demar.string().is_err());
}
