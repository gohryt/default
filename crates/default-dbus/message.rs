//! D-Bus messages: the binary frame around a [`wire`](crate::wire) body — a fixed
//! 12-byte header, the header-fields array `a(yv)`, padding to 8, then the body.
//! The fixed part carries both variable lengths (field-array at offset 12, body at
//! offset 4), so [`Message::parse`] learns a message's full extent up front and a
//! stream frames incrementally.

use anyhow::{Result, bail};

use crate::wire::{Demarshaller, Endian, Marshaller, Value};

/// D-Bus header field codes (spec, "Header Fields").
pub mod field {
    pub const PATH: u8 = 1;
    pub const INTERFACE: u8 = 2;
    pub const MEMBER: u8 = 3;
    pub const ERROR_NAME: u8 = 4;
    pub const REPLY_SERIAL: u8 = 5;
    pub const DESTINATION: u8 = 6;
    pub const SENDER: u8 = 7;
    pub const SIGNATURE: u8 = 8;
    pub const UNIX_FDS: u8 = 9;
}

/// The kind of a D-Bus message (spec, message type codes).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum MessageType {
    MethodCall = 1,
    MethodReturn = 2,
    Error = 3,
    Signal = 4,
}

impl MessageType {
    fn from_u8(value: u8) -> Result<Self> {
        Ok(match value {
            1 => MessageType::MethodCall,
            2 => MessageType::MethodReturn,
            3 => MessageType::Error,
            4 => MessageType::Signal,
            other => bail!("unknown D-Bus message type {other}"),
        })
    }
}

/// A D-Bus message: a type, flags, a serial, the header fields, and the body
/// values. [`serialize`](Self::serialize) frames it; [`parse`](Self::parse)
/// reframes one from a byte stream.
#[derive(Clone, Debug)]
pub struct Message<A: std::alloc::Allocator + Clone> {
    pub kind: MessageType,
    pub flags: u8,
    /// Header fields by code (`PATH`, `MEMBER`, `REPLY_SERIAL`, …). The
    /// `SIGNATURE` field is derived from the body at
    /// [`serialize`](Self::serialize) time.
    pub fields: std::vec::Vec<(u8, Value<A>), A>,
    /// The message's own serial — a nonzero cookie the sender assigns. Set by
    /// [`Connection::call`](crate::Connection::call) for outgoing messages.
    pub serial: u32,
    pub body: std::vec::Vec<Value<A>, A>,
}

impl<A: std::alloc::Allocator + Clone> Message<A> {
    pub fn method_call_in(
        destination: Option<&str>,
        path: &str,
        interface: Option<&str>,
        member: &str,
        alloc: A,
    ) -> Self {
        let mut fields = std::vec::Vec::new_in(alloc.clone());
        fields.push((
            field::PATH,
            Value::Path(default_contract::String::from_str_in(path, alloc.clone())),
        ));
        fields.push((
            field::MEMBER,
            Value::Str(default_contract::String::from_str_in(member, alloc.clone())),
        ));
        if let Some(interface) = interface {
            fields.push((
                field::INTERFACE,
                Value::Str(default_contract::String::from_str_in(
                    interface,
                    alloc.clone(),
                )),
            ));
        }
        if let Some(destination) = destination {
            fields.push((
                field::DESTINATION,
                Value::Str(default_contract::String::from_str_in(
                    destination,
                    alloc.clone(),
                )),
            ));
        }
        Self {
            kind: MessageType::MethodCall,
            flags: 0,
            fields,
            serial: 0,
            body: std::vec::Vec::new_in(alloc),
        }
    }

    /// Sets the message body (the call arguments).
    pub fn with_body(mut self, body: impl IntoIterator<Item = Value<A>>) -> Self {
        let mut owned = std::vec::Vec::new_in(self.body.allocator().clone());
        owned.extend(body);
        self.body = owned;
        self
    }

    /// The value of header field `code`, if present.
    pub fn field(&self, code: u8) -> Option<&Value<A>> {
        self.fields
            .iter()
            .find(|(field_code, _)| *field_code == code)
            .map(|(_, value)| value)
    }

    /// The `REPLY_SERIAL` field — the serial of the call this message answers.
    pub fn reply_serial(&self) -> Option<u32> {
        match self.field(field::REPLY_SERIAL) {
            Some(Value::U32(serial)) => Some(*serial),
            _ => None,
        }
    }

    pub fn member(&self) -> Option<&str> {
        self.field(field::MEMBER).and_then(Value::as_str)
    }

    pub fn interface(&self) -> Option<&str> {
        self.field(field::INTERFACE).and_then(Value::as_str)
    }

    pub fn path(&self) -> Option<&str> {
        self.field(field::PATH).and_then(Value::as_str)
    }

    pub fn error_name(&self) -> Option<&str> {
        self.field(field::ERROR_NAME).and_then(Value::as_str)
    }

    /// Frames the message: the fixed header (`yyyyuu`), the header-fields array
    /// `a(yv)` (with the `SIGNATURE` field appended from the body), padding to an
    /// 8-byte boundary, then the marshalled body.
    pub fn serialize(&self, endian: Endian) -> std::vec::Vec<u8, A> {
        let alloc = self.body.allocator().clone();
        let mut body_marshaller = Marshaller::new_in(endian, alloc.clone());
        let body_signature = body_marshaller.body(&self.body);
        let body_bytes = body_marshaller.into_bytes();

        let mut entries = std::vec::Vec::new_in(alloc.clone());
        for (code, value) in &self.fields {
            let mut struct_vec = std::vec::Vec::new_in(alloc.clone());
            struct_vec.push(Value::Byte(*code));
            struct_vec.push(Value::Variant(Box::new_in(value.clone(), alloc.clone())));
            entries.push(Value::Struct(struct_vec));
        }

        let has_signature = self
            .fields
            .iter()
            .any(|(code, _)| *code == field::SIGNATURE);
        if !self.body.is_empty() && !has_signature {
            let mut struct_vec = std::vec::Vec::new_in(alloc.clone());
            struct_vec.push(Value::Byte(field::SIGNATURE));
            struct_vec.push(Value::Variant(Box::new_in(
                Value::Signature(body_signature),
                alloc.clone(),
            )));
            entries.push(Value::Struct(struct_vec));
        }
        let fields_array = Value::Array(
            default_contract::String::from_str_in("(yv)", alloc.clone()),
            entries,
        );

        let mut marshaller = Marshaller::new_in(endian, alloc.clone());
        marshaller.byte(endian.flag());
        marshaller.byte(self.kind as u8);
        marshaller.byte(self.flags);
        marshaller.byte(1); // major protocol version
        marshaller.u32(body_bytes.len() as u32);
        marshaller.u32(self.serial);
        marshaller.value(&fields_array);
        marshaller.pad(8);

        let mut bytes = marshaller.into_bytes();
        bytes.extend_from_slice(&body_bytes);
        bytes
    }

    /// Reframes the first complete message at the front of `buf`, returning it
    /// and how many bytes it consumed — or `None` when `buf` does not yet hold a
    /// whole message.
    pub fn parse(buf: &[u8], allocator: A) -> Result<Option<(Self, usize)>> {
        let Some(endian) = buf.first().copied().and_then(|f| Endian::from_flag(f).ok()) else {
            return Ok(None);
        };
        if buf.len() < 16 {
            return Ok(None);
        }

        // We can't trust the lengths yet; use the safe Demarshaller just for them.
        let mut header = Demarshaller::new_in(&buf[..16], endian, allocator.clone());
        header.take(4)?; // flag, kind, flags, version
        let body_length = header.u32()? as usize;
        let _serial = header.u32()?;
        let fields_length = header.u32()? as usize;
        let header_end = (16 + fields_length).div_ceil(8) * 8;
        let total = header_end + body_length;
        if buf.len() < total {
            return Ok(None);
        }

        let mut demarshaller = Demarshaller::new_in(&buf[..total], endian, allocator.clone());
        let header = demarshaller.body("yyyyuua(yv)")?;
        let mut iter = header.into_iter();
        let (kind, flags, serial, fields) = match (
            iter.next(),
            iter.next(),
            iter.next(),
            iter.next(),
            iter.next(),
            iter.next(),
            iter.next(),
            iter.next(),
        ) {
            (
                Some(Value::Byte(_endian)),
                Some(Value::Byte(kind_val)),
                Some(Value::Byte(flags_val)),
                Some(Value::Byte(_version)),
                Some(Value::U32(_body_len)),
                Some(Value::U32(serial_val)),
                Some(fields_val),
                None,
            ) => {
                let kind = MessageType::from_u8(kind_val)?;
                let fields = extract_fields(fields_val, allocator.clone())?;
                (kind, flags_val, serial_val, fields)
            }
            _ => bail!("malformed D-Bus header format"),
        };

        demarshaller.pad(8)?;
        let body_signature = fields
            .iter()
            .find(|(code, _)| *code == field::SIGNATURE)
            .and_then(|(_, value)| value.as_str())
            .unwrap_or("");
        let body = if body_signature.is_empty() {
            std::vec::Vec::new_in(allocator.clone())
        } else {
            demarshaller.body(body_signature)?
        };

        Ok(Some((
            Message {
                kind,
                flags,
                fields,
                serial,
                body,
            },
            total,
        )))
    }
}

/// Pulls `(code, value)` pairs out of the demarshalled `a(yv)` header-fields
/// array, unwrapping each field's variant.
fn extract_fields<A: std::alloc::Allocator + Clone>(
    array: Value<A>,
    allocator: A,
) -> Result<std::vec::Vec<(u8, Value<A>), A>> {
    let Value::Array(_, items) = array else {
        bail!("header fields are not an array");
    };
    let mut fields = std::vec::Vec::with_capacity_in(items.len(), allocator);
    for item in items {
        let Value::Struct(members) = item else {
            bail!("a D-Bus header field is not a struct");
        };
        let mut iter = members.into_iter();
        match (iter.next(), iter.next(), iter.next()) {
            (Some(Value::Byte(code)), Some(Value::Variant(value)), None) => {
                fields.push((code, *value));
            }
            _ => bail!("a D-Bus header field is not a (byte, variant) pair"),
        }
    }
    Ok(fields)
}
