//! D-Bus wire marshalling: pure [`Marshaller`] / [`Demarshaller`] passes over byte
//! buffers. Marshalling is type-driven and alignment-strict — each value aligns
//! naturally to its size (`STRUCT`/`DICT_ENTRY` to 8) with nul padding. A [`Value`]
//! carries its own type, so [`Marshaller::value`] emits the layout and
//! [`Demarshaller::value`] reads it back by [`signature`](Value::signature).
//! Alignment is buffer-length-relative; the header and body each marshal from
//! offset 0 and both sit on an 8-byte boundary, so the two halves are independent.

use anyhow::{Context, Result, bail};

/// Byte order of a marshalled message — the `l`/`B` endianness flag in the
/// message header.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Endian {
    Little,
    Big,
}

impl Endian {
    /// The header's endianness byte (`b'l'` little, `b'B'` big).
    pub fn flag(self) -> u8 {
        match self {
            Endian::Little => b'l',
            Endian::Big => b'B',
        }
    }

    /// The endianness a header's flag byte denotes.
    pub fn from_flag(flag: u8) -> Result<Self> {
        match flag {
            b'l' => Ok(Endian::Little),
            b'B' => Ok(Endian::Big),
            other => bail!("invalid D-Bus endianness flag `{}`", other as char),
        }
    }
}

/// A marshalled D-Bus value. Mirrors the type system: the basic types plus the
/// containers `ARRAY` (carrying its element-type signature), `STRUCT`,
/// `VARIANT` and `DICT_ENTRY`. [`Path`](Value::Path) is an `OBJECT_PATH`
/// (encoded like a string, signature `o`); [`Signature`](Value::Signature) is
/// the `SIGNATURE` type (signature `g`).
#[derive(Clone, Debug)]
pub enum Value<A: std::alloc::Allocator + Clone> {
    Byte(u8),
    Bool(bool),
    I16(i16),
    U16(u16),
    I32(i32),
    U32(u32),
    I64(i64),
    U64(u64),
    F64(f64),
    Str(default_contract::String<A>),
    Path(default_contract::String<A>),
    Signature(default_contract::String<A>),
    /// An array of values, all of the carried element-type signature.
    Array(default_contract::String<A>, std::vec::Vec<Value<A>, A>),
    Struct(std::vec::Vec<Value<A>, A>),
    Variant(std::boxed::Box<Value<A>, A>),
    DictEntry(std::boxed::Box<Value<A>, A>, std::boxed::Box<Value<A>, A>),
}

impl<A: std::alloc::Allocator + Clone> Value<A> {
    pub fn str_in(value: impl AsRef<str>, alloc: A) -> Value<A> {
        Value::Str(default_contract::String::from_str_in(value.as_ref(), alloc))
    }

    pub fn array_in(
        element_signature: impl AsRef<str>,
        items: impl IntoIterator<Item = Value<A>>,
        alloc: A,
    ) -> Value<A> {
        let mut owned = std::vec::Vec::new_in(alloc.clone());
        owned.extend(items);
        Value::Array(
            default_contract::String::from_str_in(element_signature.as_ref(), alloc),
            owned,
        )
    }

    pub fn structure_in(fields: impl IntoIterator<Item = Value<A>>, alloc: A) -> Value<A> {
        let mut owned = std::vec::Vec::new_in(alloc);
        owned.extend(fields);
        Value::Struct(owned)
    }

    pub fn variant_in(inner: Value<A>, alloc: A) -> Value<A> {
        Value::Variant(Box::new_in(inner, alloc))
    }

    pub fn dict_in(
        entries: impl IntoIterator<Item = (impl AsRef<str>, Value<A>)>,
        alloc: A,
    ) -> Value<A> {
        let mut items = std::vec::Vec::new_in(alloc.clone());
        for (key, value) in entries {
            items.push(Value::DictEntry(
                Box::new_in(
                    Value::Str(default_contract::String::from_str_in(
                        key.as_ref(),
                        alloc.clone(),
                    )),
                    alloc.clone(),
                ),
                Box::new_in(
                    Value::Variant(Box::new_in(value, alloc.clone())),
                    alloc.clone(),
                ),
            ));
        }
        Value::Array(default_contract::String::from_str_in("{sv}", alloc), items)
    }

    /// The D-Bus type signature of this value (`s`, `u`, `a{sv}`, `(ua{sv})`, …).
    pub fn signature(&self, alloc: A) -> default_contract::String<A> {
        match self {
            Value::Byte(_) => default_contract::String::from_str_in("y", alloc),
            Value::Bool(_) => default_contract::String::from_str_in("b", alloc),
            Value::I16(_) => default_contract::String::from_str_in("n", alloc),
            Value::U16(_) => default_contract::String::from_str_in("q", alloc),
            Value::I32(_) => default_contract::String::from_str_in("i", alloc),
            Value::U32(_) => default_contract::String::from_str_in("u", alloc),
            Value::I64(_) => default_contract::String::from_str_in("x", alloc),
            Value::U64(_) => default_contract::String::from_str_in("t", alloc),
            Value::F64(_) => default_contract::String::from_str_in("d", alloc),
            Value::Str(_) => default_contract::String::from_str_in("s", alloc),
            Value::Path(_) => default_contract::String::from_str_in("o", alloc),
            Value::Signature(_) => default_contract::String::from_str_in("g", alloc),
            Value::Variant(_) => default_contract::String::from_str_in("v", alloc),
            Value::Array(element, _) => {
                let mut s = default_contract::String::from_str_in("a", alloc);
                s.push_str(element.as_str());
                s
            }
            Value::Struct(fields) => {
                let mut signature = default_contract::String::from_str_in("(", alloc.clone());
                for field in fields {
                    signature.push_str(&field.signature(alloc.clone()));
                }
                signature.push(')');
                signature
            }
            Value::DictEntry(key, value) => {
                let mut s = default_contract::String::from_str_in("{", alloc.clone());
                s.push_str(&key.signature(alloc.clone()));
                s.push_str(&value.signature(alloc.clone()));
                s.push('}');
                s
            }
        }
    }

    /// As a borrowed string, if this is a `Str` / `Path` / `Signature`.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) | Value::Path(s) | Value::Signature(s) => Some(s),
            _ => None,
        }
    }

    /// The items, if this is an `Array`.
    pub fn as_array(&self) -> Option<&[Value<A>]> {
        match self {
            Value::Array(_, items) => Some(items),
            _ => None,
        }
    }

    /// The wrapped value, if this is a `Variant`.
    pub fn as_variant(&self) -> Option<&Value<A>> {
        match self {
            Value::Variant(inner) => Some(&**inner),
            _ => None,
        }
    }
}

impl<A: std::alloc::Allocator + Clone, B: std::alloc::Allocator + Clone> PartialEq<Value<B>>
    for Value<A>
{
    fn eq(&self, other: &Value<B>) -> bool {
        match (self, other) {
            (Value::Byte(a), Value::Byte(b)) => a == b,
            (Value::Bool(a), Value::Bool(b)) => a == b,
            (Value::I16(a), Value::I16(b)) => a == b,
            (Value::U16(a), Value::U16(b)) => a == b,
            (Value::I32(a), Value::I32(b)) => a == b,
            (Value::U32(a), Value::U32(b)) => a == b,
            (Value::I64(a), Value::I64(b)) => a == b,
            (Value::U64(a), Value::U64(b)) => a == b,
            (Value::F64(a), Value::F64(b)) => a == b,
            (Value::Str(a), Value::Str(b)) => a == b,
            (Value::Path(a), Value::Path(b)) => a == b,
            (Value::Signature(a), Value::Signature(b)) => a == b,
            (Value::Array(sa, va), Value::Array(sb, vb)) => sa == sb && va == vb,
            (Value::Struct(va), Value::Struct(vb)) => va == vb,
            (Value::Variant(a), Value::Variant(b)) => **a == **b,
            (Value::DictEntry(ka, va), Value::DictEntry(kb, vb)) => **ka == **kb && **va == **vb,
            _ => false,
        }
    }
}

impl<A: std::alloc::Allocator + Clone> Eq for Value<A> {}

/// The alignment boundary of the type whose signature begins with `code`.
fn alignment_of(code: u8) -> usize {
    match code {
        b'y' | b'g' | b'v' => 1,
        b'n' | b'q' => 2,
        b'b' | b'i' | b'u' | b's' | b'o' | b'a' | b'h' => 4,
        b'x' | b't' | b'd' | b'(' | b'{' => 8,
        _ => 1,
    }
}

/// Advances `pos` in `signature` past exactly one complete type.
fn skip_type(signature: &[u8], pos: &mut usize) -> Result<()> {
    skip_type_helper(signature, pos, 0)
}

fn skip_type_helper(signature: &[u8], pos: &mut usize, depth: usize) -> Result<()> {
    if depth > 64 {
        bail!("maximum D-Bus signature nesting depth exceeded");
    }
    let code = *signature.get(*pos).context("signature ended mid-type")?;
    *pos += 1;
    match code {
        b'a' => skip_type_helper(signature, pos, depth + 1),
        b'(' => {
            while *signature
                .get(*pos)
                .context("unterminated struct in signature")?
                != b')'
            {
                skip_type_helper(signature, pos, depth + 1)?;
            }
            *pos += 1;
            Ok(())
        }
        b'{' => {
            skip_type_helper(signature, pos, depth + 1)?;
            skip_type_helper(signature, pos, depth + 1)?;
            if *signature
                .get(*pos)
                .context("unterminated dict entry in signature")?
                != b'}'
            {
                bail!("dict entry has more than two members");
            }
            *pos += 1;
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Appends marshalled values to a byte buffer in a fixed [`Endian`].
pub struct Marshaller<A: std::alloc::Allocator + Clone> {
    buf: std::vec::Vec<u8, A>,
    endian: Endian,
}

impl<A: std::alloc::Allocator + Clone> Marshaller<A> {
    pub fn new_in(endian: Endian, alloc: A) -> Self {
        Self {
            buf: std::vec::Vec::new_in(alloc),
            endian,
        }
    }

    /// The number of bytes marshalled so far.
    pub fn len(&self) -> usize {
        self.buf.len()
    }

    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    /// Consumes the marshaller, yielding its bytes.
    pub fn into_bytes(self) -> std::vec::Vec<u8, A> {
        self.buf
    }

    /// Pads with nul bytes up to the next `align` boundary.
    pub fn pad(&mut self, align: usize) {
        let len = self.buf.len();
        let remainder = len % align;
        if remainder != 0 {
            self.buf.resize(len + (align - remainder), 0);
        }
    }

    pub fn byte(&mut self, value: u8) {
        self.buf.push(value);
    }

    pub fn u16(&mut self, value: u16) {
        self.pad(2);
        let bytes = self.bytes_u16(value);
        self.put(&bytes);
    }

    pub fn i16(&mut self, value: i16) {
        self.u16(value as u16);
    }

    pub fn u32(&mut self, value: u32) {
        self.pad(4);
        let bytes = self.bytes_u32(value);
        self.put(&bytes);
    }

    pub fn i32(&mut self, value: i32) {
        self.u32(value as u32);
    }

    pub fn u64(&mut self, value: u64) {
        self.pad(8);
        let bytes = self.bytes_u64(value);
        self.put(&bytes);
    }

    pub fn i64(&mut self, value: i64) {
        self.u64(value as u64);
    }

    pub fn f64(&mut self, value: f64) {
        self.u64(value.to_bits());
    }

    /// A `STRING` / `OBJECT_PATH`: a `u32` length, the bytes, a trailing nul.
    pub fn string(&mut self, value: &str) {
        self.u32(value.len() as u32);
        self.put(value.as_bytes());
        self.buf.push(0);
    }

    /// A `SIGNATURE`: a single-byte length, the bytes, a trailing nul.
    pub fn signature(&mut self, value: &str) {
        self.byte(value.len() as u8);
        self.put(value.as_bytes());
        self.buf.push(0);
    }

    /// Marshals one [`Value`] at the current offset, padding to its alignment.
    pub fn value(&mut self, value: &Value<A>) {
        match value {
            Value::Byte(v) => self.byte(*v),
            Value::Bool(v) => self.u32(*v as u32),
            Value::I16(v) => self.i16(*v),
            Value::U16(v) => self.u16(*v),
            Value::I32(v) => self.i32(*v),
            Value::U32(v) => self.u32(*v),
            Value::I64(v) => self.i64(*v),
            Value::U64(v) => self.u64(*v),
            Value::F64(v) => self.f64(*v),
            Value::Str(v) | Value::Path(v) => self.string(v),
            Value::Signature(v) => self.signature(v),
            Value::Array(element, items) => {
                // A `u32` byte-length, padding to the element alignment, then
                // the elements; the length counts only the element bytes.
                self.pad(4);
                let length_at = self.buf.len();
                self.buf.extend_from_slice(&[0; 4]);
                let element_align = alignment_of(element.bytes().next().unwrap_or(b'y'));
                self.pad(element_align);
                let start = self.buf.len();
                for item in items {
                    self.value(item);
                }
                let length = (self.buf.len() - start) as u32;
                self.patch_u32(length_at, length);
            }
            Value::Struct(fields) => {
                self.pad(8);
                for field in fields {
                    self.value(field);
                }
            }
            Value::Variant(inner) => {
                self.signature(&inner.signature(self.buf.allocator().clone()));
                self.value(inner);
            }
            Value::DictEntry(key, value) => {
                self.pad(8);
                self.value(key);
                self.value(value);
            }
        }
    }

    /// Marshals a message body — each value in order — and returns the body's
    /// type signature (the concatenated value signatures).
    pub fn body(&mut self, values: &[Value<A>]) -> default_contract::String<A> {
        let mut signature = default_contract::String::new_in(self.buf.allocator().clone());
        for value in values {
            signature.push_str(&value.signature(self.buf.allocator().clone()));
            self.value(value);
        }
        signature
    }

    fn put(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }

    fn bytes_u16(&self, value: u16) -> [u8; 2] {
        match self.endian {
            Endian::Little => value.to_le_bytes(),
            Endian::Big => value.to_be_bytes(),
        }
    }

    fn bytes_u32(&self, value: u32) -> [u8; 4] {
        match self.endian {
            Endian::Little => value.to_le_bytes(),
            Endian::Big => value.to_be_bytes(),
        }
    }

    fn bytes_u64(&self, value: u64) -> [u8; 8] {
        match self.endian {
            Endian::Little => value.to_le_bytes(),
            Endian::Big => value.to_be_bytes(),
        }
    }

    /// Overwrites the `u32` at `at` (used to backfill an array's byte-length).
    fn patch_u32(&mut self, at: usize, value: u32) {
        let bytes = self.bytes_u32(value);
        self.buf[at..at + 4].copy_from_slice(&bytes);
    }
}

/// Reads marshalled values from a byte buffer in a fixed [`Endian`], tracking
/// the read cursor so alignment is computed from the message offset.
pub struct Demarshaller<'a, A: std::alloc::Allocator + Clone> {
    buf: &'a [u8],
    pos: usize,
    endian: Endian,
    depth: usize,
    allocator: A,
}

impl<'a, A: std::alloc::Allocator + Clone> Demarshaller<'a, A> {
    pub fn new_in(buf: &'a [u8], endian: Endian, allocator: A) -> Self {
        Self {
            buf,
            pos: 0,
            endian,
            depth: 0,
            allocator,
        }
    }

    /// The number of bytes consumed so far.
    pub fn position(&self) -> usize {
        self.pos
    }

    pub fn endian(&self) -> Endian {
        self.endian
    }

    /// Advances past nul padding to the next `align` boundary.
    pub fn pad(&mut self, align: usize) -> Result<()> {
        let remainder = self.pos % align;
        if remainder != 0 {
            let padding = align - remainder;
            self.pos = self
                .pos
                .checked_add(padding)
                .context("padding offset overflow")?;
        }
        if self.pos > self.buf.len() {
            bail!("alignment padding runs past the end of the message");
        }
        Ok(())
    }

    pub fn byte(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    pub fn u16(&mut self) -> Result<u16> {
        self.pad(2)?;
        let bytes = self.array2()?;
        Ok(match self.endian {
            Endian::Little => u16::from_le_bytes(bytes),
            Endian::Big => u16::from_be_bytes(bytes),
        })
    }

    pub fn i16(&mut self) -> Result<i16> {
        Ok(self.u16()? as i16)
    }

    pub fn u32(&mut self) -> Result<u32> {
        self.pad(4)?;
        let bytes = self.array4()?;
        Ok(match self.endian {
            Endian::Little => u32::from_le_bytes(bytes),
            Endian::Big => u32::from_be_bytes(bytes),
        })
    }

    pub fn i32(&mut self) -> Result<i32> {
        Ok(self.u32()? as i32)
    }

    pub fn u64(&mut self) -> Result<u64> {
        self.pad(8)?;
        let bytes = self.array8()?;
        Ok(match self.endian {
            Endian::Little => u64::from_le_bytes(bytes),
            Endian::Big => u64::from_be_bytes(bytes),
        })
    }

    pub fn i64(&mut self) -> Result<i64> {
        Ok(self.u64()? as i64)
    }

    pub fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_bits(self.u64()?))
    }

    /// A `STRING` / `OBJECT_PATH`: a `u32` length, the bytes, a trailing nul.
    pub fn string(&mut self) -> Result<default_contract::String<A>> {
        let length = self.u32()? as usize;
        let bytes = self.take(length)?;
        let nul = self.take(1)?[0];
        if nul != 0 {
            bail!("D-Bus string is not null-terminated");
        }
        if bytes.contains(&0) {
            bail!("D-Bus string contains embedded null byte");
        }
        default_contract::String::from_utf8_in(bytes.to_vec_in(self.allocator.clone()))
            .context("D-Bus string is not UTF-8")
    }

    /// A `SIGNATURE`: a single-byte length, the bytes, a trailing nul.
    pub fn signature(&mut self) -> Result<default_contract::String<A>> {
        let length = self.byte()? as usize;
        let bytes = self.take(length)?;
        let nul = self.take(1)?[0];
        if nul != 0 {
            bail!("D-Bus signature is not null-terminated");
        }
        if bytes.contains(&0) {
            bail!("D-Bus signature contains embedded null byte");
        }
        let sig = default_contract::String::from_utf8_in(bytes.to_vec_in(self.allocator.clone()))
            .context("D-Bus signature is not UTF-8")?;
        validate_signature(&sig)?;
        Ok(sig)
    }

    /// Reads one [`Value`] of the type at `signature[*pos]`, advancing `pos`
    /// past that complete type.
    pub fn value(&mut self, signature: &[u8], pos: &mut usize) -> Result<Value<A>> {
        self.depth += 1;
        if self.depth > 64 {
            bail!("maximum D-Bus nesting depth exceeded");
        }
        let code = *signature.get(*pos).context("signature ended mid-type")?;
        *pos += 1;
        let res = match code {
            b'y' => Value::Byte(self.byte()?),
            b'b' => Value::Bool(self.u32()? != 0),
            b'n' => Value::I16(self.i16()?),
            b'q' => Value::U16(self.u16()?),
            b'i' => Value::I32(self.i32()?),
            b'u' => Value::U32(self.u32()?),
            b'x' => Value::I64(self.i64()?),
            b't' => Value::U64(self.u64()?),
            b'd' => Value::F64(self.f64()?),
            // A UNIX_FD is a u32 index into the fd array; we never pass fds, so
            // surface it as the index.
            b'h' => Value::U32(self.u32()?),
            b's' => Value::Str(self.string()?),
            b'o' => {
                let path = self.string()?;
                validate_object_path(&path)?;
                Value::Path(path)
            }
            b'g' => Value::Signature(self.signature()?),
            b'v' => {
                let inner = self.signature()?;
                let mut inner_pos = 0;
                Value::Variant(Box::new_in(
                    self.value(inner.as_bytes(), &mut inner_pos)?,
                    self.allocator.clone(),
                ))
            }
            b'a' => {
                self.pad(4)?;
                let byte_length = self.u32()? as usize;
                let element_start = *pos;
                skip_type(signature, pos)?; // advance the outer cursor past the element type
                let element_align = alignment_of(
                    *signature
                        .get(element_start)
                        .context("array without an element type")?,
                );
                self.pad(element_align)?;
                let end = self
                    .pos
                    .checked_add(byte_length)
                    .context("array length overflow")?;
                if end > self.buf.len() {
                    bail!("array length runs past the end of the message");
                }
                let mut items = std::vec::Vec::new_in(self.allocator.clone());
                while self.pos < end {
                    let mut element_pos = element_start;
                    let prev_pos = self.pos;
                    items.push(self.value(signature, &mut element_pos)?);
                    if self.pos == prev_pos {
                        bail!("demarshalling array element did not advance read cursor");
                    }
                }
                if self.pos != end {
                    bail!("array elements overran the declared length");
                }
                let element_signature_str = std::str::from_utf8(&signature[element_start..*pos])
                    .context("array element signature is not UTF-8")?;
                let element_signature = default_contract::String::from_str_in(
                    element_signature_str,
                    self.allocator.clone(),
                );
                Value::Array(element_signature, items)
            }
            b'(' => {
                self.pad(8)?;
                let mut fields = std::vec::Vec::new_in(self.allocator.clone());
                while *signature
                    .get(*pos)
                    .context("unterminated struct in signature")?
                    != b')'
                {
                    fields.push(self.value(signature, pos)?);
                }
                *pos += 1; // past ')'
                Value::Struct(fields)
            }
            b'{' => {
                self.pad(8)?;
                let key = self.value(signature, pos)?;
                let value = self.value(signature, pos)?;
                if *signature
                    .get(*pos)
                    .context("unterminated dict entry in signature")?
                    != b'}'
                {
                    bail!("dict entry has more than two members");
                }
                *pos += 1; // past '}'
                Value::DictEntry(
                    Box::new_in(key, self.allocator.clone()),
                    Box::new_in(value, self.allocator.clone()),
                )
            }
            other => bail!("unsupported D-Bus type code `{}`", other as char),
        };
        self.depth -= 1;
        Ok(res)
    }

    /// Reads a message body of the given `signature` into its values.
    pub fn body(&mut self, signature: &str) -> Result<std::vec::Vec<Value<A>, A>> {
        let signature = signature.as_bytes();
        let mut pos = 0;
        let mut values = std::vec::Vec::new_in(self.allocator.clone());
        while pos < signature.len() {
            values.push(self.value(signature, &mut pos)?);
        }
        Ok(values)
    }

    pub fn take(&mut self, count: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(count)
            .context("read offset overflow")?;
        let slice = self
            .buf
            .get(self.pos..end)
            .context("message ended mid-value")?;
        self.pos = end;
        Ok(slice)
    }

    fn array2(&mut self) -> Result<[u8; 2]> {
        Ok(self.take(2)?.try_into().expect("took two bytes"))
    }

    fn array4(&mut self) -> Result<[u8; 4]> {
        Ok(self.take(4)?.try_into().expect("took four bytes"))
    }

    fn array8(&mut self) -> Result<[u8; 8]> {
        Ok(self.take(8)?.try_into().expect("took eight bytes"))
    }
}

pub fn validate_object_path(path: &str) -> Result<()> {
    if path.is_empty() {
        bail!("D-Bus object path is empty");
    }
    if !path.starts_with('/') {
        bail!("D-Bus object path must start with '/'");
    }
    if path == "/" {
        return Ok(());
    }
    if path.ends_with('/') {
        bail!("D-Bus object path must not end with '/'");
    }
    let mut parts = path.split('/');
    assert_eq!(parts.next(), Some(""));
    for part in parts {
        if part.is_empty() {
            bail!("D-Bus object path must not contain empty elements (consecutive slashes)");
        }
        for byte in part.bytes() {
            if !byte.is_ascii_alphanumeric() && byte != b'_' {
                bail!(
                    "D-Bus object path element contains invalid character `{}`",
                    byte as char
                );
            }
        }
    }
    Ok(())
}

pub fn validate_signature(sig: &str) -> Result<()> {
    let bytes = sig.as_bytes();
    if bytes.len() > 255 {
        bail!("D-Bus signature is too long (limit is 255 bytes)");
    }
    let mut pos = 0;
    while pos < bytes.len() {
        validate_signature_type(bytes, &mut pos, 0, false)?;
    }
    Ok(())
}

pub fn validate_signature_type(
    sig: &[u8],
    pos: &mut usize,
    depth: usize,
    _in_dict_entry: bool,
) -> Result<()> {
    if depth > 64 {
        bail!("maximum signature nesting depth exceeded");
    }
    let code = *sig.get(*pos).context("signature ended mid-type")?;
    *pos += 1;
    match code {
        b'y' | b'b' | b'n' | b'q' | b'i' | b'u' | b'x' | b't' | b'd' | b's' | b'o' | b'g'
        | b'h' => Ok(()),
        b'v' => Ok(()),
        b'a' => {
            let element_start = *pos;
            let element_code = *sig
                .get(element_start)
                .context("missing array element type in signature")?;
            if element_code == b'{' {
                *pos += 1;
                let key_code = *sig
                    .get(*pos)
                    .context("missing dict entry key in signature")?;
                if !is_basic_type(key_code) {
                    bail!(
                        "dict entry key must be a basic type (got `{}`)",
                        key_code as char
                    );
                }
                validate_signature_type(sig, pos, depth + 1, true)?;
                validate_signature_type(sig, pos, depth + 1, false)?;
                let closing = *sig
                    .get(*pos)
                    .context("unterminated dict entry in signature")?;
                if closing != b'}' {
                    bail!("dict entry has more than two members");
                }
                *pos += 1;
                Ok(())
            } else {
                validate_signature_type(sig, pos, depth + 1, false)
            }
        }
        b'(' => {
            while *sig.get(*pos).context("unterminated struct in signature")? != b')' {
                validate_signature_type(sig, pos, depth + 1, false)?;
            }
            *pos += 1;
            Ok(())
        }
        b'{' => {
            bail!("dict entry `{}` must be inside an array", '{');
        }
        b'}' | b')' => {
            bail!(
                "unexpected closing delimiter `{}` in signature",
                code as char
            );
        }
        other => {
            bail!("invalid D-Bus type code `{}` in signature", other as char);
        }
    }
}

fn is_basic_type(code: u8) -> bool {
    matches!(
        code,
        b'y' | b'b' | b'n' | b'q' | b'i' | b'u' | b'x' | b't' | b'd' | b's' | b'o' | b'g' | b'h'
    )
}
