use std::alloc::Allocator;

/// Allocation-free value decoding failures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum DecodeError {
    Null,
    InvalidUtf8,
    InvalidLength { expected: usize, actual: usize },
    InvalidInteger,
    InvalidFloat,
    InvalidBoolean,
    BorrowedHexBytea,
    InvalidHexLength,
    InvalidHexDigit,
    IndexOutOfBounds,
    ColumnNotFound,
    AllocationFailed,
}

impl std::fmt::Display for DecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Null => f.write_str("value is NULL"),
            Self::InvalidUtf8 => f.write_str("invalid UTF-8 string"),
            Self::InvalidLength { expected, actual } => {
                write!(
                    f,
                    "invalid binary length: expected {expected}, got {actual}"
                )
            }
            Self::InvalidInteger => f.write_str("invalid integer"),
            Self::InvalidFloat => f.write_str("invalid float"),
            Self::InvalidBoolean => f.write_str("invalid boolean"),
            Self::BorrowedHexBytea => f.write_str(
                "cannot decode text hex bytea into a borrowed slice; use FromSqlIn with Vec<u8, A>",
            ),
            Self::InvalidHexLength => f.write_str("invalid hex length"),
            Self::InvalidHexDigit => f.write_str("invalid hex digit"),
            Self::IndexOutOfBounds => f.write_str("column index out of bounds"),
            Self::ColumnNotFound => f.write_str("column name not found"),
            Self::AllocationFailed => f.write_str("value allocation failed"),
        }
    }
}

impl std::error::Error for DecodeError {}

pub trait FromSql<'a>: Sized {
    fn from_sql(oid: i32, format: i16, value: Option<&'a [u8]>) -> Result<Self, DecodeError>;
}

/// Decodes a SQL value that may own memory allocated by the caller.
///
/// Borrowed and scalar values use [`FromSql`]. Owned strings and byte arrays
/// deliberately require this separate trait so decoding cannot silently use
/// the process-global allocator.
pub trait FromSqlIn<'a, A: Allocator + Clone>: Sized {
    fn from_sql_in(
        oid: i32,
        format: i16,
        value: Option<&'a [u8]>,
        allocator: A,
    ) -> Result<Self, DecodeError>;
}

impl<'a, T: FromSql<'a>> FromSql<'a> for Option<T> {
    fn from_sql(oid: i32, format: i16, value: Option<&'a [u8]>) -> Result<Self, DecodeError> {
        match value {
            None => Ok(None),
            Some(_) => T::from_sql(oid, format, value).map(Some),
        }
    }
}

impl<'a, A, T> FromSqlIn<'a, A> for Option<T>
where
    A: Allocator + Clone,
    T: FromSqlIn<'a, A>,
{
    fn from_sql_in(
        oid: i32,
        format: i16,
        value: Option<&'a [u8]>,
        allocator: A,
    ) -> Result<Self, DecodeError> {
        match value {
            None => Ok(None),
            Some(_) => T::from_sql_in(oid, format, value, allocator).map(Some),
        }
    }
}

impl<'a> FromSql<'a> for &'a str {
    fn from_sql(_oid: i32, _format: i16, value: Option<&'a [u8]>) -> Result<Self, DecodeError> {
        let bytes = value.ok_or(DecodeError::Null)?;
        std::str::from_utf8(bytes).map_err(|_| DecodeError::InvalidUtf8)
    }
}

impl<'a, A: Allocator + Clone> FromSqlIn<'a, A> for default_contract::String<A> {
    fn from_sql_in(
        oid: i32,
        format: i16,
        value: Option<&'a [u8]>,
        allocator: A,
    ) -> Result<Self, DecodeError> {
        let text = <&str>::from_sql(oid, format, value)?;
        let mut bytes = Vec::new_in(allocator);
        bytes
            .try_reserve_exact(text.len())
            .map_err(|_| DecodeError::AllocationFailed)?;
        bytes.extend_from_slice(text.as_bytes());
        Ok(default_contract::String::from_utf8_in(bytes)
            .expect("bytes copied from str remain valid UTF-8"))
    }
}

impl<'a> FromSql<'a> for i32 {
    fn from_sql(_oid: i32, format: i16, value: Option<&'a [u8]>) -> Result<Self, DecodeError> {
        let bytes = value.ok_or(DecodeError::Null)?;
        if format == 1 {
            if bytes.len() != 4 {
                return Err(DecodeError::InvalidLength {
                    expected: 4,
                    actual: bytes.len(),
                });
            }
            Ok(i32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
        } else {
            let s = std::str::from_utf8(bytes).map_err(|_| DecodeError::InvalidUtf8)?;
            s.parse::<i32>().map_err(|_| DecodeError::InvalidInteger)
        }
    }
}

impl<'a> FromSql<'a> for i64 {
    fn from_sql(_oid: i32, format: i16, value: Option<&'a [u8]>) -> Result<Self, DecodeError> {
        let bytes = value.ok_or(DecodeError::Null)?;
        if format == 1 {
            if bytes.len() != 8 {
                return Err(DecodeError::InvalidLength {
                    expected: 8,
                    actual: bytes.len(),
                });
            }
            Ok(i64::from_be_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]))
        } else {
            let s = std::str::from_utf8(bytes).map_err(|_| DecodeError::InvalidUtf8)?;
            s.parse::<i64>().map_err(|_| DecodeError::InvalidInteger)
        }
    }
}

impl<'a> FromSql<'a> for f32 {
    fn from_sql(_oid: i32, format: i16, value: Option<&'a [u8]>) -> Result<Self, DecodeError> {
        let bytes = value.ok_or(DecodeError::Null)?;
        if format == 1 {
            if bytes.len() != 4 {
                return Err(DecodeError::InvalidLength {
                    expected: 4,
                    actual: bytes.len(),
                });
            }
            Ok(f32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
        } else {
            let s = std::str::from_utf8(bytes).map_err(|_| DecodeError::InvalidUtf8)?;
            s.parse::<f32>().map_err(|_| DecodeError::InvalidFloat)
        }
    }
}

impl<'a> FromSql<'a> for f64 {
    fn from_sql(_oid: i32, format: i16, value: Option<&'a [u8]>) -> Result<Self, DecodeError> {
        let bytes = value.ok_or(DecodeError::Null)?;
        if format == 1 {
            if bytes.len() != 8 {
                return Err(DecodeError::InvalidLength {
                    expected: 8,
                    actual: bytes.len(),
                });
            }
            Ok(f64::from_be_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]))
        } else {
            let s = std::str::from_utf8(bytes).map_err(|_| DecodeError::InvalidUtf8)?;
            s.parse::<f64>().map_err(|_| DecodeError::InvalidFloat)
        }
    }
}

impl<'a> FromSql<'a> for bool {
    fn from_sql(_oid: i32, format: i16, value: Option<&'a [u8]>) -> Result<Self, DecodeError> {
        let bytes = value.ok_or(DecodeError::Null)?;
        if format == 1 {
            if bytes.is_empty() {
                return Err(DecodeError::InvalidLength {
                    expected: 1,
                    actual: bytes.len(),
                });
            }
            Ok(bytes[0] != 0)
        } else {
            let s = std::str::from_utf8(bytes).map_err(|_| DecodeError::InvalidUtf8)?;
            match s {
                "t" | "true" | "1" | "y" | "yes" => Ok(true),
                "f" | "false" | "0" | "n" | "no" => Ok(false),
                _ => Err(DecodeError::InvalidBoolean),
            }
        }
    }
}

impl<'a> FromSql<'a> for &'a [u8] {
    fn from_sql(_oid: i32, format: i16, value: Option<&'a [u8]>) -> Result<Self, DecodeError> {
        let bytes = value.ok_or(DecodeError::Null)?;
        if format == 0 && bytes.starts_with(b"\\x") {
            return Err(DecodeError::BorrowedHexBytea);
        }
        Ok(bytes)
    }
}

fn hex_digit(b: u8) -> Result<u8, DecodeError> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(DecodeError::InvalidHexDigit),
    }
}

impl<'a, A: Allocator + Clone> FromSqlIn<'a, A> for Vec<u8, A> {
    fn from_sql_in(
        _oid: i32,
        format: i16,
        value: Option<&'a [u8]>,
        allocator: A,
    ) -> Result<Self, DecodeError> {
        let bytes = value.ok_or(DecodeError::Null)?;
        if format == 0 && bytes.starts_with(b"\\x") {
            let hex_str = &bytes[2..];
            if hex_str.len() % 2 != 0 {
                return Err(DecodeError::InvalidHexLength);
            }
            let mut decoded = Vec::new_in(allocator);
            decoded
                .try_reserve_exact(hex_str.len() / 2)
                .map_err(|_| DecodeError::AllocationFailed)?;
            let mut i = 0;
            while i < hex_str.len() {
                let high = hex_digit(hex_str[i])?;
                let low = hex_digit(hex_str[i + 1])?;
                decoded.push((high << 4) | low);
                i += 2;
            }
            Ok(decoded)
        } else {
            let mut decoded = Vec::new_in(allocator);
            decoded
                .try_reserve_exact(bytes.len())
                .map_err(|_| DecodeError::AllocationFailed)?;
            decoded.extend_from_slice(bytes);
            Ok(decoded)
        }
    }
}

pub trait ToSql {
    fn type_oid(&self) -> i32;
    /// Encoded payload length, or `None` for SQL NULL. The value must remain
    /// stable and exactly match the bytes subsequently written by [`encode`](Self::encode).
    fn encoded_len(&self) -> Option<usize>;
    /// Writes exactly [`encoded_len`](Self::encoded_len) bytes directly to the
    /// caller-provided sink. A NULL value writes nothing.
    fn encode(&self, write: &mut dyn FnMut(&[u8]) -> std::io::Result<()>) -> std::io::Result<()>;
    fn format_code(&self) -> i16 {
        0
    }
}

impl ToSql for &str {
    fn type_oid(&self) -> i32 {
        25
    }
    fn encoded_len(&self) -> Option<usize> {
        Some(self.len())
    }
    fn encode(&self, write: &mut dyn FnMut(&[u8]) -> std::io::Result<()>) -> std::io::Result<()> {
        write(self.as_bytes())
    }
}

impl ToSql for String {
    fn type_oid(&self) -> i32 {
        25
    }
    fn encoded_len(&self) -> Option<usize> {
        Some(self.len())
    }
    fn encode(&self, write: &mut dyn FnMut(&[u8]) -> std::io::Result<()>) -> std::io::Result<()> {
        write(self.as_bytes())
    }
}

impl<A: Allocator + Clone> ToSql for default_contract::String<A> {
    fn type_oid(&self) -> i32 {
        25
    }
    fn encoded_len(&self) -> Option<usize> {
        Some(self.len())
    }
    fn encode(&self, write: &mut dyn FnMut(&[u8]) -> std::io::Result<()>) -> std::io::Result<()> {
        write(self.as_bytes())
    }
}

impl ToSql for i32 {
    fn type_oid(&self) -> i32 {
        23
    }
    fn encoded_len(&self) -> Option<usize> {
        Some(4)
    }
    fn encode(&self, write: &mut dyn FnMut(&[u8]) -> std::io::Result<()>) -> std::io::Result<()> {
        write(&self.to_be_bytes())
    }
    fn format_code(&self) -> i16 {
        1
    }
}

impl ToSql for i64 {
    fn type_oid(&self) -> i32 {
        20
    }
    fn encoded_len(&self) -> Option<usize> {
        Some(8)
    }
    fn encode(&self, write: &mut dyn FnMut(&[u8]) -> std::io::Result<()>) -> std::io::Result<()> {
        write(&self.to_be_bytes())
    }
    fn format_code(&self) -> i16 {
        1
    }
}

impl ToSql for f32 {
    fn type_oid(&self) -> i32 {
        700
    }
    fn encoded_len(&self) -> Option<usize> {
        Some(4)
    }
    fn encode(&self, write: &mut dyn FnMut(&[u8]) -> std::io::Result<()>) -> std::io::Result<()> {
        write(&self.to_be_bytes())
    }
    fn format_code(&self) -> i16 {
        1
    }
}

impl ToSql for f64 {
    fn type_oid(&self) -> i32 {
        701
    }
    fn encoded_len(&self) -> Option<usize> {
        Some(8)
    }
    fn encode(&self, write: &mut dyn FnMut(&[u8]) -> std::io::Result<()>) -> std::io::Result<()> {
        write(&self.to_be_bytes())
    }
    fn format_code(&self) -> i16 {
        1
    }
}

impl ToSql for bool {
    fn type_oid(&self) -> i32 {
        16
    }
    fn encoded_len(&self) -> Option<usize> {
        Some(1)
    }
    fn encode(&self, write: &mut dyn FnMut(&[u8]) -> std::io::Result<()>) -> std::io::Result<()> {
        write(&[u8::from(*self)])
    }
    fn format_code(&self) -> i16 {
        1
    }
}

impl ToSql for &[u8] {
    fn type_oid(&self) -> i32 {
        17
    }
    fn encoded_len(&self) -> Option<usize> {
        Some(self.len())
    }
    fn encode(&self, write: &mut dyn FnMut(&[u8]) -> std::io::Result<()>) -> std::io::Result<()> {
        write(self)
    }
    fn format_code(&self) -> i16 {
        1
    }
}

impl<A: Allocator> ToSql for Vec<u8, A> {
    fn type_oid(&self) -> i32 {
        17
    }
    fn encoded_len(&self) -> Option<usize> {
        Some(self.len())
    }
    fn encode(&self, write: &mut dyn FnMut(&[u8]) -> std::io::Result<()>) -> std::io::Result<()> {
        write(self)
    }
    fn format_code(&self) -> i16 {
        1
    }
}

impl<T: ToSql> ToSql for Option<T> {
    fn type_oid(&self) -> i32 {
        match self {
            Some(val) => val.type_oid(),
            None => 0,
        }
    }
    fn encoded_len(&self) -> Option<usize> {
        self.as_ref().and_then(ToSql::encoded_len)
    }
    fn encode(&self, write: &mut dyn FnMut(&[u8]) -> std::io::Result<()>) -> std::io::Result<()> {
        match self {
            Some(value) => value.encode(write),
            None => Ok(()),
        }
    }
    fn format_code(&self) -> i16 {
        match self {
            Some(val) => val.format_code(),
            None => 0,
        }
    }
}
