//! HTTP method and header value types — the pieces of a request/response that carry no
//! IO and no connection state.

/// An HTTP request method.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum Method {
    Get,
    Post,
    Put,
    Delete,
    Head,
    Patch,
    Options,
    Query,
}

impl Method {
    /// The uppercase token written on the request line.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Get => "GET",
            Self::Post => "POST",
            Self::Put => "PUT",
            Self::Delete => "DELETE",
            Self::Head => "HEAD",
            Self::Patch => "PATCH",
            Self::Options => "OPTIONS",
            Self::Query => "QUERY",
        }
    }

    /// Parses a method token from a request line (the server direction). Returns `None`
    /// for an unrecognized token.
    pub fn from_token(token: &str) -> Option<Self> {
        Some(match token {
            "GET" => Self::Get,
            "POST" => Self::Post,
            "PUT" => Self::Put,
            "DELETE" => Self::Delete,
            "HEAD" => Self::Head,
            "PATCH" => Self::Patch,
            "OPTIONS" => Self::Options,
            "QUERY" => Self::Query,
            _ => return None,
        })
    }

    /// Whether the method is idempotent (safe to retry on connection closure).
    /// Per RFC 9110, GET, HEAD, PUT, DELETE, OPTIONS, and TRACE are idempotent.
    pub fn is_idempotent(self) -> bool {
        matches!(
            self,
            Self::Get | Self::Head | Self::Put | Self::Delete | Self::Options | Self::Query
        )
    }

    /// Whether a response to this method has no body (HEAD), regardless of headers.
    pub fn is_head(self) -> bool {
        matches!(self, Self::Head)
    }
}

use std::alloc::Allocator;

use crate::error::HeaderError;

#[inline]
fn valid_header_name(name: &[u8]) -> bool {
    !name.is_empty()
        && name.iter().all(|byte| {
            byte.is_ascii_alphanumeric()
                || matches!(
                    byte,
                    b'!' | b'#'
                        | b'$'
                        | b'%'
                        | b'&'
                        | b'\''
                        | b'*'
                        | b'+'
                        | b'-'
                        | b'.'
                        | b'^'
                        | b'_'
                        | b'`'
                        | b'|'
                        | b'~'
                )
        })
}

#[inline]
fn valid_header_value(value: &[u8]) -> bool {
    value
        .iter()
        .all(|&byte| byte == b'\t' || (byte >= b' ' && byte != 0x7f))
}

#[inline]
pub(crate) fn validate_header(name: &[u8], value: &[u8]) -> Result<(), HeaderError> {
    if !valid_header_name(name) {
        return Err(HeaderError::InvalidName);
    }
    if !valid_header_value(value) {
        return Err(HeaderError::InvalidValue);
    }
    Ok(())
}

/// An ordered list of header fields with case-insensitive lookup. Field names keep their
/// original casing on the wire but match case-insensitively (per RFC 9110), and a field
/// may appear more than once (e.g. `Set-Cookie`).
/// Internally uses a single contiguous buffer (Arena) to eliminate per-header allocations.
pub struct Headers<A: Allocator + Clone> {
    buf: Vec<u8, A>,
    entries: Vec<(u32, u32, u32, u32), A>, // name_start, name_end, value_start, value_end
}

impl<A: Allocator + Clone> std::fmt::Debug for Headers<A> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_map().entries(self.iter()).finish()
    }
}

impl<A: Allocator + Clone> Headers<A> {
    fn try_reserve_append(&mut self, name_len: usize, value_len: usize) -> Result<(), HeaderError> {
        let additional = name_len
            .checked_add(value_len)
            .ok_or(HeaderError::AllocationFailed)?;
        if self
            .buf
            .len()
            .checked_add(additional)
            .is_none_or(|end| end > u32::MAX as usize)
        {
            return Err(HeaderError::AllocationFailed);
        }
        self.entries
            .try_reserve(1)
            .map_err(|_| HeaderError::AllocationFailed)?;
        self.buf
            .try_reserve(additional)
            .map_err(|_| HeaderError::AllocationFailed)
    }

    /// An empty header set with a custom allocator.
    pub fn new_in(alloc: A) -> Self {
        Self {
            buf: Vec::new_in(alloc.clone()),
            entries: Vec::new_in(alloc),
        }
    }
}

impl<A: Allocator + Clone> Headers<A> {
    /// Fallibly appends raw header bytes. Reservations happen before mutation.
    pub fn append_bytes(&mut self, name: &[u8], value: &[u8]) -> Result<(), HeaderError> {
        validate_header(name, value)?;
        self.try_reserve_append(name.len(), value.len())?;

        let n_start = self.buf.len() as u32;
        self.buf.extend_from_slice(name);
        let n_end = self.buf.len() as u32;

        let v_start = self.buf.len() as u32;
        self.buf.extend_from_slice(value);
        let v_end = self.buf.len() as u32;

        self.entries.push((n_start, n_end, v_start, v_end));
        Ok(())
    }

    /// Replaces every existing field named `name` (case-insensitive) with a single
    /// `name: value`. The builder default — last write wins.
    pub fn set(
        &mut self,
        name: impl AsRef<str>,
        value: impl AsRef<str>,
    ) -> Result<(), HeaderError> {
        let name = name.as_ref();
        let value = value.as_ref();
        validate_header(name.as_bytes(), value.as_bytes())?;
        self.try_reserve_append(name.len(), value.len())?;
        self.entries.retain(|&(ns, ne, _, _)| {
            !self.buf[ns as usize..ne as usize].eq_ignore_ascii_case(name.as_bytes())
        });
        // Capacity for both vectors was reserved before mutation.
        let n_start = self.buf.len() as u32;
        self.buf.extend_from_slice(name.as_bytes());
        let n_end = self.buf.len() as u32;
        let v_start = self.buf.len() as u32;
        self.buf.extend_from_slice(value.as_bytes());
        let v_end = self.buf.len() as u32;
        self.entries.push((n_start, n_end, v_start, v_end));
        Ok(())
    }

    /// Appends `name: value`, keeping any existing field of the same name.
    pub fn append(
        &mut self,
        name: impl AsRef<str>,
        value: impl AsRef<str>,
    ) -> Result<(), HeaderError> {
        let name = name.as_ref();
        let value = value.as_ref();
        self.append_bytes(name.as_bytes(), value.as_bytes())
    }

    /// The first value for `name` (case-insensitive), if present.
    pub fn get(&self, name: &str) -> Option<&str> {
        self.entries
            .iter()
            .find(|&&(ns, ne, _, _)| {
                self.buf[ns as usize..ne as usize].eq_ignore_ascii_case(name.as_bytes())
            })
            .map(|&(_, _, vs, ve)| {
                std::str::from_utf8(&self.buf[vs as usize..ve as usize]).unwrap_or("")
            })
    }

    /// Every value for `name` (case-insensitive), in order.
    pub fn get_all<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a str> + 'a {
        self.entries
            .iter()
            .filter(move |&&(ns, ne, _, _)| {
                self.buf[ns as usize..ne as usize].eq_ignore_ascii_case(name.as_bytes())
            })
            .map(|&(_, _, vs, ve)| {
                std::str::from_utf8(&self.buf[vs as usize..ve as usize]).unwrap_or("")
            })
    }

    /// Whether any field named `name` (case-insensitive) is present.
    pub fn contains(&self, name: &str) -> bool {
        self.get(name).is_some()
    }

    /// All fields in order, as `(name, value)`.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &str)> {
        self.entries.iter().map(|&(ns, ne, vs, ve)| {
            (
                std::str::from_utf8(&self.buf[ns as usize..ne as usize]).unwrap_or(""),
                std::str::from_utf8(&self.buf[vs as usize..ve as usize]).unwrap_or(""),
            )
        })
    }

    /// Whether there are no fields.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The allocator used for this header set's storage.
    pub fn allocator(&self) -> &A {
        self.buf.allocator()
    }
}
