#![feature(allocator_api)]

#[cfg(test)]
mod url_test;

use std::{alloc::Allocator, fmt};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UrlError {
    InvalidScheme,
    InvalidPort,
    EmptyHost,
    MissingUsername,
    InvalidIPv6,
}

impl fmt::Display for UrlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            UrlError::InvalidScheme => write!(f, "invalid scheme"),
            UrlError::InvalidPort => write!(f, "invalid port number"),
            UrlError::EmptyHost => write!(f, "empty host"),
            UrlError::MissingUsername => write!(f, "missing username"),
            UrlError::InvalidIPv6 => write!(f, "invalid IPv6 address"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Url<'a> {
    original: &'a str,
    scheme: &'a str,
    username: Option<&'a str>,
    password: Option<&'a str>,
    host: Option<&'a str>,
    port: Option<u16>,
    path: &'a str,
    query: Option<&'a str>,
    fragment: Option<&'a str>,
}

impl<'a> Url<'a> {
    pub fn parse(s: &'a str) -> Result<Self, UrlError> {
        let mut rest = s;

        // 1. Parse Scheme
        let scheme;
        let mut hierarchical = false;
        let mut has_scheme = false;

        if let Some(colon_idx) = rest.find(':') {
            let prefix = &rest[..colon_idx];
            if !prefix.contains('/')
                && !prefix.contains('?')
                && !prefix.contains('#')
                && !prefix.is_empty()
            {
                let mut chars = prefix.chars();
                if let Some(first) = chars.next()
                    && first.is_ascii_alphabetic()
                    && chars.all(|c| c.is_ascii_alphanumeric() || c == '+' || c == '-' || c == '.')
                {
                    has_scheme = true;
                }
            }
        }

        if has_scheme {
            let colon_idx = rest.find(':').unwrap();
            scheme = &rest[..colon_idx];
            rest = &rest[colon_idx + 1..];
            if rest.starts_with("//") {
                hierarchical = true;
                rest = &rest[2..];
            }
        } else {
            scheme = "";
            if rest.starts_with("//") {
                hierarchical = true;
                rest = &rest[2..];
            }
        }

        // 2. Parse Authority (if hierarchical)
        let mut username = None;
        let mut password = None;
        let mut host = None;
        let mut port = None;

        if hierarchical {
            let auth_len = rest.find(['/', '?', '#']).unwrap_or(rest.len());
            let auth = &rest[..auth_len];
            rest = &rest[auth_len..];

            // Parse Userinfo
            let host_port = if let Some(at_idx) = auth.find('@') {
                let userinfo = &auth[..at_idx];
                if let Some(colon_idx) = userinfo.find(':') {
                    username = Some(&userinfo[..colon_idx]);
                    password = Some(&userinfo[colon_idx + 1..]);
                } else {
                    username = Some(userinfo);
                }
                &auth[at_idx + 1..]
            } else {
                auth
            };

            // Parse Host and Port
            if !host_port.is_empty() {
                if host_port.starts_with('[') {
                    if let Some(close_bracket_idx) = host_port.find(']') {
                        host = Some(&host_port[..close_bracket_idx + 1]);
                        let port_part = &host_port[close_bracket_idx + 1..];
                        if let Some(p_str) = port_part.strip_prefix(':') {
                            let p = p_str.parse::<u16>().map_err(|_| UrlError::InvalidPort)?;
                            port = Some(p);
                        } else if !port_part.is_empty() {
                            return Err(UrlError::InvalidIPv6);
                        }
                    } else {
                        return Err(UrlError::InvalidIPv6);
                    }
                } else {
                    if let Some(colon_idx) = host_port.rfind(':') {
                        host = Some(&host_port[..colon_idx]);
                        let p_str = &host_port[colon_idx + 1..];
                        let p = p_str.parse::<u16>().map_err(|_| UrlError::InvalidPort)?;
                        port = Some(p);
                    } else {
                        host = Some(host_port);
                    }
                }
            }
        }

        // 3. Parse Path, Query, and Fragment
        let mut path = rest;
        let mut query = None;
        let mut fragment = None;

        if let Some(hash_idx) = path.find('#') {
            fragment = Some(&path[hash_idx + 1..]);
            path = &path[..hash_idx];
        }

        if let Some(q_idx) = path.find('?') {
            query = Some(&path[q_idx + 1..]);
            path = &path[..q_idx];
        }

        Ok(Self {
            original: s,
            scheme,
            username,
            password,
            host,
            port,
            path,
            query,
            fragment,
        })
    }

    pub fn as_str(&self) -> &'a str {
        self.original
    }

    pub fn scheme(&self) -> &'a str {
        self.scheme
    }

    pub fn username(&self) -> &'a str {
        self.username.unwrap_or("")
    }

    pub fn password(&self) -> Option<&'a str> {
        self.password
    }

    pub fn host_str(&self) -> Option<&'a str> {
        self.host
    }

    pub fn port(&self) -> Option<u16> {
        self.port
    }

    pub fn port_or_known_default(&self) -> Option<u16> {
        self.port.or(match self.scheme {
            "http" => Some(80),
            "https" => Some(443),
            "postgresql" | "postgres" => Some(5432),
            "ssh" => Some(22),
            "ftp" => Some(21),
            _ => None,
        })
    }

    pub fn path(&self) -> &'a str {
        self.path
    }

    pub fn query(&self) -> Option<&'a str> {
        self.query
    }

    pub fn fragment(&self) -> Option<&'a str> {
        self.fragment
    }
}

impl<'a> fmt::Display for Url<'a> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.original)
    }
}

const SHOULD_ESCAPE: [bool; 256] = {
    let mut table = [true; 256];
    let mut i = b'a';
    while i <= b'z' {
        table[i as usize] = false;
        i += 1;
    }
    let mut i = b'A';
    while i <= b'Z' {
        table[i as usize] = false;
        i += 1;
    }
    let mut i = b'0';
    while i <= b'9' {
        table[i as usize] = false;
        i += 1;
    }
    table[b'-' as usize] = false;
    table[b'.' as usize] = false;
    table[b'_' as usize] = false;
    table[b'~' as usize] = false;
    table
};

const HEX_DIGITS_UPPER: &[u8; 16] = b"0123456789ABCDEF";

const HEX_TO_VAL: [u8; 256] = {
    let mut table = [16; 256];
    let mut i = 0;
    while i < 10 {
        table[(b'0' + i) as usize] = i;
        i += 1;
    }
    let mut i = 0;
    while i < 6 {
        table[(b'a' + i) as usize] = 10 + i;
        table[(b'A' + i) as usize] = 10 + i;
        i += 1;
    }
    table
};

pub fn percent_decode_in<A: Allocator>(
    s: &str,
    decode_plus: bool,
    alloc: A,
) -> Result<Vec<u8, A>, std::collections::TryReserveError> {
    let bytes = s.as_bytes();
    let mut decoded = Vec::new_in(alloc);
    decoded.try_reserve_exact(bytes.len())?;
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let h1 = HEX_TO_VAL[bytes[i + 1] as usize];
            let h2 = HEX_TO_VAL[bytes[i + 2] as usize];
            if h1 != 16 && h2 != 16 {
                decoded.push((h1 << 4) | h2);
                i += 3;
            } else {
                decoded.push(b'%');
                i += 1;
            }
        } else if bytes[i] == b'+' && decode_plus {
            decoded.push(b' ');
            i += 1;
        } else {
            decoded.push(bytes[i]);
            i += 1;
        }
    }
    Ok(decoded)
}

pub fn percent_encode_in<A: Allocator>(
    bytes: &[u8],
    alloc: A,
) -> Result<Vec<u8, A>, std::collections::TryReserveError> {
    let encoded_len = bytes.iter().try_fold(0usize, |len, &byte| {
        len.checked_add(if SHOULD_ESCAPE[byte as usize] { 3 } else { 1 })
    });
    let mut encoded = Vec::new_in(alloc);
    let Some(encoded_len) = encoded_len else {
        encoded.try_reserve(usize::MAX)?;
        unreachable!("an overflowing percent-encoded length must fail reservation");
    };
    encoded.try_reserve_exact(encoded_len)?;
    for &b in bytes {
        if SHOULD_ESCAPE[b as usize] {
            encoded.push(b'%');
            encoded.push(HEX_DIGITS_UPPER[(b >> 4) as usize]);
            encoded.push(HEX_DIGITS_UPPER[(b & 0xf) as usize]);
        } else {
            encoded.push(b);
        }
    }
    Ok(encoded)
}
