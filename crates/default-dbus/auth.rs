//! SASL EXTERNAL authentication as a sans-I/O state machine. A D-Bus connection
//! opens with a text handshake before the binary protocol: a NUL byte, then
//! `AUTH EXTERNAL <hex-uid>` → server `OK <guid>` → `BEGIN`. EXTERNAL trusts the
//! transport's proven credentials (the Unix socket's `SO_PEERCRED` uid), so
//! nothing secret crosses the wire. [`Auth::external`] yields the opening bytes;
//! [`Auth::feed`] consumes replies and yields the next bytes; the caller does I/O.

use std::alloc::Allocator;

use anyhow::{Result, bail};

/// One step of the handshake returned by [`Auth::feed`]: bytes to send next
/// (often empty), and whether authentication has completed.
pub struct Progress<A: Allocator> {
    pub send: Vec<u8, A>,
    pub authenticated: bool,
}

impl<A: Allocator> Progress<A> {
    fn pending(allocator: A) -> Self {
        Self {
            send: Vec::new_in(allocator),
            authenticated: false,
        }
    }
}

/// The EXTERNAL handshake state: it line-buffers the server's reply and drives
/// `AUTH EXTERNAL` → `OK` → `BEGIN`.
pub struct Auth<A: Allocator + Clone> {
    /// Reply bytes not yet split into a complete `\r\n` line.
    buffer: Vec<u8, A>,
    done: bool,
}

impl<A: Allocator + Clone> Auth<A> {
    /// Begins EXTERNAL authentication for `uid` (the process's real user id):
    /// returns the state machine and the opening bytes to send — the mandatory
    /// leading NUL followed by `AUTH EXTERNAL <hex-uid>\r\n` (uid `1000` → the
    /// decimal string `"1000"` → its ASCII-hex `31303030`).
    pub fn external_in(uid: u32, allocator: A) -> (Self, Vec<u8, A>) {
        let mut decimal = [0u8; 10];
        let mut value = uid;
        let mut start = decimal.len();
        loop {
            start -= 1;
            decimal[start] = b'0' + (value % 10) as u8;
            value /= 10;
            if value == 0 {
                break;
            }
        }

        let mut send =
            Vec::with_capacity_in(1 + 14 + (decimal.len() - start) * 2, allocator.clone());
        send.push(0);
        send.extend_from_slice(b"AUTH EXTERNAL ");
        for &byte in &decimal[start..] {
            send.push(b'3');
            send.push(byte);
        }
        send.extend_from_slice(b"\r\n");
        (
            Self {
                buffer: Vec::new_in(allocator),
                done: false,
            },
            send,
        )
    }

    /// Feeds bytes received from the server. With no complete `\r\n` line yet,
    /// returns an empty pending step; on `OK <guid>`, returns the `BEGIN\r\n` to
    /// send with `authenticated = true` (the binary protocol starts after it). A
    /// `REJECTED`/`ERROR` reply — or anything unexpected — is an error.
    pub fn feed(&mut self, incoming: &[u8]) -> Result<Progress<A>> {
        if self.buffer.len() + incoming.len() > 16384 {
            bail!("D-Bus authentication line exceeds maximum allowed length");
        }
        self.buffer.extend_from_slice(incoming);
        let Some(end) = self.buffer.windows(2).position(|pair| pair == b"\r\n") else {
            return Ok(Progress::pending(self.buffer.allocator().clone()));
        };
        let line = std::str::from_utf8(&self.buffer[..end])
            .map_err(|_| anyhow::anyhow!("D-Bus authentication reply is not UTF-8"))?;
        let response = line.split(' ').next().unwrap_or("");
        let kind = match response {
            "OK" => 0,
            "REJECTED" => 1,
            "ERROR" => 2,
            _ => 3,
        };
        self.buffer.drain(..end + 2);
        match kind {
            0 => {
                self.done = true;
                let mut send = Vec::new_in(self.buffer.allocator().clone());
                send.extend_from_slice(b"BEGIN\r\n");
                Ok(Progress {
                    send,
                    authenticated: true,
                })
            }
            1 => bail!("D-Bus rejected EXTERNAL authentication"),
            2 => bail!("D-Bus authentication error"),
            _ => bail!("unexpected D-Bus authentication reply"),
        }
    }

    /// Whether the handshake completed (the `OK` reply was seen).
    pub fn is_done(&self) -> bool {
        self.done
    }

    /// Takes any bytes received past the completed `OK` line — the start of the
    /// binary message stream, if it arrived in the same read. Empty in the
    /// common case (the server waits for `BEGIN` before sending messages).
    pub fn take_buffer(&mut self) -> Vec<u8, A> {
        let allocator = self.buffer.allocator().clone();
        std::mem::replace(&mut self.buffer, Vec::new_in(allocator))
    }
}
