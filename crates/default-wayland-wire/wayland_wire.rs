//! The Wayland wire-protocol core, on `default-system` / `default-runner` (no libwayland).
//!
//! A [`Connection`] owns the compositor socket and the framing state: an outgoing byte
//! buffer + a queue of fds to pass with the next flush, an incoming byte buffer + a FIFO
//! of received fds (consumed in order by `fd` args), and the client object-id allocator.
//! Requests are marshalled with the [`Request`] builder; inbound messages are framed into
//! [`RawMessage`] and decoded with [`ArgReader`] by code that knows the object's interface — the
//! generated [`protocol`] bindings. Reads are readiness-driven: pair [`Connection::fill`] with
//! `Runtime::select_readable` on [`Connection::as_fd`].

#![cfg(target_os = "linux")]
#![feature(allocator_api)]

#[cfg(test)]
mod wayland_wire_test;
use std::{
    collections::VecDeque,
    os::fd::{AsFd, BorrowedFd, OwnedFd},
    path::{Path, PathBuf},
};

use default_system::Socket;

// The generated bindings name the wire core by crate path (`default_wayland_wire::Connection`, …) so
// the same code works in a downstream crate; alias ourselves so those paths resolve here too.
extern crate self as default_wayland_wire;

/// A Wayland object id. `wl_display` is always [`DISPLAY_ID`].
pub type ObjectId = u32;

/// The `wl_display` object — id 1, present from the moment we connect.
pub const DISPLAY_ID: ObjectId = 1;

const READ_CHUNK: usize = 4096;

/// The client connection to the compositor: the socket plus framing state.
pub struct Connection<A: std::alloc::Allocator + Clone> {
    socket: Socket,
    /// Pending outgoing bytes (one or more whole messages), flushed by [`flush`](Self::flush).
    out: Vec<u8, A>,
    /// Fds queued to send (via SCM_RIGHTS) with the next flush, in arg order.
    out_fds: Vec<OwnedFd, A>,
    /// Accumulated inbound bytes, framed by [`poll_message`](Self::poll_message).
    incoming: Vec<u8, A>,
    /// Received fds, consumed in order by `fd` args via [`take_fd`](Self::take_fd).
    in_fds: VecDeque<OwnedFd, A>,
    /// Next client id to hand out (ids `2..`; `1` is `wl_display`).
    next_id: ObjectId,
    /// Freed ids available for reuse.
    free_ids: Vec<ObjectId, A>,
    /// The allocator.
    alloc: A,
}

impl<A: std::alloc::Allocator + Clone> Connection<A> {
    /// Connects to `$WAYLAND_DISPLAY` (absolute, or under `$XDG_RUNTIME_DIR`).
    pub fn connect_in(alloc: A) -> std::io::Result<Self> {
        let path = socket_path().ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "no WAYLAND_DISPLAY / XDG_RUNTIME_DIR",
            )
        })?;
        Self::connect_path_in(&path, alloc)
    }

    /// Connects to an explicit socket path.
    pub fn connect_path_in(path: &Path, alloc: A) -> std::io::Result<Self> {
        let stream = std::os::unix::net::UnixStream::connect(path)?;
        // Non-blocking: reads are gated by `Runtime::select_readable`, so a recv on a
        // ready socket returns immediately and never stalls the runtime thread.
        stream.set_nonblocking(true)?;
        Ok(Self::from_socket_in(
            Socket::from_owned(OwnedFd::from(stream)),
            alloc,
        ))
    }

    /// Wraps an already-connected socket (the caller manages its blocking mode).
    pub fn from_socket_in(socket: Socket, alloc: A) -> Self {
        Self {
            socket,
            out: Vec::new_in(alloc.clone()),
            out_fds: Vec::new_in(alloc.clone()),
            incoming: Vec::new_in(alloc.clone()),
            in_fds: VecDeque::new_in(alloc.clone()),
            next_id: 2,
            free_ids: Vec::new_in(alloc.clone()),
            alloc,
        }
    }

    /// The socket fd — for `Runtime::select_readable` to wait on.
    pub fn as_fd(&self) -> BorrowedFd<'_> {
        self.socket.as_fd()
    }

    /// Allocates a fresh client object id (reusing a freed one when available).
    pub fn allocate_id(&mut self) -> ObjectId {
        self.free_ids.pop().unwrap_or_else(|| {
            let id = self.next_id;
            self.next_id += 1;
            id
        })
    }

    /// Returns an id to the free list (after the object is destroyed).
    pub fn free_id(&mut self, id: ObjectId) {
        self.free_ids.push(id);
    }

    /// Begins a request to `object` with `opcode`; push args, then [`Request::finish`].
    pub fn request(&mut self, object: ObjectId, opcode: u16) -> Request<'_, A> {
        let start = self.out.len();
        let start_fds = self.out_fds.len();
        self.out.extend_from_slice(&object.to_ne_bytes());
        self.out.extend_from_slice(&[0u8; 4]); // size|opcode patched by `finish`
        Request {
            conn: self,
            start,
            start_fds,
            opcode,
        }
    }

    /// Flushes queued bytes (and their fds) to the compositor. Backpressure (`WouldBlock`) is not
    /// fatal: the unsent remainder stays queued for the next flush — so a partial write neither
    /// re-sends already-sent bytes (corruption) nor tears the connection down. Drains `out` by what
    /// was actually written each call.
    pub fn flush(&mut self) -> std::io::Result<()> {
        while !self.out.is_empty() {
            // The queued fds ride the first `sendmsg` that carries any bytes; the compositor matches
            // them to messages in order. Cleared once sent so a follow-up write doesn't re-attach.
            let fds: Vec<BorrowedFd> = self.out_fds.iter().map(|fd| fd.as_fd()).collect();
            match default_runner_linux::send_with_fds(&self.socket, &self.out, &fds) {
                Ok(0) => return Err(std::io::Error::from(std::io::ErrorKind::WriteZero)),
                Ok(n) => {
                    self.out.drain(..n);
                    self.out_fds.clear();
                }
                // Socket buffer full: leave the remainder (and any not-yet-sent fds) queued.
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => return Ok(()),
                Err(error) => return Err(error),
            }
        }
        self.out_fds.clear();
        Ok(())
    }

    /// Reads one batch of bytes + fds off the socket into the inbound buffers (call when
    /// the socket is readable). Returns the byte count (`0` = compositor closed).
    pub fn fill(&mut self) -> std::io::Result<usize> {
        let mut buf = [0u8; READ_CHUNK];
        let mut fds: Vec<OwnedFd> = Vec::new();
        let n = default_runner_linux::recv_with_fds(&self.socket, &mut buf, &mut fds)?;
        self.incoming.extend_from_slice(&buf[..n]);
        self.in_fds.extend(fds);
        Ok(n)
    }

    /// Frames the next complete inbound message: `Ok(Some)` if one is fully buffered, `Ok(None)` if
    /// more bytes are needed, `Err` if the header is corrupt (`size < 8`, which would otherwise spin
    /// forever since the bytes are present but never consumable).
    pub fn poll_message(&mut self) -> std::io::Result<Option<RawMessage<A>>> {
        if self.incoming.len() < 8 {
            return Ok(None);
        }
        let object = u32::from_ne_bytes(self.incoming[0..4].try_into().unwrap());
        let word1 = u32::from_ne_bytes(self.incoming[4..8].try_into().unwrap());
        let size = (word1 >> 16) as usize;
        let opcode = (word1 & 0xFFFF) as u16;
        if size < 8 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "wire: message header size < 8 (stream desynced)",
            ));
        }
        if self.incoming.len() < size {
            return Ok(None);
        }
        let mut body = Vec::new_in(self.alloc.clone());
        body.extend_from_slice(&self.incoming[8..size]);
        self.incoming.drain(..size);
        Ok(Some(RawMessage {
            object,
            opcode,
            body,
        }))
    }

    /// Pops the next received fd — for an `fd` arg in the message currently being decoded.
    pub fn take_fd(&mut self) -> Option<OwnedFd> {
        self.in_fds.pop_front()
    }
}

/// A request being marshalled into the outgoing buffer; push typed args, then [`finish`](Self::finish).
pub struct Request<'a, A: std::alloc::Allocator + Clone> {
    conn: &'a mut Connection<A>,
    start: usize,
    start_fds: usize,
    opcode: u16,
}

impl<'a, A: std::alloc::Allocator + Clone> Request<'a, A> {
    /// A signed 32-bit `int` arg.
    pub fn int(self, value: i32) -> Self {
        self.conn.out.extend_from_slice(&value.to_ne_bytes());
        self
    }
    /// An unsigned 32-bit `uint` arg.
    pub fn uint(self, value: u32) -> Self {
        self.conn.out.extend_from_slice(&value.to_ne_bytes());
        self
    }
    /// A `fixed` arg as its raw signed 24.8 representation.
    pub fn fixed(self, raw: i32) -> Self {
        self.int(raw)
    }
    /// An `object` arg (`0` = null).
    pub fn object(self, id: ObjectId) -> Self {
        self.uint(id)
    }
    /// A `new_id` arg whose interface is known statically (the common case).
    pub fn new_id(self, id: ObjectId) -> Self {
        self.uint(id)
    }
    /// A generic `new_id` (interface + version + id) — only `wl_registry.bind` uses this.
    pub fn new_id_generic(self, interface: &str, version: u32, id: ObjectId) -> Self {
        self.string(interface).uint(version).uint(id)
    }
    /// A `string` arg (length incl. NUL, the bytes + NUL, padded to 4).
    pub fn string(self, value: &str) -> Self {
        let bytes = value.as_bytes();
        let len = bytes.len() + 1; // include the trailing NUL
        let conn = self.conn;
        conn.out.extend_from_slice(&(len as u32).to_ne_bytes());
        conn.out.extend_from_slice(bytes);
        conn.out.push(0);
        let pad = (4 - (len % 4)) % 4;
        conn.out.extend(std::iter::repeat_n(0u8, pad));
        Request {
            conn,
            start: self.start,
            start_fds: self.start_fds,
            opcode: self.opcode,
        }
    }
    /// A nullable `string` arg (`None` writes a zero length — the wire form of a null string).
    pub fn string_opt(self, value: Option<&str>) -> Self {
        match value {
            Some(text) => self.string(text),
            None => self.uint(0),
        }
    }
    /// An `array` arg (length, the bytes, padded to 4).
    pub fn array(self, value: &[u8]) -> Self {
        let conn = self.conn;
        conn.out
            .extend_from_slice(&(value.len() as u32).to_ne_bytes());
        conn.out.extend_from_slice(value);
        let pad = (4 - (value.len() % 4)) % 4;
        conn.out.extend(std::iter::repeat_n(0u8, pad));
        Request {
            conn,
            start: self.start,
            start_fds: self.start_fds,
            opcode: self.opcode,
        }
    }
    /// An `fd` arg — carried out-of-band via SCM_RIGHTS, no bytes in the message body.
    pub fn fd(self, fd: OwnedFd) -> Self {
        self.conn.out_fds.push(fd);
        self
    }
    /// Patches the message size into the header and finalizes the message.
    pub fn finish(self) {
        let total = (self.conn.out.len() - self.start) as u32;
        if total > 0xFFFF {
            self.conn.out.truncate(self.start);
            self.conn.out_fds.truncate(self.start_fds);
            return;
        }
        let header = (total << 16) | self.opcode as u32;
        self.conn.out[self.start + 4..self.start + 8].copy_from_slice(&header.to_ne_bytes());
    }
}

/// A framed inbound message: which object, which opcode, and the un-decoded arg bytes.
/// `fd` args are not in `body` — decode them via [`Connection::take_fd`].
pub struct RawMessage<A: std::alloc::Allocator + Clone> {
    pub object: ObjectId,
    pub opcode: u16,
    pub body: Vec<u8, A>,
}

/// Decodes the typed args out of a [`RawMessage`] body (the decoder knows the signature). Every read
/// is bounds-checked: a malformed/truncated body sets [`ok`](Self::ok) false (the methods return
/// defaults) instead of indexing out of bounds and panicking — generated `decode` checks `ok` and
/// returns `None`.
pub struct ArgReader<'a, A: std::alloc::Allocator + Clone> {
    body: &'a [u8],
    pos: usize,
    ok: bool,
    alloc: A,
}

impl<'a, A: std::alloc::Allocator + Clone> ArgReader<'a, A> {
    /// A reader over a message body.
    pub fn new(body: &'a [u8], alloc: A) -> Self {
        Self {
            body,
            pos: 0,
            ok: true,
            alloc,
        }
    }
    /// Whether every read so far stayed within the body.
    pub fn ok(&self) -> bool {
        self.ok
    }
    /// Advances over `n` bytes, or returns `None` (and flags `!ok`) if they run past the body.
    fn take(&mut self, n: usize) -> Option<&[u8]> {
        let end = self.pos.checked_add(n)?;
        if end > self.body.len() {
            self.ok = false;
            return None;
        }
        let slice = &self.body[self.pos..end];
        self.pos = end;
        Some(slice)
    }
    /// A signed 32-bit `int`.
    pub fn int(&mut self) -> i32 {
        self.take(4)
            .map_or(0, |b| i32::from_ne_bytes(b.try_into().unwrap()))
    }
    /// An unsigned 32-bit `uint`.
    pub fn uint(&mut self) -> u32 {
        self.take(4)
            .map_or(0, |b| u32::from_ne_bytes(b.try_into().unwrap()))
    }
    /// A `fixed` as its raw signed 24.8 representation.
    pub fn fixed(&mut self) -> i32 {
        self.int()
    }
    /// An `object` id (`0` = null).
    pub fn object(&mut self) -> ObjectId {
        self.uint()
    }
    /// A `new_id` id.
    pub fn new_id(&mut self) -> ObjectId {
        self.uint()
    }
    /// A `string` (the NUL and padding are consumed; `None` for a null string — or an overflow,
    /// which `ok` then reports).
    pub fn string(&mut self) -> Option<default_contract::String<A>> {
        let alloc = self.alloc.clone();
        let len = self.uint() as usize;
        if len == 0 {
            return None;
        }
        // `saturating_add` so a hostile `len` near `usize::MAX` (32-bit) can't overflow before the
        // bounds-check in `take` — keeps the "never panic, flag `ok`" contract on every target.
        let padded = self.take(len.saturating_add(3) & !3)?;
        Some(default_contract::String::from_str_in(
            &String::from_utf8_lossy(&padded[..len - 1]),
            alloc,
        ))
    }
    /// An `array` (the padding is consumed; empty on overflow, which `ok` reports).
    pub fn array(&mut self) -> Vec<u8, A> {
        let alloc = self.alloc.clone();
        let len = self.uint() as usize;
        self.take(len.saturating_add(3) & !3).map_or_else(
            || Vec::new_in(alloc.clone()),
            |padded| {
                let mut v = Vec::new_in(alloc.clone());
                v.extend_from_slice(&padded[..len]);
                v
            },
        )
    }
}

/// Converts an `f64` to Wayland's signed 24.8 fixed-point wire representation.
pub fn to_fixed(value: f64) -> i32 {
    (value * 256.0) as i32
}

/// Converts Wayland's signed 24.8 fixed-point to `f64`.
pub fn from_fixed(raw: i32) -> f64 {
    raw as f64 / 256.0
}

/// The binding generator, re-exported so a framework user can plug in any protocol XML from their
/// own crate: `mod my { default_wayland_wire::protocols!("my-ext.xml"); }`. Paths are relative to
/// the invoking crate; nothing is vendored into our tree or read from the system.
pub use default_wayland_scanner::protocols;

/// The interface bindings for the protocols this crate ships — one `pub mod` per interface
/// (`INTERFACE`/`VERSION`, a marshalling fn per request, an `Event` enum + `decode`), all on the wire
/// core above. Generated by [`protocols!`] at compile time from the vendored XML.
pub mod protocol {
    default_wayland_scanner::protocols!(
        "protocols/wayland.xml",
        "protocols/xdg-shell.xml",
        "protocols/linux-dmabuf-v1.xml",
        "protocols/viewporter.xml",
        "protocols/fractional-scale-v1.xml",
        "protocols/xdg-decoration-v1.xml",
        "protocols/xdg-activation-v1.xml",
        "protocols/cursor-shape-v1.xml",
        "protocols/pointer-constraints-v1.xml",
        "protocols/relative-pointer-v1.xml",
    );
}

/// `$WAYLAND_DISPLAY` resolved against `$XDG_RUNTIME_DIR` (absolute display paths win).
fn socket_path() -> Option<PathBuf> {
    let display = std::env::var_os("WAYLAND_DISPLAY")?;
    let display = Path::new(&display);
    if display.is_absolute() {
        Some(display.to_path_buf())
    } else {
        Some(Path::new(&std::env::var_os("XDG_RUNTIME_DIR")?).join(display))
    }
}
