//! Buffered socket I/O generic over a [`Network`](crate::Network) implementation.

use std::io::{Error, ErrorKind, Result};

use crate::{Network, TerminalState, WriteProgress};

/// A buffered reader over any socket type supported by `network`.
#[must_use = "a socket reader does nothing until it is read"]
pub struct SocketReader<'a, Socket> {
    network: &'a dyn Network<Socket>,
    socket: &'a Socket,
    buf: &'a mut [u8],
    filled: usize,
    cursor: usize,
}

impl<'a, Socket> SocketReader<'a, Socket> {
    /// Creates a reader receiving into the caller-provided `buf`.
    pub fn new(network: &'a dyn Network<Socket>, socket: &'a Socket, buf: &'a mut [u8]) -> Self {
        Self {
            network,
            socket,
            buf,
            filled: 0,
            cursor: 0,
        }
    }

    /// Returns `(filled, cursor)` so a short-lived reader can preserve read-ahead.
    #[must_use]
    pub const fn state(&self) -> (usize, usize) {
        (self.filled, self.cursor)
    }

    /// Restores state previously returned by [`state`](Self::state).
    ///
    /// Panics if the state cannot describe this reader's backing buffer.
    pub fn restore_state(&mut self, filled: usize, cursor: usize) {
        assert!(
            cursor <= filled,
            "socket reader cursor exceeds filled bytes"
        );
        assert!(
            filled <= self.buf.len(),
            "socket reader state exceeds buffer"
        );
        self.filled = filled;
        self.cursor = cursor;
    }

    /// Every received-but-unconsumed byte, contiguous.
    #[must_use]
    pub fn buffered(&self) -> &[u8] {
        &self.buf[self.cursor..self.filled]
    }

    /// Whether unconsumed bytes fill the complete backing buffer.
    #[must_use]
    pub const fn is_full(&self) -> bool {
        self.filled - self.cursor == self.buf.len()
    }

    /// The backing buffer's length.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.buf.len()
    }

    /// Marks the first `n` buffered bytes consumed.
    pub fn consume(&mut self, n: usize) {
        self.cursor = (self.cursor + n).min(self.filled);
    }

    /// Receives more bytes onto the buffer.
    pub fn fill(&mut self) -> Result<usize> {
        if self.cursor > 0 {
            self.buf.copy_within(self.cursor..self.filled, 0);
            self.filled -= self.cursor;
            self.cursor = 0;
        }
        if self.filled == self.buf.len() {
            return Err(Error::from(ErrorKind::InvalidData));
        }
        let n = self
            .network
            .recv(self.socket, &mut self.buf[self.filled..])?;
        if n > self.buf.len() - self.filled {
            return Err(Error::from(ErrorKind::InvalidData));
        }
        self.filled += n;
        Ok(n)
    }

    /// Reads up to `out.len()` bytes.
    pub fn read(&mut self, out: &mut [u8]) -> Result<usize> {
        if self.cursor == self.filled {
            self.cursor = 0;
            self.filled = 0;
            let n = self.network.recv(self.socket, out)?;
            return if n <= out.len() {
                Ok(n)
            } else {
                Err(Error::from(ErrorKind::InvalidData))
            };
        }
        let available = &self.buf[self.cursor..self.filled];
        let n = available.len().min(out.len());
        out[..n].copy_from_slice(&available[..n]);
        self.cursor += n;
        Ok(n)
    }

    /// Reads exactly `out.len()` bytes or reports `UnexpectedEof`.
    pub fn read_exact(&mut self, mut out: &mut [u8]) -> Result<()> {
        while !out.is_empty() {
            let n = self.read(out)?;
            if n == 0 {
                return Err(Error::from(ErrorKind::UnexpectedEof));
            }
            out = &mut out[n..];
        }
        Ok(())
    }
}

/// A buffered writer over any socket type supported by `network`.
///
/// The writer performs no allocation and never writes from `Drop`. Its
/// [`progress`](Self::progress) describes the current logical batch: buffering
/// alone is `NotStarted`; the first transport call is `Started`; a successful
/// explicit [`flush`](Self::flush) is `Complete`; any transport failure is
/// terminal `Failed`. Writing after a completed batch starts a new batch.
#[must_use = "buffered socket writes are lost unless the writer is flushed"]
pub struct SocketWriter<'a, Socket> {
    network: &'a dyn Network<Socket>,
    socket: &'a Socket,
    buf: &'a mut [u8],
    filled: usize,
    progress: WriteProgress,
}

impl<'a, Socket> SocketWriter<'a, Socket> {
    /// Creates a writer buffering into caller-owned storage.
    pub fn new(network: &'a dyn Network<Socket>, socket: &'a Socket, buf: &'a mut [u8]) -> Self {
        assert!(!buf.is_empty(), "SocketWriter buffer cannot be empty");
        Self {
            network,
            socket,
            buf,
            filled: 0,
            progress: WriteProgress::new(),
        }
    }

    /// Progress of the current logical batch.
    pub const fn progress(&self) -> WriteProgress {
        self.progress
    }

    /// Bytes accepted into the caller-owned buffer but not yet sent.
    #[must_use]
    pub const fn buffered_len(&self) -> usize {
        self.filled
    }

    fn prepare_write(&mut self) -> Result<()> {
        match self.progress.terminal_state() {
            TerminalState::Active => Ok(()),
            TerminalState::Complete => {
                self.progress = WriteProgress::new();
                Ok(())
            }
            TerminalState::Failed => Err(Error::from(ErrorKind::BrokenPipe)),
        }
    }

    fn fail(&mut self, error: Error) -> Error {
        let transitioned = self.progress.fail();
        debug_assert!(transitioned, "only an active writer can fail");
        error
    }

    fn send_direct(&mut self, data: &[u8]) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        let transitioned = self.progress.begin_io();
        debug_assert!(transitioned, "only an active writer can start I/O");
        let mut written = 0;
        while written < data.len() {
            let remaining = data.len() - written;
            let n = self
                .network
                .send(self.socket, &data[written..])
                .map_err(|error| self.fail(error))?;
            if n == 0 {
                return Err(self.fail(Error::from(ErrorKind::WriteZero)));
            }
            if n > remaining {
                return Err(self.fail(Error::from(ErrorKind::InvalidData)));
            }
            written += n;
        }
        Ok(())
    }

    fn flush_buffer(&mut self) -> Result<()> {
        let filled = self.filled;
        if filled == 0 {
            return Ok(());
        }
        let transitioned = self.progress.begin_io();
        debug_assert!(transitioned, "only an active writer can start I/O");
        let mut written = 0;
        while written < filled {
            let remaining = filled - written;
            match self.network.send(self.socket, &self.buf[written..filled]) {
                Ok(0) => {
                    self.buf.copy_within(written..filled, 0);
                    self.filled = remaining;
                    return Err(self.fail(Error::from(ErrorKind::WriteZero)));
                }
                Ok(n) if n <= remaining => written += n,
                Ok(_) => {
                    self.buf.copy_within(written..filled, 0);
                    self.filled = remaining;
                    return Err(self.fail(Error::from(ErrorKind::InvalidData)));
                }
                Err(error) => {
                    self.buf.copy_within(written..filled, 0);
                    self.filled = remaining;
                    return Err(self.fail(error));
                }
            }
        }
        self.filled = 0;
        Ok(())
    }

    /// Buffers `data`, sending complete buffer-sized spans as needed.
    ///
    /// On an error, [`progress`](Self::progress) is terminal `Failed`; a later
    /// call cannot accidentally resend the prefix already accepted by the peer.
    pub fn write(&mut self, data: &[u8]) -> Result<usize> {
        if data.is_empty() {
            return Ok(0);
        }
        self.prepare_write()?;
        let buffered = self
            .filled
            .checked_add(data.len())
            .ok_or_else(|| Error::from(ErrorKind::InvalidInput))?;
        if buffered >= self.buf.len() {
            self.flush_buffer()?;
            if data.len() >= self.buf.len() {
                self.send_direct(data)?;
                return Ok(data.len());
            }
        }
        let end = self.filled + data.len();
        self.buf[self.filled..end].copy_from_slice(data);
        self.filled = end;
        Ok(data.len())
    }

    /// Sends every buffered byte and commits this logical batch.
    ///
    /// Calling `flush` again is idempotent. A subsequent non-empty `write`
    /// starts a fresh batch with `NotStarted` delivery.
    pub fn flush(&mut self) -> Result<()> {
        match self.progress.terminal_state() {
            TerminalState::Complete => return Ok(()),
            TerminalState::Failed => return Err(Error::from(ErrorKind::BrokenPipe)),
            TerminalState::Active => {}
        }
        self.flush_buffer()?;
        let transitioned = self.progress.complete();
        debug_assert!(transitioned, "only an active writer can complete");
        Ok(())
    }
}
