//! Shared server buffer and timeout defaults.

use std::time::Duration;

pub(crate) const INITIAL_HEAD_BUFFER: usize = 4 * 1024;
pub(crate) const HEAD_BUFFER: usize = 16 * 1024;
pub(crate) const MAX_HEADERS: usize = 96;
pub(crate) const DEFAULT_MAX_BODY: usize = 8 * 1024 * 1024;
pub(crate) const DEFAULT_REQUEST_ARENA_RETAIN: usize = 8 * 1024;
pub(crate) const DEFAULT_REQUEST_HEAD_TIMEOUT: Duration = Duration::from_secs(10);
pub(crate) const DEFAULT_KEEP_ALIVE_TIMEOUT: Duration = Duration::from_secs(30);
pub(crate) const DEFAULT_REQUEST_BODY_TIMEOUT: Duration = Duration::from_secs(30);
pub(crate) const DEFAULT_RESPONSE_WRITE_TIMEOUT: Duration = Duration::from_secs(30);
pub(crate) const DEFAULT_HANDLER_TIMEOUT: Duration = Duration::from_secs(30);
pub(crate) const DEFAULT_MAX_REQUESTS_PER_CONNECTION: usize = 100_000;
pub(crate) const CHUNK_LINE_MAX: usize = 128;
pub(crate) const TRAILER_LINE_MAX: usize = 8 * 1024;
pub(crate) const TRAILERS_MAX: usize = HEAD_BUFFER;
pub(crate) const RESPONSE_HEAD_MAX: usize = 2048;
