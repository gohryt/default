//! Crate error type.
//!
//! Hot-path variants carry codes or static text, not heap-built strings. Format human bodies
//! into a caller allocator (`format_in!(arena, "{err}")`).

use std::fmt;

/// Why an HTTP/1.x message failed to parse (request or response).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ParseError {
    /// `httparse` rejected the bytes (generic).
    Malformed,
    /// Token / header name invalid.
    Token,
    /// Newline / line ending invalid.
    NewLine,
    /// Status / version invalid.
    Status,
    /// Too many headers for the fixed storage.
    TooManyHeaders,
    /// Missing status code on a response.
    MissingStatus,
    /// Too many informational responses arrived before a final response.
    TooManyInformational,
    /// Missing or unknown method on a request.
    UnknownMethod,
    /// Missing request target.
    MissingTarget,
    /// HTTP/1.1 request omitted its required `Host` field.
    MissingHost,
    /// More than one `Host` field makes request routing ambiguous.
    MultipleHost,
    /// Response or request head exceeded the buffer cap.
    HeadTooLarge,
    /// A single header line exceeded the line buffer.
    LineTooLarge,
    /// Invalid `Content-Length` value.
    InvalidContentLength,
    /// Multiple `Content-Length` headers (or disagreeing values).
    MultipleContentLength,
    /// `Transfer-Encoding` is unsupported, duplicated, or conflicts with `Content-Length`.
    TransferEncoding,
    /// Declared body larger than configured max.
    BodyTooLarge,
    /// Chunked framing invalid.
    InvalidChunk,
}

impl ParseError {
    fn as_str(self) -> &'static str {
        match self {
            Self::Malformed => "malformed HTTP message",
            Self::Token => "invalid HTTP token",
            Self::NewLine => "invalid HTTP newline",
            Self::Status => "invalid HTTP status line",
            Self::TooManyHeaders => "too many HTTP headers",
            Self::MissingStatus => "missing status code",
            Self::TooManyInformational => "too many informational HTTP responses",
            Self::UnknownMethod => "unknown or missing method",
            Self::MissingTarget => "missing request target",
            Self::MissingHost => "HTTP/1.1 request is missing Host",
            Self::MultipleHost => "multiple Host headers",
            Self::HeadTooLarge => "HTTP head too large",
            Self::LineTooLarge => "HTTP line too large",
            Self::InvalidContentLength => "invalid Content-Length",
            Self::MultipleContentLength => "multiple Content-Length headers",
            Self::TransferEncoding => "unsupported or conflicting Transfer-Encoding",
            Self::BodyTooLarge => "request body too large",
            Self::InvalidChunk => "invalid chunked body",
        }
    }
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// TLS handshake / name validation failure (no owned strings).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum TlsError {
    /// HTTPS/WSS was requested without an explicitly supplied TLS configuration.
    Disabled,
    /// Host could not be used as a server name.
    InvalidServerName,
    /// Handshake or session setup failed.
    Handshake,
}

impl TlsError {
    fn as_str(self) -> &'static str {
        match self {
            Self::Disabled => "TLS is not configured for this client",
            Self::InvalidServerName => "invalid TLS server name",
            Self::Handshake => "TLS handshake failed",
        }
    }
}

impl fmt::Display for TlsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Why an outgoing header field was rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum HeaderError {
    /// The field name is empty or contains a byte outside the HTTP token grammar.
    InvalidName,
    /// The field value contains CR, LF, DEL, or another forbidden control byte.
    InvalidValue,
    /// The selected allocator could not grow header storage.
    AllocationFailed,
}

impl fmt::Display for HeaderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::InvalidName => "invalid HTTP header name",
            Self::InvalidValue => "invalid HTTP header value",
            Self::AllocationFailed => "HTTP header allocation failed",
        })
    }
}

impl std::error::Error for HeaderError {}

/// Why a server response transition was rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ResponseError {
    /// A final response, streaming body, failure, or takeover already committed the exchange.
    AlreadyCommitted,
    /// HTTP status codes must contain exactly three decimal digits.
    InvalidStatus,
    /// This request method or response status cannot carry a body.
    BodyNotAllowed,
    /// Framing headers are owned by the response state machine.
    FramingHeader,
    /// A fixed-length body was overrun or finished before every declared byte was written.
    ContentLengthMismatch,
    /// Protocol takeover requires the complete HTTP request body to be consumed first.
    RequestBodyIncomplete,
    /// A successful handler returned without committing or explicitly aborting its response.
    NotCommitted,
}

impl fmt::Display for ResponseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::AlreadyCommitted => "HTTP response is already committed",
            Self::InvalidStatus => "invalid HTTP response status",
            Self::BodyNotAllowed => "HTTP response cannot carry a body",
            Self::FramingHeader => "HTTP response framing headers are state-machine owned",
            Self::ContentLengthMismatch => {
                "HTTP response body length does not match Content-Length"
            }
            Self::RequestBodyIncomplete => {
                "HTTP request body is incomplete and the connection cannot be taken over"
            }
            Self::NotCommitted => "HTTP handler returned without committing a response",
        })
    }
}

impl std::error::Error for ResponseError {}

/// Why a client request transition was rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum RequestError {
    /// The request has already completed, failed, or moved on to its response.
    AlreadyCommitted,
    /// Framing headers are generated by the request state machine.
    FramingHeader,
    /// A buffered body was configured before selecting a streaming writer.
    BodyAlreadySet,
    /// A fixed-length body was overrun or finished before every declared byte was written.
    ContentLengthMismatch,
}

/// The absolute server/client budget that elapsed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum TimeoutPhase {
    /// Client-side hostname resolution did not complete in time.
    Resolve,
    /// Client-side TCP connection establishment did not complete in time.
    Connect,
    /// Client-side TLS negotiation did not complete in time.
    TlsHandshake,
    /// One client request-head or request-body write operation did not complete in time.
    RequestWrite,
    /// A final client response head did not arrive in time.
    ResponseHead,
    /// One client response-body operation did not reach its requested boundary in time.
    ResponseBody,
    /// One client Server-Sent Events operation did not reach its requested boundary in time.
    SseRead,
    /// One client WebSocket read operation did not complete in time.
    WebSocketRead,
    /// One client WebSocket write operation did not complete in time.
    WebSocketWrite,
    /// A complete request head did not arrive in time.
    RequestHead,
    /// An idle keep-alive connection did not start another request in time.
    KeepAlive,
    /// The complete request body did not reach its framing boundary in time.
    RequestBody,
    /// Application handler work exceeded its configured budget.
    Handler,
    /// One complete response write operation did not finish in time.
    ResponseWrite,
}

impl fmt::Display for TimeoutPhase {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Resolve => "HTTP client resolve deadline elapsed",
            Self::Connect => "HTTP client connect deadline elapsed",
            Self::TlsHandshake => "HTTP client TLS-handshake deadline elapsed",
            Self::RequestWrite => "HTTP client request-write deadline elapsed",
            Self::ResponseHead => "HTTP client response-head deadline elapsed",
            Self::ResponseBody => "HTTP client response-body deadline elapsed",
            Self::SseRead => "HTTP client SSE-read deadline elapsed",
            Self::WebSocketRead => "HTTP client WebSocket-read deadline elapsed",
            Self::WebSocketWrite => "HTTP client WebSocket-write deadline elapsed",
            Self::RequestHead => "HTTP request-head deadline elapsed",
            Self::KeepAlive => "HTTP keep-alive deadline elapsed",
            Self::RequestBody => "HTTP request-body deadline elapsed",
            Self::Handler => "HTTP handler deadline elapsed",
            Self::ResponseWrite => "HTTP response-write deadline elapsed",
        })
    }
}

impl std::error::Error for TimeoutPhase {}

impl fmt::Display for RequestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::AlreadyCommitted => "HTTP request is already committed",
            Self::FramingHeader => "HTTP request framing headers are state-machine owned",
            Self::BodyAlreadySet => {
                "a buffered HTTP request body cannot be combined with a streaming writer"
            }
            Self::ContentLengthMismatch => "HTTP request body length does not match Content-Length",
        })
    }
}

impl std::error::Error for RequestError {}

/// Why an SSE stream or field was rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SseError {
    /// A response does not declare `text/event-stream`.
    InvalidContentType,
    /// An event name or ID contains a forbidden line break/NUL byte.
    InvalidField,
}

impl fmt::Display for SseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::InvalidContentType => "response is not a text/event-stream",
            Self::InvalidField => "invalid Server-Sent Event field",
        })
    }
}

impl std::error::Error for SseError {}

/// Why a WebSocket handshake or frame transition failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum WebSocketError {
    /// Required request/response handshake fields are missing, duplicated, or inconsistent.
    Handshake,
    /// The peer did not offer RFC 6455 version 13.
    UnsupportedVersion,
    /// An extension was requested or selected before its codec is implemented.
    UnsupportedExtension,
    /// The server's `Sec-WebSocket-Accept` does not prove the client nonce.
    InvalidAccept,
    /// A frame opcode, reserved bit, length encoding, or fragmentation transition is invalid.
    InvalidFrame,
    /// A client frame was unmasked or a server frame was masked.
    InvalidMask,
    /// A text message is not valid UTF-8 across all of its fragments.
    InvalidUtf8,
    /// A close payload has an invalid length, status code, or UTF-8 reason.
    InvalidClose,
    /// Owned aggregation or the RFC wire length exceeds its explicit bound.
    MessageTooLarge,
    /// A control frame cannot fit atomically in the supplied lending output slice.
    OutputTooSmall,
    /// The close handshake started, completed, or a prior protocol error poisoned the session.
    Closed,
    /// The caller-provided client entropy capability failed.
    Entropy,
}

impl fmt::Display for WebSocketError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Handshake => "invalid WebSocket handshake",
            Self::UnsupportedVersion => "unsupported WebSocket version",
            Self::UnsupportedExtension => "unsupported WebSocket extension",
            Self::InvalidAccept => "invalid WebSocket accept proof",
            Self::InvalidFrame => "invalid WebSocket frame",
            Self::InvalidMask => "invalid WebSocket masking direction",
            Self::InvalidUtf8 => "invalid WebSocket UTF-8 payload",
            Self::InvalidClose => "invalid WebSocket close payload",
            Self::MessageTooLarge => "WebSocket message exceeds configured limit",
            Self::OutputTooSmall => "WebSocket output buffer is too small",
            Self::Closed => "WebSocket session is closing or closed",
            Self::Entropy => "WebSocket entropy source failed",
        })
    }
}

impl std::error::Error for WebSocketError {}

/// Anything that can go wrong issuing a request or reading a response.
#[derive(Debug)]
#[non_exhaustive]
pub enum HttpError {
    /// A JSON serialization/deserialization error.
    Json,
    /// A socket / DNS / TLS-transport IO error.
    System(std::io::Error),
    /// The request URL could not be parsed, or lacks a host/port/address.
    InvalidUrl,
    /// The URL scheme is not `http`/`https`/`ws`/`wss`.
    UnsupportedScheme,
    /// The response or request could not be parsed as HTTP/1.x.
    Parse(ParseError),
    /// The peer closed the connection before a complete response arrived.
    UnexpectedEof,
    /// A TLS handshake / session error.
    Tls(TlsError),
    /// A configured body/event memory budget was exceeded.
    BodyTooLarge,
    /// An outgoing header field is unsafe or malformed.
    Header(HeaderError),
    /// A client request state/framing transition is invalid.
    Request(RequestError),
    /// A Server-Sent Events stream or field is invalid.
    Sse(SseError),
    /// A WebSocket handshake or frame is invalid.
    WebSocket(WebSocketError),
    /// A server response state/framing transition is invalid.
    Response(ResponseError),
    /// An absolute operation budget elapsed.
    Timeout(TimeoutPhase),
    /// The selected allocator could not grow a protocol buffer.
    AllocationFailed,
}

/// A `Result` whose error is [`HttpError`].
pub type Result<T> = std::result::Result<T, HttpError>;

impl fmt::Display for HttpError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::System(error) => write!(formatter, "IO error: {error}"),
            Self::InvalidUrl => write!(formatter, "invalid URL"),
            Self::UnsupportedScheme => write!(formatter, "unsupported URL scheme"),
            Self::Parse(why) => write!(formatter, "malformed HTTP: {why}"),
            Self::UnexpectedEof => {
                write!(formatter, "connection closed before the response completed")
            }
            Self::Tls(why) => write!(formatter, "TLS error: {why}"),
            Self::Json => write!(formatter, "JSON error"),
            Self::BodyTooLarge => write!(formatter, "HTTP body or event exceeds configured limit"),
            Self::Header(why) => write!(formatter, "invalid outgoing HTTP header: {why}"),
            Self::Request(why) => write!(formatter, "invalid HTTP request transition: {why}"),
            Self::Sse(why) => write!(formatter, "invalid Server-Sent Events stream: {why}"),
            Self::WebSocket(why) => write!(formatter, "WebSocket error: {why}"),
            Self::Response(why) => write!(formatter, "invalid HTTP response transition: {why}"),
            Self::Timeout(phase) => write!(formatter, "{phase}"),
            Self::AllocationFailed => write!(formatter, "HTTP buffer allocation failed"),
        }
    }
}

impl std::error::Error for HttpError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::System(error) => Some(error),
            Self::Header(error) => Some(error),
            Self::Request(error) => Some(error),
            Self::Sse(error) => Some(error),
            Self::WebSocket(error) => Some(error),
            Self::Response(error) => Some(error),
            _ => None,
        }
    }
}

impl From<std::io::Error> for HttpError {
    fn from(error: std::io::Error) -> Self {
        if let Some(phase) = crate::deadline::timeout_phase(&error) {
            Self::Timeout(phase)
        } else {
            Self::System(error)
        }
    }
}

impl From<HeaderError> for HttpError {
    fn from(error: HeaderError) -> Self {
        match error {
            HeaderError::AllocationFailed => Self::AllocationFailed,
            other => Self::Header(other),
        }
    }
}

impl From<ResponseError> for HttpError {
    fn from(error: ResponseError) -> Self {
        Self::Response(error)
    }
}

impl From<RequestError> for HttpError {
    fn from(error: RequestError) -> Self {
        Self::Request(error)
    }
}

impl From<SseError> for HttpError {
    fn from(error: SseError) -> Self {
        Self::Sse(error)
    }
}

impl From<WebSocketError> for HttpError {
    fn from(error: WebSocketError) -> Self {
        Self::WebSocket(error)
    }
}

impl From<default_url::UrlError> for HttpError {
    fn from(_error: default_url::UrlError) -> Self {
        Self::InvalidUrl
    }
}

impl From<httparse::Error> for HttpError {
    fn from(error: httparse::Error) -> Self {
        Self::Parse(match error {
            httparse::Error::HeaderName | httparse::Error::HeaderValue | httparse::Error::Token => {
                ParseError::Token
            }
            httparse::Error::NewLine => ParseError::NewLine,
            httparse::Error::TooManyHeaders => ParseError::TooManyHeaders,
            httparse::Error::Status | httparse::Error::Version => ParseError::Status,
        })
    }
}
