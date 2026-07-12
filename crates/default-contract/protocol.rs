//! Small, allocation-free protocol state vocabulary shared across protocol crates.
//!
//! Concrete HTTP and PostgreSQL wire machines deliberately remain in their own
//! crates. These types describe only the progress facts that transport and
//! recovery policy need to exchange without coupling their complete event sets.

use std::time::{Duration, Instant};

/// How far one outbound protocol operation may have reached its peer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum DeliveryState {
    /// No operation capable of reaching the peer has started.
    #[default]
    NotStarted,
    /// An I/O operation has started, so bytes may have reached the peer.
    Started,
    /// The complete logical operation was delivered successfully.
    Complete,
}

impl DeliveryState {
    /// Whether retrying a non-replayable operation could duplicate peer-visible work.
    #[must_use]
    pub const fn may_have_reached_peer(self) -> bool {
        matches!(self, Self::Started | Self::Complete)
    }

    /// Whether the complete logical operation was delivered.
    #[must_use]
    pub const fn is_complete(self) -> bool {
        matches!(self, Self::Complete)
    }
}

/// What connection/session ownership may happen after an exchange.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum SessionDisposition {
    /// The synchronization boundary has been reached and the session may be reused.
    Reusable,
    /// The protocol owner must close/drop the session instead of pooling it.
    #[default]
    Close,
    /// Ownership has moved to another protocol (for example WebSocket).
    TakenOver,
}

impl SessionDisposition {
    #[must_use]
    pub const fn is_reusable(self) -> bool {
        matches!(self, Self::Reusable)
    }

    #[must_use]
    pub const fn must_close(self) -> bool {
        matches!(self, Self::Close)
    }

    #[must_use]
    pub const fn is_taken_over(self) -> bool {
        matches!(self, Self::TakenOver)
    }
}

/// Whether a scoped state machine can still make progress.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum TerminalState {
    #[default]
    Active,
    Complete,
    Failed,
}

impl TerminalState {
    #[must_use]
    pub const fn is_active(self) -> bool {
        matches!(self, Self::Active)
    }

    #[must_use]
    pub const fn is_complete(self) -> bool {
        matches!(self, Self::Complete)
    }

    #[must_use]
    pub const fn is_failed(self) -> bool {
        matches!(self, Self::Failed)
    }
}

/// An optional absolute monotonic deadline.
///
/// Protocol code derives this once from a duration budget and repeatedly asks for the remaining
/// time. Partial progress therefore cannot restart the original budget. The value is inline and
/// owns no timer or allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[must_use = "a deadline must be checked or passed to an operation"]
pub struct Deadline {
    instant: Option<Instant>,
}

impl Deadline {
    /// A disabled deadline.
    pub const NEVER: Self = Self { instant: None };

    /// Creates a deadline at an already selected monotonic instant.
    pub const fn at(instant: Instant) -> Self {
        Self {
            instant: Some(instant),
        }
    }

    /// Creates a deadline `duration` after `now`.
    ///
    /// An unrepresentably distant instant is equivalent to no practical deadline.
    pub fn after(now: Instant, duration: Duration) -> Self {
        Self {
            instant: now.checked_add(duration),
        }
    }

    /// Starts an optional duration budget at `now`.
    pub fn from_timeout(now: Instant, timeout: Option<Duration>) -> Self {
        timeout.map_or(Self::NEVER, |timeout| Self::after(now, timeout))
    }

    /// The selected absolute instant, or `None` when disabled.
    pub const fn instant(self) -> Option<Instant> {
        self.instant
    }

    /// Remaining duration. An expired deadline returns `Duration::ZERO`.
    pub fn remaining(self, now: Instant) -> Option<Duration> {
        self.instant
            .map(|instant| instant.saturating_duration_since(now))
    }

    /// Whether the deadline is enabled and has elapsed.
    pub fn is_expired(self, now: Instant) -> bool {
        self.instant.is_some_and(|instant| now >= instant)
    }

    /// The earlier of two enabled deadlines, preserving the enabled one if only one exists.
    pub fn earliest(self, other: Self) -> Self {
        match (self.instant, other.instant) {
            (Some(left), Some(right)) => Self::at(left.min(right)),
            (Some(instant), None) | (None, Some(instant)) => Self::at(instant),
            (None, None) => Self::NEVER,
        }
    }
}

/// Progress of one logical outbound operation.
///
/// The legal terminal edges are `Active -> Complete` and `Active -> Failed`.
/// Starting I/O while active changes delivery from `NotStarted` to `Started`.
/// Terminal states reject every later transition. The structure contains no
/// allocator, error payload, or transport handle.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
#[must_use = "write progress must be inspected or advanced"]
pub struct WriteProgress {
    delivery: DeliveryState,
    terminal: TerminalState,
}

impl WriteProgress {
    pub const fn new() -> Self {
        Self {
            delivery: DeliveryState::NotStarted,
            terminal: TerminalState::Active,
        }
    }

    #[must_use]
    pub const fn delivery(self) -> DeliveryState {
        self.delivery
    }

    #[must_use]
    pub const fn terminal_state(self) -> TerminalState {
        self.terminal
    }

    /// Records that an operation which may partially reach the peer is about to run.
    /// Repeated calls while active are allowed for short writes.
    ///
    /// Returns `false` without mutation after completion or failure.
    #[must_use]
    pub fn begin_io(&mut self) -> bool {
        if !self.terminal.is_active() {
            return false;
        }
        self.delivery = DeliveryState::Started;
        true
    }

    /// Commits successful completion, including a valid zero-byte operation.
    /// Returns `false` without mutation if already terminal.
    #[must_use]
    pub fn complete(&mut self) -> bool {
        if !self.terminal.is_active() {
            return false;
        }
        self.delivery = DeliveryState::Complete;
        self.terminal = TerminalState::Complete;
        true
    }

    /// Makes the operation terminal while retaining its delivery evidence.
    /// Returns `false` without mutation if already terminal.
    #[must_use]
    pub fn fail(&mut self) -> bool {
        if !self.terminal.is_active() {
            return false;
        }
        self.terminal = TerminalState::Failed;
        true
    }
}
