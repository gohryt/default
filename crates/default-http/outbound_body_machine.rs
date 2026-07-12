//! Direction-neutral outbound HTTP body transitions.
//!
//! Request and response owners apply their own HTTP classification and error types around this
//! small machine. It owns only the byte-count/chunk completion invariant.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OutboundBodyPhase {
    Fixed { remaining: u64 },
    Chunked,
    Complete,
    Failed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OutboundBodyError {
    AlreadyComplete,
    ContentLengthMismatch,
}

/// State for one encoded outbound HTTP body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct OutboundBodyMachine {
    phase: OutboundBodyPhase,
}

impl OutboundBodyMachine {
    pub(crate) const fn fixed(content_length: u64) -> Self {
        Self {
            phase: OutboundBodyPhase::Fixed {
                remaining: content_length,
            },
        }
    }

    pub(crate) const fn chunked() -> Self {
        Self {
            phase: OutboundBodyPhase::Chunked,
        }
    }

    pub(crate) const fn remaining(self) -> Option<u64> {
        match self.phase {
            OutboundBodyPhase::Fixed { remaining } => Some(remaining),
            OutboundBodyPhase::Chunked
            | OutboundBodyPhase::Complete
            | OutboundBodyPhase::Failed => None,
        }
    }

    pub(crate) fn validate_write(self, length: usize) -> Result<u64, OutboundBodyError> {
        let length = u64::try_from(length).map_err(|_| OutboundBodyError::ContentLengthMismatch)?;
        match self.phase {
            OutboundBodyPhase::Fixed { remaining } if length <= remaining => Ok(length),
            OutboundBodyPhase::Fixed { .. } => Err(OutboundBodyError::ContentLengthMismatch),
            OutboundBodyPhase::Chunked => Ok(length),
            OutboundBodyPhase::Complete | OutboundBodyPhase::Failed => {
                Err(OutboundBodyError::AlreadyComplete)
            }
        }
    }

    pub(crate) fn commit_write(&mut self, length: u64) {
        match &mut self.phase {
            OutboundBodyPhase::Fixed { remaining } => {
                debug_assert!(length <= *remaining);
                *remaining -= length;
            }
            OutboundBodyPhase::Chunked => {}
            OutboundBodyPhase::Complete | OutboundBodyPhase::Failed => {
                debug_assert!(false, "a terminal outbound body cannot accept bytes");
            }
        }
    }

    pub(crate) fn finish(&mut self) -> Result<(), OutboundBodyError> {
        match self.phase {
            OutboundBodyPhase::Fixed { remaining: 0 } | OutboundBodyPhase::Chunked => {
                self.phase = OutboundBodyPhase::Complete;
                Ok(())
            }
            OutboundBodyPhase::Fixed { .. } => Err(OutboundBodyError::ContentLengthMismatch),
            OutboundBodyPhase::Complete | OutboundBodyPhase::Failed => {
                Err(OutboundBodyError::AlreadyComplete)
            }
        }
    }

    pub(crate) fn fail(&mut self) {
        if !matches!(
            self.phase,
            OutboundBodyPhase::Complete | OutboundBodyPhase::Failed
        ) {
            self.phase = OutboundBodyPhase::Failed;
        }
    }
}

#[cfg(test)]
#[path = "outbound_body_machine_test.rs"]
mod outbound_body_machine_test;
