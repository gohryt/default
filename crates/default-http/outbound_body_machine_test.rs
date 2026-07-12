use super::*;

#[test]
fn fixed_length_is_validated_before_progress_is_committed() {
    let mut body = OutboundBodyMachine::fixed(5);
    assert_eq!(
        body.validate_write(6),
        Err(OutboundBodyError::ContentLengthMismatch)
    );
    assert_eq!(body.remaining(), Some(5));

    let first = body.validate_write(2).unwrap();
    body.commit_write(first);
    assert_eq!(body.remaining(), Some(3));
    assert_eq!(body.finish(), Err(OutboundBodyError::ContentLengthMismatch));

    let rest = body.validate_write(3).unwrap();
    body.commit_write(rest);
    assert_eq!(body.finish(), Ok(()));
    assert_eq!(
        body.validate_write(1),
        Err(OutboundBodyError::AlreadyComplete)
    );
}

#[test]
fn chunked_body_needs_explicit_completion() {
    let mut body = OutboundBodyMachine::chunked();
    assert_eq!(body.remaining(), None);
    let length = body.validate_write(12).unwrap();
    body.commit_write(length);
    assert_eq!(body.finish(), Ok(()));
}
