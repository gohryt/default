use std::{
    alloc::{AllocError, Allocator, Layout},
    cell::RefCell,
    ptr::NonNull,
    rc::Rc,
};

use crate::{
    Deadline, DeliveryState, FrameId, FrameLifecycle, FrameRegistration, SessionDisposition,
    String as AllocString, TerminalState, WriteProgress, stack_pool_budget,
};

#[derive(Clone, Copy)]
struct FailingAllocator;

unsafe impl Allocator for FailingAllocator {
    fn allocate(&self, _layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        Err(AllocError)
    }

    unsafe fn deallocate(&self, _ptr: NonNull<u8>, _layout: Layout) {}
}

const MIN: usize = 8 * 1024 * 1024;
const MAX: usize = 256 * 1024 * 1024;

struct RecordingLifecycle(Rc<RefCell<Vec<FrameId>>>);

impl FrameLifecycle for RecordingLifecycle {
    fn detach_frame(&self, frame: FrameId) {
        self.0.borrow_mut().push(frame);
    }
}

#[test]
fn write_progress_allows_only_active_terminal_transitions() {
    let mut delivered = WriteProgress::new();
    assert_eq!(delivered.delivery(), DeliveryState::NotStarted);
    assert_eq!(delivered.terminal_state(), TerminalState::Active);
    assert!(delivered.begin_io());
    assert!(
        delivered.begin_io(),
        "short writes keep the operation active"
    );
    assert_eq!(delivered.delivery(), DeliveryState::Started);
    assert!(delivered.complete());
    assert_eq!(delivered.delivery(), DeliveryState::Complete);
    assert_eq!(delivered.terminal_state(), TerminalState::Complete);
    assert!(!delivered.begin_io());
    assert!(!delivered.fail());

    let mut validation_failure = WriteProgress::new();
    assert!(validation_failure.fail());
    assert_eq!(validation_failure.delivery(), DeliveryState::NotStarted);
    assert_eq!(validation_failure.terminal_state(), TerminalState::Failed);
    assert!(!validation_failure.complete());
}

#[test]
fn shared_protocol_vocabulary_has_conservative_defaults() {
    assert!(!DeliveryState::NotStarted.may_have_reached_peer());
    assert!(DeliveryState::Started.may_have_reached_peer());
    assert!(DeliveryState::Complete.may_have_reached_peer());
    assert!(DeliveryState::Complete.is_complete());

    assert!(SessionDisposition::default().must_close());
    assert!(SessionDisposition::Reusable.is_reusable());
    assert!(SessionDisposition::TakenOver.is_taken_over());
    assert!(TerminalState::default().is_active());
}

#[test]
fn deadlines_preserve_one_absolute_budget_across_partial_progress() {
    use std::time::{Duration, Instant};

    let start = Instant::now();
    let deadline = Deadline::after(start, Duration::from_secs(10));
    assert_eq!(deadline.remaining(start), Some(Duration::from_secs(10)));
    assert_eq!(
        deadline.remaining(start + Duration::from_secs(4)),
        Some(Duration::from_secs(6))
    );
    assert!(deadline.is_expired(start + Duration::from_secs(10)));
    assert_eq!(
        deadline.remaining(start + Duration::from_secs(11)),
        Some(Duration::ZERO)
    );

    let earlier = Deadline::after(start, Duration::from_secs(3));
    assert_eq!(deadline.earliest(earlier).instant(), earlier.instant());
    assert_eq!(deadline.earliest(Deadline::NEVER), deadline);
}

#[test]
fn frame_registration_detaches_exactly_once_on_drop_or_explicit_detach() {
    let detached = Rc::new(RefCell::new(Vec::new()));
    let lifecycle = Rc::new(RecordingLifecycle(detached.clone()));

    drop(FrameRegistration::new(FrameId(7), &lifecycle));
    assert_eq!(&*detached.borrow(), &[FrameId(7)]);

    let id = FrameRegistration::new(FrameId(9), &lifecycle).detach();
    assert_eq!(id, FrameId(9));
    assert_eq!(&*detached.borrow(), &[FrameId(7), FrameId(9)]);
}

#[test]
fn joined_frame_registration_does_not_detach() {
    let detached = Rc::new(RefCell::new(Vec::new()));
    let lifecycle = Rc::new(RecordingLifecycle(detached.clone()));
    let mut registration = FrameRegistration::new(FrameId(11), &lifecycle);

    registration.joined();
    drop(registration);
    assert!(detached.borrow().is_empty());
}

#[test]
fn frame_registration_does_not_prolong_runtime_lifecycle() {
    let detached = Rc::new(RefCell::new(Vec::new()));
    let lifecycle = Rc::new(RecordingLifecycle(detached.clone()));
    let weak = Rc::downgrade(&lifecycle);
    let registration = FrameRegistration::new(FrameId(13), &lifecycle);

    drop(lifecycle);
    assert!(weak.upgrade().is_none());
    drop(registration);
    assert!(detached.borrow().is_empty());
}

#[test]
fn scales_with_ram_between_the_clamps() {
    let budget = stack_pool_budget(32 * 1024 * 1024 * 1024, 12);
    assert!(budget > MIN && budget < MAX, "got {budget}");
    assert_eq!(budget, 32 * 1024 * 1024 * 1024 / 64 / 12);
}

#[test]
fn floors_a_tiny_machine() {
    assert_eq!(stack_pool_budget(1024 * 1024 * 1024, 8), MIN);
}

#[test]
fn caps_a_huge_machine() {
    assert_eq!(stack_pool_budget(1024 * 1024 * 1024 * 1024, 1), MAX);
}

#[test]
fn divides_by_cores() {
    let ram = 32 * 1024 * 1024 * 1024;
    assert_eq!(stack_pool_budget(ram, 8), 64 * 1024 * 1024);
    assert_eq!(stack_pool_budget(ram, 16), 32 * 1024 * 1024);
}

#[test]
fn treats_zero_cores_as_one() {
    assert_eq!(
        stack_pool_budget(64 * 1024 * 1024 * 1024, 0),
        stack_pool_budget(64 * 1024 * 1024 * 1024, 1)
    );
}

#[test]
fn allocated_string_supports_creation_mutation_equality_and_clear() {
    let alloc = std::alloc::Global;
    let mut s = AllocString::new_in(alloc);
    assert!(s.is_empty());

    s.push_str("hello");
    assert_eq!(s.as_str(), "hello");

    s.push(' ');
    s.push_str("world");
    assert_eq!(s.as_str(), "hello world");

    let s2 = AllocString::from_str_in("hello world", alloc);
    assert_eq!(s, s2);

    s.clear();
    assert!(s.is_empty());
}

#[test]
fn format_in_writes_into_an_allocated_string() {
    let alloc = std::alloc::Global;
    let formatted = crate::format_in!(alloc, "number: {}, text: {}", 42, "hello");
    assert_eq!(formatted.as_str(), "number: 42, text: hello");
}

#[test]
fn allocated_string_decodes_lossy_utf8_without_an_ambient_string() {
    let string = AllocString::from_utf8_lossy_in(b"caf\xc3\xa9 bad\xff", std::alloc::Global);
    assert_eq!(string, "café bad�");
}

#[test]
fn fallible_string_growth_reports_exhaustion_without_mutation() {
    assert!(AllocString::try_from_str_in("owned", FailingAllocator).is_err());

    let mut string = AllocString::new_in(FailingAllocator);
    assert!(string.try_push_utf8_lossy(b"bad\xff").is_err());
    assert!(string.is_empty());
}

#[test]
fn infallible_string_convenience_makes_its_panic_policy_explicit() {
    let panic = std::panic::catch_unwind(|| AllocString::from_str_in("owned", FailingAllocator));
    assert!(panic.is_err());
}
