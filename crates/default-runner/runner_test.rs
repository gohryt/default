//! Tests for the platform-neutral `runner` module.

#[test]
fn frame_completion_interest_has_one_join_edge() {
    use crate::FrameCompletionInterest::{Awaited, Detached, Joinable};

    for (state, retained) in [(Detached, false), (Joinable, true), (Awaited, false)] {
        assert_eq!(state.retain_after_return(), retained);
    }

    let mut state = Joinable;
    assert!(state.begin_join());
    assert_eq!(state, Awaited);
    assert!(!state.begin_join());

    state.detach();
    assert_eq!(state, Detached);
    assert!(!state.begin_join());

    let mut completed_but_unjoined = Joinable;
    completed_but_unjoined.detach();
    assert!(!completed_but_unjoined.retain_after_return());
}

#[test]
fn scoped_context_nests_and_restores_after_panic() {
    crate::with_context_raw(&41u32, || {
        assert_eq!(crate::with_context::<u32, _>(|value| *value), 41);

        let panic = std::panic::catch_unwind(|| {
            crate::with_context_raw(&"inner", || {
                assert_eq!(crate::with_context::<&str, _>(|value| *value), "inner");
                panic!("exercise context guard");
            });
        });
        assert!(panic.is_err());
        assert_eq!(crate::with_context::<u32, _>(|value| *value), 41);
    });

    assert!(std::panic::catch_unwind(|| crate::with_context::<u32, _>(|_| ())).is_err());
}

/// A minimal [`crate::Backend`] so mailbox / cluster logic can be unit-tested
/// without a platform Runtime.
struct MockBackend;

impl crate::Backend for MockBackend {
    type File = ();
    type Socket = ();
    type Stream = ();
    type Runtime = ();
    type AttachToken = ();

    fn runtime(_config: Option<default_contract::RuntimeConfig>) -> std::io::Result<Self::Runtime> {
        Ok(())
    }

    fn attach_token(_runtime: &Self::Runtime) -> Self::AttachToken {}

    fn attached_runtime(
        _token: Self::AttachToken,
        _config: Option<default_contract::RuntimeConfig>,
    ) -> std::io::Result<Self::Runtime> {
        Ok(())
    }

    fn pin_thread_to_core(_core: usize) -> std::io::Result<()> {
        Ok(())
    }

    fn wake(_word: &std::sync::atomic::AtomicU32) {}

    fn block_on(
        _runtime: &Self::Runtime,
        _stack_size: usize,
        _entry: Box<
            dyn FnOnce(&dyn default_contract::System<Self::File, Self::Socket, Self::Stream>)
                + 'static,
        >,
    ) {
    }

    fn blocking<T, F>(
        _task: &dyn default_contract::Task<Self::File, Self::Socket, Self::Stream>,
        f: F,
    ) -> T
    where
        T: Send + 'static,
        F: FnOnce() -> T + Send + 'static,
    {
        f()
    }
}

#[test]
fn channel_try_recv_is_empty_until_send() {
    let (tx, rx) = crate::channel::<MockBackend, u32>();
    assert!(rx.try_recv().is_none());
    tx.send(7);
    assert_eq!(rx.try_recv(), Some(7));
    assert!(rx.try_recv().is_none());
}

#[test]
fn channel_try_recv_after_sender_drop_drains_then_stays_empty() {
    let (tx, rx) = crate::channel::<MockBackend, u8>();
    let tx2 = tx.clone();
    tx.send(1);
    drop(tx);
    drop(tx2);
    assert_eq!(rx.try_recv(), Some(1));
    assert!(rx.try_recv().is_none());
}
