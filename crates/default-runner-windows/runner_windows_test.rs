//! Tests for the Windows runtime (`runner_windows`).

use std::{
    cell::{Cell, RefCell},
    rc::Rc,
    time::{Duration, Instant},
};

use default_contract::{OpenOptions, RuntimeConfig, System, spawn};

use crate::{File, Runtime, Socket, StackPool, Stream, channel};

// ── stack pool / decay ───────────────────────────────────────────────────────

const STACK: usize = 128 * 1024;

fn stack_pool(budget: usize) -> Rc<StackPool> {
    Rc::new(StackPool::new(RuntimeConfig::new(
        budget,
        default_contract::DEFAULT_DECAY_IDLE_THRESHOLD,
        default_contract::DEFAULT_DECAY_SWEEP_INTERVAL,
    )))
}

fn assert_no_join_metadata(runtime: &Runtime) {
    let scheduler = runtime.inner.sched.borrow();
    assert!(
        scheduler.join_parked.is_empty(),
        "parked join metadata leaked"
    );
    assert!(
        scheduler.completed.is_empty(),
        "completed frame metadata leaked"
    );
}

struct DropProbe(Rc<Cell<usize>>);

impl Drop for DropProbe {
    fn drop(&mut self) {
        self.0.set(self.0.get() + 1);
    }
}

#[test]
fn pages_reject_byte_size_overflow() {
    let runtime = Runtime::new().expect("runtime");
    runtime.block_on(64 * 1024, |system: &dyn System<File, Socket, Stream>| {
        assert!(system.map(usize::MAX).is_err());
    });
}

#[test]
fn dropped_completed_futures_do_not_accumulate_scheduler_metadata() {
    let runtime = Runtime::new().expect("runtime");
    runtime.block_on(128 * 1024, |system: &dyn System<File, Socket, Stream>| {
        for _ in 0..64 {
            drop(spawn(system, 64 * 1024, |_| ()));
        }
    });

    assert_no_join_metadata(&runtime);
}

#[test]
fn dropping_a_future_after_completion_releases_result_and_join_metadata() {
    let runtime = Runtime::new().expect("runtime");
    let finished = Rc::new(Cell::new(false));
    let dropped = Rc::new(Cell::new(0));
    let observed_drops = dropped.clone();

    runtime.block_on(128 * 1024, move |system| {
        let child_finished = finished.clone();
        let child_dropped = dropped.clone();
        let future = spawn(system, 64 * 1024, move |_| {
            child_finished.set(true);
            DropProbe(child_dropped)
        });
        while !finished.get() {
            system.sleep(Duration::from_millis(1));
        }

        assert_eq!(dropped.get(), 0, "the Future still owns its result");
        drop(future);
        assert_eq!(dropped.get(), 1, "dropping Future releases its result");
    });

    assert_eq!(observed_drops.get(), 1);
    assert_no_join_metadata(&runtime);
}

#[test]
fn explicitly_detached_frame_completes_without_join_metadata() {
    let runtime = Runtime::new().expect("runtime");
    let finished = Rc::new(Cell::new(false));
    let observed = finished.clone();

    runtime.block_on(128 * 1024, move |system| {
        let child_finished = finished.clone();
        spawn(system, 64 * 1024, move |_| child_finished.set(true)).detach();
        while !finished.get() {
            system.sleep(Duration::from_millis(1));
        }
    });

    assert!(observed.get());
    assert_no_join_metadata(&runtime);
}

#[test]
fn detached_frame_id_remains_cancellable() {
    let runtime = Runtime::new().expect("runtime");
    let observed_cancel = Rc::new(Cell::new(false));
    let observed = observed_cancel.clone();

    runtime.block_on(128 * 1024, move |system| {
        let child_observed = observed_cancel.clone();
        let frame = spawn(system, 64 * 1024, move |system| {
            system.sleep(Duration::from_secs(10));
            child_observed.set(system.frame_cancelled());
        })
        .detach();
        system.cancel_frame(frame);
        while !observed_cancel.get() {
            system.sleep(Duration::from_millis(1));
        }
    });

    assert!(observed.get());
    assert_no_join_metadata(&runtime);
}

#[test]
fn root_and_runtime_spawned_frames_are_never_retained_as_joinable() {
    let runtime = Runtime::new().expect("runtime");
    let ran = Rc::new(Cell::new(false));
    let child_ran = ran.clone();
    runtime.spawn(64 * 1024, move |_| child_ran.set(true));

    for _ in 0..8 {
        let ran = ran.clone();
        runtime.block_on(64 * 1024, move |_| assert!(ran.get()));
        assert_no_join_metadata(&runtime);
    }
}

#[test]
fn cancelling_an_unknown_or_completed_frame_does_not_leave_metadata() {
    let runtime = Runtime::new().expect("runtime");
    runtime.block_on(64 * 1024, |system| {
        system.cancel_frame(default_contract::FrameId(u64::MAX));
    });

    assert!(runtime.inner.sched.borrow().cancelled.is_empty());
    assert_no_join_metadata(&runtime);
}

#[test]
fn pools_up_to_budget_then_drops_the_overflow() {
    let pool = stack_pool(2 * STACK);
    let live: Vec<_> = (0..4).map(|_| pool.acquire(STACK)).collect();
    assert_eq!(pool.pooled.get(), 0);
    drop(live);
    assert_eq!(
        pool.pooled.get(),
        2 * STACK,
        "idle pool capped at the budget"
    );
    assert_eq!(
        pool.free.borrow().values().map(Vec::len).sum::<usize>(),
        2,
        "only 2 stacks kept; the overflow was freed, not banked"
    );
}

#[test]
fn reuse_draws_down_pooled_bytes() {
    let pool = stack_pool(usize::MAX);
    drop(pool.acquire(STACK));
    assert_eq!(pool.pooled.get(), STACK);
    let reused = pool.acquire(STACK);
    assert_eq!(
        pool.pooled.get(),
        0,
        "a reused stack leaves the idle accounting"
    );
    drop(reused);
    assert_eq!(pool.pooled.get(), STACK, "and returns to it on drop");
}

#[test]
fn zero_budget_pools_nothing() {
    let pool = stack_pool(0);
    drop(pool.acquire(STACK));
    assert_eq!(pool.pooled.get(), 0);
    assert!(pool.free.borrow().values().all(Vec::is_empty));
}

#[test]
fn decay_marks_idle_stacks_once() {
    let pool = stack_pool(usize::MAX);
    for _ in 0..3 {
        drop(pool.acquire(STACK));
    }
    pool.decay(Instant::now(), Duration::ZERO);
    assert!(
        pool.free.borrow().values().flatten().all(|i| i.decayed),
        "first sweep marks every idle stack"
    );
    let reused = pool.acquire(STACK);
    drop(reused);
    let armed = pool
        .free
        .borrow()
        .values()
        .flatten()
        .filter(|i| !i.decayed)
        .count();
    assert_eq!(armed, 1, "a returned stack is eligible again");
}

#[test]
fn threshold_holds_back_fresh_stacks() {
    let pool = stack_pool(usize::MAX);
    drop(pool.acquire(STACK));
    pool.decay(Instant::now(), Duration::from_secs(3600));
    assert!(
        pool.free.borrow().values().flatten().all(|i| !i.decayed),
        "stacks fresher than the threshold are left resident"
    );
}

#[test]
fn maybe_decay_throttles_to_the_sweep_interval() {
    let pool = stack_pool(usize::MAX);
    drop(pool.acquire(STACK));
    for stacks in pool.free.borrow_mut().values_mut() {
        for i in stacks {
            i.returned_at = Instant::now()
                - default_contract::DEFAULT_DECAY_IDLE_THRESHOLD
                - Duration::from_secs(1);
        }
    }
    pool.maybe_decay();
    assert!(
        pool.free.borrow().values().flatten().all(|i| !i.decayed),
        "within the sweep interval the hook does nothing"
    );
    pool.last_sweep.set(
        Instant::now() - default_contract::DEFAULT_DECAY_SWEEP_INTERVAL - Duration::from_secs(1),
    );
    pool.maybe_decay();
    assert!(
        pool.free.borrow().values().flatten().all(|i| i.decayed),
        "past the interval the hook advises the idle stack"
    );
}

// ── Runtime integration ──────────────────────────────────────────────────────

/// A unique temp path (process id + name).
fn temp_path(name: &str) -> std::path::PathBuf {
    let mut path = std::env::temp_dir();
    path.push(format!("default-runner-win-{}-{name}", std::process::id()));
    path
}

// Probe: can the Win32 message loop wake on runtime completions by waiting on the IOCP
// handle (the basis for integrating default-runner into the windowing loop)?
#[test]
fn iocp_handle_is_waitable_and_does_not_consume_the_packet() {
    use windows::Win32::{
        Foundation::{CloseHandle, INVALID_HANDLE_VALUE, WAIT_OBJECT_0, WAIT_TIMEOUT},
        System::{
            IO::{CreateIoCompletionPort, GetQueuedCompletionStatus, PostQueuedCompletionStatus},
            Threading::WaitForSingleObject,
        },
    };

    unsafe {
        let iocp = CreateIoCompletionPort(INVALID_HANDLE_VALUE, None, 0, 1).expect("iocp");
        // Empty → the wait times out.
        assert_eq!(
            WaitForSingleObject(iocp, 30),
            WAIT_TIMEOUT,
            "empty port is not signaled"
        );
        // Queue a packet → the handle signals.
        PostQueuedCompletionStatus(iocp, 7, 42, None).expect("post");
        assert_eq!(
            WaitForSingleObject(iocp, 1000),
            WAIT_OBJECT_0,
            "a queued completion signals the port handle"
        );
        // Waiting must NOT consume the packet — GQCS still dequeues it.
        let (mut bytes, mut key, mut ov) = (0u32, 0usize, std::ptr::null_mut());
        GetQueuedCompletionStatus(iocp, &mut bytes, &mut key, &mut ov, 0).expect("gqcs");
        assert_eq!((bytes, key), (7, 42), "the packet survived the wait");
        CloseHandle(iocp).expect("close IOCP handle");
    }
}

#[test]
fn block_on_drives_a_frame_across_timer_sleeps() {
    let runtime = Runtime::new().expect("runtime");
    let resumed = Rc::new(Cell::new(0u32));
    let counter = resumed.clone();
    let start = Instant::now();

    runtime.block_on(
        64 * 1024,
        move |system: &dyn System<File, Socket, Stream>| {
            system.sleep(Duration::from_millis(15));
            counter.set(counter.get() + 1);
            system.sleep(Duration::from_millis(15));
            counter.set(counter.get() + 1);
        },
    );

    assert_eq!(resumed.get(), 2, "the frame resumed past both timer sleeps");
    assert!(
        start.elapsed() >= Duration::from_millis(25),
        "the timers actually elapsed ({:?})",
        start.elapsed()
    );
}

#[test]
fn frame_writes_then_reads_a_file_through_iocp() {
    let runtime = Runtime::new().expect("runtime");
    let path = temp_path("file");
    let frame_path = path.clone();
    let ok = Rc::new(Cell::new(false));
    let flag = ok.clone();

    runtime.block_on(
        256 * 1024,
        move |system: &dyn System<File, Socket, Stream>| {
            const TEXT: &[u8] = b"iocp round trip";
            {
                let file = system.open(&frame_path, OpenOptions::create()).unwrap();
                let mut offset = 0u64;
                while offset < TEXT.len() as u64 {
                    let end = ((offset as usize) + 8).min(TEXT.len());
                    let n = system
                        .write_at(&file, offset, &TEXT[offset as usize..end])
                        .unwrap();
                    assert!(n > 0);
                    offset += n as u64;
                }
            }
            let file = system.open(&frame_path, OpenOptions::read()).unwrap();
            let mut out = [0u8; TEXT.len()];
            let mut offset = 0u64;
            while offset < TEXT.len() as u64 {
                let n = system
                    .read_at(&file, offset, &mut out[offset as usize..])
                    .unwrap();
                assert!(n > 0);
                offset += n as u64;
            }
            assert_eq!(
                system
                    .read_at(&file, TEXT.len() as u64, &mut [0u8; 1])
                    .unwrap(),
                0,
                "a positional read at EOF uses the portable zero-byte result"
            );
            flag.set(out == *TEXT);
        },
    );

    assert!(
        ok.get(),
        "wrote + read the file back through the runtime's IOCP"
    );
    let _ = std::fs::remove_file(&path);
}

#[test]
fn frame_connects_sends_and_receives_over_iocp() {
    use std::io::{Read, Write};

    // Fake TCP server: accept one connection, read 5 bytes, reply "pong".
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().expect("addr");
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept");
        let mut buf = [0u8; 5];
        stream.read_exact(&mut buf).expect("read");
        assert_eq!(&buf, b"hello");
        stream.write_all(b"pong").expect("write");
        std::thread::sleep(Duration::from_millis(50));
    });

    let runtime = Runtime::new().expect("runtime");
    let got = Rc::new(RefCell::new(Vec::new()));
    let out = got.clone();
    runtime.block_on(
        256 * 1024,
        move |system: &dyn System<File, Socket, Stream>| {
            let socket = system.connect(addr).expect("connect");
            let mut sent = 0;
            while sent < b"hello".len() {
                let n = system.send(&socket, &b"hello"[sent..]).expect("send");
                assert_ne!(n, 0, "socket send must make progress");
                sent += n;
            }
            let mut buf = [0u8; 4];
            let mut received = 0;
            while received < buf.len() {
                let n = system.recv(&socket, &mut buf[received..]).expect("recv");
                assert_ne!(n, 0, "socket closed before the complete reply");
                received += n;
            }
            out.borrow_mut().extend_from_slice(&buf);
        },
    );

    server.join().expect("server thread");
    assert_eq!(
        &*got.borrow(),
        b"pong",
        "round-tripped a message over the IOCP socket"
    );
}

#[test]
fn runtime_initializes_winsock_in_a_fresh_process() {
    const CHILD: &str = "DEFAULT_RUNNER_WINDOWS_WINSOCK_CHILD";
    if std::env::var_os(CHILD).is_some() {
        use std::os::windows::io::{FromRawSocket, OwnedSocket};

        use windows::Win32::Networking::WinSock::{
            AF_INET, IPPROTO_TCP, SOCK_STREAM, WSA_FLAG_OVERLAPPED, WSASocketW,
        };

        let runtime = Runtime::new().expect("runtime initializes Winsock");
        let socket = unsafe {
            WSASocketW(
                AF_INET.0 as i32,
                SOCK_STREAM.0,
                IPPROTO_TCP.0,
                None,
                0,
                WSA_FLAG_OVERLAPPED,
            )
        }
        .expect("Winsock is usable before any std socket is created");
        let owned = unsafe { OwnedSocket::from_raw_socket(socket.0 as _) };
        drop(owned);
        drop(runtime);
        return;
    }

    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .arg("--exact")
        .arg("runner_windows_test::runtime_initializes_winsock_in_a_fresh_process")
        .arg("--nocapture")
        .env(CHILD, "1")
        .output()
        .expect("launch isolated Winsock test process");
    assert!(
        output.status.success(),
        "isolated Winsock test failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
}

#[test]
fn socket_recv_timeout_cancels_a_silent_overlapped_operation() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().expect("addr");
    let server = std::thread::spawn(move || {
        let (_stream, _) = listener.accept().expect("accept");
        std::thread::sleep(Duration::from_millis(150));
    });

    let runtime = Runtime::new().expect("runtime");
    let outcome = Rc::new(RefCell::new(None));
    let out = outcome.clone();
    runtime.block_on(
        128 * 1024,
        move |system: &dyn System<File, Socket, Stream>| {
            let socket = system.connect(addr).expect("connect");
            let mut byte = [0u8; 1];
            let start = system.now();
            let error = system
                .recv_timeout(&socket, &mut byte, Duration::from_millis(30))
                .expect_err("silent recv must time out");
            *out.borrow_mut() = Some((error.kind(), system.now().duration_since(start)));
        },
    );
    server.join().expect("server thread");

    let (kind, elapsed) = outcome.borrow().expect("recorded timeout");
    assert_eq!(kind, std::io::ErrorKind::TimedOut);
    assert!(elapsed >= Duration::from_millis(20));
    assert!(elapsed < Duration::from_secs(1));
}

#[test]
fn timed_connect_and_resolve_honor_zero_and_positive_budgets() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().expect("addr");

    let runtime = Runtime::new().expect("runtime");
    let outcome = Rc::new(RefCell::new(None));
    let out = outcome.clone();
    runtime.block_on(
        128 * 1024,
        move |system: &dyn System<File, Socket, Stream>| {
            let zero_connect = system
                .connect_timeout(addr, Duration::ZERO)
                .err()
                .map(|error| error.kind());
            let positive_connect = system.connect_timeout(addr, Duration::from_secs(1)).is_ok();

            let mut addresses = Vec::new();
            let zero_resolve = system
                .resolve_timeout(
                    "localhost",
                    addr.port(),
                    &mut |address| addresses.push(address),
                    Duration::ZERO,
                )
                .err()
                .map(|error| error.kind());
            let zero_resolve_addresses = addresses.len();
            let positive_resolve = system
                .resolve_timeout(
                    "localhost",
                    addr.port(),
                    &mut |address| addresses.push(address),
                    Duration::from_secs(1),
                )
                .is_ok();
            *out.borrow_mut() = Some((
                zero_connect,
                positive_connect,
                zero_resolve,
                zero_resolve_addresses,
                positive_resolve,
                addresses.len(),
            ));
        },
    );

    let observed = outcome
        .borrow()
        .expect("timed connect/resolve frame completed without panic");
    assert_eq!(observed.0, Some(std::io::ErrorKind::TimedOut));
    assert!(observed.1, "positive timed connect succeeds");
    assert_eq!(observed.2, Some(std::io::ErrorKind::TimedOut));
    assert_eq!(observed.3, 0, "zero timed resolve invokes no callback");
    assert!(observed.4, "positive timed resolve succeeds");
    assert_ne!(observed.5, 0, "positive timed resolve yields addresses");
    drop(listener);
}

#[test]
fn nonzero_connect_timeout_expires_on_a_saturated_loopback_queue_and_reaps_state() {
    use std::os::windows::io::AsRawSocket;

    use windows::Win32::Networking::WinSock::{SOCKET, listen};

    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
    let listen_result = unsafe { listen(SOCKET(listener.as_raw_socket() as usize), 1) };
    assert_eq!(listen_result, 0, "reduce loopback listener backlog");
    let addr = listener.local_addr().expect("addr");

    // Keep successful handshakes queued and unaccepted. A timed-out ordinary connect proves the
    // local accept queue is saturated before ConnectEx is exercised, with no external network.
    let mut queued = Vec::new();
    let mut saturated = false;
    for _ in 0..16 {
        match std::net::TcpStream::connect_timeout(&addr, Duration::from_millis(100)) {
            Ok(stream) => queued.push(stream),
            Err(error)
                if matches!(
                    error.kind(),
                    std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
                ) =>
            {
                saturated = true;
                break;
            }
            Err(error) => panic!("saturating local accept queue failed: {error}"),
        }
    }
    assert!(saturated, "local accept queue reached its timeout boundary");

    let runtime = Runtime::new().expect("runtime");
    let outcome = Rc::new(RefCell::new(None));
    let out = outcome.clone();
    runtime.block_on(
        128 * 1024,
        move |system: &dyn System<File, Socket, Stream>| {
            let start = system.now();
            let kind = system
                .connect_timeout(addr, Duration::from_millis(30))
                .err()
                .map(|error| error.kind());
            *out.borrow_mut() = Some((kind, system.now().duration_since(start)));
        },
    );

    let (kind, elapsed) = outcome
        .borrow()
        .expect("timed connect frame completed without panic");
    assert_eq!(kind, Some(std::io::ErrorKind::TimedOut));
    assert!(elapsed >= Duration::from_millis(20));
    assert!(elapsed < Duration::from_secs(1));
    assert!(runtime.inner.pending.borrow().is_empty());
    assert!(runtime.inner.timers.borrow().is_empty());
    assert!(runtime.inner.timeout_ops.borrow().is_empty());
    assert!(runtime.inner.op_timeouts.borrow().is_empty());
    assert!(runtime.inner.timed_out_ops.borrow().is_empty());
    drop(queued);
    drop(listener);
}

#[test]
fn timed_atomic_park_and_blocking_work_preserve_one_wait_budget() {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering},
    };

    struct SendDropProbe(Arc<AtomicUsize>);

    impl Drop for SendDropProbe {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    let word = Arc::new(AtomicU32::new(0));
    let wake_word = word.clone();
    let waker = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(30));
        wake_word.store(1, Ordering::Release);
        crate::wake(&wake_word);
    });
    let dropped = Arc::new(AtomicUsize::new(0));
    let observed_drop = dropped.clone();
    let frame_dropped = dropped.clone();
    let invoked = Arc::new(AtomicBool::new(false));
    let observed_invoked = invoked.clone();
    let frame_invoked = invoked.clone();
    let outcome = Rc::new(RefCell::new(None));
    let out = outcome.clone();

    Runtime::new().expect("runtime").block_on(
        128 * 1024,
        move |system: &dyn System<File, Socket, Stream>| {
            let unchanged = AtomicU32::new(7);
            let unchanged_timed_out =
                !system.park_until_changed_timeout(&unchanged, 7, Duration::from_millis(15));
            let changed = system.park_until_changed_timeout(&word, 0, Duration::from_secs(1));

            let pool = crate::blocking::BlockingPool::new();
            let zero_skipped = pool
                .run_timeout(system, crate::wake, Duration::ZERO, move || {
                    observed_invoked.store(true, Ordering::SeqCst);
                })
                .is_none();
            let invoked_after_zero = frame_invoked.load(Ordering::SeqCst);
            let completed = pool.run_timeout(system, crate::wake, Duration::from_secs(1), || 17);
            let late_timed_out = pool
                .run_timeout(system, crate::wake, Duration::from_millis(15), move || {
                    std::thread::sleep(Duration::from_millis(60));
                    SendDropProbe(observed_drop)
                })
                .is_none();
            drop(pool);
            *out.borrow_mut() = Some((
                unchanged_timed_out,
                changed,
                zero_skipped,
                invoked_after_zero,
                completed,
                late_timed_out,
                frame_dropped.load(Ordering::SeqCst),
            ));
        },
    );
    waker.join().expect("waker thread");

    assert_eq!(
        *outcome.borrow(),
        Some((true, true, true, false, Some(17), true, 1)),
        "timed park/blocking frame completed every assertion without panic"
    );
    assert!(!invoked.load(Ordering::SeqCst));
    assert_eq!(dropped.load(Ordering::SeqCst), 1);
}

#[test]
fn successful_timed_recv_disarms_its_iocp_deadline_immediately() {
    use std::io::Write;

    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().expect("addr");
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept");
        stream.write_all(b"x").expect("write");
        std::thread::sleep(Duration::from_millis(50));
    });

    let runtime = Runtime::new().expect("runtime");
    runtime.block_on(
        128 * 1024,
        move |system: &dyn System<File, Socket, Stream>| {
            let socket = system.connect(addr).expect("connect");
            let mut byte = [0u8; 1];
            let count = system
                .recv_timeout(&socket, &mut byte, Duration::from_secs(30))
                .expect("timed recv");
            assert_eq!(count, 1);
            assert_eq!(byte, *b"x");
        },
    );
    server.join().expect("server thread");

    assert!(runtime.inner.timers.borrow().is_empty());
    assert!(runtime.inner.timeout_ops.borrow().is_empty());
    assert!(runtime.inner.op_timeouts.borrow().is_empty());
    assert!(runtime.inner.timed_out_ops.borrow().is_empty());
}

// The integration an external event loop (the Win32 windowing loop) will use: set the
// ambient runtime, spawn frames via the free `spawn`, then drive them by waiting on the
// IOCP handle and calling `pump` — never `block_on`. Mirrors `MsgWaitForMultipleObjects`.
#[test]
fn external_loop_drives_an_ambient_socket_frame_via_iocp_wait_and_pump() {
    use std::io::{Read, Write};

    use windows::Win32::System::Threading::WaitForSingleObject;

    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().expect("addr");
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept");
        let mut buf = [0u8; 5];
        stream.read_exact(&mut buf).expect("read");
        stream.write_all(b"pong").expect("write");
        std::thread::sleep(Duration::from_millis(50));
    });

    let runtime = Runtime::new().expect("runtime");
    let _ambient = runtime.enter();
    let got = Rc::new(RefCell::new(Vec::new()));
    let done = Rc::new(Cell::new(false));
    let (out, flag) = (got.clone(), done.clone());

    // Spawn through the FREE ambient spawn, as UI-dispatched code (the daemon client) would.
    crate::spawn(
        256 * 1024,
        move |system: &dyn System<File, Socket, Stream>| {
            let socket = system.connect(addr).expect("connect");
            system.send(&socket, b"hello").expect("send");
            let mut buf = [0u8; 4];
            let n = system.recv(&socket, &mut buf).expect("recv");
            out.borrow_mut().extend_from_slice(&buf[..n]);
            flag.set(true);
        },
    );

    let start = Instant::now();
    while !done.get() {
        runtime.pump();
        if done.get() {
            break;
        }
        let timeout = runtime
            .next_timeout()
            .map(|delay| delay.as_millis().min(1000) as u32)
            .unwrap_or(1000);
        // The send/recv completions signal the port, so the wait wakes to pump them.
        unsafe {
            let _ = WaitForSingleObject(runtime.iocp(), timeout);
        }
        assert!(
            start.elapsed() < Duration::from_secs(5),
            "frame did not finish"
        );
    }

    server.join().expect("server thread");
    assert_eq!(
        &*got.borrow(),
        b"pong",
        "ambient socket frame ran under external pump/wait"
    );
}

#[test]
fn spawn_then_join_returns_the_child_frames_value() {
    let runtime = Runtime::new().expect("runtime");
    let got = Rc::new(Cell::new(0u32));
    let out = got.clone();

    runtime.block_on(
        256 * 1024,
        move |system: &dyn System<File, Socket, Stream>| {
            let child = spawn(
                system,
                64 * 1024,
                |system: &dyn System<File, Socket, Stream>| {
                    system.sleep(Duration::from_millis(10));
                    7u32
                },
            );
            out.set(child.join(system));
        },
    );

    assert_eq!(got.get(), 7, "join returned the child frame's value");
    assert_no_join_metadata(&runtime);
}

#[test]
fn frame_receives_a_message_sent_from_another_thread() {
    let runtime = Runtime::new().expect("runtime");
    let (tx, rx) = channel::<u32>();

    let sender = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(20));
        tx.send(99);
    });

    let got = Rc::new(RefCell::new(0u32));
    let out = got.clone();
    runtime.block_on(
        256 * 1024,
        move |system: &dyn System<File, Socket, Stream>| {
            *out.borrow_mut() = rx.recv(system);
        },
    );

    sender.join().expect("sender thread");
    assert_eq!(*got.borrow(), 99, "the frame woke on the cross-thread send");
}

#[test]
fn mailbox_recv_parks_the_frame_not_the_thread() {
    // The IOCP mailbox parks the *frame*: a sibling frame must keep running while the
    // receiver waits. (The old thread-blocking `WaitOnAddress` would stall the sibling
    // until the message arrived, leaving `progressed_during == 0`.)
    let runtime = Runtime::new().expect("runtime");
    let (tx, rx) = channel::<u32>();

    let sender = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(60));
        tx.send(1);
    });

    let progress = Rc::new(Cell::new(0u32));
    let during = Rc::new(Cell::new(u32::MAX));
    let (worker_progress, recv_during) = (progress.clone(), during.clone());

    runtime.block_on(
        256 * 1024,
        move |system: &dyn System<File, Socket, Stream>| {
            let counter = worker_progress.clone();
            let worker = spawn(
                system,
                64 * 1024,
                move |system: &dyn System<File, Socket, Stream>| {
                    for _ in 0..4 {
                        system.sleep(Duration::from_millis(10));
                        counter.set(counter.get() + 1);
                    }
                },
            );
            let _ = rx.recv(system); // parks ~60ms while the worker frame runs
            recv_during.set(worker_progress.get()); // how far the worker got during the wait
            worker.join(system);
        },
    );

    sender.join().expect("sender thread");
    assert!(
        during.get() >= 1,
        "the worker frame ran while recv was parked (got {})",
        during.get()
    );
}

#[test]
fn accept_receives_a_connection_over_iocp_acceptex() {
    // The server path: bind a listener, `accept` (AcceptEx) a connection, and read what
    // the client frame sends — proving the Windows accept gap is closed.

    let runtime = Runtime::new().expect("runtime");
    let (listener, addr) = Socket::bind("127.0.0.1:0".parse().unwrap()).expect("bind");
    let got = Rc::new(RefCell::new(Vec::new()));
    let out = got.clone();

    runtime.block_on(
        256 * 1024,
        move |system: &dyn System<File, Socket, Stream>| {
            let server = spawn(
                system,
                64 * 1024,
                move |system: &dyn System<File, Socket, Stream>| {
                    let conn = system.accept(&listener).expect("accept");
                    let mut buf = [0u8; 5];
                    let mut received = 0;
                    while received < buf.len() {
                        let n = system.recv(&conn, &mut buf[received..]).expect("recv");
                        assert_ne!(n, 0, "client closed before the complete request");
                        received += n;
                    }
                    buf.to_vec()
                },
            );
            let client = spawn(
                system,
                64 * 1024,
                move |system: &dyn System<File, Socket, Stream>| {
                    let conn = system.connect(addr).expect("connect");
                    let mut sent = 0;
                    while sent < b"hello".len() {
                        let n = system.send(&conn, &b"hello"[sent..]).expect("send");
                        assert_ne!(n, 0, "socket send must make progress");
                        sent += n;
                    }
                },
            );
            client.join(system);
            *out.borrow_mut() = server.join(system);
        },
    );

    assert_eq!(
        &*got.borrow(),
        b"hello",
        "AcceptEx accepted the connection and read its bytes"
    );
}

#[test]
fn cancel_frame_interrupts_a_sleeping_frame() {
    let runtime = Runtime::new().expect("runtime");
    let got = Rc::new(std::cell::RefCell::new(None::<bool>));
    let out = got.clone();

    runtime.block_on(
        256 * 1024,
        move |system: &dyn System<File, Socket, Stream>| {
            let sleeper = spawn(
                system,
                128 * 1024,
                move |system: &dyn System<File, Socket, Stream>| {
                    system.sleep(Duration::from_secs(10));
                    system.frame_cancelled()
                },
            );

            let sleeper_id = sleeper.id();
            spawn(
                system,
                128 * 1024,
                move |system: &dyn System<File, Socket, Stream>| {
                    system.sleep(Duration::from_millis(20));
                    system.cancel_frame(sleeper_id);
                },
            )
            .detach();

            system.sleep(Duration::from_millis(50));
            let cancelled = sleeper.join(system);
            *out.borrow_mut() = Some(cancelled);
        },
    );

    assert_eq!(
        *got.borrow(),
        Some(true),
        "sleeping frame was woken up and returned true for frame_cancelled"
    );
}

#[test]
fn cancel_frame_interrupts_a_mailbox_recv() {
    let runtime = Runtime::new().expect("runtime");
    let (_tx, rx) = channel::<i32>();
    let got = Rc::new(std::cell::RefCell::new(None::<Option<i32>>));
    let out = got.clone();

    runtime.block_on(
        256 * 1024,
        move |system: &dyn System<File, Socket, Stream>| {
            let receiver = spawn(
                system,
                128 * 1024,
                move |system: &dyn System<File, Socket, Stream>| rx.recv_cancellable(system),
            );

            let receiver_id = receiver.id();
            spawn(
                system,
                128 * 1024,
                move |system: &dyn System<File, Socket, Stream>| {
                    system.sleep(Duration::from_millis(20));
                    system.cancel_frame(receiver_id);
                },
            )
            .detach();

            system.sleep(Duration::from_millis(50));
            let val = receiver.join(system);
            *out.borrow_mut() = Some(val);
        },
    );

    assert_eq!(
        *got.borrow(),
        Some(None),
        "mailbox recv was cancelled (returned None)"
    );
}
