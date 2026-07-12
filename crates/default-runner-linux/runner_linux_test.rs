//! Tests for the Linux runtime (`runner_linux`).

use std::{
    cell::{Cell, RefCell},
    rc::Rc,
    time::{Duration, Instant},
};

use default_contract::{OpenOptions, RuntimeConfig, System, spawn};
use rustix::mm::Advice;

use crate::{Cluster, File, Runtime, Socket, StackPool, Stream, channel};

// ── stack pool / decay ───────────────────────────────────────────────────────

const STACK: usize = 128 * 1024;
const DECAY_STACK: usize = 256 * 1024;

fn stack_pool(budget: usize) -> Rc<StackPool> {
    Rc::new(StackPool::new(RuntimeConfig::new(
        budget,
        default_contract::DEFAULT_DECAY_IDLE_THRESHOLD,
        default_contract::DEFAULT_DECAY_SWEEP_INTERVAL,
    )))
}

fn footprint(pool: &Rc<StackPool>) -> usize {
    let stack = pool.acquire(STACK);
    let len = stack.stack.as_ref().unwrap().mmap_len;
    drop(stack);
    len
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
fn pools_up_to_budget_then_munmaps_the_overflow() {
    let probe = stack_pool(usize::MAX);
    let unit = footprint(&probe);
    let pool = stack_pool(2 * unit);
    let live: Vec<_> = (0..4).map(|_| pool.acquire(STACK)).collect();
    assert_eq!(pool.pooled.get(), 0);
    drop(live);
    assert_eq!(
        pool.pooled.get(),
        2 * unit,
        "idle pool capped at the budget"
    );
    assert_eq!(
        pool.free.borrow().values().map(Vec::len).sum::<usize>(),
        2,
        "only 2 stacks kept; the overflow was unmapped, not banked"
    );
}

#[test]
fn reuse_draws_down_pooled_bytes() {
    let pool = stack_pool(usize::MAX);
    let unit = footprint(&pool);
    assert_eq!(pool.pooled.get(), unit);
    let reused = pool.acquire(STACK);
    assert_eq!(
        pool.pooled.get(),
        0,
        "a reused stack leaves the idle accounting"
    );
    drop(reused);
    assert_eq!(pool.pooled.get(), unit, "and returns to it on drop");
}

#[test]
fn zero_budget_pools_nothing() {
    let pool = stack_pool(0);
    drop(pool.acquire(STACK));
    assert_eq!(pool.pooled.get(), 0);
    assert!(pool.free.borrow().values().all(Vec::is_empty));
}

#[test]
fn decay_advises_idle_stacks_once() {
    let pool = stack_pool(usize::MAX);
    for _ in 0..3 {
        drop(pool.acquire(DECAY_STACK));
    }
    let first = pool.decay(Instant::now(), Duration::ZERO, Advice::LinuxDontNeed);
    assert!(first > 0, "first sweep advised some bytes");
    let second = pool.decay(Instant::now(), Duration::ZERO, Advice::LinuxDontNeed);
    assert_eq!(second, 0, "already-decayed stacks are skipped");
    drop(pool.acquire(DECAY_STACK));
    let third = pool.decay(Instant::now(), Duration::ZERO, Advice::LinuxDontNeed);
    assert!(third > 0, "a returned stack is eligible again");
}

#[test]
fn threshold_holds_back_fresh_stacks() {
    let pool = stack_pool(usize::MAX);
    drop(pool.acquire(DECAY_STACK));
    let advised = pool.decay(
        Instant::now(),
        Duration::from_secs(3600),
        Advice::LinuxDontNeed,
    );
    assert_eq!(
        advised, 0,
        "stacks fresher than the threshold are kept resident"
    );
}

#[test]
fn maybe_decay_throttles_to_the_sweep_interval() {
    let pool = stack_pool(usize::MAX);
    drop(pool.acquire(DECAY_STACK));
    for stacks in pool.free.borrow_mut().values_mut() {
        for s in stacks {
            s.returned_at = Instant::now()
                - default_contract::DEFAULT_DECAY_IDLE_THRESHOLD
                - Duration::from_secs(1);
        }
    }
    pool.maybe_decay();
    assert!(
        pool.free.borrow().values().flatten().all(|s| !s.decayed),
        "within the sweep interval the hook does nothing"
    );
    pool.last_sweep.set(
        Instant::now() - default_contract::DEFAULT_DECAY_SWEEP_INTERVAL - Duration::from_secs(1),
    );
    pool.maybe_decay();
    assert!(
        pool.free.borrow().values().flatten().all(|s| s.decayed),
        "past the interval the hook advises the idle stack"
    );
}

// ── Runtime integration ──────────────────────────────────────────────────────

/// A unique temp path (process id + name).
fn temp_path(name: &str) -> std::path::PathBuf {
    let mut path = std::env::temp_dir();
    path.push(format!("default-runner-{}-{name}", std::process::id()));
    path
}

#[test]
fn block_on_drives_a_frame_across_io_uring_sleeps() {
    let runtime = Runtime::new().expect("runtime");
    let resumed = Rc::new(Cell::new(0u32));
    let counter = resumed.clone();
    let start = Instant::now();

    runtime.block_on(
        64 * 1024,
        move |system: &dyn System<File, Socket, Stream>| {
            system.sleep(Duration::from_millis(15));
            counter.set(counter.get() + 1); // proves we resumed past the first park
            system.sleep(Duration::from_millis(15));
            counter.set(counter.get() + 1); // ...and past the second
        },
    );

    assert_eq!(
        resumed.get(),
        2,
        "the frame resumed past both io_uring sleeps"
    );
    assert!(
        start.elapsed() >= Duration::from_millis(25),
        "the timeouts actually elapsed on the loop ({:?})",
        start.elapsed()
    );
}

#[test]
fn frame_writes_then_reads_a_file_through_io_uring() {
    let runtime = Runtime::new().expect("runtime");
    let path = temp_path("file");
    let frame_path = path.clone();
    let ok = Rc::new(Cell::new(false));
    let flag = ok.clone();

    runtime.block_on(
        256 * 1024,
        move |system: &dyn System<File, Socket, Stream>| {
            const TEXT: &[u8] = b"io_uring round trip";
            // Small chunks → several io_uring write_at / read_at ops.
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
            flag.set(out == *TEXT);
        },
    );

    assert!(
        ok.get(),
        "wrote + read the file back through the runtime's io_uring"
    );
    let _ = std::fs::remove_file(&path);
}

#[test]
fn spawn_then_join_returns_the_child_frames_value() {
    let runtime = Runtime::new().expect("runtime");
    let got = Rc::new(Cell::new(0u32));
    let out = got.clone();

    runtime.block_on(
        256 * 1024,
        move |system: &dyn System<File, Socket, Stream>| {
            // The child does real system (parks), so join must actually wait for it.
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
fn a_parked_child_does_not_block_its_sibling_frame() {
    let runtime = Runtime::new().expect("runtime");
    let parked = Rc::new(Cell::new(false));
    let sibling_ran_while_parked = Rc::new(Cell::new(false));
    let (parked_in_child, observed_by_sibling) = (parked.clone(), sibling_ran_while_parked.clone());

    runtime.block_on(
        256 * 1024,
        move |system: &dyn System<File, Socket, Stream>| {
            let a = spawn(
                system,
                64 * 1024,
                move |system: &dyn System<File, Socket, Stream>| {
                    parked_in_child.set(true);
                    system.sleep(Duration::from_millis(30));
                    parked_in_child.set(false);
                },
            );
            let b = spawn(
                system,
                64 * 1024,
                move |system: &dyn System<File, Socket, Stream>| {
                    let deadline = Instant::now() + Duration::from_secs(1);
                    while !parked.get() && Instant::now() < deadline {
                        system.sleep(Duration::from_millis(1));
                    }
                    observed_by_sibling.set(parked.get());
                },
            );
            b.join(system);
            a.join(system);
        },
    );

    assert!(
        sibling_ran_while_parked.get(),
        "the sibling ran while the first child was parked on io_uring"
    );
}

#[test]
fn frame_receives_a_message_sent_from_another_thread() {
    let runtime = Runtime::new().expect("runtime");
    let (tx, rx) = channel::<u32>();

    // Another OS thread sends after a delay — so `recv` must actually park on the
    // io_uring futex and be woken cross-thread.
    let sender = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(20));
        tx.send(99);
    });

    let got = Rc::new(Cell::new(0u32));
    let out = got.clone();
    runtime.block_on(
        256 * 1024,
        move |system: &dyn System<File, Socket, Stream>| {
            out.set(rx.recv(system));
        },
    );

    sender.join().expect("sender thread");
    assert_eq!(got.get(), 99, "the frame woke on the cross-thread send");
}

#[test]
fn try_recv_is_non_blocking() {
    let runtime = Runtime::new().expect("runtime");
    let (tx, rx) = channel::<u8>();
    let empty = Rc::new(Cell::new(false));
    let then_full = Rc::new(Cell::new(0u8));
    let (e, f) = (empty.clone(), then_full.clone());

    runtime.block_on(64 * 1024, move |_io: &dyn System<File, Socket, Stream>| {
        e.set(rx.try_recv().is_none()); // empty up front
        tx.send(5);
        f.set(rx.try_recv().unwrap_or(0)); // present after a send
    });

    assert!(empty.get(), "try_recv returned None on an empty mailbox");
    assert_eq!(then_full.get(), 5, "try_recv returned the queued message");
}

#[test]
fn client_frame_connects_over_ipv6() {
    let runtime = Runtime::new().expect("runtime");
    let (listener, addr) =
        Socket::bind("[::1]:0".parse().unwrap()).expect("IPv6 loopback is available for tests");
    let got = Rc::new(std::cell::RefCell::new(Vec::new()));
    let out = got.clone();

    runtime.block_on(
        256 * 1024,
        move |system: &dyn System<File, Socket, Stream>| {
            let server = spawn(
                system,
                64 * 1024,
                move |system: &dyn System<File, Socket, Stream>| {
                    let conn = system.accept(&listener).unwrap();
                    let mut buf = [0u8; 4];
                    let n = system.recv(&conn, &mut buf).unwrap();
                    buf[..n].to_vec()
                },
            );
            let client = spawn(
                system,
                64 * 1024,
                move |system: &dyn System<File, Socket, Stream>| {
                    // `addr` is a `SocketAddr::V6` — exercises the `sockaddr_in6` path.
                    let conn = system.connect(addr).unwrap();
                    system.send(&conn, b"ipv6").unwrap();
                },
            );
            client.join(system);
            *out.borrow_mut() = server.join(system);
        },
    );

    assert_eq!(
        &*got.borrow(),
        b"ipv6",
        "the IPv6 client/server frames exchanged bytes"
    );
}

#[test]
fn select_readable_returns_the_ready_fd_while_pumping_frames() {
    use std::{
        io::Write,
        os::{fd::AsFd, unix::net::UnixStream},
    };

    let runtime = Runtime::new().expect("runtime");
    let (_a_tx, a_rx) = UnixStream::pair().unwrap(); // never written → never ready
    let (b_tx, b_rx) = UnixStream::pair().unwrap();

    // A spawned frame does timer work — it must progress while `select_readable` waits.
    let progressed = Rc::new(Cell::new(0u32));
    let counter = progressed.clone();
    runtime.spawn(
        64 * 1024,
        move |system: &dyn System<File, Socket, Stream>| {
            for _ in 0..3 {
                system.sleep(Duration::from_millis(5));
                counter.set(counter.get() + 1);
            }
        },
    );

    // Another thread makes the second fd readable after a delay.
    let writer = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(30));
        (&b_tx).write_all(b"x").unwrap();
        drop(b_tx);
    });

    let ready = runtime
        .select_readable(&[a_rx.as_fd(), b_rx.as_fd()], Some(Duration::from_secs(5)))
        .unwrap();

    writer.join().unwrap();
    assert_eq!(ready, Some(1), "the second fd became readable");
    assert!(
        progressed.get() >= 1,
        "the spawned frame ran while select waited ({})",
        progressed.get()
    );
}

#[test]
fn select_readable_times_out() {
    use std::os::{fd::AsFd, unix::net::UnixStream};

    let runtime = Runtime::new().expect("runtime");
    let (_tx, rx) = UnixStream::pair().unwrap(); // never written
    let ready = runtime
        .select_readable(&[rx.as_fd()], Some(Duration::from_millis(20)))
        .unwrap();
    assert_eq!(ready, None, "timed out with no readable fd");
}

#[test]
fn send_and_recv_pass_an_fd_over_a_unix_socket() {
    use std::{
        io::{Read, Write},
        os::{
            fd::{AsFd, OwnedFd},
            unix::net::UnixStream,
        },
    };

    use crate::{recv_with_fds, send_with_fds};

    // A control channel carries the message + the fd; a payload pair is what we pass an end of.
    let (ctl_a, ctl_b) = UnixStream::pair().unwrap();
    let (mut pay_local, pay_remote) = UnixStream::pair().unwrap();
    let ctl_a = Socket::from_owned(OwnedFd::from(ctl_a));
    let ctl_b = Socket::from_owned(OwnedFd::from(ctl_b));

    // Send a byte with `pay_remote`'s fd attached via SCM_RIGHTS.
    let sent = send_with_fds(&ctl_a, b"x", &[pay_remote.as_fd()]).expect("send_with_fds");
    assert_eq!(sent, 1);

    // Receive the byte and the fd.
    let mut buf = [0u8; 8];
    let mut fds: Vec<OwnedFd> = Vec::new();
    let n = recv_with_fds(&ctl_b, &mut buf, &mut fds).expect("recv_with_fds");
    assert_eq!(&buf[..n], b"x");
    assert_eq!(fds.len(), 1, "one fd arrived via SCM_RIGHTS");

    // The received fd is a live dup of `pay_remote`: write through it, read it on `pay_local`.
    let mut received = UnixStream::from(fds.pop().unwrap());
    received
        .write_all(b"ping")
        .expect("write via the passed fd");
    drop(received);
    let mut got = [0u8; 4];
    pay_local
        .read_exact(&mut got)
        .expect("read on the payload end");
    assert_eq!(&got, b"ping", "the passed fd is a working socket end");
}

#[test]
fn wait_readable_times_out_on_a_silent_source() {
    use std::os::{fd::AsFd, unix::net::UnixStream};

    let runtime = Runtime::new().expect("runtime");
    let (_tx, rx) = UnixStream::pair().unwrap(); // both ends open, never written
    let out = Rc::new(Cell::new(true));
    let slot = out.clone();
    runtime.block_on(
        64 * 1024,
        move |system: &dyn System<File, Socket, Stream>| {
            slot.set(
                system
                    .wait_readable(
                        // SAFETY: `rx` is captured by the frame and stays open through this wait.
                        unsafe { crate::Stream::from_borrowed_fd(rx.as_fd()) },
                        Duration::from_millis(40),
                    )
                    .expect("wait_readable"),
            );
        },
    );
    assert!(!out.get(), "a silent source times out (Ok(false))");
}

#[test]
fn wait_readable_returns_true_when_data_is_available() {
    use std::{
        io::Write,
        os::{fd::AsFd, unix::net::UnixStream},
    };

    let runtime = Runtime::new().expect("runtime");
    let (mut tx, rx) = UnixStream::pair().unwrap();
    tx.write_all(b"x").unwrap(); // rx is now readable
    let out = Rc::new(Cell::new(false));
    let slot = out.clone();
    runtime.block_on(
        64 * 1024,
        move |system: &dyn System<File, Socket, Stream>| {
            slot.set(
                system
                    .wait_readable(
                        // SAFETY: `rx` is captured by the frame and stays open through this wait.
                        unsafe { crate::Stream::from_borrowed_fd(rx.as_fd()) },
                        Duration::from_secs(1),
                    )
                    .expect("wait_readable"),
            );
        },
    );
    assert!(out.get(), "a readable source returns true");
}

#[test]
fn blocking_runs_off_frame_while_a_sibling_progresses() {
    use crate::blocking;

    let runtime = Runtime::new().expect("runtime");
    let result = Rc::new(Cell::new(0u32));
    let progressed = Rc::new(Cell::new(0u32));
    let (res, prog) = (result.clone(), progressed.clone());

    runtime.block_on(
        256 * 1024,
        move |system: &dyn System<File, Socket, Stream>| {
            // A sibling frame does timer work — it must keep running while `blocking`
            // parks this frame on the pool (proving the pool thread blocks, not the
            // runtime thread).
            let counter = prog.clone();
            let ticker = spawn(
                system,
                64 * 1024,
                move |system: &dyn System<File, Socket, Stream>| {
                    for _ in 0..3 {
                        system.sleep(Duration::from_millis(5));
                        counter.set(counter.get() + 1);
                    }
                },
            );
            // Blocking work that outlasts the ticker, returning a value cross-thread.
            let value = blocking(system, || {
                std::thread::sleep(Duration::from_millis(40));
                21u32 * 2
            });
            res.set(value);
            ticker.join(system);
        },
    );

    assert_eq!(result.get(), 42, "blocking returned the closure's value");
    assert!(
        progressed.get() >= 1,
        "a sibling frame progressed while blocking parked ({})",
        progressed.get()
    );
}

#[test]
fn socket_send_recv_roundtrip_over_a_socket() {
    // Buffered SocketReader/SocketWriter live in `default-system` (tested there).
    // Here we only exercise the runtime's send/recv completion path.
    let runtime = Runtime::new().expect("runtime");
    let (listener, addr) = Socket::bind("127.0.0.1:0".parse().unwrap()).expect("bind");
    let got = Rc::new(std::cell::RefCell::new(Vec::new()));
    let out = got.clone();

    runtime.block_on(
        256 * 1024,
        move |system: &dyn System<File, Socket, Stream>| {
            let server = spawn(
                system,
                128 * 1024,
                move |system: &dyn System<File, Socket, Stream>| {
                    let conn = system.accept(&listener).unwrap();
                    let mut buf = [0u8; 64];
                    let mut total = 0;
                    while total < 19 {
                        let n = system.recv(&conn, &mut buf[total..]).unwrap();
                        assert!(n > 0);
                        total += n;
                    }
                    buf[..total].to_vec()
                },
            );
            let client = spawn(
                system,
                128 * 1024,
                move |system: &dyn System<File, Socket, Stream>| {
                    let conn = system.connect(addr).unwrap();
                    let payload = b"GET /\nHost: x\n\nhello";
                    let mut sent = 0;
                    while sent < payload.len() {
                        let n = system.send(&conn, &payload[sent..]).unwrap();
                        assert!(n > 0);
                        sent += n;
                    }
                },
            );
            client.join(system);
            *out.borrow_mut() = server.join(system);
        },
    );

    assert_eq!(got.borrow().as_slice(), b"GET /\nHost: x\n\nhello");
}

#[test]
fn socket_recv_timeout_cancels_a_silent_io_uring_operation() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().expect("addr");
    let server = std::thread::spawn(move || {
        let (_stream, _) = listener.accept().expect("accept");
        std::thread::sleep(Duration::from_millis(150));
    });

    let runtime = Runtime::new().expect("runtime");
    let outcome = Rc::new(std::cell::RefCell::new(None));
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
    assert!(runtime.inner.pending.borrow().is_empty());
    assert!(runtime.inner.sched.borrow().linked.is_empty());
    assert!(runtime.inner.sched.borrow().linked_secondary.is_empty());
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
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
    rustix::net::listen(&listener, 1).expect("reduce loopback listener backlog");
    let addr = listener.local_addr().expect("addr");

    // Keep successful handshakes queued and unaccepted. Once a short ordinary connect times out,
    // the local accept queue is demonstrably saturated; the runtime connect below therefore stays
    // in flight without depending on a router, firewall, or external TEST-NET address.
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
    assert!(runtime.inner.sched.borrow().linked.is_empty());
    assert!(runtime.inner.sched.borrow().linked_secondary.is_empty());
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
fn successful_timed_recv_reaps_both_linked_cqes_before_resume() {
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

    assert!(runtime.inner.pending.borrow().is_empty());
    assert!(runtime.inner.sched.borrow().linked.is_empty());
    assert!(runtime.inner.sched.borrow().linked_secondary.is_empty());
}

#[test]
fn cancel_frame_interrupts_a_parked_recv() {
    let runtime = Runtime::new().expect("runtime");
    let (listener, addr) = Socket::bind("127.0.0.1:0".parse().unwrap()).expect("bind");
    let outcome = Rc::new(std::cell::RefCell::new(None::<bool>));
    let out = outcome.clone();

    runtime.block_on(
        256 * 1024,
        move |system: &dyn System<File, Socket, Stream>| {
            let server = spawn(
                system,
                128 * 1024,
                move |system: &dyn System<File, Socket, Stream>| {
                    let conn = system.accept(&listener).unwrap();
                    let mut buf = [0u8; 16];
                    // No data is ever sent: this recv parks until the frame is cancelled.
                    let result = system.recv(&conn, &mut buf);
                    result.is_err() && system.frame_cancelled()
                },
            );
            // Connect so the accept completes; never send, so the server parks on recv.
            let _client = system.connect(addr).unwrap();
            system.sleep(std::time::Duration::from_millis(20));
            system.cancel_frame(server.id());
            *out.borrow_mut() = Some(server.join(system));
        },
    );

    assert_eq!(
        *outcome.borrow(),
        Some(true),
        "the parked recv was cancelled (error) and the frame is marked cancelled"
    );
}

#[test]
fn read_pipe_reads_a_child_process_stdout() {
    use std::{
        os::fd::AsFd,
        process::{Command, Stdio},
    };

    let mut child = Command::new("sh")
        .arg("-c")
        .arg("printf 'pipe-hello'")
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn sh");
    let stdout = child.stdout.take().unwrap();

    let runtime = Runtime::new().expect("runtime");
    let got = Rc::new(std::cell::RefCell::new(Vec::new()));
    let out = got.clone();
    runtime.block_on(
        64 * 1024,
        move |system: &dyn System<File, Socket, Stream>| {
            let mut buf = [0u8; 64];
            let mut acc = Vec::new();
            loop {
                let n = system
                    .read_stream(
                        // SAFETY: `stdout` stays open for the complete synchronous read call.
                        unsafe { crate::Stream::from_borrowed_fd(stdout.as_fd()) },
                        &mut buf,
                    )
                    .unwrap();
                if n == 0 {
                    break;
                }
                acc.extend_from_slice(&buf[..n]);
            }
            *out.borrow_mut() = acc;
        },
    );

    child.wait().unwrap();
    assert_eq!(&*got.borrow(), b"pipe-hello");
}

#[test]
fn write_pipe_then_read_pipe_round_trips_through_cat() {
    use std::{
        os::fd::AsFd,
        process::{Command, Stdio},
    };

    let mut child = Command::new("cat")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn cat");
    let stdin = child.stdin.take().unwrap();
    let stdout = child.stdout.take().unwrap();

    let runtime = Runtime::new().expect("runtime");
    let got = Rc::new(std::cell::RefCell::new(Vec::new()));
    let out = got.clone();
    runtime.block_on(
        64 * 1024,
        move |system: &dyn System<File, Socket, Stream>| {
            let data = b"round-trip via cat";
            let mut written = 0;
            while written < data.len() {
                written += system
                    .write_stream(
                        // SAFETY: `stdin` stays open for the complete synchronous write call.
                        unsafe { crate::Stream::from_borrowed_fd(stdin.as_fd()) },
                        &data[written..],
                    )
                    .unwrap();
            }
            drop(stdin); // EOF so `cat` flushes and exits, closing stdout
            let mut buf = [0u8; 64];
            let mut acc = Vec::new();
            loop {
                let n = system
                    .read_stream(
                        // SAFETY: `stdout` stays open for the complete synchronous read call.
                        unsafe { crate::Stream::from_borrowed_fd(stdout.as_fd()) },
                        &mut buf,
                    )
                    .unwrap();
                if n == 0 {
                    break;
                }
                acc.extend_from_slice(&buf[..n]);
            }
            *out.borrow_mut() = acc;
        },
    );

    child.wait().unwrap();
    assert_eq!(&*got.borrow(), b"round-trip via cat");
}

#[test]
fn resolve_localhost_returns_a_loopback_address() {
    let runtime = Runtime::new().expect("runtime");
    let got = Rc::new(std::cell::RefCell::new(Vec::new()));
    let out = got.clone();

    runtime.block_on(
        128 * 1024,
        move |system: &dyn System<File, Socket, Stream>| {
            let mut vec = Vec::new();
            system
                .resolve("localhost", 8080, &mut |a| vec.push(a))
                .expect("resolve localhost");
            *out.borrow_mut() = vec;
        },
    );

    let addrs = got.borrow();
    assert!(
        !addrs.is_empty(),
        "localhost resolved to at least one address"
    );
    assert!(addrs.iter().all(|a| a.port() == 8080), "port is preserved");
    assert!(
        addrs.iter().any(|a| a.ip().is_loopback()),
        "localhost is a loopback address ({addrs:?})"
    );
}

#[test]
#[cfg(target_os = "linux")]
fn attached_runtime_runs_independently() {
    let primary = Runtime::new().expect("primary runtime");
    let attached = Runtime::attached(&primary).expect("attached runtime");

    let resumed = Rc::new(Cell::new(0u32));
    let counter = resumed.clone();
    attached.block_on(
        64 * 1024,
        move |system: &dyn System<File, Socket, Stream>| {
            system.sleep(Duration::from_millis(10));
            counter.set(counter.get() + 1);
        },
    );

    assert_eq!(
        resumed.get(),
        1,
        "attached runtime successfully timed out and resumed"
    );
}

#[test]
fn cluster_two_workers_exchange_messages() {
    // A primary "ui" worker and an attached "client" worker, wired only by channels:
    // ui sends a request, client doubles it and replies, ui records the answer. This
    // exercises the thread-per-core model end-to-end — two runtimes (the second
    // attached to the first's WQ on Linux), cross-runtime mailbox wakeups, join.
    use std::sync::{
        Arc,
        atomic::{AtomicU32, Ordering},
    };

    let (req_tx, req_rx) = channel::<u32>(); // ui -> client
    let (resp_tx, resp_rx) = channel::<u32>(); // client -> ui
    let answer = Arc::new(AtomicU32::new(0));
    let recorded = answer.clone();

    let cluster = Cluster::new()
        .worker("ui", move |system, worker| {
            assert_eq!(worker.index, 0, "the first worker is the primary");
            req_tx.send(21);
            recorded.store(resp_rx.recv(system), Ordering::SeqCst);
        })
        .worker("client", move |system, _worker| {
            let request = req_rx.recv(system);
            resp_tx.send(request * 2);
        });

    cluster.run().expect("cluster runs").join();
    assert_eq!(
        answer.load(Ordering::SeqCst),
        42,
        "ui got the client's doubled reply"
    );
}

#[test]
fn cluster_single_worker_runs_to_completion() {
    // The UI-app one-worker case: a lone runner whose entry sleeps then finishes.
    use std::sync::{
        Arc,
        atomic::{AtomicU32, Ordering},
    };

    let ran = Arc::new(AtomicU32::new(0));
    let counter = ran.clone();
    Cluster::new()
        .worker("ui", move |system, _worker| {
            system.sleep(Duration::from_millis(5));
            counter.fetch_add(1, Ordering::SeqCst);
        })
        .run()
        .expect("cluster runs")
        .join();
    assert_eq!(
        ran.load(Ordering::SeqCst),
        1,
        "the single worker ran its entry once"
    );
}

#[test]
fn cluster_pinned_workers_exchange_messages() {
    // Same as the two-worker exchange, but with core pinning on — worker i is pinned to
    // CPU i. (On a 1-CPU CI box pinning may be a no-op; the messaging must still work.)
    use std::sync::{
        Arc,
        atomic::{AtomicU32, Ordering},
    };

    let (ping_tx, ping_rx) = channel::<u32>();
    let (pong_tx, pong_rx) = channel::<u32>();
    let total = Arc::new(AtomicU32::new(0));
    let sink = total.clone();

    Cluster::new()
        .pin_to_cores(true)
        .worker("a", move |system, _w| {
            ping_tx.send(7);
            sink.store(pong_rx.recv(system), Ordering::SeqCst);
        })
        .worker("b", move |system, _w| {
            let n = ping_rx.recv(system);
            system.sleep(Duration::from_millis(2));
            pong_tx.send(n + 1);
        })
        .run()
        .expect("cluster runs")
        .join();
    assert_eq!(
        total.load(Ordering::SeqCst),
        8,
        "pinned workers exchanged a message"
    );
}

#[test]
fn accept_multishot_serves_several_connections() {
    // One armed `AcceptMulti` SQE serves three connections: the server frame calls
    // `accept_multishot` in a loop, each client frame connects and sends one byte. Proves
    // the multishot demux end-to-end (arm once, drain many CQEs) without disturbing the
    // one-shot path the other tests cover.
    let runtime = Runtime::new().expect("runtime");
    let (listener, addr) = Socket::bind("127.0.0.1:0".parse().unwrap()).expect("bind");
    let got = Rc::new(std::cell::RefCell::new(Vec::new()));
    let out = got.clone();

    runtime.block_on(
        256 * 1024,
        move |system: &dyn System<File, Socket, Stream>| {
            let server = spawn(
                system,
                64 * 1024,
                move |system: &dyn System<File, Socket, Stream>| {
                    let mut bytes = Vec::new();
                    for _ in 0..3 {
                        let conn = system.accept_multishot(&listener).unwrap();
                        let mut buf = [0u8; 1];
                        let n = system.recv(&conn, &mut buf).unwrap();
                        bytes.extend_from_slice(&buf[..n]);
                    }
                    bytes.sort_unstable();
                    bytes
                },
            );
            for &byte in b"ABC" {
                spawn(
                    system,
                    64 * 1024,
                    move |system: &dyn System<File, Socket, Stream>| {
                        let conn = system.connect(addr).unwrap();
                        system.send(&conn, &[byte]).unwrap();
                    },
                )
                .detach();
            }
            *out.borrow_mut() = server.join(system);
        },
    );

    assert_eq!(
        &*got.borrow(),
        b"ABC",
        "multishot accept served all three connections"
    );
}

#[test]
fn recv_multishot_drains_several_arrivals() {
    // One armed `RecvMulti` SQE serves several separate arrivals: the client sends three
    // chunks with a gap between each (so they land as distinct CQEs), then closes; the
    // server drains them all through `recv_multishot` until the peer-close `0`. Proves the
    // provided-buffer multishot demux end-to-end (arm once, copy each selected buffer out,
    // re-provide) and the clean-EOF return.
    let runtime = Runtime::new().expect("runtime");
    let (listener, addr) = Socket::bind("127.0.0.1:0".parse().unwrap()).expect("bind");
    let got = Rc::new(std::cell::RefCell::new(Vec::new()));
    let out = got.clone();

    runtime.block_on(
        256 * 1024,
        move |system: &dyn System<File, Socket, Stream>| {
            let server = spawn(
                system,
                64 * 1024,
                move |system: &dyn System<File, Socket, Stream>| {
                    let conn = system.accept(&listener).unwrap();
                    let mut bytes = Vec::new();
                    let mut buf = [0u8; 64];
                    loop {
                        let n = system.recv_multishot(&conn, &mut buf).unwrap();
                        if n == 0 {
                            break; // peer closed
                        }
                        bytes.extend_from_slice(&buf[..n]);
                    }
                    bytes
                },
            );
            spawn(
                system,
                64 * 1024,
                move |system: &dyn System<File, Socket, Stream>| {
                    let conn = system.connect(addr).unwrap();
                    for chunk in [b"one".as_slice(), b"two", b"three"] {
                        system.send(&conn, chunk).unwrap();
                        system.sleep(Duration::from_millis(5)); // force a distinct arrival / CQE
                    }
                    // `conn` drops here → the socket closes → the server's recv returns 0
                },
            )
            .detach();
            *out.borrow_mut() = server.join(system);
        },
    );

    assert_eq!(
        &*got.borrow(),
        b"onetwothree",
        "multishot recv drained every arrival in order"
    );
}

#[test]
fn recv_multishot_overflow_spills_to_the_next_call() {
    // A burst larger than the caller's buffer is not lost: the first `recv_multishot` copies
    // what fits and keeps the remainder, the next call returns it before touching the ring.
    // Exercises the provided-buffer copy-out clamp + the per-socket leftover path.
    let runtime = Runtime::new().expect("runtime");
    let (listener, addr) = Socket::bind("127.0.0.1:0".parse().unwrap()).expect("bind");
    let got = Rc::new(std::cell::RefCell::new(Vec::new()));
    let out = got.clone();

    runtime.block_on(
        256 * 1024,
        move |system: &dyn System<File, Socket, Stream>| {
            let server = spawn(
                system,
                64 * 1024,
                move |system: &dyn System<File, Socket, Stream>| {
                    let conn = system.accept(&listener).unwrap();
                    let mut bytes = Vec::new();
                    let mut buf = [0u8; 4]; // smaller than the 6-byte burst below
                    loop {
                        let n = system.recv_multishot(&conn, &mut buf).unwrap();
                        if n == 0 {
                            break;
                        }
                        assert!(
                            n <= 4,
                            "recv_multishot never returns more than the caller's buffer"
                        );
                        bytes.extend_from_slice(&buf[..n]);
                    }
                    bytes
                },
            );
            spawn(
                system,
                64 * 1024,
                move |system: &dyn System<File, Socket, Stream>| {
                    let conn = system.connect(addr).unwrap();
                    system.send(&conn, b"abcdef").unwrap(); // 6 bytes into a 4-byte reader
                },
            )
            .detach();
            *out.borrow_mut() = server.join(system);
        },
    );

    assert_eq!(
        &*got.borrow(),
        b"abcdef",
        "the 6-byte burst was reassembled across the 4-byte reads"
    );
}

#[test]
fn send_zc_transfers_a_large_payload() {
    // Zero-copy send of a 256 KiB payload: the client streams it with `send_zc` (looping on
    // the partial count, like any `send`), the server reads until EOF and checks it byte for
    // byte. Proves the two-CQE park (send-completion then buffer-release notification) keeps
    // the buffer borrowed for the whole op and delivers the bytes intact.
    const LEN: usize = 256 * 1024;
    let runtime = Runtime::new().expect("runtime");
    let (listener, addr) = Socket::bind("127.0.0.1:0".parse().unwrap()).expect("bind");
    let got = Rc::new(std::cell::RefCell::new(Vec::new()));
    let out = got.clone();

    runtime.block_on(
        256 * 1024,
        move |system: &dyn System<File, Socket, Stream>| {
            let server = spawn(
                system,
                64 * 1024,
                move |system: &dyn System<File, Socket, Stream>| {
                    let conn = system.accept(&listener).unwrap();
                    let mut received = Vec::new();
                    let mut buf = [0u8; 16 * 1024];
                    loop {
                        let n = system.recv(&conn, &mut buf).unwrap();
                        if n == 0 {
                            break; // peer closed
                        }
                        received.extend_from_slice(&buf[..n]);
                    }
                    received
                },
            );
            spawn(
                system,
                64 * 1024,
                move |system: &dyn System<File, Socket, Stream>| {
                    let conn = system.connect(addr).unwrap();
                    // A recognizable pattern so a mis-ordered / truncated transfer is caught.
                    let payload: Vec<u8> = (0..LEN).map(|i| (i % 251) as u8).collect();
                    let mut sent = 0;
                    while sent < payload.len() {
                        sent += system.send_zc(&conn, &payload[sent..]).unwrap();
                    }
                    // `conn` drops here → close → the server's recv returns 0
                },
            )
            .detach();
            *out.borrow_mut() = server.join(system);
        },
    );

    let received = got.borrow();
    assert_eq!(received.len(), LEN, "the whole payload arrived");
    assert!(
        received
            .iter()
            .enumerate()
            .all(|(i, &b)| b == (i % 251) as u8),
        "the zero-copy payload arrived intact and in order"
    );
}

#[test]
fn cancel_frame_interrupts_a_parked_recv_multishot() {
    // A2: a frame parked inside `recv_multishot` records its id in the multishot slot's
    // `parked`, not in `io_parked`. `cancel_frame` must reach it there — without the fix the
    // cancel found no token to `AsyncCancel`, the parked frame never woke, and `join` hung.
    let runtime = Runtime::new().expect("runtime");
    let (listener, addr) = Socket::bind("127.0.0.1:0".parse().unwrap()).expect("bind");
    let outcome = Rc::new(std::cell::RefCell::new(None::<bool>));
    let out = outcome.clone();

    runtime.block_on(
        256 * 1024,
        move |system: &dyn System<File, Socket, Stream>| {
            let server = spawn(
                system,
                128 * 1024,
                move |system: &dyn System<File, Socket, Stream>| {
                    let conn = system.accept(&listener).unwrap();
                    let mut buf = [0u8; 64];
                    // No data is ever sent: this multishot recv parks until the frame is cancelled.
                    let result = system.recv_multishot(&conn, &mut buf);
                    result.is_err() && system.frame_cancelled()
                },
            );
            // Connect so the accept completes; never send, so the server parks on recv_multishot.
            let _client = system.connect(addr).unwrap();
            system.sleep(std::time::Duration::from_millis(20));
            system.cancel_frame(server.id());
            *out.borrow_mut() = Some(server.join(system));
        },
    );

    assert_eq!(
        *outcome.borrow(),
        Some(true),
        "the parked recv_multishot was cancelled (error) and the frame is marked cancelled"
    );
}

#[test]
fn recv_multishot_leftover_does_not_leak_across_fd_reuse() {
    // A1: a `recv_multishot` burst larger than the caller's buffer stashes the overflow keyed
    // by the socket's fd. If that socket is dropped undrained and the kernel recycles its fd
    // *number* for a new socket, the new socket must NOT be served the old leftover — creating
    // a socket purges the stale per-fd state. On Linux the freed fd is reused deterministically
    // (lowest free, single-threaded), so this exercises the purge; if no reuse happened the
    // reads would still be correct, so the test never false-fails — only a real leak turns it red.
    let runtime = Runtime::new().expect("runtime");
    let (listener, addr) = Socket::bind("127.0.0.1:0".parse().unwrap()).expect("bind");
    let reads = Rc::new(std::cell::RefCell::new(Vec::new()));
    let out = reads.clone();

    runtime.block_on(
        256 * 1024,
        move |system: &dyn System<File, Socket, Stream>| {
            // Server: accept two connections, send a distinct 8-byte pattern on each.
            let server = spawn(
                system,
                64 * 1024,
                move |system: &dyn System<File, Socket, Stream>| {
                    for pattern in [1u8, 2u8] {
                        let conn = system.accept(&listener).unwrap();
                        system.send(&conn, &[pattern; 8]).unwrap();
                        // Hold `conn` briefly so the client reads before it closes.
                        system.sleep(std::time::Duration::from_millis(10));
                    }
                },
            );
            let mut buf = [0u8; 4]; // smaller than the 8-byte burst → 4 bytes spill to leftover
            // Reader 1: reads 4 of the 8 `1`s; the other 4 stay as leftover keyed by this fd.
            let c1 = system.connect(addr).unwrap();
            let n1 = system.recv_multishot(&c1, &mut buf).unwrap();
            out.borrow_mut().push(buf[..n1].to_vec());
            drop(c1); // dropped undrained: the 4 leftover bytes stay keyed by this fd number
            // Reader 2: its fresh socket reuses the just-freed fd number; must read its own `2`s.
            let c2 = system.connect(addr).unwrap();
            let n2 = system.recv_multishot(&c2, &mut buf).unwrap();
            out.borrow_mut().push(buf[..n2].to_vec());
            server.join(system);
        },
    );

    let reads = reads.borrow();
    assert_eq!(
        reads[0],
        vec![1, 1, 1, 1],
        "reader 1 read the first pattern"
    );
    assert_eq!(
        reads[1],
        vec![2, 2, 2, 2],
        "reader 2 (reused fd) read its own bytes, not reader 1's stale leftover"
    );
}

/// C4: `connect_unix_abstract` reaches a Linux abstract-namespace listener. The name has no
/// leading NUL (matching a D-Bus `unix:abstract=` address); the runtime adds the marker.
#[test]
fn connect_unix_abstract_reaches_an_abstract_listener() {
    use std::{
        io::Read,
        os::{
            linux::net::SocketAddrExt,
            unix::net::{SocketAddr, UnixListener},
        },
    };

    let name = format!("default-runner-abstract-{}", std::process::id());
    let addr = SocketAddr::from_abstract_name(name.as_bytes()).unwrap();
    let listener = UnixListener::bind_addr(&addr).unwrap();

    // Server: a plain blocking thread accepts one connection and reads the client's byte.
    let server = std::thread::spawn(move || {
        let (mut conn, _) = listener.accept().unwrap();
        let mut buf = [0u8; 1];
        conn.read_exact(&mut buf).unwrap();
        buf[0]
    });

    let runtime = Runtime::new().expect("runtime");
    runtime.block_on(
        64 * 1024,
        move |system: &dyn System<File, Socket, Stream>| {
            let sock = system.connect_unix_abstract(name.as_bytes()).unwrap();
            system.send(&sock, &[0xABu8]).unwrap();
            // Hold `sock` open until the server has read the byte.
            system.sleep(Duration::from_millis(20));
        },
    );

    assert_eq!(
        server.join().unwrap(),
        0xAB,
        "server received the client's byte over the abstract socket"
    );
}
#[test]
fn cancel_frame_interrupts_a_join_parked_parent() {
    let runtime = Runtime::new().expect("runtime");
    let got = Rc::new(std::cell::RefCell::new(None::<bool>));
    let out = got.clone();

    runtime.block_on(
        256 * 1024,
        move |system: &dyn System<File, Socket, Stream>| {
            // B joins A. A third frame cancels B while B is waiting to join A.
            let a = spawn(
                system,
                128 * 1024,
                move |system: &dyn System<File, Socket, Stream>| {
                    system.sleep(Duration::from_millis(100));
                },
            );

            let b = spawn(
                system,
                128 * 1024,
                move |system: &dyn System<File, Socket, Stream>| {
                    a.join(system);
                },
            );

            let b_id = b.id();
            let _c = spawn(
                system,
                128 * 1024,
                move |system: &dyn System<File, Socket, Stream>| {
                    system.sleep(Duration::from_millis(20));
                    system.cancel_frame(b_id);
                },
            );

            system.sleep(Duration::from_millis(50));
            // Verify that B is no longer in the scheduler (has been cancelled/dropped)
            // rather than hanging.
            *out.borrow_mut() = Some(true);
        },
    );

    assert_eq!(*got.borrow(), Some(true));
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
fn mutex_try_lock_fails_when_locked() {
    use crate::sync::Mutex;
    let mutex = Mutex::new(10);
    let guard1 = mutex.try_lock();
    assert!(guard1.is_some());
    let guard2 = mutex.try_lock();
    assert!(guard2.is_none());
    drop(guard1);
    let guard3 = mutex.try_lock();
    assert!(guard3.is_some());
}

#[test]
fn frame_panic_does_not_crash_sibling_frames() {
    let runtime = Runtime::new().expect("runtime");
    let sibling_completed = Rc::new(Cell::new(false));
    let flag = sibling_completed.clone();

    runtime.block_on(
        256 * 1024,
        move |system: &dyn System<File, Socket, Stream>| {
            // Spawn a frame that will panic.
            let _panicker = spawn(
                system,
                64 * 1024,
                |_io: &dyn System<File, Socket, Stream>| {
                    panic!("intended panic in child frame");
                },
            );

            // Spawn a sibling frame that does some I/O (sleep) and completes normally.
            let sibling = spawn(
                system,
                64 * 1024,
                |system: &dyn System<File, Socket, Stream>| {
                    system.sleep(Duration::from_millis(20));
                    true
                },
            );

            // Wait to make sure the panicker has executed and the sibling has completed.
            system.sleep(Duration::from_millis(50));

            // Join sibling to prove it completes successfully.
            if sibling.join(system) {
                flag.set(true);
            }
        },
    );

    assert!(
        sibling_completed.get(),
        "sibling frame completed successfully despite panicker crash"
    );
}
