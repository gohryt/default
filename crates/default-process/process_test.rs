//! Tests run the child IO on the `default-runner-linux` io_uring runtime (unix).

use std::{cell::RefCell, rc::Rc, time::Duration};

use default_runner_linux::Runtime;
use default_system::System;

use crate::{Command, Stdio};

#[test]
fn reads_child_stdout_to_end() {
    let runtime = Runtime::new().expect("runtime");
    let got = Rc::new(RefCell::new((Vec::new(), false)));
    let out = got.clone();

    runtime.block_on(128 * 1024, move |system: &dyn System| {
        let mut child = Command::new("sh")
            .arg("-c")
            .arg("printf 'out-data'")
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let stdout = child.stdout.take().unwrap();
        let data = stdout
            .read_to_end_in(system, default_memory::Gpa::process())
            .unwrap();
        let status = child.wait(system).unwrap();
        *out.borrow_mut() = (data.to_vec(), status.success());
    });

    let (data, ok) = &*got.borrow();
    assert_eq!(data, b"out-data");
    assert!(ok, "child exited successfully");
}

#[test]
fn writes_stdin_and_reads_stdout_round_trip() {
    let runtime = Runtime::new().expect("runtime");
    let got = Rc::new(RefCell::new((Vec::new(), false)));
    let out = got.clone();

    runtime.block_on(128 * 1024, move |system: &dyn System| {
        let mut child = Command::new("cat")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let stdin = child.stdin.take().unwrap();
        let stdout = child.stdout.take().unwrap();
        stdin.write_all(system, b"hello process").unwrap();
        drop(stdin); // EOF so `cat` finishes
        let data = stdout
            .read_to_end_in(system, default_memory::Gpa::process())
            .unwrap();
        let status = child.wait(system).unwrap();
        *out.borrow_mut() = (data.to_vec(), status.success());
    });

    let (data, ok) = &*got.borrow();
    assert_eq!(data, b"hello process");
    assert!(ok);
}

#[test]
fn wait_timeout_then_kill() {
    let runtime = Runtime::new().expect("runtime");
    let timed_out = Rc::new(RefCell::new(false));
    let out = timed_out.clone();

    runtime.block_on(128 * 1024, move |system: &dyn System| {
        let mut child = Command::new("sleep").arg("30").spawn().unwrap();
        let exited = child
            .wait_timeout(system, Duration::from_millis(50))
            .unwrap();
        let did_time_out = exited.is_none();
        if did_time_out {
            child.kill().unwrap();
            child.wait(system).unwrap();
        }
        *out.borrow_mut() = did_time_out;
    });

    assert!(*timed_out.borrow(), "`sleep 30` did not exit within 50ms");
}
