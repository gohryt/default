use std::{
    cell::{Cell, RefCell},
    collections::VecDeque,
    time::Duration,
};

use crate::{Stream, StreamReader};

fn test_stream() -> Stream {
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsFd;

        // SAFETY: process stdin remains open for the test process. The scripted Pipe never
        // dereferences this token; it is only the required neutral Stream identity.
        unsafe { Stream::from_borrowed_fd(std::io::stdin().as_fd()) }
    }
    #[cfg(windows)]
    {
        use std::os::windows::io::AsHandle;

        // SAFETY: process stdin remains open for the test process. The scripted Pipe never
        // dereferences this token; it is only the required neutral Stream identity.
        unsafe { Stream::from_borrowed_handle(std::io::stdin().as_handle()) }
    }
}

struct MockPipe {
    reads: RefCell<VecDeque<Vec<u8>>>,
    largest_read: Cell<usize>,
}

impl MockPipe {
    fn new(reads: impl IntoIterator<Item = &'static [u8]>) -> Self {
        Self {
            reads: RefCell::new(reads.into_iter().map(<[u8]>::to_vec).collect()),
            largest_read: Cell::new(0),
        }
    }

    fn largest_read(&self) -> usize {
        self.largest_read.get()
    }
}

impl default_contract::Pipe<Stream> for MockPipe {
    fn wait_readable(&self, _stream: Stream, _timeout: Duration) -> Result<bool, std::io::Error> {
        Ok(true)
    }

    fn read_stream(&self, _stream: Stream, buf: &mut [u8]) -> Result<usize, std::io::Error> {
        self.largest_read
            .set(self.largest_read.get().max(buf.len()));
        let Some(bytes) = self.reads.borrow_mut().pop_front() else {
            return Ok(0);
        };
        let n = buf.len().min(bytes.len());
        buf[..n].copy_from_slice(&bytes[..n]);
        if n < bytes.len() {
            self.reads.borrow_mut().push_front(bytes[n..].to_vec());
        }
        Ok(n)
    }

    fn write_stream(&self, _stream: Stream, _buf: &[u8]) -> Result<usize, std::io::Error> {
        Ok(0)
    }
}

#[test]
fn read_line_in_buffers_remainders_and_returns_the_final_unterminated_line() {
    let mock_pipe = MockPipe::new([
        b"first\nsecond".as_slice(),
        b" line\nunterminated".as_slice(),
    ]);
    let stream = test_stream();

    let gpa = default_memory::Gpa::process();
    let mut reader = StreamReader::new_in(stream, &gpa);
    let mut line = Vec::new();
    assert_eq!(reader.read_line_in(&mock_pipe, &mut line).unwrap(), 6);
    assert_eq!(line, b"first\n");

    line.clear();
    assert_eq!(reader.read_line_in(&mock_pipe, &mut line).unwrap(), 12);
    assert_eq!(line, b"second line\n");

    line.clear();
    assert_eq!(reader.read_line_in(&mock_pipe, &mut line).unwrap(), 12);
    assert_eq!(line, b"unterminated");

    line.clear();
    assert_eq!(reader.read_line_in(&mock_pipe, &mut line).unwrap(), 0);
    assert!(line.is_empty());
}

#[test]
fn read_line_decodes_utf8_and_replaces_invalid_sequences() {
    let mock_pipe = MockPipe::new([b"caf\xc3".as_slice(), b"\xa9\nbad\xff\n".as_slice()]);
    let stream = test_stream();

    let gpa = default_memory::Gpa::process();
    let mut reader = StreamReader::new_in(stream, &gpa);
    let mut line = default_contract::String::new_in(gpa.clone());

    assert_eq!(reader.read_line(&mock_pipe, &mut line).unwrap(), 6);
    assert_eq!(line, "café\n");

    line.clear();
    assert_eq!(reader.read_line(&mock_pipe, &mut line).unwrap(), 5);
    assert_eq!(line, "bad�\n");
}

#[test]
fn read_line_rejects_a_line_past_its_memory_budget() {
    let mock_pipe = MockPipe::new([b"123456789\n".as_slice()]);
    let stream = test_stream();

    let gpa = default_memory::Gpa::process();
    let mut reader = StreamReader::with_max_line_in(stream, 8, &gpa);
    let mut line = Vec::new_in(gpa.clone());
    let error = reader.read_line_in(&mock_pipe, &mut line).unwrap_err();
    assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
    assert!(line.is_empty());
    assert_eq!(mock_pipe.largest_read(), 8);
    assert_eq!(reader.buf.len(), 8);
}

#[test]
fn sync_mutex_lock_and_try_lock_are_reexported() {
    let mutex = crate::sync::Mutex::new(7u32);
    {
        let mut guard = mutex.lock();
        assert_eq!(*guard, 7);
        *guard = 11;
    }
    assert!(mutex.try_lock().is_some_and(|guard| *guard == 11));
    let _held = mutex.lock();
    assert!(mutex.try_lock().is_none());
}

#[test]
fn sync_condvar_wakes_a_waiter() {
    use std::{sync::Arc, thread, time::Duration};

    let pair = Arc::new((crate::sync::Mutex::new(false), crate::sync::Condvar::new()));
    let waiter = {
        let pair = Arc::clone(&pair);
        thread::spawn(move || {
            let (mutex, condvar) = &*pair;
            let mut ready = mutex.lock();
            while !*ready {
                ready = condvar.wait(ready);
            }
        })
    };

    // Give the waiter a chance to park before the notify.
    thread::sleep(Duration::from_millis(20));
    {
        let (mutex, condvar) = &*pair;
        let mut ready = mutex.lock();
        *ready = true;
        condvar.notify_one();
    }
    waiter
        .join()
        .expect("condvar waiter should finish after notify");
}
