use std::time::{Duration, Instant};

use default_host::Waker;
#[cfg(target_os = "linux")]
use default_runner_linux as runner;
#[cfg(target_os = "windows")]
use default_runner_windows as runner;
use default_system::Socket;
use runner::Runtime;

use crate::{DebugBridge, DebugCommand, write_all};

fn read_line(system: &dyn default_system::System, socket: &Socket) -> Vec<u8> {
    let mut line = Vec::new();
    let mut buf = [0u8; 64];
    while !line.ends_with(b"\n") {
        let read = system
            .recv(socket, &mut buf)
            .expect("receive debug response");
        assert_ne!(read, 0, "debug connection closed before the response line");
        line.extend_from_slice(&buf[..read]);
    }
    line
}

#[test]
fn debug_bridge_answers_ping_and_queues_parsed_commands() {
    let runtime = Runtime::new().unwrap();
    let _enter = runtime.enter();
    let waker = Waker::new();

    runtime.block_on(128 * 1024, |system| {
        // Find a free port
        let (temp_socket, bound_addr) = Socket::bind("127.0.0.1:0".parse().unwrap()).unwrap();
        let port = bound_addr.port();
        drop(temp_socket);

        let mut bridge = DebugBridge::new(port, waker);
        bridge.start();

        // The listener starts on another frame. Retry instead of relying on a
        // fixed startup sleep that can race on a busy test host.
        let deadline = Instant::now() + Duration::from_secs(1);
        let client = loop {
            match system.connect(bound_addr) {
                Ok(client) => break client,
                Err(_) if Instant::now() < deadline => {
                    system.sleep(Duration::from_millis(5));
                }
                Err(error) => panic!("connect to debug bridge: {error}"),
            }
        };

        // Send ping
        write_all(system, &client, b"ping\n").unwrap();

        assert_eq!(read_line(system, &client), b"pong\n");

        // Send standard close JSON command
        let cmd_close = b"{\"method\": \"close\"}\n";
        write_all(system, &client, cmd_close).unwrap();

        assert_eq!(read_line(system, &client), b"{\"result\": \"ok\"}\n");

        // Send custom toggle_cell command
        let cmd_custom = b"{\"method\": \"toggle_cell\", \"params\": {\"x\": 10, \"y\": 20}}\n";
        write_all(system, &client, cmd_custom).unwrap();

        assert_eq!(read_line(system, &client), b"{\"result\": \"ok\"}\n");

        // Check drained commands
        let commands = bridge.drain();
        assert_eq!(commands.len(), 2);
        assert!(matches!(commands[0], DebugCommand::Close));
        assert!(matches!(
            commands[1],
            DebugCommand::ToggleCell { x: 10, y: 20 }
        ));
    });
}
