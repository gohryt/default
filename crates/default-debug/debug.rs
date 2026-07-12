//! Optional debug control server for `default` apps.
//!
//! A tiny line-protocol TCP server run on the app's `default-runner` runtime
//! over the `default-system` socket interface — no async/channel crate, just a
//! shared command queue and the host [`Waker`]. It lets an external tool drive
//! the app for headless verification: connect to the port and send a command
//! line; the server queues it (the app drains it each frame) and replies.
//!
//! Commands (one per line):
//!   - `screenshot` / `shot` — queues [`DebugCommand::Screenshot`]; the app
//!     turns it into a window capture. Replies `ok`.
//!   - `ping` — replies `pong`.
//!
//! Wiring: build a [`DebugBridge`] with the port + the run's `Waker`, hold it in
//! the app, call [`DebugBridge::start`] once from inside the runtime scope (e.g.
//! the first frame), and [`DebugBridge::drain`] each frame to apply commands.
//! More commands can be added to [`DebugCommand`] + [`handle_command`].

use std::{net::SocketAddr, sync::Arc, time::Duration};

use default_host::Waker;
#[cfg(target_os = "linux")]
use default_runner_linux as runner;
#[cfg(target_os = "windows")]
use default_runner_windows as runner;
use default_system::{Network, Socket, System};
use runner::{spawn, sync::Mutex};
use serde::Deserialize;

#[derive(Deserialize)]
struct RpcRequest {
    method: String,
    #[serde(default)]
    params: serde_json::Value,
}

/// Coroutine stack for the accept loop (connections are handled inline on it —
/// one debug client at a time, which is all a control port needs).
const SERVER_STACK: usize = 128 * 1024;
/// Backoff after a failed `accept`, so a broken listener can't spin.
const ACCEPT_BACKOFF: Duration = Duration::from_millis(200);

/// A command received over the debug port, applied by the app on its frame.
#[derive(Debug, Clone)]
pub enum DebugCommand {
    /// Capture the window (the app calls its screenshot request).
    Screenshot,
    /// Clicks a tab by its 1-based index.
    ClickTab(usize),
    /// Closes the app.
    Close,
    /// Resets the application state.
    Reset,
    /// TodoMVC: Add a todo item.
    AddTodo(String),
    /// TodoMVC: Toggle a todo item by index.
    ToggleTodo(usize),
    /// TodoMVC: Delete a todo item by index.
    DeleteTodo(usize),
    /// TodoMVC: Set the active filter.
    SetTodoFilter(usize),
    /// Game of Life: Toggle playing state.
    SetPlay(bool),
    /// Game of Life: Step one generation.
    Step,
    /// Game of Life: Toggle a grid cell.
    ToggleCell { x: usize, y: usize },
}

/// Shared between the server frame and the app's frame (same runtime thread, so
/// the lock is uncontended) — the queued commands.
type Queue = Arc<Mutex<Vec<DebugCommand>>>;

/// The app side of the debug server: holds the command queue and, until
/// [`start`](Self::start) runs, the data needed to spawn the listener.
pub struct DebugBridge {
    queue: Queue,
    pending: Option<(u16, Waker)>,
}

impl DebugBridge {
    /// Prepares a debug bridge for `port`. The listener is spawned later, from
    /// within the runtime scope, by [`start`](Self::start).
    pub fn new(port: u16, waker: Waker) -> Self {
        Self {
            queue: Arc::new(Mutex::new(Vec::new())),
            pending: Some((port, waker)),
        }
    }

    /// Spawns the listener on the ambient runtime. Idempotent — only the first
    /// call (once a `Runtime::enter` scope exists) actually spawns.
    pub fn start(&mut self) {
        let Some((port, waker)) = self.pending.take() else {
            return;
        };
        let queue = self.queue.clone();
        spawn(SERVER_STACK, move |system| {
            accept_loop(system, port, queue, waker)
        });
    }

    /// Drains the commands received since the last frame.
    pub fn drain(&mut self) -> Vec<DebugCommand> {
        std::mem::take(&mut *lock(&self.queue))
    }
}

fn lock(queue: &Queue) -> runner::sync::MutexGuard<'_, Vec<DebugCommand>> {
    queue.lock()
}

/// Binds the port and accepts connections forever, handling each inline.
fn accept_loop(system: &dyn System, port: u16, queue: Queue, waker: Waker) {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let listener = match Socket::bind(addr) {
        Ok((socket, bound)) => {
            tracing::info!(target: "default::debug", %bound, "debug server listening");
            socket
        }
        Err(error) => {
            tracing::error!(target: "default::debug", %error, port, "debug server failed to bind");
            return;
        }
    };
    loop {
        match system.accept(&listener) {
            Ok(client) => handle_connection(system, &client, &queue, &waker),
            Err(error) => {
                tracing::warn!(target: "default::debug", %error, "debug accept failed");
                system.sleep(ACCEPT_BACKOFF);
            }
        }
    }
}

/// Reads newline-delimited commands from one connection until it closes,
/// applying each and writing its reply.
fn handle_connection(system: &dyn Network, client: &Socket, queue: &Queue, waker: &Waker) {
    let mut accumulated: Vec<u8> = Vec::new();
    let mut buffer = [0u8; 1024];
    loop {
        match system.recv(client, &mut buffer) {
            Ok(0) | Err(_) => break,
            Ok(read) => accumulated.extend_from_slice(&buffer[..read]),
        }
        while let Some(newline) = accumulated.iter().position(|&byte| byte == b'\n') {
            let line: Vec<u8> = accumulated.drain(..=newline).collect();
            let command = String::from_utf8_lossy(&line);
            let reply = handle_command(command.trim(), queue, waker);
            if write_all(system, client, reply.as_bytes()).is_err() {
                return;
            }
        }
    }
}

/// Interprets one JSON command line, queuing app work, and returns the reply line.
fn handle_command(line: &str, queue: &Queue, waker: &Waker) -> String {
    // Fallback for simple pings if someone manually tests via netcat
    if line.trim() == "ping" {
        return "pong\n".to_string();
    }

    match serde_json::from_str::<RpcRequest>(line) {
        Ok(req) => {
            let cmd = match req.method.as_str() {
                "screenshot" => Some(DebugCommand::Screenshot),
                "click_tab" => {
                    let index = req
                        .params
                        .get("index")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(1) as usize;
                    Some(DebugCommand::ClickTab(index))
                }
                "close" => Some(DebugCommand::Close),
                "reset" => Some(DebugCommand::Reset),
                "add_todo" => {
                    let text = req
                        .params
                        .get("text")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    Some(DebugCommand::AddTodo(text))
                }
                "toggle_todo" => {
                    let index = req
                        .params
                        .get("index")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0) as usize;
                    Some(DebugCommand::ToggleTodo(index))
                }
                "delete_todo" => {
                    let index = req
                        .params
                        .get("index")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0) as usize;
                    Some(DebugCommand::DeleteTodo(index))
                }
                "set_todo_filter" => {
                    let filter = req
                        .params
                        .get("filter")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0) as usize;
                    Some(DebugCommand::SetTodoFilter(filter))
                }
                "set_play" => {
                    let play = req
                        .params
                        .get("play")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(true);
                    Some(DebugCommand::SetPlay(play))
                }
                "step" => Some(DebugCommand::Step),
                "toggle_cell" => {
                    let x = req.params.get("x").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                    let y = req.params.get("y").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                    Some(DebugCommand::ToggleCell { x, y })
                }
                _ => None,
            };

            match cmd {
                Some(cmd) => {
                    lock(queue).push(cmd);
                    waker.wake();
                    "{\"result\": \"ok\"}\n".to_string()
                }
                None => format!("{{\"error\": \"unknown method '{}'\"}}\n", req.method),
            }
        }
        Err(e) => format!("{{\"error\": \"invalid json: {}\"}}\n", e),
    }
}

/// Writes all of `bytes` to `socket`.
fn write_all(system: &dyn Network, socket: &Socket, bytes: &[u8]) -> std::io::Result<()> {
    let mut written = 0;
    while written < bytes.len() {
        match system.send(socket, &bytes[written..])? {
            0 => return Err(std::io::Error::from(std::io::ErrorKind::WriteZero)),
            sent => written += sent,
        }
    }
    Ok(())
}

#[cfg(test)]
mod debug_test;
