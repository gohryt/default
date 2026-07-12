//! Shared helpers for the `default` examples — not part of the framework, just the
//! plumbing every example's `main` would otherwise repeat.

use tracing_subscriber::EnvFilter;

/// Initialises tracing from `RUST_LOG` (defaulting to `info`). Each example calls
/// this once at the top of `main`, instead of repeating the subscriber setup.
pub fn init_tracing() {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();
}

use clap::Parser;
use default_2d::reactive::UpdateCx;
use default_debug::{DebugBridge, DebugCommand};
use default_host::{Waker, WindowAction};
/// A shared helper for UI examples to manage the `--debug` control server.
pub struct ExampleDebug {
    bridge: Option<DebugBridge>,
}

impl ExampleDebug {
    /// Creates a new `ExampleDebug` by parsing `--debug <port>` from the CLI arguments.
    pub fn new(waker: Waker) -> Self {
        #[derive(clap::Parser, Debug)]
        #[command(ignore_errors = true)]
        struct DebugArgs {
            #[arg(long)]
            debug: Option<u16>,
        }

        let args = DebugArgs::parse();
        let bridge = args.debug.map(|p| DebugBridge::new(p, waker));
        Self { bridge }
    }

    /// Drains and processes commands. Automatically handles `Screenshot` and `Close`.
    /// Returns any unhandled, high-level commands for the example to apply.
    pub fn update(&mut self, cx: &mut UpdateCx<'_>) -> Vec<DebugCommand> {
        let Some(bridge) = &mut self.bridge else {
            return Vec::new();
        };
        bridge.start();

        let mut unhandled = Vec::new();
        for cmd in bridge.drain() {
            match cmd {
                DebugCommand::Screenshot => {
                    cx.request_screenshot();
                }
                DebugCommand::Close => {
                    cx.request_window_action(WindowAction::Close);
                }
                other => {
                    unhandled.push(other);
                }
            }
        }
        unhandled
    }
}
