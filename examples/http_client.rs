//! HTTP client: buffered GET and fixed-length streaming POST.
//!
//! `cargo run --bin http_client`
//!
//! Uses `Client::worker_in(base, …)`. Process-wide: `Client::shared_in(base, ProcessHeap::new())`.

use std::time::Duration;

use anyhow::{Result, anyhow};
use default_http::Client;
#[cfg(target_os = "linux")]
use default_runner_linux as runner;
#[cfg(target_os = "windows")]
use default_runner_windows as runner;
use default_system::Deadline;
use runner::Runtime;

const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
const HTTPBIN: &str = "http://httpbin.org";

fn main() -> Result<()> {
    let runtime = Runtime::new()?;
    runtime.block_on(256 * 1024, |system| {
        println!("Sending HTTP GET request to http://httpbin.org/get...");

        let gpa = default_memory::Gpa::process();
        let client = Client::worker_in(HTTPBIN, gpa.clone()).expect("allocate HTTP client");
        let get_deadline = Deadline::after(system.now(), REQUEST_TIMEOUT);
        let response_res = client
            .get("/get")
            .map_err(|e| anyhow!("Failed to build request: {}", e))
            .and_then(|req| {
                req.send(system, get_deadline)
                    .map_err(|e| anyhow!("Request failed: {}", e))
            });

        let mut response = match response_res {
            Ok(resp) => resp,
            Err(e) => {
                eprintln!("\nError: {}. Do you have internet access?", e);
                return;
            }
        };
        println!("\nResponse Status: {}", response.status());
        println!("Response Headers:");
        for (name, value) in response.headers().iter() {
            println!("  {}: {}", name, value);
        }
        println!("\nResponse Body:");
        match response.text_in(system, gpa) {
            Ok(body_str) => {
                println!("{}", body_str);
            }
            Err(e) => {
                eprintln!("Failed to read response body: {}", e);
            }
        }
        // `finish` is mandatory: dropping this writer closes the connection and sends nothing
        // implicitly. Use `start_chunked` when the final length is not known up front.
        let payload = b"one streamed request body";
        let upload_deadline = Deadline::after(system.now(), REQUEST_TIMEOUT);
        println!("\nSending fixed-length streaming POST...");
        let writer = client
            .post("/post")
            .and_then(|request| request.header("Content-Type", "text/plain"))
            .and_then(|request| request.start_fixed(system, payload.len() as u64, upload_deadline));
        let mut writer = match writer {
            Ok(writer) => writer,
            Err(error) => {
                eprintln!("Failed to start upload: {error}");
                return;
            }
        };
        if let Err(error) = writer.write(system, &payload[..4]) {
            eprintln!("Failed to write upload prefix: {error}");
            return;
        }
        if let Err(error) = writer.write(system, &payload[4..]) {
            eprintln!("Failed to write upload tail: {error}");
            return;
        }
        match writer.finish(system) {
            Ok(response) => {
                println!("Upload response status: {}", response.status());
                if let Err(error) = response.discard(system) {
                    eprintln!("Failed to drain upload response: {error}");
                }
            }
            Err(error) => eprintln!("Failed to finish upload: {error}"),
        }
    });

    Ok(())
}
