//! PostgreSQL: queries, params, streaming, pipeline, COPY IN/OUT.
//!
//! `cargo run --bin postgres_client [connection_url]`
//!
//! Single exclusive `Connection`. Shared multi-worker access: `Pool::shared_in` on ProcessHeap.

use std::{env, time::Duration};

use anyhow::{Result, anyhow};
use default_memory::Gpa;
use default_postgresql::{Config, Connection, SslMode, default_tls_config};
#[cfg(target_os = "linux")]
use default_runner_linux as runner;
#[cfg(target_os = "windows")]
use default_runner_windows as runner;
use default_system::Deadline;
use runner::Runtime;

fn main() -> Result<()> {
    let url = env::args().nth(1).unwrap_or_else(|| {
        String::from("postgresql://test_user:test_password@localhost:5432/test_database")
    });
    let config = match Config::from_str_in(&url, Gpa::process()) {
        Ok(cfg) => cfg,
        Err(e) => {
            return Err(anyhow!("Failed to parse connection URL: {}", e));
        }
    };
    let config = if config.ssl_mode() == SslMode::VerifyFull {
        config.with_tls_config(Some(default_tls_config()))
    } else {
        config
    };
    let runtime = Runtime::new()?;
    runtime.block_on(256 * 1024, move |system| {
        println!(
            "Connecting to PostgreSQL database at {}:{}...",
            config.host(),
            config.port()
        );

        let gpa = default_memory::Gpa::process();
        let deadline = Deadline::after(system.now(), Duration::from_secs(60));
        let mut conn = match Connection::connect_in(system, &config, deadline, gpa.clone()) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("\nFailed to connect to PostgreSQL: {}", e);
                eprintln!("To run a local Postgres instance for testing, you can use Docker:");
                eprintln!("  docker run --name pg-test -e POSTGRES_PASSWORD=secret -e POSTGRES_DB=postgres -p 5432:5432 -d postgres");
                return;
            }
        };

        println!("Connected successfully!");

        let mut arena = default_memory::Arena::with_capacity_in(64 * 1024, gpa.clone());

        // ==========================================
        // ==========================================
        println!("\n=== 1. Basic Query ===");
        let version_query = "SELECT version(), current_database(), current_user;";
        {
            let result = conn
                .execute_in(system, version_query, deadline, &arena)
                .unwrap();
            println!("Query: {}", version_query);
            for col in result.columns() {
                let val = result.rows()[0]
                    .get_by_name::<Option<&str>>(col.name())
                    .unwrap()
                    .unwrap_or("NULL");
                println!("  {}: {}", col.name(), val);
            }
        }
        arena.reset_retain(64 * 1024);

        // ==========================================
        // ==========================================
        println!("\n=== 2. Parameterized Query ===");
        let param_query = "SELECT $1::int AS val1, $2::text AS val2;";
        let val1 = 42i32;
        let val2 = "hello postgres";
        {
            let param_result = conn
                .execute_params_in(system, param_query, &[&val1, &val2], deadline, &arena)
                .unwrap();
            println!("Query: {}", param_query);
            for row in param_result.rows() {
                let v1: i32 = row.get_by_name("val1").unwrap();
                let v2: &str = row.get_by_name("val2").unwrap();
                println!("  val1: {}, val2: {}", v1, v2);
            }
        }
        arena.reset_retain(64 * 1024);

        // ==========================================
        // ==========================================
        println!("\n=== 3. Streaming Rows ===");
        let stream_query = "SELECT generate_series(1, $1) AS num;";
        let stream_count = 3i32;
        println!("Query: {}", stream_query);
        {
            let mut stream = conn
                .query_params_stream(system, stream_query, &[&stream_count], deadline)
                .unwrap();
            while let Some(row) = stream.next_row(system).unwrap() {
                let num: i32 = row.get_by_name("num").unwrap();
                println!("  Received row: {}", num);
            }
            println!("Stream complete. Command tag: {}", stream.command_tag());
        }

        // ==========================================
        // ==========================================
        println!("\n=== 4. Pipelining ===");
        drop(
            conn.execute_in(
                system,
                "CREATE TEMP TABLE test_pipeline (id serial PRIMARY KEY, val text);",
                deadline,
                &arena,
            )
            .unwrap(),
        );
        arena.reset_retain(64 * 1024);

        {
            let mut pipeline = conn.pipeline(deadline);
            pipeline
                .send_batch(
                    system,
                    &[
                        "INSERT INTO test_pipeline (val) VALUES ('pipelined_row_1');",
                        "INSERT INTO test_pipeline (val) VALUES ('pipelined_row_2');",
                        "SELECT val FROM test_pipeline ORDER BY id;",
                    ],
                )
                .unwrap();

            // Consume insertions
            let insert_res1 = pipeline.read_next_in(system, &arena).unwrap().unwrap();
            let tag1 = insert_res1.command_tag().to_string();
            drop(insert_res1);

            let insert_res2 = pipeline.read_next_in(system, &arena).unwrap().unwrap();
            let tag2 = insert_res2.command_tag().to_string();
            drop(insert_res2);

            println!("  Insert 1 tag: {}", tag1);
            println!("  Insert 2 tag: {}", tag2);

            // Consume select
            let select_res = pipeline.read_next_in(system, &arena).unwrap().unwrap();
            println!("  Pipelined Query Result Rows:");
            for row in select_res.rows() {
                let val: &str = row.get_by_name("val").unwrap();
                println!("    - {}", val);
            }
        }

        // ==========================================
        // ==========================================
        println!("\n=== 5. Streaming COPY ===");
        drop(
            conn.execute_in(
                system,
                "CREATE TEMP TABLE test_copy (id int, name text);",
                deadline,
                &arena,
            )
            .unwrap(),
        );
        arena.reset_retain(64 * 1024);

        // Streaming COPY IN
        println!("  Streaming data into table using COPY IN...");
        let mut writer = conn
            .copy_in_writer(system, "COPY test_copy FROM stdin;", deadline)
            .unwrap();
        writer.write(system, b"1\tcopy_row_1\n").unwrap();
        writer.write(system, b"2\tcopy_row_2\n").unwrap();
        writer.write(system, b"3\tcopy_row_3\n").unwrap();
        let copy_in_res = writer.finish_in(system, &arena).unwrap();
        println!("  COPY IN completed: {}", copy_in_res.command_tag());

        // Streaming COPY OUT
        println!("  Streaming data out of table using COPY OUT...");
        let mut stream = conn
            .copy_out_stream(system, "COPY test_copy TO stdout;", deadline)
            .unwrap();
        let mut copy_out_data = Vec::new();
        while let Some(chunk) = stream.next_chunk(system).unwrap() {
            copy_out_data.extend_from_slice(chunk);
        }
        print!("  COPY OUT result:\n{}", String::from_utf8_lossy(&copy_out_data));

        println!("\nAll database use-cases demonstrated successfully!");
    });

    Ok(())
}
