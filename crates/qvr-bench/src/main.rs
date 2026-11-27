//! `qvr-bench`: throughput benchmarks on synthetic embeddings shaped like SOTA models.

mod data;
mod raw;

use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::Result;
use clap::{Parser, Subcommand};
use serde::Serialize;

#[derive(Parser)]
#[command(version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Raw-disk write/read and blake3 baselines (the ceiling for qvr's I/O paths).
    Raw(RawArgs),
}

#[derive(clap::Args)]
struct RawArgs {
    /// Embedding widths to test.
    #[arg(long, value_delimiter = ',', default_values_t = [768, 1024, 2560, 4096])]
    dims: Vec<usize>,
    /// Row counts to test.
    #[arg(long, value_delimiter = ',', default_values_t = [100_000, 1_000_000])]
    rows: Vec<usize>,
    /// Scratch directory for data and results.
    #[arg(long, default_value = "bench-data")]
    dir: PathBuf,
    /// Skip cases larger than this many GB.
    #[arg(long, default_value_t = 40.0)]
    max_gb: f64,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Worker threads for the sharded (parallel) I/O mode.
    #[arg(long, default_value_t = 8)]
    threads: usize,
}

#[derive(Serialize)]
struct Report {
    kind: &'static str,
    created_unix: u64,
    seed: u64,
    threads: usize,
    shard_bytes: usize,
    machine: Machine,
    hash: raw::HashResult,
    io: Vec<raw::IoResult>,
    skipped: Vec<String>,
}

#[derive(Serialize)]
struct Machine {
    os: &'static str,
    arch: &'static str,
    logical_cpus: usize,
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Raw(args) => run_raw(&args),
    }
}

fn run_raw(args: &RawArgs) -> Result<()> {
    fs::create_dir_all(&args.dir)?;
    let pool = data::vectors_le_bytes(args.seed, raw::POOL_BYTES / 4096, 1024);

    let hash = raw::hash(&pool);
    println!(
        "blake3: {:.2} GB/s single, {:.2} GB/s rayon",
        hash.single_gbps, hash.rayon_gbps
    );

    println!(
        "{:>5} {:>10} {:>8} | {:>12} {:>12} | {:>12} {:>12}",
        "",
        "",
        "",
        "single",
        "",
        format!("{} threads", args.threads),
        ""
    );
    println!(
        "{:>5} {:>10} {:>8} | {:>12} {:>12} | {:>12} {:>12}",
        "dims", "rows", "GB", "write GB/s", "read GB/s", "write GB/s", "read GB/s"
    );
    let (mut io, mut skipped) = (Vec::new(), Vec::new());
    for &rows in &args.rows {
        for &dims in &args.dims {
            let gb = (rows * dims * 4) as f64 / 1e9;
            let free_gb = fs4::available_space(&args.dir)? as f64 / 1e9;
            if gb > args.max_gb || gb * 1.1 > free_gb {
                let why = format!(
                    "{dims}x{rows}: {gb:.1} GB (max {}, free {free_gb:.0})",
                    args.max_gb
                );
                println!("{dims:>5} {rows:>10} {gb:>8.2}   skipped");
                skipped.push(why);
                continue;
            }
            let r = raw::disk(&args.dir, &pool, dims, rows, args.threads)?;
            println!(
                "{dims:>5} {rows:>10} {gb:>8.2} | {:>12.2} {:>12.2} | {:>12.2} {:>12.2}",
                r.single.write_gbps,
                r.single.read_gbps,
                r.parallel.write_gbps,
                r.parallel.read_gbps
            );
            io.push(r);
        }
    }

    let created_unix = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
    let report = Report {
        kind: "raw",
        created_unix,
        seed: args.seed,
        threads: args.threads,
        shard_bytes: raw::SHARD_BYTES,
        machine: Machine {
            os: std::env::consts::OS,
            arch: std::env::consts::ARCH,
            logical_cpus: std::thread::available_parallelism()?.get(),
        },
        hash,
        io,
        skipped,
    };
    let out = args
        .dir
        .join("results")
        .join(format!("raw-{created_unix}.json"));
    fs::create_dir_all(out.parent().unwrap())?;
    fs::write(&out, serde_json::to_string_pretty(&report)?)?;
    println!("results: {}", out.display());
    Ok(())
}
