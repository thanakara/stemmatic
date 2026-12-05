//! `stemmatic-bench`: throughput benchmarks on synthetic embeddings shaped like SOTA models.

mod add;
mod cli;
mod commit;
mod data;
mod diff;
mod ingest;
mod raw;
mod remote;
mod shard;

use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::Result;
use clap::{Parser, Subcommand};
use serde::Serialize;

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[derive(Parser)]
#[command(version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Raw-disk write/read and blake3 baselines (the ceiling for stemmatic's I/O paths).
    Raw(RawArgs),
    /// stemmatic shard write/read vs raw 128 MiB files (same bytes, same threads).
    Shard(ShardArgs),
    /// End-to-end `add` from .npy + ids.txt vs raw sharded writes (the M1 target).
    Add(AddArgs),
    /// Push / pull throughput against a real HF bucket (network; run in release).
    Remote(RemoteArgs),
    /// `diff` of two commits: self, 1% re-embed (spread out, contiguous) and cross-model.
    Diff(DiffArgs),
    /// `commit` by change shape: full, 1% / 0.1% spread out, 1% as documents, 1% contiguous.
    Commit(CommitArgs),
    /// The `stem` binary end to end: time and peak memory per command, storage of 5 versions.
    Cli(CliArgs),
    /// Ingest from a cold input (evicted from the page cache): plain copies vs stemmatic shards,
    /// memory-mapped vs positioned reads.
    Ingest(IngestArgs),
    /// Drop files (directories: every file inside) from the OS page cache.
    Evict { paths: Vec<PathBuf> },
    /// Run a command; print its wall time and peak memory (Windows).
    Measure {
        #[arg(trailing_var_arg = true, required = true)]
        cmd: Vec<String>,
    },
}

#[derive(clap::Args)]
struct IngestArgs {
    #[arg(long, default_value_t = 1024)]
    dims: usize,
    #[arg(long, default_value_t = 10_000_000)]
    rows: usize,
    #[arg(long, default_value_t = 8)]
    threads: usize,
    /// Each pass runs every case; even passes in reverse order.
    #[arg(long, default_value_t = 2)]
    passes: usize,
    /// Seconds to rest the drive before each case.
    #[arg(long, default_value_t = 30)]
    rest: u64,
    /// Also time `<stem> add` end to end with this binary (repeatable, e.g. old vs new).
    #[arg(long)]
    stem: Vec<PathBuf>,
    #[arg(long, default_value = "bench-data")]
    dir: PathBuf,
    #[arg(long, default_value_t = 42)]
    seed: u64,
}

#[derive(clap::Args)]
struct CliArgs {
    #[arg(long, default_value_t = 1024)]
    dims: usize,
    /// Width of the second model's table.
    #[arg(long, default_value_t = 384)]
    other_dims: usize,
    #[arg(long, default_value_t = 1_000_000)]
    rows: usize,
    #[arg(long, default_value = "bench-data")]
    dir: PathBuf,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// The `stem` binary (default: the one next to this executable; build it in release).
    #[arg(long)]
    stem: Option<PathBuf>,
}

#[derive(clap::Args)]
struct DiffArgs {
    #[arg(long, default_value_t = 1024)]
    dims: usize,
    /// Width of the second model's branch.
    #[arg(long, default_value_t = 384)]
    other_dims: usize,
    #[arg(long, default_value_t = 1_000_000)]
    rows: usize,
    #[arg(long, default_value = "bench-data")]
    dir: PathBuf,
    #[arg(long, default_value_t = 42)]
    seed: u64,
}

#[derive(clap::Args)]
struct CommitArgs {
    #[arg(long, default_value_t = 1024)]
    dims: usize,
    #[arg(long, default_value_t = 1_000_000)]
    rows: usize,
    /// Commits per case; the median and minimum are reported.
    #[arg(long, default_value_t = 3)]
    repeats: usize,
    #[arg(long, default_value = "bench-data")]
    dir: PathBuf,
    #[arg(long, default_value_t = 42)]
    seed: u64,
}

#[derive(clap::Args)]
struct RemoteArgs {
    /// `<owner>/<bucket>`; everything goes under a throwaway `stemmatic-bench/<ts>` prefix.
    #[arg(long)]
    bucket: String,
    #[arg(long, default_value_t = 1024)]
    dims: usize,
    #[arg(long, default_value_t = 1_000_000)]
    rows: usize,
    #[arg(long, default_value = "bench-data")]
    dir: PathBuf,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Keep the remote prefix and local stores instead of deleting them.
    #[arg(long)]
    keep: bool,
}

#[derive(clap::Args)]
struct AddArgs {
    #[arg(long, default_value_t = 1024)]
    dims: usize,
    #[arg(long, default_value_t = 1_000_000)]
    rows: usize,
    #[arg(long, default_value_t = 8)]
    threads: usize,
    #[arg(long, default_value = "bench-data")]
    dir: PathBuf,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Skip the vectors(HEAD) read-back, which holds the whole payload in RAM.
    #[arg(long)]
    skip_read: bool,
}

#[derive(clap::Args)]
struct ShardArgs {
    #[arg(long, default_value_t = 1024)]
    dims: usize,
    /// Number of shards (128 MiB of vectors each).
    #[arg(long, default_value_t = 32)]
    shards: usize,
    #[arg(long, default_value_t = 8)]
    threads: usize,
    #[arg(long, default_value = "bench-data")]
    dir: PathBuf,
    #[arg(long, default_value_t = 42)]
    seed: u64,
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
        Command::Shard(args) => run_shard(&args),
        Command::Add(args) => run_add(&args),
        Command::Remote(args) => run_remote(&args),
        Command::Diff(args) => run_diff(&args),
        Command::Commit(args) => run_commit(&args),
        Command::Cli(args) => run_cli(&args),
        Command::Ingest(args) => run_ingest(&args),
        Command::Evict { paths } => {
            let n = paths
                .iter()
                .map(|p| ingest::evict_all(p))
                .sum::<Result<usize>>()?;
            println!("evicted {n} file(s)");
            Ok(())
        }
        Command::Measure { cmd } => cli::measure(&cmd),
    }
}

fn run_ingest(args: &IngestArgs) -> Result<()> {
    fs::create_dir_all(&args.dir)?;
    let r = ingest::run(args)?;
    let created_unix = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
    let out = args
        .dir
        .join("results")
        .join(format!("ingest-{created_unix}.json"));
    fs::create_dir_all(out.parent().unwrap())?;
    fs::write(&out, serde_json::to_string_pretty(&r)?)?;
    println!("results: {}", out.display());
    Ok(())
}

fn run_cli(args: &CliArgs) -> Result<()> {
    let stem = match &args.stem {
        Some(p) => p.clone(),
        None => {
            std::env::current_exe()?.with_file_name(format!("stem{}", std::env::consts::EXE_SUFFIX))
        }
    };
    anyhow::ensure!(
        stem.exists(),
        "{} not found: build it with `cargo build --release -p stemmatic-cli`",
        stem.display()
    );
    fs::create_dir_all(&args.dir)?;
    let r = cli::run(
        &args.dir,
        &stem,
        args.seed,
        args.dims,
        args.other_dims,
        args.rows,
    )?;
    println!(
        "{:>8} {:>12} {:>12} {:>7}",
        "versions", "stem GB", "copies GB", "ratio"
    );
    for v in &r.versions {
        println!(
            "{:>8} {:>12.2} {:>12.2} {:>6.1}%",
            v.version,
            v.store_bytes as f64 / 1e9,
            v.copies_bytes as f64 / 1e9,
            100.0 * v.store_bytes as f64 / v.copies_bytes as f64
        );
    }
    let created_unix = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
    let out = args
        .dir
        .join("results")
        .join(format!("cli-{created_unix}.json"));
    fs::create_dir_all(out.parent().unwrap())?;
    fs::write(&out, serde_json::to_string_pretty(&r)?)?;
    println!("results: {}", out.display());
    Ok(())
}

fn run_diff(args: &DiffArgs) -> Result<()> {
    fs::create_dir_all(&args.dir)?;
    let r = diff::run(&args.dir, args.seed, args.dims, args.other_dims, args.rows)?;
    let created_unix = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
    let out = args
        .dir
        .join("results")
        .join(format!("diff-{created_unix}.json"));
    fs::create_dir_all(out.parent().unwrap())?;
    fs::write(&out, serde_json::to_string_pretty(&r)?)?;
    println!("results: {}", out.display());
    Ok(())
}

fn run_commit(args: &CommitArgs) -> Result<()> {
    fs::create_dir_all(&args.dir)?;
    let r = commit::run(&args.dir, args.seed, args.dims, args.rows, args.repeats)?;
    let created_unix = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
    let out = args
        .dir
        .join("results")
        .join(format!("commit-{created_unix}.json"));
    fs::create_dir_all(out.parent().unwrap())?;
    fs::write(&out, serde_json::to_string_pretty(&r)?)?;
    println!("results: {}", out.display());
    Ok(())
}

fn run_add(args: &AddArgs) -> Result<()> {
    fs::create_dir_all(&args.dir)?;
    let r = add::run(
        &args.dir,
        args.seed,
        args.dims,
        args.rows,
        args.threads,
        args.skip_read,
    )?;
    println!(
        "add {} x {} ({:.2} GB) with {} threads: {:.2} s = {:.2} GB/s; raw {:.2} GB/s; ratio {:.0}% (ids.txt read {:.2} s)",
        r.rows,
        r.dims,
        r.payload_bytes as f64 / 1e9,
        r.threads,
        r.add_s,
        r.add_gbps,
        r.raw_write_gbps,
        r.ratio * 100.0,
        r.ids_read_s
    );
    println!(
        "commit {:.3} s = {:.1}% of add time",
        r.commit_s,
        r.commit_ratio * 100.0
    );
    println!(
        "incremental: re-embed {} rows (1%): add {:.3} s, commit {:.3} s; wrote {:.2}% of the full commit's bytes",
        r.incr_rows,
        r.incr_add_s,
        r.incr_commit_s,
        r.incr_bytes_ratio * 100.0
    );
    match &r.read {
        Some(read) => println!(
            "read vectors(HEAD): {:.2} s = {:.2} GB/s; raw read {:.2} GB/s; ratio {:.0}%",
            read.seconds,
            read.gbps,
            r.raw_read_gbps,
            read.ratio * 100.0
        ),
        None => println!("read vectors(HEAD): skipped"),
    }
    let created_unix = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
    let out = args
        .dir
        .join("results")
        .join(format!("add-{created_unix}.json"));
    fs::create_dir_all(out.parent().unwrap())?;
    fs::write(&out, serde_json::to_string_pretty(&r)?)?;
    println!("results: {}", out.display());
    Ok(())
}

fn run_remote(args: &RemoteArgs) -> Result<()> {
    fs::create_dir_all(&args.dir)?;
    let r = remote::run(
        &args.dir,
        &args.bucket,
        args.seed,
        args.rows,
        args.dims,
        args.keep,
    )?;
    println!(
        "{} x {} ({:.2} GB) via {}",
        r.rows,
        r.dims,
        r.payload_bytes as f64 / 1e9,
        r.url
    );
    println!(
        "{:>16} {:>9} {:>8} {:>12} {:>9}",
        "", "seconds", "objects", "MB", "Mbit/s"
    );
    for (name, s) in [
        ("full push", &r.full_push),
        ("unchanged push", &r.unchanged_push),
        ("1% push", &r.incr_push),
        ("fresh pull", &r.fresh_pull),
    ] {
        println!(
            "{name:>16} {:>9.2} {:>8} {:>12.1} {:>9.1}",
            s.seconds,
            s.objects,
            s.bytes as f64 / 1e6,
            s.mbit_s
        );
    }
    println!(
        "1% push sent {:.2}% of the full push's bytes; pulled store verified: {}",
        100.0 * r.incr_push.bytes as f64 / r.full_push.bytes as f64,
        r.verified
    );
    let created_unix = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
    let out = args
        .dir
        .join("results")
        .join(format!("remote-{created_unix}.json"));
    fs::create_dir_all(out.parent().unwrap())?;
    fs::write(&out, serde_json::to_string_pretty(&r)?)?;
    println!("results: {}", out.display());
    Ok(())
}

fn run_shard(args: &ShardArgs) -> Result<()> {
    fs::create_dir_all(&args.dir)?;
    let r = shard::run(&args.dir, args.seed, args.dims, args.shards, args.threads)?;
    println!(
        "{} shards x {} rows x {} dims = {:.2} GB payload, {} threads",
        r.shards,
        r.rows_per_shard,
        r.dims,
        r.payload_bytes as f64 / 1e9,
        r.threads
    );
    println!("{:>6} {:>12} {:>12}", "", "write GB/s", "read GB/s");
    println!(
        "{:>6} {:>12.2} {:>12.2}",
        "raw", r.raw.write_gbps, r.raw.read_gbps
    );
    println!(
        "{:>6} {:>12.2} {:>12.2}",
        "stem", r.stem.write_gbps, r.stem.read_gbps
    );
    println!(
        "{:>6} {:>11.0}% {:>11.0}%",
        "ratio",
        r.write_ratio * 100.0,
        r.read_ratio * 100.0
    );
    let created_unix = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
    let out = args
        .dir
        .join("results")
        .join(format!("shard-{created_unix}.json"));
    fs::create_dir_all(out.parent().unwrap())?;
    fs::write(&out, serde_json::to_string_pretty(&r)?)?;
    println!("results: {}", out.display());
    Ok(())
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
