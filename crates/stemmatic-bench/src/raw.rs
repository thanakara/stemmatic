//! Raw-disk and hashing baselines: the ceiling stemmatic's write/read paths are measured against.
//!
//! Two I/O shapes are measured for every case:
//! - `single`: one file, one stream (what `numpy.save` does).
//! - `parallel`: shard-sized files written/read by N threads (what stemmatic's write path does).
//!
//! Reads happen right after writes, so they are largely served from the OS page cache when
//! the data fits in RAM. stemmatic's read path is measured the same way, keeping comparisons fair.

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use serde::Serialize;

/// Size of the pre-generated data pool. Cases larger than this write the pool repeatedly,
/// so generation cost never pollutes the I/O timings.
pub const POOL_BYTES: usize = 256 << 20;
/// Default shard size from Design v1 (§2.3).
pub const SHARD_BYTES: usize = 128 << 20;
const READ_BUF: usize = 8 << 20;

#[derive(Serialize)]
pub struct IoResult {
    pub dims: usize,
    pub rows: usize,
    pub bytes: u64,
    pub single: Throughput,
    pub parallel: Throughput,
}

#[derive(Serialize)]
pub struct Throughput {
    pub write_gbps: f64,
    pub read_gbps: f64,
}

#[derive(Serialize)]
pub struct HashResult {
    pub bytes: u64,
    pub single_gbps: f64,
    pub rayon_gbps: f64,
}

pub fn disk(dir: &Path, pool: &[u8], dims: usize, rows: usize, threads: usize) -> Result<IoResult> {
    let bytes = (rows * dims * 4) as u64;
    let single = single_stream(dir, pool, bytes)?;
    let parallel = sharded(dir, pool, bytes, threads)?;
    Ok(IoResult {
        dims,
        rows,
        bytes,
        single,
        parallel,
    })
}

/// One file, written in pool-sized chunks, fsync'd, read back, deleted.
fn single_stream(dir: &Path, pool: &[u8], bytes: u64) -> Result<Throughput> {
    let path = dir.join("raw-single.bin");
    let write = timed(|| write_file(&path, pool, bytes))?;
    let read = timed(|| read_file(&path, bytes))?;
    fs::remove_file(&path)?;
    Ok(throughput(bytes, write, read))
}

/// `bytes` split into SHARD_BYTES files, written then read by `threads` workers.
pub fn sharded(dir: &Path, pool: &[u8], bytes: u64, threads: usize) -> Result<Throughput> {
    let shard = SHARD_BYTES as u64;
    let files: Vec<(PathBuf, u64)> = (0..bytes.div_ceil(shard))
        .map(|i| {
            let size = shard.min(bytes - i * shard);
            (dir.join(format!("raw-shard-{i:05}.bin")), size)
        })
        .collect();

    let write = timed(|| for_each_parallel(&files, threads, |(p, n)| write_file(p, pool, *n)))?;
    let read = timed(|| for_each_parallel(&files, threads, |(p, n)| read_file(p, *n)))?;
    for (path, _) in &files {
        fs::remove_file(path)?;
    }
    Ok(throughput(bytes, write, read))
}

/// Run `f` over `items` on `threads` scoped workers pulling from a shared index.
pub fn for_each_parallel<T, F>(items: &[T], threads: usize, f: F) -> Result<()>
where
    T: Sync,
    F: Fn(&T) -> Result<()> + Sync,
{
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        let workers: Vec<_> = (0..threads.max(1))
            .map(|_| {
                s.spawn(|| -> Result<()> {
                    while let Some(item) = items.get(next.fetch_add(1, Ordering::Relaxed)) {
                        f(item)?;
                    }
                    Ok(())
                })
            })
            .collect();
        workers
            .into_iter()
            .try_for_each(|w| w.join().expect("worker panicked"))
    })
}

fn write_file(path: &Path, pool: &[u8], bytes: u64) -> Result<()> {
    let mut file = File::create(path).with_context(|| format!("create {}", path.display()))?;
    let mut left = bytes;
    while left > 0 {
        let n = left.min(pool.len() as u64) as usize;
        file.write_all(&pool[..n])?;
        left -= n as u64;
    }
    file.sync_all()?;
    Ok(())
}

fn read_file(path: &Path, expected: u64) -> Result<()> {
    let mut file = File::open(path)?;
    let mut buf = vec![0u8; READ_BUF];
    let mut total = 0u64;
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        total += n as u64;
    }
    anyhow::ensure!(
        total == expected,
        "{}: read {total} of {expected} bytes",
        path.display()
    );
    Ok(())
}

/// blake3 throughput over the in-memory pool, single-threaded and with rayon (best of 3).
pub fn hash(pool: &[u8]) -> HashResult {
    let best = |f: &dyn Fn() -> blake3::Hash| {
        (0..3)
            .map(|_| {
                let start = Instant::now();
                std::hint::black_box(f());
                start.elapsed()
            })
            .min()
            .unwrap()
    };
    let single = best(&|| blake3::hash(pool));
    let rayon = best(&|| blake3::Hasher::new().update_rayon(pool).finalize());
    let bytes = pool.len() as u64;
    HashResult {
        bytes,
        single_gbps: gbps(bytes, single),
        rayon_gbps: gbps(bytes, rayon),
    }
}

pub fn timed(f: impl FnOnce() -> Result<()>) -> Result<Duration> {
    let start = Instant::now();
    f()?;
    Ok(start.elapsed())
}

pub fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(f64::total_cmp);
    xs[xs.len() / 2]
}

pub fn throughput(bytes: u64, write: Duration, read: Duration) -> Throughput {
    Throughput {
        write_gbps: gbps(bytes, write),
        read_gbps: gbps(bytes, read),
    }
}

/// Decimal GB/s (1 GB = 1e9 bytes), matching how disk vendors quote speeds.
fn gbps(bytes: u64, elapsed: Duration) -> f64 {
    bytes as f64 / 1e9 / elapsed.as_secs_f64()
}
