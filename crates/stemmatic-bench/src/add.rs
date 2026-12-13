//! End-to-end `add` from a real `.npy` + `ids.txt` vs raw sharded writes of the same payload.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use anyhow::Result;
use serde::Serialize;
use stemmatic_core::ingest::{Ids, MatrixFile};
use stemmatic_core::{AddOptions, CommitOptions, add, add_matrix, commit, resolve, shard, vectors};

use crate::diff::init_store;
use crate::{data, raw};

#[derive(Serialize)]
pub struct AddResult {
    pub dims: usize,
    pub rows: usize,
    pub payload_bytes: u64,
    pub threads: usize,
    pub raw_write_gbps: f64,
    pub ids_read_s: f64,
    pub add_s: f64,
    pub add_gbps: f64,
    /// add vs raw 8-thread write; the M1 target is >= 0.80.
    pub ratio: f64,
    pub commit_s: f64,
    /// commit time / add time; the M1 target is < 0.05.
    pub commit_ratio: f64,
    /// Re-embed 1% of rows (every 100th id, spread over the whole set), then commit.
    pub incr_rows: usize,
    pub incr_add_s: f64,
    pub incr_commit_s: f64,
    /// Bytes the incremental add + commit wrote, as a fraction of the first full commit's.
    pub incr_bytes_ratio: f64,
    pub raw_read_gbps: f64,
    /// `vectors(HEAD)` (every row gathered into one array, in id order); None when skipped.
    pub read: Option<ReadResult>,
}

#[derive(Serialize)]
pub struct ReadResult {
    pub seconds: f64,
    pub gbps: f64,
    /// read vs raw 8-thread read; the M1 target is >= 0.80.
    pub ratio: f64,
}

pub fn run(
    dir: &Path,
    seed: u64,
    dims: usize,
    rows: usize,
    threads: usize,
    skip_read: bool,
) -> Result<AddResult> {
    let payload_bytes = (rows * dims * 4) as u64;
    // The input .npy, then the raw files or the store (raw ones are deleted first).
    ensure_space(dir, payload_bytes * 2 + payload_bytes / 10)?;
    // One shard's worth of vectors, repeated; ids are unique, so every shard is distinct.
    let pool = data::vectors_le_bytes(seed, shard::rows_per_shard(dims), dims);

    let npy_path = dir.join("add-bench.npy");
    let ids_path = dir.join("add-bench-ids.txt");
    write_npy(&npy_path, &pool, rows, dims)?;
    write_ids(&ids_path, 0..rows)?;

    let raw = raw::sharded(dir, &pool, payload_bytes, threads)?;

    let workdir = dir.join("stem-add-bench");
    fresh_dir(&workdir)?;
    let store = init_store(&workdir, "bench/model")?;
    let npy = MatrixFile::open(&npy_path)?;
    let start = Instant::now();
    let ids = Ids::read(&ids_path, npy.rows())?;
    let ids_read_s = start.elapsed().as_secs_f64();

    let opts = AddOptions {
        threads,
        ..AddOptions::default()
    };
    let start = Instant::now();
    add_matrix(&store, &npy, &ids, &opts)?;
    let add_s = start.elapsed().as_secs_f64();
    let start = Instant::now();
    commit(
        &store,
        &CommitOptions {
            message: "bench".into(),
            ..CommitOptions::default()
        },
    )?;
    let commit_s = start.elapsed().as_secs_f64();

    let full_bytes = dir_bytes(&workdir.join(".stem/objects"))?;
    let incr_ids: Vec<&str> = (0..ids.len()).step_by(100).map(|i| ids.get(i)).collect();
    let incr_vectors = data::vectors(seed + 1, incr_ids.len(), dims);
    let start = Instant::now();
    add(&store, &incr_ids, incr_vectors.into(), dims, &opts)?;
    let incr_add_s = start.elapsed().as_secs_f64();
    let start = Instant::now();
    commit(
        &store,
        &CommitOptions {
            message: "re-embed 1%".into(),
            ..CommitOptions::default()
        },
    )?;
    let incr_commit_s = start.elapsed().as_secs_f64();
    let incr_bytes = dir_bytes(&workdir.join(".stem/objects"))? - full_bytes;
    let incr_rows = incr_ids.len();
    drop(incr_ids);

    let read_s = if skip_read {
        None
    } else {
        let head = resolve(&store, "HEAD")?;
        let start = Instant::now();
        let read = vectors(&store, head)?;
        let read_s = start.elapsed().as_secs_f64();
        anyhow::ensure!(
            read.ids.len() == rows,
            "read {} of {rows} rows",
            read.ids.len()
        );
        Some(read_s)
    };

    drop((npy, ids, store));
    fs::remove_dir_all(&workdir)?;
    fs::remove_file(&npy_path)?;
    fs::remove_file(&ids_path)?;

    let add_gbps = payload_bytes as f64 / 1e9 / add_s;
    Ok(AddResult {
        dims,
        rows,
        payload_bytes,
        threads,
        raw_write_gbps: raw.write_gbps,
        ids_read_s,
        add_s,
        add_gbps,
        ratio: add_gbps / raw.write_gbps,
        commit_s,
        commit_ratio: commit_s / add_s,
        incr_rows,
        incr_add_s,
        incr_commit_s,
        incr_bytes_ratio: incr_bytes as f64 / full_bytes as f64,
        raw_read_gbps: raw.read_gbps,
        read: read_s.map(|seconds| {
            let gbps = payload_bytes as f64 / 1e9 / seconds;
            ReadResult {
                seconds,
                gbps,
                ratio: gbps / raw.read_gbps,
            }
        }),
    })
}

/// Fail before writing anything when `dir`'s drive has less than `need` bytes free.
pub fn ensure_space(dir: &Path, need: u64) -> Result<()> {
    let free = fs4::available_space(dir)?;
    anyhow::ensure!(
        free >= need,
        "needs ~{:.0} GB free in {}, has {:.0} GB",
        need as f64 / 1e9,
        dir.display(),
        free as f64 / 1e9
    );
    Ok(())
}

/// Empty `dir`, creating it if needed.
pub fn fresh_dir(dir: &Path) -> Result<()> {
    if dir.exists() {
        fs::remove_dir_all(dir)?;
    }
    fs::create_dir_all(dir)?;
    Ok(())
}

pub fn id(i: usize) -> String {
    format!("doc{i:09}")
}

/// One [`id`] per line.
pub fn write_ids(path: &Path, rows: impl Iterator<Item = usize>) -> Result<()> {
    let mut f = BufWriter::new(File::create(path)?);
    for i in rows {
        writeln!(f, "{}", id(i))?;
    }
    f.into_inner()?.sync_all()?;
    Ok(())
}

pub fn dir_bytes(dir: &Path) -> Result<u64> {
    let mut total = 0;
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let meta = entry.metadata()?;
        total += if meta.is_dir() {
            dir_bytes(&entry.path())?
        } else {
            meta.len()
        };
    }
    Ok(total)
}

/// A v1 `.npy` header for a C-order `<f4` (rows, dims) array, padded to 64 bytes.
pub fn write_npy(path: &Path, pool: &[u8], rows: usize, dims: usize) -> Result<()> {
    let dict = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({rows}, {dims}), }}");
    let pad = 64 - (10 + dict.len() + 1) % 64;
    let header = format!("{dict}{}\n", " ".repeat(pad % 64));
    let mut f = BufWriter::with_capacity(8 << 20, File::create(path)?);
    f.write_all(b"\x93NUMPY\x01\x00")?;
    f.write_all(&u16::try_from(header.len())?.to_le_bytes())?;
    f.write_all(header.as_bytes())?;
    let mut left = rows * dims * 4;
    while left > 0 {
        let n = left.min(pool.len());
        f.write_all(&pool[..n])?;
        left -= n;
    }
    f.into_inner()?.sync_all()?;
    Ok(())
}
