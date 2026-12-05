//! stemmatic shard write/read vs raw 128 MiB files, same total bytes, same thread count.

use std::fs;
use std::path::Path;

use anyhow::Result;
use serde::Serialize;
use stemmatic_core::{Shard, Store, shard};

use crate::{data, raw};

#[derive(Serialize)]
pub struct ShardResult {
    pub dims: usize,
    pub shards: usize,
    pub rows_per_shard: usize,
    /// Vector payload bytes; both sides are measured against this.
    pub payload_bytes: u64,
    pub threads: usize,
    pub raw: raw::Throughput,
    pub stem: raw::Throughput,
    pub write_ratio: f64,
    pub read_ratio: f64,
}

pub fn run(
    dir: &Path,
    seed: u64,
    dims: usize,
    shards: usize,
    threads: usize,
) -> Result<ShardResult> {
    let rows = shard::rows_per_shard(dims);
    let vectors = data::vectors(seed, rows, dims);
    let payload_bytes = (shards * rows * dims * 4) as u64;
    // Distinct ids per shard, so every shard is a distinct object; generated before timing.
    let ids: Vec<Vec<String>> = (0..shards)
        .map(|s| (0..rows).map(|r| format!("s{s:04}-doc{r:08}")).collect())
        .collect();

    let pool: Vec<u8> = vectors.iter().flat_map(|x| x.to_le_bytes()).collect();
    let raw = raw::sharded(dir, &pool, payload_bytes, threads)?;

    let workdir = dir.join("stem-shard-bench");
    if workdir.exists() {
        fs::remove_dir_all(&workdir)?;
    }
    fs::create_dir_all(&workdir)?;
    let store = Store::init(&workdir)?;

    let written = std::sync::Mutex::new(Vec::with_capacity(shards));
    let write = raw::timed(|| {
        raw::for_each_parallel(&ids, threads, |shard_ids| {
            let id = shard::write(&store, shard_ids, &vectors, dims)?;
            written.lock().unwrap().push(id);
            Ok(())
        })
    })?;
    let written = written.into_inner().unwrap();
    anyhow::ensure!(
        written.len() == shards,
        "wrote {} of {shards} shards",
        written.len()
    );

    let read = raw::timed(|| {
        raw::for_each_parallel(&written, threads, |id| {
            let shard = Shard::open(&store, *id)?;
            let sum: f32 = shard.vectors().iter().sum();
            std::hint::black_box(sum);
            Ok(())
        })
    })?;
    drop(store);
    fs::remove_dir_all(&workdir)?;

    let stem = raw::throughput(payload_bytes, write, read);
    Ok(ShardResult {
        dims,
        shards,
        rows_per_shard: rows,
        payload_bytes,
        threads,
        write_ratio: stem.write_gbps / raw.write_gbps,
        read_ratio: stem.read_gbps / raw.read_gbps,
        raw,
        stem,
    })
}
