//! Exact top-k throughput: a whole-commit scan (every row scored against every query).

use std::path::Path;
use std::time::Instant;

use anyhow::Result;
use qvr_core::{AddOptions, CommitOptions, CommitView, Store, add, commit};
use serde::Serialize;

use crate::data;

#[derive(Serialize)]
pub struct SearchResult {
    pub rows: usize,
    pub dims: usize,
    pub queries: usize,
    pub k: usize,
    /// Opening the commit: decode the manifest, map shards, check every row's id.
    pub open_s: f64,
    /// One batched scan for all queries.
    pub search_s: f64,
    /// Vector bytes scanned per second (each row is read once per batch).
    pub scan_gbps: f64,
    /// Row-query scores per second.
    pub scores_per_s: f64,
    /// The same search, one query at a time (per-query latency).
    pub single_query_s: f64,
}

pub fn run(
    dir: &Path,
    seed: u64,
    dims: usize,
    rows: usize,
    queries: usize,
    k: usize,
) -> Result<SearchResult> {
    let work = dir.join(format!("search-{rows}x{dims}"));
    if work.exists() {
        std::fs::remove_dir_all(&work)?;
    }
    std::fs::create_dir_all(&work)?;
    let store = Store::init(&work)?;
    let ids: Vec<String> = (0..rows).map(|i| format!("doc-{i:09}")).collect();
    let opts = AddOptions {
        normalized: true,
        ..AddOptions::default()
    };
    add(
        &store,
        &ids,
        data::vectors(seed, rows, dims).into(),
        dims,
        &opts,
    )?;
    let id = commit(&store, &CommitOptions::default())?;

    let t = Instant::now();
    let view = CommitView::open(&store, id)?;
    let open_s = t.elapsed().as_secs_f64();

    let q = data::vectors(seed ^ 0x5eed, queries, dims);
    let t = Instant::now();
    let hits = view.top_k(&q, k)?;
    let search_s = t.elapsed().as_secs_f64();
    anyhow::ensure!(hits.len() == queries && hits.iter().all(|h| h.len() == k.min(rows)));

    let t = Instant::now();
    view.top_k(&q[..dims], k)?;
    let single_query_s = t.elapsed().as_secs_f64();

    drop(view);
    std::fs::remove_dir_all(&work)?;
    Ok(SearchResult {
        rows,
        dims,
        queries,
        k,
        open_s,
        search_s,
        scan_gbps: (rows * dims * 4) as f64 / 1e9 / search_s,
        scores_per_s: (rows * queries) as f64 / search_s,
        single_query_s,
    })
}
