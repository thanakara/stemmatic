//! `diff` cost at scale: self-diff, a 1% re-embed spread out and in one contiguous run, and a
//! cross-model diff (every case opens both commits from scratch; median of 3).

use std::path::Path;
use std::time::Instant;

use anyhow::{Result, ensure};
use serde::Serialize;
use stemmatic_core::{AddOptions, CommitOptions, Model, Store, add, checkout_orphan, commit, diff};

use crate::data;

#[derive(Serialize)]
pub struct DiffCase {
    pub case: &'static str,
    pub seconds: f64,
    pub reembedded: usize,
}

#[derive(Serialize)]
pub struct DiffResult {
    pub rows: usize,
    pub dims: usize,
    pub other_dims: usize,
    pub cases: Vec<DiffCase>,
}

fn model(name: &str) -> AddOptions {
    AddOptions {
        model: Some(Model {
            name: name.into(),
            revision: None,
        }),
        normalized: Some(true),
        ..AddOptions::default()
    }
}

pub fn run(
    dir: &Path,
    seed: u64,
    dims: usize,
    other_dims: usize,
    rows_n: usize,
) -> Result<DiffResult> {
    let work = dir.join(format!("diff-{rows_n}x{dims}"));
    if work.exists() {
        std::fs::remove_dir_all(&work)?;
    }
    std::fs::create_dir_all(&work)?;
    let store = Store::init(&work)?;
    let ids: Vec<String> = (0..rows_n).map(|i| format!("doc-{i:09}")).collect();
    let none = CommitOptions::default();

    println!("setup: {rows_n} x {dims} (main), 1% re-embed, {rows_n} x {other_dims} (model/b)");
    let a_opts = model("model-a");
    add(
        &store,
        &ids,
        data::vectors(seed, rows_n, dims).into(),
        dims,
        &a_opts,
    )?;
    let a = commit(&store, &none)?;
    // 1% re-embed, spread over the whole key range (the hard case for segment reuse).
    let picked: Vec<String> = ids.iter().step_by(100).cloned().collect();
    let fresh = data::vectors(seed ^ 0x1, picked.len(), dims);
    add(&store, &picked, fresh.into(), dims, &a_opts)?;
    let b = commit(&store, &none)?;
    // Then 1% in one contiguous run: diff b..d decodes only the segments it touches.
    let run = &ids[rows_n / 2..rows_n / 2 + rows_n / 100];
    let fresh = data::vectors(seed ^ 0x3, run.len(), dims);
    add(&store, run, fresh.into(), dims, &a_opts)?;
    let d = commit(&store, &none)?;
    checkout_orphan(&store, "model/b", false)?;
    let c_opts = model("model-b");
    let c_vectors = data::vectors(seed ^ 0x2, rows_n, other_dims);
    add(&store, &ids, c_vectors.into(), other_dims, &c_opts)?;
    let c = commit(&store, &none)?;

    let mut cases = Vec::new();
    for (case, x, y, want) in [
        ("self", a, a, 0),
        ("1% re-embed", a, b, picked.len()),
        ("1% contiguous", b, d, run.len()),
        ("cross-model", a, c, rows_n),
    ] {
        // Median of 3.
        let mut times = Vec::new();
        let mut reembedded = 0;
        for _ in 0..3 {
            let t = Instant::now();
            reembedded = diff(&store, x, y, 10)?.reembedded;
            times.push(t.elapsed().as_secs_f64());
        }
        times.sort_by(f64::total_cmp);
        let seconds = times[1];
        ensure!(reembedded == want, "{case}: {reembedded} re-embedded");
        println!("{case:<14} {seconds:>6.3} s  re-embedded {reembedded}");
        cases.push(DiffCase {
            case,
            seconds,
            reembedded,
        });
    }
    drop(store);
    std::fs::remove_dir_all(&work)?;
    Ok(DiffResult {
        rows: rows_n,
        dims,
        other_dims,
        cases,
    })
}
