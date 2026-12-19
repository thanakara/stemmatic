//! `diff` cost at scale: self-diff, a 1% re-embed spread out and in one contiguous run, and a
//! cross-model diff (every case opens both commits from scratch; median of 3).

use std::path::Path;
use std::time::Instant;

use anyhow::{Result, ensure};
use serde::Serialize;
use stemmatic_core::{
    AddOptions, CommitOptions, Model, Store, add, checkout_orphan, commit, diff, set_model,
};

use crate::add::fresh_dir;
use crate::data;
use crate::raw::median;

#[derive(Serialize)]
pub struct DiffCase {
    pub case: &'static str,
    pub seconds: f64,
    pub changed: usize,
}

#[derive(Serialize)]
pub struct DiffResult {
    pub rows: usize,
    pub dims: usize,
    pub other_dims: usize,
    pub cases: Vec<DiffCase>,
}

/// Configure the current branch's model as the local `<name>@bench` (add needs one).
pub fn configure(store: &Store, name: &str) -> Result<()> {
    let model = Model::parse(&format!("{name}@bench"));
    set_model(store, model, true, &stemmatic_hf::HubModels)?;
    Ok(())
}

/// A fresh store in `dir` with `main` configured as `name` (see [`configure`]).
pub fn init_store(dir: &Path, name: &str) -> Result<Store> {
    let store = Store::init(dir)?;
    configure(&store, name)?;
    Ok(store)
}

pub fn run(
    dir: &Path,
    seed: u64,
    dims: usize,
    other_dims: usize,
    rows_n: usize,
) -> Result<DiffResult> {
    let work = dir.join(format!("diff-{rows_n}x{dims}"));
    fresh_dir(&work)?;
    let store = init_store(&work, "model-a")?;
    let ids: Vec<String> = (0..rows_n).map(|i| format!("doc-{i:09}")).collect();
    let commit_opts = CommitOptions {
        message: "bench".into(),
        ..CommitOptions::default()
    };

    println!("setup: {rows_n} x {dims} (main), 1% re-embed, {rows_n} x {other_dims} (model/b)");
    let opts = AddOptions::default();
    let patch = AddOptions {
        patch: true,
        ..AddOptions::default()
    };
    add(
        &store,
        &ids,
        data::vectors(seed, rows_n, dims).into(),
        dims,
        &opts,
    )?;
    let a = commit(&store, &commit_opts)?;
    // 1% re-embed, spread over the whole key range (the hard case for segment reuse).
    let picked: Vec<String> = ids.iter().step_by(100).cloned().collect();
    let fresh = data::vectors(seed ^ 0x1, picked.len(), dims);
    add(&store, &picked, fresh.into(), dims, &patch)?;
    let b = commit(&store, &commit_opts)?;
    // Then 1% in one contiguous run: diff b..d decodes only the segments it touches.
    let run = &ids[rows_n / 2..rows_n / 2 + rows_n / 100];
    let fresh = data::vectors(seed ^ 0x3, run.len(), dims);
    add(&store, run, fresh.into(), dims, &patch)?;
    let d = commit(&store, &commit_opts)?;
    checkout_orphan(&store, "model/b", false)?;
    configure(&store, "model-b")?;
    let c_vectors = data::vectors(seed ^ 0x2, rows_n, other_dims);
    add(&store, &ids, c_vectors.into(), other_dims, &opts)?;
    let c = commit(&store, &commit_opts)?;

    let mut cases = Vec::new();
    for (case, x, y, want) in [
        ("self", a, a, 0),
        ("1% re-embed", a, b, picked.len()),
        ("1% contiguous", b, d, run.len()),
        ("cross-model", a, c, rows_n),
    ] {
        let mut times = Vec::new();
        let mut changed = 0;
        for _ in 0..3 {
            let t = Instant::now();
            changed = diff(&store, x, y, 10)?.changed;
            times.push(t.elapsed().as_secs_f64());
        }
        let seconds = median(times);
        ensure!(changed == want, "{case}: {changed} changed");
        println!("{case:<14} {seconds:>6.3} s  changed {changed}");
        cases.push(DiffCase {
            case,
            seconds,
            changed,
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
