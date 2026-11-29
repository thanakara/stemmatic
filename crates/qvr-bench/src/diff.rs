//! `diff` cost at scale: self-diff, a 1% re-embed, and a cross-model diff, each without and
//! with an eval set (every case opens both commits from scratch).

use std::path::Path;
use std::time::Instant;

use anyhow::{Result, ensure};
use qvr_core::{
    AddOptions, Commit, CommitOptions, EvalQuery, EvalSet, Model, ObjectId, Store, add,
    checkout_orphan, commit, diff,
};
use serde::Serialize;

use crate::data;

#[derive(Serialize)]
pub struct DiffCase {
    pub case: &'static str,
    pub eval: bool,
    pub seconds: f64,
    pub reembedded: usize,
    pub jaccard: Option<f64>,
}

#[derive(Serialize)]
pub struct DiffResult {
    pub rows: usize,
    pub dims: usize,
    pub other_dims: usize,
    pub queries: usize,
    pub k: usize,
    pub cases: Vec<DiffCase>,
}

fn model(name: &str) -> AddOptions {
    AddOptions {
        model: Some(Model {
            name: name.into(),
            revision: None,
        }),
        normalized: true,
        ..AddOptions::default()
    }
}

fn space(store: &Store, id: ObjectId) -> Result<String> {
    Ok(Commit::read(store, id)?.space.fingerprint)
}

fn rows(flat: Vec<f32>, dims: usize) -> Vec<Vec<f32>> {
    flat.chunks_exact(dims).map(<[f32]>::to_vec).collect()
}

#[allow(clippy::too_many_arguments)]
pub fn run(
    dir: &Path,
    seed: u64,
    dims: usize,
    other_dims: usize,
    rows_n: usize,
    queries: usize,
    k: usize,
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
    checkout_orphan(&store, "model/b", false)?;
    let c_opts = model("model-b");
    let c_vectors = data::vectors(seed ^ 0x2, rows_n, other_dims);
    add(&store, &ids, c_vectors.into(), other_dims, &c_opts)?;
    let c = commit(&store, &none)?;

    let set = EvalSet {
        name: "bench".into(),
        k,
        queries: (0..queries)
            .map(|i| EvalQuery {
                id: format!("q{i}"),
                text: None,
            })
            .collect(),
        vectors: [
            (
                space(&store, a)?,
                rows(data::vectors(seed ^ 0x5eed, queries, dims), dims),
            ),
            (
                space(&store, c)?,
                rows(
                    data::vectors(seed ^ 0x5eed, queries, other_dims),
                    other_dims,
                ),
            ),
        ]
        .into(),
    };

    let mut cases = Vec::new();
    for (case, x, y, want) in [
        ("self", a, a, 0),
        ("1% re-embed", a, b, picked.len()),
        ("cross-model", a, c, rows_n),
    ] {
        for eval in [false, true] {
            let t = Instant::now();
            let r = diff(&store, x, y, eval.then_some(&set), 10)?;
            let seconds = t.elapsed().as_secs_f64();
            ensure!(r.reembedded == want, "{case}: {} re-embedded", r.reembedded);
            let jaccard = r.eval.map(|e| e.jaccard);
            println!(
                "{case:<12} eval={eval:<5} {seconds:>6.2} s  re-embedded {}{}",
                r.reembedded,
                jaccard.map_or_else(String::new, |j| format!("  jaccard {j:.3}"))
            );
            cases.push(DiffCase {
                case,
                eval,
                seconds,
                reembedded: r.reembedded,
                jaccard,
            });
        }
    }
    drop(store);
    std::fs::remove_dir_all(&work)?;
    Ok(DiffResult {
        rows: rows_n,
        dims,
        other_dims,
        queries,
        k,
        cases,
    })
}
