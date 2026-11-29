use std::collections::{BTreeMap, HashSet};

use arrow_buffer::ScalarBuffer;
use qvr_core::{
    AddOptions, Commit, CommitOptions, CommitView, Error, EvalQuery, EvalSet, Model, ObjectId,
    Store, add, checkout_orphan, commit, diff, rm,
};

/// Deterministic pseudo-random floats in [-1, 1).
fn floats(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn unit(seed: u64, rows: usize, dims: usize) -> Vec<f32> {
    let mut v = floats(seed, rows * dims);
    for r in v.chunks_exact_mut(dims) {
        let n = r.iter().map(|x| x * x).sum::<f32>().sqrt();
        r.iter_mut().for_each(|x| *x /= n);
    }
    v
}

fn ids(n: usize) -> Vec<String> {
    (0..n).map(|i| format!("doc-{i:05}")).collect()
}

fn opts(model: &str) -> AddOptions {
    AddOptions {
        model: Some(Model {
            name: model.into(),
            revision: None,
        }),
        normalized: true,
        rows_per_shard: Some(300),
        ..AddOptions::default()
    }
}

fn stage(store: &Store, ids: &[String], values: Vec<f32>, dims: usize, model: &str) {
    add(store, ids, ScalarBuffer::from(values), dims, &opts(model)).unwrap();
}

fn commit_now(store: &Store, msg: &str) -> ObjectId {
    let opts = CommitOptions {
        message: msg.into(),
        created_at: Some(1),
        ..CommitOptions::default()
    };
    commit(store, &opts).unwrap()
}

fn fingerprint(store: &Store, id: ObjectId) -> String {
    Commit::read(store, id).unwrap().space.fingerprint
}

fn eval_set(k: usize, vectors: BTreeMap<String, Vec<Vec<f32>>>) -> EvalSet {
    let n = vectors.values().next().unwrap().len();
    EvalSet {
        name: "faq".into(),
        k,
        queries: (0..n)
            .map(|i| EvalQuery {
                id: format!("q{i}"),
                text: None,
            })
            .collect(),
        vectors,
    }
}

fn rows(flat: &[f32], dims: usize) -> Vec<Vec<f32>> {
    flat.chunks_exact(dims).map(<[f32]>::to_vec).collect()
}

fn naive_distance(x: &[f32], y: &[f32]) -> f64 {
    let d = |a: &[f32], b: &[f32]| -> f64 {
        a.iter()
            .zip(b)
            .map(|(&p, &q)| f64::from(p) * f64::from(q))
            .sum()
    };
    1.0 - d(x, y) / (d(x, x) * d(y, y)).sqrt()
}

/// Exit criterion 2: a version diffed against itself has overlap 1.0 and drift 0.
#[test]
fn self_diff_is_identity() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::init(dir.path()).unwrap();
    let (n, d) = (1_000, 16);
    stage(&store, &ids(n), unit(1, n, d), d, "model-a");
    let a = commit_now(&store, "a");
    let set = eval_set(
        10,
        [(fingerprint(&store, a), rows(&unit(2, 7, d), d))].into(),
    );

    let r = diff(&store, a, a, Some(&set), 10).unwrap();
    assert!(r.same_space);
    assert_eq!(
        (r.added, r.removed, r.reembedded, r.unchanged),
        (0, 0, 0, n)
    );
    let drift = r.drift.unwrap();
    assert_eq!((drift.count, drift.mean, drift.max), (0, 0.0, 0.0));
    assert!(drift.most_moved.is_empty());
    let e = r.eval.unwrap();
    assert_eq!((e.k, e.queries, e.jaccard, e.recall), (10, 7, 1.0, 1.0));
    assert!(e.most_changed.is_empty());

    // Re-adding identical vectors moves them to a new shard, but that's not a change.
    let same: Vec<String> = ids(n).into_iter().step_by(97).collect();
    let all = unit(1, n, d);
    let values: Vec<f32> = (0..n)
        .step_by(97)
        .flat_map(|i| all[i * d..(i + 1) * d].to_vec())
        .collect();
    stage(&store, &same, values, d, "model-a");
    let b = commit_now(&store, "same vectors, new shard");
    let (va, vb) = (
        CommitView::open(&store, a).unwrap(),
        CommitView::open(&store, b).unwrap(),
    );
    let relocated = va
        .records()
        .iter()
        .zip(vb.records())
        .filter(|(x, y)| x.location != y.location)
        .count();
    assert_eq!(relocated, same.len(), "the re-added rows did move");
    drop((va, vb));
    let r = diff(&store, a, b, Some(&set), 10).unwrap();
    assert_eq!(
        (r.added, r.removed, r.reembedded, r.unchanged),
        (0, 0, 0, n)
    );
    assert_eq!(r.eval.unwrap().jaccard, 1.0);
}

/// A 1% re-embed shows exactly those ids as re-embedded, with drift > 0.
#[test]
fn one_percent_reembed() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::init(dir.path()).unwrap();
    let (n, d) = (1_000, 16);
    let base = unit(1, n, d);
    stage(&store, &ids(n), base.clone(), d, "model-a");
    let a = commit_now(&store, "a");

    let picked: Vec<usize> = (7..n).step_by(100).collect(); // 10 ids
    let fresh = unit(9, picked.len(), d);
    let reembed: Vec<String> = picked.iter().map(|&i| format!("doc-{i:05}")).collect();
    stage(&store, &reembed, fresh.clone(), d, "model-a");
    let new_ids: Vec<String> = (0..3).map(|i| format!("new-{i}")).collect();
    stage(&store, &new_ids, unit(5, 3, d), d, "model-a");
    rm(&store, &["doc-00001", "doc-00002"]).unwrap();
    let b = commit_now(&store, "b");

    let r = diff(&store, a, b, None, 100).unwrap();
    assert!(r.same_space && r.eval.is_none());
    assert_eq!(
        (r.added, r.removed, r.reembedded, r.unchanged),
        (3, 2, 10, n - 2 - 10)
    );
    let drift = r.drift.unwrap();
    assert_eq!(drift.count, 10);
    let got: HashSet<&str> = drift
        .most_moved
        .iter()
        .map(|m| m.chunk_id.as_str())
        .collect();
    assert_eq!(got, reembed.iter().map(String::as_str).collect());
    for m in &drift.most_moved {
        let i: usize = m.chunk_id[4..].parse().unwrap();
        let k = picked.iter().position(|&p| p == i).unwrap();
        let want = naive_distance(&base[i * d..(i + 1) * d], &fresh[k * d..(k + 1) * d]);
        assert!(
            (f64::from(m.distance) - want).abs() < 1e-5,
            "{}: {} vs {want}",
            m.chunk_id,
            m.distance
        );
        assert!(m.distance > 0.0);
    }
    let dist: Vec<f32> = drift.most_moved.iter().map(|m| m.distance).collect();
    assert!(dist.windows(2).all(|w| w[0] >= w[1]), "largest first");
    assert_eq!(drift.max, dist[0]);
    assert_eq!(drift.p95, dist[0], "nearest rank: 95% of 10 is the 10th");
    assert_eq!(drift.p50, dist[5], "the 5th smallest");
    let mean = dist.iter().map(|&x| f64::from(x)).sum::<f64>() / 10.0;
    assert!((drift.mean - mean).abs() < 1e-9);

    // `top` caps the list, not the stats.
    let r = diff(&store, a, b, None, 3).unwrap();
    let capped = r.drift.unwrap();
    assert_eq!((capped.count, capped.most_moved.len()), (10, 3));
    assert_eq!(capped.most_moved[..], drift.most_moved[..3]);
    // The reverse direction swaps added and removed.
    let r = diff(&store, b, a, None, 3).unwrap();
    assert_eq!((r.added, r.removed, r.reembedded), (2, 3, 10));
}

/// A model relabel (another space, same dims, identical vectors) changes nothing, even
/// though the spaces differ; one really re-embedded row still counts.
#[test]
fn relabel_across_spaces_compares_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::init(dir.path()).unwrap();
    let (n, d) = (400, 8);
    let mut values = unit(1, n, d);
    stage(&store, &ids(n), values.clone(), d, "model-a");
    let a = commit_now(&store, "a");
    checkout_orphan(&store, "relabel", false).unwrap();
    values[..d].copy_from_slice(&unit(2, 1, d)); // doc-00000 differs
    stage(&store, &ids(n), values, d, "model-a-renamed");
    let b = commit_now(&store, "b");

    let r = diff(&store, a, b, None, 10).unwrap();
    assert!(!r.same_space && r.drift.is_none());
    assert_eq!(
        (r.added, r.removed, r.reembedded, r.unchanged),
        (0, 0, 1, n - 1)
    );
}

/// Across models drift is skipped, while eval overlap is still computed per side.
#[test]
fn cross_model_eval() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::init(dir.path()).unwrap();
    let (n, d, k) = (500, 8, 5);
    let base = unit(1, n, d);
    stage(&store, &ids(n), base.clone(), d, "model-a");
    let a = commit_now(&store, "a");
    let queries = unit(3, 4, d);

    // Model B: the same vectors zero-padded to 2d dims, so every cosine is unchanged...
    let pad = |v: &[f32]| -> Vec<f32> {
        v.chunks_exact(d)
            .flat_map(|r| r.iter().copied().chain(std::iter::repeat_n(0.0, d)))
            .collect()
    };
    // ...except one doc outside q0's top-k in A, which becomes q0 itself.
    let view_a = CommitView::open(&store, a).unwrap();
    let top_a: Vec<String> = view_a.top_k(&queries[..d], k).unwrap()[0]
        .iter()
        .map(|h| view_a.records()[h.index as usize].chunk_id.clone())
        .collect();
    drop(view_a);
    let target = ids(n)
        .into_iter()
        .rev()
        .find(|id| !top_a.contains(id))
        .unwrap();
    let t: usize = target[4..].parse().unwrap();
    let mut b_values = pad(&base);
    b_values[t * 2 * d..(t + 1) * 2 * d].copy_from_slice(&pad(&queries[..d]));

    checkout_orphan(&store, "model/b", false).unwrap();
    stage(&store, &ids(n), b_values, 2 * d, "model-b");
    let b = commit_now(&store, "b");

    let (fa, fb) = (fingerprint(&store, a), fingerprint(&store, b));
    assert_ne!(fa, fb);
    let set = eval_set(
        k,
        [
            (fa.clone(), rows(&queries, d)),
            (fb.clone(), rows(&pad(&queries), 2 * d)),
        ]
        .into(),
    );

    let r = diff(&store, a, b, Some(&set), 10).unwrap();
    assert!(!r.same_space);
    assert!(r.drift.is_none(), "no drift across spaces");
    assert_eq!(
        (r.added, r.removed, r.reembedded, r.unchanged),
        (0, 0, n, 0),
        "different dims: every vector differs"
    );
    let e = r.eval.unwrap();
    let q0 = e.most_changed.iter().find(|c| c.id == "q0").unwrap();
    assert_eq!(q0.entered, std::slice::from_ref(&target));
    assert_eq!(
        q0.left,
        [top_a[k - 1].clone()],
        "the last of A's top-k drops out"
    );
    assert_eq!(q0.jaccard, (k - 1) as f64 / (k + 1) as f64);
    assert_eq!(q0.recall, (k - 1) as f64 / k as f64);
    assert!(e.jaccard < 1.0 && e.recall < 1.0);
    assert!(
        e.most_changed
            .windows(2)
            .all(|w| w[0].jaccard <= w[1].jaccard)
    );

    // Each side needs its own space's query vectors.
    let only_a = eval_set(k, [(fa, rows(&queries, d))].into());
    assert!(diff(&store, a, a, Some(&only_a), 10).is_ok());
    match diff(&store, a, b, Some(&only_a), 10) {
        Err(Error::EvalSpaceMissing { fingerprint, .. }) => assert_eq!(fingerprint, fb),
        other => panic!("expected EvalSpaceMissing, got {other:?}"),
    }
}
