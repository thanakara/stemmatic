use std::collections::HashSet;

use arrow_buffer::ScalarBuffer;
use stemmatic_core::{
    AddOptions, Commit, CommitOptions, CommitView, ObjectId, ObjectKind, Store, add,
    checkout_orphan, commit, diff, manifest, rm,
};

mod common;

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

/// Stage on the current branch as a patch, configured as the local `<model>@r1` if it has no
/// model yet.
fn stage(store: &Store, ids: &[String], values: Vec<f32>, dims: usize, model: &str) {
    if stemmatic_core::model(store).unwrap().is_none() {
        common::configure(store, &format!("{model}@r1"));
    }
    let opts = AddOptions {
        patch: true,
        rows_per_shard: Some(300),
        ..AddOptions::default()
    };
    add(store, ids, ScalarBuffer::from(values), dims, &opts).unwrap();
}

fn commit_now(store: &Store, msg: &str) -> ObjectId {
    let opts = CommitOptions {
        message: msg.into(),
        created_at: Some(1),
    };
    commit(store, &opts).unwrap()
}

fn fingerprint(store: &Store, id: ObjectId) -> String {
    Commit::read(store, id).unwrap().space.fingerprint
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

/// A version diffed against itself changes nothing and has drift 0.
#[test]
fn self_diff_is_identity() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::init(dir.path()).unwrap();
    let (n, d) = (1_000, 16);
    stage(&store, &ids(n), unit(1, n, d), d, "model-a");
    let a = commit_now(&store, "a");

    let r = diff(&store, a, a, 10).unwrap();
    assert!(r.same_space);
    assert_eq!((r.added, r.removed, r.changed, r.unchanged), (0, 0, 0, n));
    let drift = r.drift.unwrap();
    assert_eq!((drift.count, drift.mean, drift.max), (0, 0.0, 0.0));
    assert!(drift.most_moved.is_empty());

    // Re-adding identical vectors keeps their old location (commit), and is no change.
    let same: Vec<String> = ids(n).into_iter().step_by(97).collect();
    let all = unit(1, n, d);
    let values: Vec<f32> = (0..n)
        .step_by(97)
        .flat_map(|i| all[i * d..(i + 1) * d].to_vec())
        .collect();
    stage(&store, &same, values, d, "model-a");
    let b = commit_now(&store, "same vectors again");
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
    assert_eq!(relocated, 0, "identical re-adds keep their location");
    drop((va, vb));
    let r = diff(&store, a, b, 10).unwrap();
    assert_eq!((r.added, r.removed, r.changed, r.unchanged), (0, 0, 0, n));
}

/// A 1% re-embed shows exactly those ids as changed, with drift > 0.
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

    let r = diff(&store, a, b, 100).unwrap();
    assert!(r.same_space);
    assert_eq!(
        (r.added, r.removed, r.changed, r.unchanged),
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
    let r = diff(&store, a, b, 3).unwrap();
    let capped = r.drift.unwrap();
    assert_eq!((capped.count, capped.most_moved.len()), (10, 3));
    assert_eq!(capped.most_moved[..], drift.most_moved[..3]);
    // The reverse direction swaps added and removed.
    let r = diff(&store, b, a, 3).unwrap();
    assert_eq!((r.added, r.removed, r.changed), (2, 3, 10));
}

/// A model relabel (another space, same dims, identical vectors) changes nothing, even
/// though the spaces differ; one row with other vector bytes still counts.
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

    let r = diff(&store, a, b, 10).unwrap();
    assert!(!r.same_space && r.drift.is_none());
    assert_eq!(
        (r.added, r.removed, r.changed, r.unchanged),
        (0, 0, 1, n - 1)
    );
}

/// Segments both commits share are not decoded, nor are the shards only they reference mapped:
/// with those files deleted, diff still counts their rows as unchanged.
#[test]
fn shared_segments_are_not_read() {
    let dir = tempfile::tempdir().unwrap();
    let store = common::init(dir.path());
    let (n, d) = (200_000, 2);
    let opts = AddOptions {
        patch: true,
        rows_per_shard: Some(10_000),
        ..AddOptions::default()
    };
    let ids: Vec<String> = (0..n).map(|i| format!("doc-{i:06}")).collect();
    add(&store, &ids, ScalarBuffer::from(unit(1, n, d)), d, &opts).unwrap();
    let a = commit_now(&store, "a");
    // A clustered change: the first 100 ids, re-embedded.
    add(
        &store,
        &ids[..100],
        ScalarBuffer::from(unit(9, 100, d)),
        d,
        &opts,
    )
    .unwrap();
    let b = commit_now(&store, "b");

    let (ca, cb) = (
        Commit::read(&store, a).unwrap(),
        Commit::read(&store, b).unwrap(),
    );
    let shared: HashSet<ObjectId> = ca
        .manifest
        .iter()
        .map(|m| m.id)
        .filter(|id| cb.manifest.iter().any(|m| m.id == *id))
        .collect();
    assert!(
        !shared.is_empty() && shared.len() < ca.manifest.len(),
        "{} of {} segments shared",
        shared.len(),
        ca.manifest.len()
    );
    let differing: HashSet<ObjectId> = ca
        .manifest
        .iter()
        .chain(&cb.manifest)
        .filter(|m| !shared.contains(&m.id))
        .flat_map(|m| manifest::segment_shards(&store, m.id).unwrap())
        .collect();
    let unread: HashSet<ObjectId> = ca
        .shards
        .iter()
        .chain(&cb.shards)
        .copied()
        .filter(|s| !differing.contains(s))
        .chain(shared.iter().copied())
        .collect();
    assert!(
        unread.len() > shared.len(),
        "some shards only shared segments reference"
    );
    for id in unread {
        std::fs::remove_file(store.object_path(id, ObjectKind::Arrow)).unwrap();
    }

    let r = diff(&store, a, b, 10).unwrap();
    assert_eq!(
        (r.added, r.removed, r.changed, r.unchanged),
        (0, 0, 100, n - 100)
    );
    assert_eq!(r.drift.unwrap().count, 100);
}

/// Across models (another width) there is no drift, and every common id counts as changed
/// without reading a vector; added and removed ids still count.
#[test]
fn cross_model() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::init(dir.path()).unwrap();
    let (n, d) = (500, 8);
    stage(&store, &ids(n), unit(1, n, d), d, "model-a");
    let a = commit_now(&store, "a");
    checkout_orphan(&store, "model/b", false).unwrap();
    let b_ids: Vec<String> = ids(n + 2).into_iter().skip(1).collect(); // -doc-00000, +2 new
    stage(&store, &b_ids, unit(2, n + 1, 2 * d), 2 * d, "model-b");
    let b = commit_now(&store, "b");
    assert_ne!(fingerprint(&store, a), fingerprint(&store, b));

    let r = diff(&store, a, b, 10).unwrap();
    assert!(!r.same_space);
    assert!(r.drift.is_none(), "no drift across spaces");
    assert_eq!(
        (r.added, r.removed, r.changed, r.unchanged),
        (2, 1, n - 1, 0),
        "different dims: every common vector differs"
    );
}
