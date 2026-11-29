use arrow_buffer::ScalarBuffer;
use qvr_core::{AddOptions, CommitOptions, CommitView, ObjectId, Store, add, commit};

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

fn repo(
    rows: usize,
    dims: usize,
    normalized: bool,
    rows_per_shard: usize,
) -> (tempfile::TempDir, Store, ObjectId, Vec<f32>) {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::init(dir.path()).unwrap();
    let mut values = floats(7, rows * dims);
    if normalized {
        for r in values.chunks_exact_mut(dims) {
            let n = r.iter().map(|x| x * x).sum::<f32>().sqrt();
            r.iter_mut().for_each(|x| *x /= n);
        }
    }
    let ids: Vec<String> = (0..rows).map(|i| format!("doc-{i:05}")).collect();
    let opts = AddOptions {
        normalized,
        rows_per_shard: Some(rows_per_shard),
        ..AddOptions::default()
    };
    add(
        &store,
        &ids,
        ScalarBuffer::from(values.clone()),
        dims,
        &opts,
    )
    .unwrap();
    let id = commit(
        &store,
        &CommitOptions {
            created_at: Some(1),
            ..CommitOptions::default()
        },
    )
    .unwrap();
    (dir, store, id, values)
}

/// Naive reference: cosine of every row (f64), best first, ties by index.
fn naive(values: &[f32], dims: usize, q: &[f32], k: usize) -> Vec<u32> {
    let norm = |v: &[f32]| v.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt();
    let qn = norm(q);
    let mut scored: Vec<(f64, u32)> = values
        .chunks_exact(dims)
        .enumerate()
        .map(|(i, v)| {
            let d: f64 = v
                .iter()
                .zip(q)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            (d / (norm(v) * qn), i as u32)
        })
        .collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    scored.into_iter().take(k).map(|s| s.1).collect()
}

#[test]
fn matches_a_naive_reference() {
    for (normalized, dims) in [(true, 64), (false, 37)] {
        // Several shards, and more rows than one parallel task.
        let (_dir, store, id, values) = repo(10_000, dims, normalized, 3_000);
        let view = CommitView::open(&store, id).unwrap();
        assert_eq!(view.records().len(), 10_000);
        let queries = floats(99, 5 * dims);
        let hits = view.top_k(&queries, 10).unwrap();
        assert_eq!(hits.len(), 5);
        for (qi, h) in hits.iter().enumerate() {
            let q = &queries[qi * dims..(qi + 1) * dims];
            let got: Vec<u32> = h.iter().map(|x| x.index).collect();
            assert_eq!(
                got,
                naive(&values, dims, q, 10),
                "normalized={normalized} q{qi}"
            );
            assert!(h.windows(2).all(|w| w[0].score >= w[1].score));
        }
        // A row as its own query scores ~1 and ranks first.
        let self_hit = view.top_k(view.vector(1234), 1).unwrap();
        assert_eq!(self_hit[0][0].index, 1234);
        assert!((self_hit[0][0].score - 1.0).abs() < 1e-4);
    }
}

#[test]
fn ties_k_bounds_and_bad_input() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::init(dir.path()).unwrap();
    // Identical vectors: ties resolve to chunk_id order.
    let ids = ["c", "a", "d", "b"];
    add(
        &store,
        &ids,
        ScalarBuffer::from([1.0f32, 0.0].repeat(4)),
        2,
        &AddOptions::default(),
    )
    .unwrap();
    let id = commit(&store, &CommitOptions::default()).unwrap();
    let view = CommitView::open(&store, id).unwrap();
    let names = |h: &[qvr_core::Hit]| -> Vec<String> {
        h.iter()
            .map(|x| view.records()[x.index as usize].chunk_id.clone())
            .collect()
    };
    let hits = view.top_k(&[2.0, 0.0], 3).unwrap();
    assert_eq!(names(&hits[0]), ["a", "b", "c"]);
    assert_eq!(view.top_k(&[1.0, 0.0], 10).unwrap()[0].len(), 4, "k > rows");
    assert!(view.top_k(&[1.0, 0.0], 0).unwrap()[0].is_empty());
    assert!(
        view.top_k(&[1.0, 0.0, 1.0], 1).is_err(),
        "not a multiple of dims"
    );
}
