//! Diff of two commits: what changed, not whether it got better (stemmatic doesn't evaluate).
//!
//! A segment both manifests list holds the same records in both commits, and no other segment
//! of either commit holds ids in its key range: its rows are unchanged, and it isn't decoded.
//! The rest of both record lists is sorted by `chunk_id`, so one merge-join gives the added
//! (B only), removed (A only) and common ids. A common id at the same location is unchanged
//! without reading anything; otherwise its vector bytes are compared, and it counts as
//! re-embedded only if they differ (the rule `show --history` uses), across spaces too: a model
//! relabel with the same vectors is no change. Vectors of different widths can't match, so they
//! aren't read. Vectors are read in place from the mapped shards ([`CommitView`]), so memory
//! stays at about the two decoded record lists.
//!
//! Cosine drift (`1 - cos`) is reported only when both commits share a space fingerprint:
//! across models the vectors aren't comparable.

use std::collections::HashSet;

use rayon::prelude::*;
use serde::Serialize;

use crate::commit::Commit;
use crate::error::Result;
use crate::id::ObjectId;
use crate::store::Store;
use crate::view::{CommitView, dot};

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DiffReport {
    pub a: ObjectId,
    pub b: ObjectId,
    /// Both commits have the same space fingerprint (model, dims, dtype, normalized).
    pub same_space: bool,
    /// In B only.
    pub added: usize,
    /// In A only.
    pub removed: usize,
    /// In both, with different vector bytes.
    pub reembedded: usize,
    /// In both, with identical vectors.
    pub unchanged: usize,
    /// Over the re-embedded chunks; `None` across spaces.
    pub drift: Option<Drift>,
}

/// Cosine distance (`1 - cos`) of the re-embedded chunks; all zero when there are none.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Drift {
    pub count: usize,
    pub mean: f64,
    pub p50: f32,
    pub p95: f32,
    pub max: f32,
    /// The chunks that moved most, largest distance first.
    pub most_moved: Vec<Moved>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Moved {
    pub chunk_id: String,
    pub distance: f32,
}

/// Compare commit `a` with commit `b`, listing at most `top` most-moved chunks.
pub fn diff(store: &Store, a: ObjectId, b: ObjectId, top: usize) -> Result<DiffReport> {
    let (ca, cb) = rayon::join(|| Commit::read(store, a), || Commit::read(store, b));
    let (ca, cb) = (ca?, cb?);
    let in_a: HashSet<ObjectId> = ca.manifest.iter().map(|m| m.id).collect();
    let shared: HashSet<ObjectId> = cb
        .manifest
        .iter()
        .map(|m| m.id)
        .filter(|id| in_a.contains(id))
        .collect();
    let shared_rows: usize = cb
        .manifest
        .iter()
        .filter(|m| shared.contains(&m.id))
        .map(|m| m.count as usize)
        .sum();
    tracing::debug!(
        segments = shared.len(),
        rows = shared_rows,
        "shared, not decoded"
    );

    let (va, vb) = tracing::debug_span!("open").in_scope(|| {
        rayon::join(
            || CommitView::without(store, ca, &shared),
            || CommitView::without(store, cb, &shared),
        )
    });
    let (va, vb) = (va?, vb?);
    let _compare = tracing::debug_span!("compare").entered();
    let same_space = va.commit.space.fingerprint == vb.commit.space.fingerprint;

    // Merge-join: common ids whose location differs need a look at the vectors.
    let (ra, rb) = (va.records(), vb.records());
    let (mut i, mut j) = (0, 0);
    let (mut added, mut removed, mut same_location) = (0, 0, 0);
    let mut moved = Vec::new();
    while i < ra.len() && j < rb.len() {
        match ra[i].chunk_id.cmp(&rb[j].chunk_id) {
            std::cmp::Ordering::Less => {
                removed += 1;
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                added += 1;
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                if ra[i].location == rb[j].location {
                    same_location += 1;
                } else {
                    moved.push((i, j));
                }
                i += 1;
                j += 1;
            }
        }
    }
    removed += ra.len() - i;
    added += rb.len() - j;

    // Per moved pair: the cosine distance if the bytes differ, None if they're identical.
    // Vectors of different widths always differ, so then nothing is read.
    let distances: Vec<Option<f32>> = if va.dims() == vb.dims() {
        moved
            .par_iter()
            .map(|&(i, j)| {
                let (x, y) = (va.vector(i), vb.vector(j));
                let identical = x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits());
                (!identical).then(|| if same_space { distance(x, y) } else { 0.0 })
            })
            .collect()
    } else {
        vec![Some(0.0); moved.len()]
    };
    let reembedded = distances.iter().flatten().count();
    let unchanged = shared_rows + same_location + distances.len() - reembedded;

    let drift = same_space.then(|| {
        let changed = moved
            .iter()
            .zip(&distances)
            .filter_map(|(&(i, _), d)| d.map(|d| (ra[i].chunk_id.as_str(), d)));
        drift_stats(changed.collect(), top)
    });
    Ok(DiffReport {
        a,
        b,
        same_space,
        added,
        removed,
        reembedded,
        unchanged,
        drift,
    })
}

/// `1 - cos(x, y)`, in [0, 2]; 1 when either vector is zero.
fn distance(x: &[f32], y: &[f32]) -> f32 {
    let n = (dot(x, x) * dot(y, y)).sqrt();
    if n > 0.0 {
        (1.0 - dot(x, y) / n).clamp(0.0, 2.0)
    } else {
        1.0
    }
}

fn drift_stats(mut changed: Vec<(&str, f32)>, top: usize) -> Drift {
    let count = changed.len();
    if count == 0 {
        return Drift {
            count,
            mean: 0.0,
            p50: 0.0,
            p95: 0.0,
            max: 0.0,
            most_moved: Vec::new(),
        };
    }
    let mean = changed.iter().map(|&(_, d)| f64::from(d)).sum::<f64>() / count as f64;
    // Largest first, ties by chunk_id, so `most_moved` is deterministic.
    changed.par_sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(b.0)));
    // Nearest-rank percentile on the descending list.
    let pct = |p: f64| changed[count - (p * count as f64).ceil().max(1.0) as usize].1;
    Drift {
        count,
        mean,
        p50: pct(0.5),
        p95: pct(0.95),
        max: changed[0].1,
        most_moved: changed
            .iter()
            .take(top)
            .map(|&(id, distance)| Moved {
                chunk_id: id.to_owned(),
                distance,
            })
            .collect(),
    }
}
