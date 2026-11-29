//! Semantic diff of two commits (Design: M3 `diff --eval`).
//!
//! Both record lists are sorted by `chunk_id`, so one merge-join gives the added (B only),
//! removed (A only) and common ids. A common id at the same location is unchanged without
//! reading anything; otherwise its vector bytes are compared, and it counts as re-embedded only
//! if they differ (the rule `show --history` uses), across spaces too: a model relabel with the
//! same vectors is no change. Vectors of different widths can't match, so they aren't read.
//! Vectors are read in place from the mapped shards ([`CommitView`]), so memory stays at about
//! the two record lists.
//!
//! Cosine drift (`1 - cos`) is reported only when both commits share a space fingerprint:
//! across models the vectors aren't comparable. An eval set works across models, though:
//! each side is searched with its own space's query vectors, and the top-k ids are compared.

use std::collections::HashSet;

use rayon::prelude::*;
use serde::Serialize;

use crate::error::Result;
use crate::eval::EvalSet;
use crate::id::ObjectId;
use crate::search::{CommitView, Hit, dot};
use crate::store::Store;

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
    pub eval: Option<EvalReport>,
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

/// How each side's top-k results compare for the eval set's queries.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct EvalReport {
    pub name: String,
    pub k: usize,
    pub queries: usize,
    /// Mean over queries of |A ∩ B| / |A ∪ B| of the top-k ids.
    pub jaccard: f64,
    /// Mean over queries of |A ∩ B| / |A|: how much of A's top-k B still finds.
    pub recall: f64,
    /// Queries whose results changed, lowest Jaccard first.
    pub most_changed: Vec<QueryChange>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct QueryChange {
    pub id: String,
    pub text: Option<String>,
    pub jaccard: f64,
    pub recall: f64,
    /// In B's top-k but not A's, in B's rank order.
    pub entered: Vec<String>,
    /// In A's top-k but not B's, in A's rank order.
    pub left: Vec<String>,
}

/// Compare commit `a` with commit `b`, listing at most `top` most-moved chunks and
/// most-changed queries.
pub fn diff(
    store: &Store,
    a: ObjectId,
    b: ObjectId,
    eval: Option<&EvalSet>,
    top: usize,
) -> Result<DiffReport> {
    if let Some(set) = eval {
        set.validate()?;
    }
    let (va, vb) = rayon::join(|| CommitView::open(store, a), || CommitView::open(store, b));
    let (va, vb) = (va?, vb?);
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
    let unchanged = same_location + distances.len() - reembedded;

    let drift = same_space.then(|| {
        let changed = moved
            .iter()
            .zip(&distances)
            .filter_map(|(&(i, _), d)| d.map(|d| (ra[i].chunk_id.as_str(), d)));
        drift_stats(changed.collect(), top)
    });
    let eval = eval
        .map(|set| eval_report(set, &va, &vb, top))
        .transpose()?;
    Ok(DiffReport {
        a,
        b,
        same_space,
        added,
        removed,
        reembedded,
        unchanged,
        drift,
        eval,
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

fn eval_report(set: &EvalSet, va: &CommitView, vb: &CommitView, top: usize) -> Result<EvalReport> {
    let (qa, qb) = (
        set.vectors_for(&va.commit.space)?,
        set.vectors_for(&vb.commit.space)?,
    );
    let (ha, hb) = rayon::join(|| va.top_k(&qa, set.k), || vb.top_k(&qb, set.k));
    let (ha, hb) = (ha?, hb?);
    let ids = |view: &CommitView, hits: &[Hit]| -> Vec<String> {
        hits.iter()
            .map(|h| view.records()[h.index as usize].chunk_id.clone())
            .collect()
    };
    let mut changes: Vec<(usize, QueryChange)> = Vec::with_capacity(set.queries.len());
    let (mut jaccard_sum, mut recall_sum) = (0.0, 0.0);
    for (qi, query) in set.queries.iter().enumerate() {
        let (a, b) = (ids(va, &ha[qi]), ids(vb, &hb[qi]));
        let (sa, sb): (HashSet<&str>, HashSet<&str>) = (
            a.iter().map(String::as_str).collect(),
            b.iter().map(String::as_str).collect(),
        );
        let common = sa.intersection(&sb).count();
        let union = sa.len() + sb.len() - common;
        let jaccard = if union == 0 {
            1.0
        } else {
            common as f64 / union as f64
        };
        let recall = if sa.is_empty() {
            1.0
        } else {
            common as f64 / sa.len() as f64
        };
        jaccard_sum += jaccard;
        recall_sum += recall;
        if common < union {
            let entered = b
                .iter()
                .filter(|id| !sa.contains(id.as_str()))
                .cloned()
                .collect();
            let left = a
                .iter()
                .filter(|id| !sb.contains(id.as_str()))
                .cloned()
                .collect();
            changes.push((
                qi,
                QueryChange {
                    id: query.id.clone(),
                    text: query.text.clone(),
                    jaccard,
                    recall,
                    entered,
                    left,
                },
            ));
        }
    }
    // Lowest Jaccard first, ties in query order.
    changes.sort_by(|(i, x), (j, y)| x.jaccard.total_cmp(&y.jaccard).then(i.cmp(j)));
    let n = set.queries.len() as f64;
    Ok(EvalReport {
        name: set.name.clone(),
        k: set.k,
        queries: set.queries.len(),
        jaccard: jaccard_sum / n,
        recall: recall_sum / n,
        most_changed: changes.into_iter().take(top).map(|(_, c)| c).collect(),
    })
}
