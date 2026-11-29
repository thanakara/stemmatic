//! Exact brute-force top-k over a commit (Design: M3 `diff --eval`).
//!
//! A [`CommitView`] memory-maps the commit's shards once and resolves every record to its row
//! (checking the stored id, as the read path does). [`CommitView::top_k`] scans all rows in
//! parallel: each row is read once and scored against every query while it is in cache, and
//! each thread keeps a bounded min-heap per query. Scores are cosine similarity: a plain dot
//! product when the space is normalized, else divided by both norms. Ties go to the smaller
//! `chunk_id`, so results are deterministic.

use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap};

use rayon::prelude::*;

use crate::commit::Commit;
use crate::error::{Error, Result};
use crate::id::ObjectId;
use crate::manifest::Record;
use crate::object::ObjectKind;
use crate::shard::Shard;
use crate::store::Store;

/// Rows scored per parallel task.
const ROWS_PER_TASK: usize = 4_096;

/// One search result: the record's position in [`CommitView::records`] and its score.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hit {
    pub index: u32,
    pub score: f32,
}

/// A commit opened for reading vectors by record, without copying them.
pub struct CommitView {
    pub commit: Commit,
    records: Vec<Record>,
    shards: Vec<Shard>,
    /// Per record: (index into `shards`, row).
    rows: Vec<(u32, u32)>,
    dims: usize,
}

impl CommitView {
    pub fn open(store: &Store, id: ObjectId) -> Result<Self> {
        let commit = Commit::read(store, id)?;
        let dims = commit.space.space.dims;
        let records = commit.records(store)?;
        let shards: Vec<Shard> = commit
            .shards
            .par_iter()
            .map(|&s| Shard::open(store, s))
            .collect::<Result<_>>()?;
        let slot: HashMap<ObjectId, u32> = commit
            .shards
            .iter()
            .enumerate()
            .map(|(i, &s)| (s, i as u32))
            .collect();
        let rows = records
            .par_iter()
            .map(|r| {
                let loc = r.location;
                let corrupt = |message: String| Error::Corrupt {
                    path: store.object_path(loc.shard, ObjectKind::Arrow),
                    message,
                };
                let &i = slot
                    .get(&loc.shard)
                    .ok_or_else(|| corrupt("shard missing from the commit's shard list".into()))?;
                let shard = &shards[i as usize];
                let row = loc.row as usize;
                if shard.dims() != dims {
                    return Err(corrupt(format!(
                        "shard has {} dims, commit has {dims}",
                        shard.dims()
                    )));
                }
                if row >= shard.rows() || shard.ids().value(row) != r.chunk_id {
                    return Err(corrupt(format!("row {row} does not hold {:?}", r.chunk_id)));
                }
                Ok((i, loc.row))
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            commit,
            records,
            shards,
            rows,
            dims,
        })
    }

    /// Records in `chunk_id` order.
    pub fn records(&self) -> &[Record] {
        &self.records
    }

    pub fn dims(&self) -> usize {
        self.dims
    }

    /// The vector of record `index` (a view into the mapped shard).
    pub fn vector(&self, index: usize) -> &[f32] {
        let (shard, row) = self.rows[index];
        self.shards[shard as usize].vector(row as usize)
    }

    /// The `k` most similar records for each query (`queries` is row-major, `dims` wide),
    /// best first.
    pub fn top_k(&self, queries: &[f32], k: usize) -> Result<Vec<Vec<Hit>>> {
        let d = self.dims;
        if d == 0 || !queries.len().is_multiple_of(d) {
            return Err(Error::InvalidInput(format!(
                "{} query floats is not a multiple of {d} dims",
                queries.len()
            )));
        }
        let nq = queries.len() / d;
        if nq == 0 || k == 0 || self.records.is_empty() {
            return Ok(vec![Vec::new(); nq]);
        }
        let normalized = self.commit.space.space.normalized;
        // Cosine needs unit queries; rows are normalized while scanning unless the space is.
        let mut q = queries.to_vec();
        for row in q.chunks_exact_mut(d) {
            let n = dot(row, row).sqrt();
            if n > 0.0 {
                row.iter_mut().for_each(|x| *x /= n);
            }
        }

        type Heaps = Vec<BinaryHeap<Reverse<Cand>>>;
        let empty = || -> Heaps { (0..nq).map(|_| BinaryHeap::with_capacity(k + 1)).collect() };
        let heaps = (0..self.records.len())
            .into_par_iter()
            .step_by(ROWS_PER_TASK)
            .map(|start| {
                let mut heaps = empty();
                for i in start..(start + ROWS_PER_TASK).min(self.records.len()) {
                    let v = self.vector(i);
                    let scale = if normalized {
                        1.0
                    } else {
                        let n = dot(v, v).sqrt();
                        if n > 0.0 { 1.0 / n } else { 0.0 }
                    };
                    for (heap, query) in heaps.iter_mut().zip(q.chunks_exact(d)) {
                        push(heap, k, Cand(dot(v, query) * scale, i as u32));
                    }
                }
                heaps
            })
            .reduce(empty, |mut a, b| {
                for (ha, hb) in a.iter_mut().zip(b) {
                    for Reverse(c) in hb {
                        push(ha, k, c);
                    }
                }
                a
            });
        Ok(heaps
            .into_iter()
            .map(|h| {
                let mut hits: Vec<Cand> = h.into_iter().map(|Reverse(c)| c).collect();
                hits.sort_unstable_by(|a, b| b.cmp(a));
                hits.into_iter()
                    .map(|Cand(score, index)| Hit { index, score })
                    .collect()
            })
            .collect())
    }
}

/// A candidate ordered "better is greater": higher score, then smaller record index.
#[derive(Clone, Copy)]
struct Cand(f32, u32);

impl Ord for Cand {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0).then(other.1.cmp(&self.1))
    }
}
impl PartialOrd for Cand {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl PartialEq for Cand {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Cand {}

/// Keep the best `k` in a min-heap (worst on top).
fn push(heap: &mut BinaryHeap<Reverse<Cand>>, k: usize, c: Cand) {
    if heap.len() < k {
        heap.push(Reverse(c));
    } else if heap.peek().is_some_and(|Reverse(worst)| c > *worst) {
        heap.pop();
        heap.push(Reverse(c));
    }
}

/// Dot product with 8 independent accumulators, so the compiler can vectorize it.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let ((ca, ra), (cb, rb)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    let tail: f32 = ra.iter().zip(rb).map(|(x, y)| x * y).sum();
    let mut acc = [0f32; 8];
    for (x, y) in ca.iter().zip(cb) {
        for j in 0..8 {
            acc[j] += x[j] * y[j];
        }
    }
    acc.iter().sum::<f32>() + tail
}
