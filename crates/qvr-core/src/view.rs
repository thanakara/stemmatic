//! A commit opened for reading vectors by record, without copying them (used by `diff`).
//!
//! A [`CommitView`] memory-maps the commit's shards once and resolves every record to its row
//! (checking the stored id, as the read path does).

use std::collections::HashMap;

use rayon::prelude::*;

use crate::commit::Commit;
use crate::error::{Error, Result};
use crate::id::ObjectId;
use crate::manifest::Record;
use crate::object::ObjectKind;
use crate::shard::Shard;
use crate::store::Store;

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
