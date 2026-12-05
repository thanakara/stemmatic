//! A commit opened for reading vectors by record, without copying them (used by `diff`).
//!
//! A [`CommitView`] decodes the commit's segments (all, or all but some), memory-maps the shards
//! their records reference once, and resolves every record to its row (checking the stored id,
//! as the read path does).

use std::collections::{HashMap, HashSet};

use rayon::prelude::*;

use crate::commit::Commit;
use crate::error::{Error, Result};
use crate::id::ObjectId;
use crate::manifest::{self, ManifestEntry, Record};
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
        Self::without(store, Commit::read(store, id)?, &HashSet::new())
    }

    /// The view of `commit` without the segments in `skip`: those are neither decoded nor
    /// their shards mapped (unless a kept segment references them too).
    pub fn without(store: &Store, commit: Commit, skip: &HashSet<ObjectId>) -> Result<Self> {
        let dims = commit.space.space.dims;
        let kept: Vec<ManifestEntry> = commit
            .manifest
            .iter()
            .filter(|m| !skip.contains(&m.id))
            .cloned()
            .collect();
        let records = manifest::read_manifest(store, &kept)?;

        // The shards the records reference: the commit's list, unless segments were skipped.
        // Neighbouring rows mostly share a shard: look up only a change of shard.
        let ids: Vec<ObjectId> = if kept.len() == commit.manifest.len() {
            commit.shards.clone()
        } else {
            let mut seen = HashSet::new();
            let mut last = None;
            for r in &records {
                let shard = r.location.shard;
                if last != Some(shard) {
                    last = Some(shard);
                    seen.insert(shard);
                }
            }
            if let Some(&s) = seen
                .iter()
                .find(|s| commit.shards.binary_search(s).is_err())
            {
                return Err(Error::Corrupt {
                    path: store.object_path(s, ObjectKind::Arrow),
                    message: "shard missing from the commit's shard list".into(),
                });
            }
            seen.into_iter().collect()
        };
        let slot: HashMap<ObjectId, u32> = ids
            .iter()
            .enumerate()
            .map(|(i, &s)| (s, i as u32))
            .collect();
        let shards: Vec<Shard> = ids
            .par_iter()
            .map(|&s| Shard::open(store, s))
            .collect::<Result<_>>()?;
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
