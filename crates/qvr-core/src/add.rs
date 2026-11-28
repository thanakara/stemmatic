//! `add` and `rm`: write shards in parallel, then stage their rows in the index.
//!
//! Shards are written first and the index is replaced last, so a crash at any point leaves
//! the store valid (at worst with unreferenced shards, which `gc` removes).

use arrow_buffer::ScalarBuffer;
use rayon::prelude::*;

use crate::commit::{self, Commit};
use crate::error::{Error, Result};
use crate::id::ObjectId;
use crate::index::{Index, Location, Model, Space, Staged};
use crate::ingest::{Ids, NpyF32};
use crate::shard;
use crate::store::Store;

#[derive(Debug, Clone)]
pub struct AddOptions {
    pub model: Option<Model>,
    pub normalized: bool,
    /// The added rows are the complete set; on commit, all other rows are deleted.
    pub snapshot: bool,
    pub threads: usize,
    /// Override the shard size (default: [`shard::rows_per_shard`]). Mostly for tests.
    pub rows_per_shard: Option<usize>,
}

impl Default for AddOptions {
    fn default() -> Self {
        Self {
            model: None,
            normalized: false,
            snapshot: false,
            threads: default_threads(),
            rows_per_shard: None,
        }
    }
}

/// `min(8, logical CPUs)`: the M0 benchmark found 8 I/O threads to be the sweet spot.
pub fn default_threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get().min(8))
}

#[derive(Debug)]
pub struct AddReport {
    pub rows: usize,
    pub shards: Vec<ObjectId>,
}

/// Add `ids` with row-major `vectors` (`ids.len() * dims` floats, not copied).
pub fn add<S: AsRef<str> + Sync>(
    store: &Store,
    ids: &[S],
    vectors: ScalarBuffer<f32>,
    dims: usize,
    opts: &AddOptions,
) -> Result<AddReport> {
    let rows = ids.len();
    if rows == 0 || dims == 0 || vectors.len() != rows * dims {
        return Err(Error::InvalidInput(format!(
            "{rows} ids x {dims} dims needs {} floats, got {}",
            rows * dims,
            vectors.len()
        )));
    }
    let _lock = store.lock()?;
    let mut index = Index::load(store)?;
    if index.space.is_none() {
        // The branch's space is fixed by its commits; fail here, not at commit time.
        match commit::branch_tip(store) {
            Ok((_, Some(tip))) => index.space = Some(Commit::read(store, tip)?.space.space),
            Ok((_, None)) | Err(Error::DetachedHead) => {}
            Err(e) => return Err(e),
        }
    }
    index.check_space(&Space::f32(dims, opts.model.clone(), opts.normalized))?;
    validate_ids(ids)?;

    let per_shard = opts
        .rows_per_shard
        .unwrap_or_else(|| shard::rows_per_shard(dims))
        .max(1);
    let ranges: Vec<(usize, usize)> = (0..rows)
        .step_by(per_shard)
        .map(|start| (start, per_shard.min(rows - start)))
        .collect();

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(opts.threads.max(1))
        .build()
        .map_err(|e| Error::InvalidInput(format!("thread pool: {e}")))?;
    let shards: Vec<ObjectId> = pool.install(|| {
        ranges
            .par_iter()
            .map(|&(start, len)| {
                let values = vectors.slice(start * dims, len * dims);
                shard::write_values(store, &ids[start..start + len], values, dims)
            })
            .collect::<Result<_>>()
    })?;

    let staged = ranges
        .iter()
        .zip(&shards)
        .flat_map(|(&(start, len), &shard)| {
            (0..len).map(move |row| {
                (
                    start + row,
                    Location {
                        shard,
                        row: row as u32,
                    },
                )
            })
        })
        .map(|(i, location)| Staged {
            chunk_id: ids[i].as_ref().to_owned(),
            location: Some(location),
        })
        .collect();
    index.snapshot |= opts.snapshot;
    index.stage(staged)?;
    index.save(store)?;
    tracing::info!(rows, shards = shards.len(), "added");
    Ok(AddReport { rows, shards })
}

/// Add a memory-mapped `.npy` file with its ids sidecar.
pub fn add_npy(store: &Store, npy: &NpyF32, ids: &Ids, opts: &AddOptions) -> Result<AddReport> {
    let ids = ids.slice(0, ids.len());
    add(
        store,
        &ids,
        npy.rows_buffer(0, npy.rows()),
        npy.dims(),
        opts,
    )
}

/// Stage deletion of `ids`. Returns how many were staged.
pub fn rm<S: AsRef<str>>(store: &Store, ids: &[S]) -> Result<usize> {
    let _lock = store.lock()?;
    let mut index = Index::load(store)?;
    index.stage(
        ids.iter()
            .map(|id| Staged {
                chunk_id: id.as_ref().to_owned(),
                location: None,
            })
            .collect(),
    )?;
    index.save(store)?;
    Ok(ids.len())
}

/// Reject bad ids before any shard is written: empty, containing a line break (they must
/// survive a one-per-line `ids.txt` export), or duplicated (cheap: sorts references only).
fn validate_ids<S: AsRef<str>>(ids: &[S]) -> Result<()> {
    if let Some(bad) = ids
        .iter()
        .map(AsRef::as_ref)
        .find(|id| id.is_empty() || id.contains(['\n', '\r']))
    {
        return Err(Error::InvalidInput(format!(
            "chunk ids must be non-empty and contain no line breaks: {bad:?}"
        )));
    }
    let mut sorted: Vec<&str> = ids.iter().map(AsRef::as_ref).collect();
    sorted.par_sort_unstable();
    match sorted.windows(2).find(|w| w[0] == w[1]) {
        Some(w) => Err(Error::DuplicateId(w[0].to_owned())),
        None => Ok(()),
    }
}
