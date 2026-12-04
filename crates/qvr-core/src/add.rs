//! `add` and `rm`: write shards in parallel, then stage their rows in the index.
//!
//! Shards are written first and the index is replaced last, so a crash at any point leaves
//! the store valid (at worst with unreferenced shards, which `gc` removes).

use std::path::{Path, PathBuf};

use arrow_buffer::ScalarBuffer;
use rayon::prelude::*;

use crate::commit::{self, Commit};
use crate::error::{Error, Result};
use crate::id::ObjectId;
use crate::index::{Index, Lineage, Location, Model, Space, Staged};
use crate::ingest::{Ids, MappedMatrix};
use crate::shard;
use crate::store::Store;
use crate::table::Table;

#[derive(Debug, Clone)]
pub struct AddOptions {
    /// `None` reuses the model of the branch's tip commit (none on an unborn branch).
    pub model: Option<Model>,
    /// `None` reuses the branch tip's normalization (`false` on an unborn branch).
    pub normalized: Option<bool>,
    /// The added rows are the complete set; on commit, all other rows are deleted.
    pub snapshot: bool,
    pub threads: usize,
    /// Override the shard size (default: [`shard::rows_per_shard`]). Mostly for tests.
    pub rows_per_shard: Option<usize>,
    /// Keep chunk text in the manifest (off by default: hashes suffice for staleness).
    pub store_text: bool,
}

impl Default for AddOptions {
    fn default() -> Self {
        Self {
            model: None,
            normalized: None,
            snapshot: false,
            threads: default_threads(),
            rows_per_shard: None,
            store_text: false,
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
    pub dims: usize,
    pub shards: Vec<ObjectId>,
    /// The model the rows were staged with (given, or the branch's).
    pub model: Option<Model>,
}

/// Add `ids` with row-major `vectors` (`ids.len() * dims` floats, not copied).
pub fn add<S: AsRef<str> + Sync>(
    store: &Store,
    ids: &[S],
    vectors: ScalarBuffer<f32>,
    dims: usize,
    opts: &AddOptions,
) -> Result<AddReport> {
    add_with_lineage(store, ids, vectors, dims, Vec::new(), opts)
}

/// Like [`add`], with per-row lineage (`lineage` is empty, or one entry per id).
///
/// A row with `text` but no `text_hash` gets `text_hash = blake3(text)`; the text itself is
/// kept only with [`AddOptions::store_text`].
pub fn add_with_lineage<S: AsRef<str> + Sync>(
    store: &Store,
    ids: &[S],
    vectors: ScalarBuffer<f32>,
    dims: usize,
    mut lineage: Vec<Lineage>,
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
    if !lineage.is_empty() && lineage.len() != rows {
        return Err(Error::InvalidInput(format!(
            "{} lineage entries for {rows} ids",
            lineage.len()
        )));
    }
    for l in &mut lineage {
        l.fill_text_hash();
        if !opts.store_text {
            l.text = None;
        }
    }
    let _lock = store.lock()?;
    let mut index = Index::load(store)?;
    // The branch's space is fixed by its commits; fail here, not at commit time.
    let (branch, branch_space) = match commit::branch_tip(store) {
        Ok((name, Some(tip))) => (name, Some(Commit::read(store, tip)?.space.space)),
        Ok((name, None)) => (name, None),
        Err(Error::DetachedHead) => (String::new(), None),
        Err(e) => return Err(e),
    };
    // Model or normalization not given: the branch's (unborn and detached have none to offer).
    let model = opts
        .model
        .clone()
        .or_else(|| branch_space.as_ref().and_then(|s| s.model.clone()));
    let normalized = opts
        .normalized
        .or_else(|| branch_space.as_ref().map(|s| s.normalized))
        .unwrap_or(false);
    if index.space.is_none() {
        index.space.clone_from(&branch_space);
    }
    let holder = if branch_space.is_some() && index.space == branch_space {
        format!("branch {branch} is")
    } else {
        "staged vectors are".to_owned()
    };
    index.check_space(&Space::f32(dims, model.clone(), normalized), &holder)?;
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

    let locations = ranges.iter().zip(&shards).flat_map(|(&(_, len), &shard)| {
        (0..len).map(move |row| Location {
            shard,
            row: row as u32,
        })
    });
    let staged = ids
        .iter()
        .zip(locations)
        .zip(
            lineage
                .into_iter()
                .map(|l| (l != Lineage::default()).then(|| Box::new(l)))
                .chain(std::iter::repeat(None)),
        )
        .map(|((id, location), lineage)| Staged {
            chunk_id: id.as_ref().to_owned(),
            location: Some(location),
            lineage,
        })
        .collect();
    index.snapshot |= opts.snapshot;
    index.stage(staged)?;
    index.save(store)?;
    tracing::info!(rows, shards = shards.len(), "added");
    Ok(AddReport {
        rows,
        dims,
        shards,
        model,
    })
}

/// Add any supported file by extension: `.npy` / `.safetensors` (ids from `ids`, default
/// `<stem>.ids.txt` beside the file) or a `.parquet` / `.arrow` / `.feather` / `.ipc` table
/// (ids and optional lineage inside).
pub fn add_file(
    store: &Store,
    path: &Path,
    ids: Option<&Path>,
    opts: &AddOptions,
) -> Result<AddReport> {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default()
    {
        "npy" | "safetensors" => {
            let matrix = MappedMatrix::open(path)?;
            let ids_path = ids.map_or_else(|| sibling_ids(path), Path::to_path_buf);
            add_mapped(store, &matrix, &Ids::read(&ids_path, matrix.rows())?, opts)
        }
        "parquet" | "arrow" | "feather" | "ipc" => {
            if ids.is_some() {
                return Err(Error::InvalidInput(
                    "an ids file is for .npy/.safetensors; tables carry an `id` column".into(),
                ));
            }
            let t = Table::read(path)?;
            add_with_lineage(store, &t.ids, t.vectors, t.dims, t.lineage, opts)
        }
        _ => Err(Error::InvalidInput(format!(
            "{}: expected .npy, .safetensors, .parquet, .arrow, .feather or .ipc",
            path.display()
        ))),
    }
}

/// `dir/stem.ids.txt` for `dir/stem.npy` (the default ids sidecar, also used by `export`).
pub fn sibling_ids(file: &Path) -> PathBuf {
    let stem = file.file_stem().unwrap_or_default().to_string_lossy();
    file.with_file_name(format!("{stem}.ids.txt"))
}

/// Add a memory-mapped `.npy` / `.safetensors` matrix with its ids.
pub fn add_mapped(
    store: &Store,
    npy: &MappedMatrix,
    ids: &Ids,
    opts: &AddOptions,
) -> Result<AddReport> {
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
                lineage: None,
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
