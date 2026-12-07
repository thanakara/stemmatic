//! `add` and `rm`: write shards in parallel, then stage their rows in the index.
//!
//! Shards are written first and the index is replaced last, so a crash at any point leaves
//! the store valid (at worst with unreferenced shards, which `gc` removes).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use arrow_buffer::ScalarBuffer;
use rayon::prelude::*;

use crate::commit::{self, Commit};
use crate::error::{Error, Result};
use crate::id::ObjectId;
use crate::index::{Index, Lineage, Location, Model, Space, Staged};
use crate::ingest::{Ids, MatrixFile};
use crate::shard;
use crate::store::Store;
use crate::table::{self, Table, VectorBatches};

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
    lineage: Vec<Lineage>,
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
    add_rows(store, ids, dims, lineage, opts, &|start, len| {
        Ok(vectors.slice(start * dims, len * dims))
    })
}

/// `lineage` must be empty or have one entry per id.
pub(crate) fn check_lineage_len(lineage: &[Lineage], ids: usize) -> Result<()> {
    if !lineage.is_empty() && lineage.len() != ids {
        return Err(Error::InvalidInput(format!(
            "{} lineage entries for {ids} ids",
            lineage.len()
        )));
    }
    Ok(())
}

/// Rows `start..start + len` of the vectors being added, row-major.
type ReadRows<'a> = dyn Fn(usize, usize) -> Result<ScalarBuffer<f32>> + Sync + 'a;

/// The body of every add: `read` gives each shard's rows when that shard is written, so a
/// file input is never held whole.
fn add_rows<S: AsRef<str> + Sync>(
    store: &Store,
    ids: &[S],
    dims: usize,
    mut lineage: Vec<Lineage>,
    opts: &AddOptions,
    read: &ReadRows,
) -> Result<AddReport> {
    let rows = ids.len();
    check_lineage_len(&lineage, rows)?;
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

    let ranges = shard_ranges(rows, per_shard(opts, dims));
    let shards = write_shards(&ranges, opts.threads, &|start, len| {
        shard::write_values(store, &ids[start..start + len], read(start, len)?, dims)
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
            let matrix = MatrixFile::open(path)?;
            let ids_path = ids.map_or_else(|| sibling_ids(path), Path::to_path_buf);
            add_matrix(store, &matrix, &Ids::read(&ids_path, matrix.rows())?, opts)
        }
        "parquet" | "arrow" | "feather" | "ipc" => {
            if ids.is_some() {
                return Err(Error::InvalidInput(
                    "an ids file is for .npy/.safetensors; tables carry an `id` column".into(),
                ));
            }
            // Ids and lineage first (validated before any shard is written), then the
            // vectors streamed a shard at a time.
            let t = Table::read_chunks(path)?;
            let (dims, batches) = table::vector_batches(path)?;
            let rows = InOrder::new(batches, t.ids.len(), dims, per_shard(opts, dims));
            add_rows(store, &t.ids, dims, t.lineage, opts, &|start, len| {
                rows.read(start, len)
            })
        }
        _ => Err(Error::InvalidInput(format!(
            "{}: expected .npy, .safetensors, .parquet, .arrow, .feather or .ipc",
            path.display()
        ))),
    }
}

fn per_shard(opts: &AddOptions, dims: usize) -> usize {
    opts.rows_per_shard
        .unwrap_or_else(|| shard::rows_per_shard(dims))
        .max(1)
}

/// `(first row, rows)` of each shard.
fn shard_ranges(rows: usize, per_shard: usize) -> Vec<(usize, usize)> {
    (0..rows)
        .step_by(per_shard)
        .map(|start| (start, per_shard.min(rows - start)))
        .collect()
}

/// Write one shard per range on `threads` workers. Workers claim ranges in order, so a
/// sequential source ([`InOrder`]) is never asked for rows far ahead of the ones it has read.
fn write_shards(
    ranges: &[(usize, usize)],
    threads: usize,
    write: &(dyn Fn(usize, usize) -> Result<ObjectId> + Sync),
) -> Result<Vec<ObjectId>> {
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let mut shards = vec![None; ranges.len()];
    std::thread::scope(|s| {
        let workers: Vec<_> = (0..threads.max(1))
            .map(|_| {
                s.spawn(|| -> Result<Vec<(usize, ObjectId)>> {
                    let mut done = Vec::new();
                    while !failed.load(Ordering::Relaxed) {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(&(start, len)) = ranges.get(i) else {
                            break;
                        };
                        match write(start, len) {
                            Ok(id) => done.push((i, id)),
                            Err(e) => {
                                failed.store(true, Ordering::Relaxed);
                                return Err(e);
                            }
                        }
                    }
                    Ok(done)
                })
            })
            .collect();
        for worker in workers {
            for (i, id) in worker.join().expect("shard writer panicked")? {
                shards[i] = Some(id);
            }
        }
        Ok::<_, Error>(())
    })?;
    Ok(shards
        .into_iter()
        .map(|s| s.expect("every range written"))
        .collect())
}

/// Serves shard ranges, in order, from a stream of row-major batches: a range asked for
/// before its turn is read and held until its worker takes it (at most about one per worker,
/// since [`write_shards`] claims in order). The stream must hold exactly `rows` rows.
struct InOrder {
    rows: usize,
    dims: usize,
    per_shard: usize,
    state: Mutex<InOrderState>,
}

struct InOrderState {
    batches: VectorBatches,
    /// Rows of the current batch not yet handed out.
    carry: ScalarBuffer<f32>,
    /// Rows read into ranges so far.
    read: usize,
    ready: HashMap<usize, ScalarBuffer<f32>>,
}

impl InOrder {
    fn new(batches: VectorBatches, rows: usize, dims: usize, per_shard: usize) -> Self {
        Self {
            rows,
            dims,
            per_shard,
            state: Mutex::new(InOrderState {
                batches,
                carry: ScalarBuffer::from(Vec::new()),
                read: 0,
                ready: HashMap::new(),
            }),
        }
    }

    fn read(&self, start: usize, len: usize) -> Result<ScalarBuffer<f32>> {
        let mut s = self.state.lock().expect("no panics while held");
        while !s.ready.contains_key(&start) {
            let at = s.read;
            assert!(at < self.rows, "rows {start}.. asked for twice");
            let n = self.per_shard.min(self.rows - at);
            let range = s.next_rows(n * self.dims, self.rows)?;
            s.read += n;
            if s.read == self.rows && s.has_more()? {
                return Err(mismatch(self.rows, "more"));
            }
            s.ready.insert(at, range);
        }
        let range = s.ready.remove(&start).expect("checked above");
        debug_assert_eq!(range.len(), len * self.dims);
        Ok(range)
    }
}

impl InOrderState {
    /// The next `n` floats of the stream, copied into one buffer.
    fn next_rows(&mut self, n: usize, rows: usize) -> Result<ScalarBuffer<f32>> {
        let mut out = Vec::with_capacity(n);
        while out.len() < n {
            if self.carry.is_empty() {
                self.carry = match self.batches.next() {
                    Some(batch) => batch?,
                    None => return Err(mismatch(rows, "fewer")),
                };
            }
            let take = (n - out.len()).min(self.carry.len());
            out.extend_from_slice(&self.carry[..take]);
            self.carry = self.carry.slice(take, self.carry.len() - take);
        }
        Ok(out.into())
    }

    fn has_more(&mut self) -> Result<bool> {
        while self.carry.is_empty() {
            match self.batches.next() {
                Some(batch) => self.carry = batch?,
                None => return Ok(false),
            }
        }
        Ok(true)
    }
}

fn mismatch(rows: usize, which: &str) -> Error {
    Error::InvalidInput(format!("{rows} ids, but {which} vector rows"))
}

/// `dir/stem.ids.txt` for `dir/stem.npy` (the default ids sidecar, also used by `export`).
pub fn sibling_ids(file: &Path) -> PathBuf {
    let stem = file.file_stem().unwrap_or_default().to_string_lossy();
    file.with_file_name(format!("{stem}.ids.txt"))
}

/// Add a `.npy` / `.safetensors` matrix with its ids, reading one shard's rows at a time.
pub fn add_matrix(
    store: &Store,
    matrix: &MatrixFile,
    ids: &Ids,
    opts: &AddOptions,
) -> Result<AddReport> {
    if ids.len() != matrix.rows() {
        return Err(Error::InvalidInput(format!(
            "{} ids for {} vectors",
            ids.len(),
            matrix.rows()
        )));
    }
    let ids = ids.slice(0, ids.len());
    add_rows(
        store,
        &ids,
        matrix.dims(),
        Vec::new(),
        opts,
        &|start, len| matrix.read_rows(start, len),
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
