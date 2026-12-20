//! `add` and `rm`: write shards in parallel, then stage their rows in the index.
//!
//! Shards are written first and the index is replaced last, so a crash at any point leaves
//! the store valid (at worst with unreferenced shards, which `gc` removes).

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use arrow_buffer::ScalarBuffer;
use rayon::prelude::*;

use crate::commit::{self, Commit};
use crate::error::{Error, Result};
use crate::id::ObjectId;
use crate::index::{
    Index, Lineage, Location, Space, Staged, check_lineage_len, describe_model, space_mismatch,
};
use crate::ingest::{Ids, MatrixFile};
use crate::plan;
use crate::read::{checked_row, open_shard};
use crate::shard::{self, Shard};
use crate::store::Store;
use crate::table::{self, Table, VectorBatches};

/// The space of added rows comes from the branch and the data, never from options: the model
/// is the one configured for the branch (`stem config model`), dims come from the input, and
/// normalization is detected while the shards are written (a normalized branch takes unit
/// rows only; one that isn't takes any rows).
#[derive(Debug, Clone)]
pub struct AddOptions {
    /// The added rows replace or extend their own ids only; other rows stay. Without it the
    /// added rows are the whole set: on commit, all other rows are deleted.
    pub patch: bool,
    pub threads: usize,
    /// Override the shard size (default: [`shard::rows_per_shard`]). Mostly for tests.
    pub rows_per_shard: Option<usize>,
    /// Keep chunk text in the manifest (off by default: hashes suffice for staleness).
    pub store_text: bool,
}

impl Default for AddOptions {
    fn default() -> Self {
        Self {
            patch: false,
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
}

/// A row counts as unit length when its L2 norm is within this of 1.
const UNIT_TOLERANCE: f64 = 1e-4;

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
    let (branch, tip) = commit::branch_tip(store)?;
    index.check_patch(opts.patch, "this add", tip.is_some())?;
    let model = store
        .branch_model(&branch)?
        .ok_or_else(|| Error::NoModel(branch.clone()))?;
    // The branch's space is fixed by its commits; fail here, not at commit time.
    let branch_space = tip
        .map(|tip| Commit::read(store, tip))
        .transpose()?
        .map(|c| c.space.space);
    if let Some(s) = &branch_space
        && s.model.as_ref() != Some(&model)
    {
        return Err(Error::SpaceMismatch(format!(
            "branch {branch} is {}, config.toml says {}",
            describe_model(s.model.as_ref()),
            describe_model(Some(&model))
        )));
    }
    if index.space.is_none() {
        index.space.clone_from(&branch_space);
    }
    let holder = if branch_space.is_some() && index.space == branch_space {
        format!("branch {branch} is")
    } else {
        "staged vectors are".to_owned()
    };
    // All but normalization is known before anything is written.
    if let Some(have) = &index.space {
        let want = Space::f32(dims, Some(model.clone()), have.normalized);
        if *have != want {
            return Err(space_mismatch(&holder, have, &want));
        }
    }
    validate_ids(ids)?;

    let ranges = shard_ranges(rows, per_shard(opts, dims));
    let unit = AtomicUsize::new(0);
    let shards = write_shards(&ranges, opts.threads, &|start, len| {
        let ids = &ids[start..start + len];
        let values = read(start, len)?;
        unit.fetch_add(unit_rows(ids, &values, dims)?, Ordering::Relaxed);
        shard::write_values(store, ids, values, dims)
    })?;
    let all_unit = every_row_unit(unit.into_inner(), rows)?;
    // A branch's commits fix its space: a normalized one takes unit rows only.
    if let Some(have) = &index.space
        && tip.is_some()
        && have.normalized
        && !all_unit
    {
        let want = Space {
            normalized: false,
            ..have.clone()
        };
        return Err(space_mismatch(&holder, have, &want));
    }
    let staged_normalized = index.space.as_ref().map(|s| s.normalized);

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
    index.stage(staged)?;
    let normalized = match staged_normalized {
        None => all_unit,
        Some(n) if tip.is_some() => n,
        // Unborn: normalized while every staged row is unit length.
        Some(n) => all_unit && (n || staged_rows_unit(store, &index, &shards, dims)?),
    };
    index.space = Some(Space::f32(dims, Some(model), normalized));
    index.save(store)?;
    tracing::info!(rows, shards = shards.len(), "added");
    Ok(AddReport { rows, dims, shards })
}

/// Every staged row outside `shards` (this add's) has unit length: read from its shard. A
/// shard is named by its content, so an earlier add's row in one of `shards` is this add's.
fn staged_rows_unit(
    store: &Store,
    index: &Index,
    shards: &[ObjectId],
    dims: usize,
) -> Result<bool> {
    let shards: HashSet<&ObjectId> = shards.iter().collect();
    let mut open: HashMap<ObjectId, Shard> = HashMap::new();
    for e in index.entries() {
        let Some(l) = e.location.filter(|l| !shards.contains(&l.shard)) else {
            continue;
        };
        let shard = match open.entry(l.shard) {
            Entry::Occupied(e) => e.into_mut(),
            Entry::Vacant(e) => e.insert(open_shard(store, l.shard, dims)?),
        };
        let row = checked_row(store, shard, &e.chunk_id, l)?;
        if !is_unit(sum_of_squares(shard.vector(row))) {
            return Ok(false);
        }
    }
    Ok(true)
}

fn is_unit(squares: f64) -> bool {
    (squares.sqrt() - 1.0).abs() <= UNIT_TOLERANCE
}

/// How many rows of `values` have unit length. A row with a NaN or infinite value is refused
/// (its id named), before its shard is written.
fn unit_rows<S: AsRef<str>>(ids: &[S], values: &[f32], dims: usize) -> Result<usize> {
    let mut unit = 0;
    for (id, row) in ids.iter().zip(values.chunks_exact(dims)) {
        let squares = sum_of_squares(row);
        if !squares.is_finite() {
            return Err(Error::InvalidInput(format!(
                "vector {:?} has a NaN or infinite value",
                id.as_ref()
            )));
        }
        unit += usize::from(is_unit(squares));
    }
    Ok(unit)
}

/// In f64, so it is finite exactly when every value is (no f32 overflow); eight independent
/// sums let the compiler vectorize it.
fn sum_of_squares(row: &[f32]) -> f64 {
    let mut sums = [0f64; 8];
    let (lanes, rest) = row.as_chunks::<8>();
    let rest: f64 = rest.iter().map(|&x| f64::from(x).powi(2)).sum();
    for lane in lanes {
        for (sum, &x) in sums.iter_mut().zip(lane) {
            *sum += f64::from(x) * f64::from(x);
        }
    }
    sums.iter().sum::<f64>() + rest
}

/// Whether every row has unit length. Most but not all: refused, as a normalized set with
/// stray rows (a few is fine: unnormalized vectors can land near length 1 by chance).
fn every_row_unit(unit: usize, rows: usize) -> Result<bool> {
    if unit == rows {
        Ok(true)
    } else if unit * 2 > rows {
        Err(Error::InvalidInput(format!(
            "{unit} of {rows} vectors have unit length"
        )))
    } else {
        Ok(false)
    }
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

/// `threads` writers, but no more than there are shards to write (and at least one).
fn writers(threads: usize, shards: usize) -> usize {
    threads.min(shards).max(1)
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
        let workers: Vec<_> = (0..writers(threads, ranges.len()))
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

/// Stage deletion of `ids`, a patch, on the current branch. Returns how many of them the
/// branch's tip has (the deletions a commit would make; the others only drop a staged add).
pub fn rm<S: AsRef<str>>(store: &Store, ids: &[S]) -> Result<usize> {
    validate_ids(ids)?;
    let _lock = store.lock()?;
    let mut index = Index::load(store)?;
    let (_, tip) = commit::branch_tip(store)?;
    index.check_patch(true, "rm", tip.is_some())?;
    let deleted = match tip {
        Some(tip) => {
            let mut sorted: Vec<&str> = ids.iter().map(AsRef::as_ref).collect();
            sorted.sort_unstable();
            let present = plan::present(store, &Commit::read(store, tip)?, &sorted)?;
            present.into_iter().filter(|&p| p).count()
        }
        None => 0,
    };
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
    Ok(deleted)
}

/// Discard everything staged (`reset`); commits and refs stay as they are, and the staged
/// shards are left for `gc`. Returns whether anything was staged.
pub fn reset(store: &Store) -> Result<bool> {
    let _lock = store.lock()?;
    Index::discard(store)
}

/// The id check `add`, `rm` and `plan` share. Refused: empty, containing a line break, or
/// starting with U+FEFF (ids must survive a one-per-line ids file, whose reader drops a BOM),
/// and duplicates (cheap: sorts references only).
pub(crate) fn validate_ids<S: AsRef<str>>(ids: &[S]) -> Result<()> {
    for id in ids.iter().map(AsRef::as_ref) {
        let bad = if id.is_empty() {
            return Err(Error::InvalidInput("empty chunk id".into()));
        } else if id.contains(['\n', '\r']) {
            "contains a line break"
        } else if id.starts_with('\u{feff}') {
            "starts with U+FEFF"
        } else {
            continue;
        };
        return Err(Error::InvalidInput(format!("chunk id {id:?} {bad}")));
    }
    let mut sorted: Vec<&str> = ids.iter().map(AsRef::as_ref).collect();
    sorted.par_sort_unstable();
    match sorted.windows(2).find(|w| w[0] == w[1]) {
        Some(w) => Err(Error::DuplicateId(w[0].to_owned())),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::writers;

    /// A thread per shard at most (B2: `--threads 200000` spawned 200k threads for 10 rows).
    #[test]
    fn writers_never_outnumber_shards() {
        assert_eq!(writers(200_000, 1), 1);
        assert_eq!(writers(8, 3), 3);
        assert_eq!(writers(8, 100), 8);
        assert_eq!(writers(0, 5), 1);
    }
}
