//! Python bindings: the `stemmatic._stemmatic` extension module. The typed public API lives in
//! `python/stemmatic/`; this layer stays thin.

use std::panic::AssertUnwindSafe;
use std::path::PathBuf;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, PoisonError};

use arrow_buffer::{Buffer, ScalarBuffer};
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::create_exception;
use pyo3::exceptions::PyException;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use stemmatic_core::{
    AddOptions, Commit, CommitOptions, Error, Head, Lineage, Model, ObjectId, Store, Vectors,
};

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

create_exception!(
    stemmatic,
    StemmaticError,
    PyException,
    "Base class for stemmatic errors."
);
create_exception!(
    stemmatic,
    NotARepoError,
    StemmaticError,
    "No .stem/ repository found."
);
create_exception!(
    stemmatic,
    InvalidInputError,
    StemmaticError,
    "Bad ids, vectors, files, names or space, or an operation the repository's state refuses."
);
create_exception!(
    stemmatic,
    RevisionError,
    StemmaticError,
    "Unknown, ambiguous or unborn revision, or a detached HEAD."
);
create_exception!(
    stemmatic,
    LockedError,
    StemmaticError,
    "Another stemmatic process holds the lock."
);
create_exception!(
    stemmatic,
    CorruptError,
    StemmaticError,
    "A store file is damaged, missing, or in a format this version can't read."
);

create_exception!(
    stemmatic,
    RemoteError,
    StemmaticError,
    "Unknown remote or a failed remote operation."
);

create_exception!(
    stemmatic,
    NonFastForwardError,
    RemoteError,
    "Push rejected: the remote branch isn't an ancestor of the local one, or moved meanwhile."
);

/// Forwards transfer progress to a Python object with `start(files, bytes)`,
/// `advance(bytes)` and `finish()`. Advances are batched to at most ~10 calls a second, since
/// each one has to take the GIL. Errors raised by the callbacks are ignored.
struct PyProgress {
    target: Py<PyAny>,
    pending: std::sync::Mutex<(u64, std::time::Instant)>,
}

impl PyProgress {
    fn new(target: Py<PyAny>) -> Self {
        Self {
            target,
            pending: std::sync::Mutex::new((0, std::time::Instant::now())),
        }
    }

    fn flush(&self) {
        let bytes = std::mem::take(&mut self.pending.lock().unwrap().0);
        if bytes > 0 {
            Python::attach(|py| {
                let _ = self.target.call_method1(py, "advance", (bytes,));
            });
        }
    }
}

impl stemmatic_core::Progress for PyProgress {
    fn start(&self, files: usize, bytes: u64) {
        Python::attach(|py| {
            let _ = self.target.call_method1(py, "start", (files, bytes));
        });
    }

    fn advance(&self, bytes: u64) {
        let due = {
            let mut pending = self.pending.lock().unwrap();
            pending.0 += bytes;
            let due = pending.1.elapsed() >= std::time::Duration::from_millis(100);
            if due {
                pending.1 = std::time::Instant::now();
            }
            due
        };
        if due {
            self.flush();
        }
    }

    fn finish(&self) {
        self.flush();
        Python::attach(|py| {
            let _ = self.target.call_method0(py, "finish");
        });
    }
}

fn connect(store: &Store, name: &str) -> PyResult<Box<dyn stemmatic_core::Remote>> {
    stemmatic_hf::connect(&store.remote_url(name).map_err(to_py)?).map_err(to_py)
}

fn or_none(progress: &Option<PyProgress>) -> &dyn stemmatic_core::Progress {
    match progress {
        Some(p) => p,
        None => &stemmatic_core::NoProgress,
    }
}

fn hex(id: Option<ObjectId>) -> Option<String> {
    id.map(|id| id.to_hex())
}

fn branch_of(head: Head) -> Option<String> {
    match head {
        Head::Branch(b) => Some(b),
        Head::Detached(_) => None,
    }
}

/// The `branch`, `old` and `new` entries shared by the reports of commands that move a branch.
fn moved_dict<'py>(
    py: Python<'py>,
    branch: &str,
    old: Option<ObjectId>,
    new: ObjectId,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("branch", branch)?;
    d.set_item("old", hex(old))?;
    d.set_item("new", new.to_hex())?;
    Ok(d)
}

fn fetch_dict<'py>(
    py: Python<'py>,
    r: &stemmatic_core::FetchReport,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let updated: Vec<(String, Option<String>, String)> = r
        .updated
        .iter()
        .map(|(b, old, new)| (b.clone(), hex(*old), new.to_hex()))
        .collect();
    d.set_item("updated", updated)?;
    let gone: Vec<(String, String)> = r
        .gone
        .iter()
        .map(|(b, id)| (b.clone(), id.to_hex()))
        .collect();
    d.set_item("gone", gone)?;
    d.set_item("pruned", r.pruned.clone())?;
    d.set_item("objects", r.objects)?;
    d.set_item("bytes", r.bytes)?;
    Ok(d)
}

/// Every variant is listed, so a new one has to pick its class here.
fn to_py(e: Error) -> PyErr {
    let msg = e.to_string();
    match e {
        Error::NotARepo(_) => NotARepoError::new_err(msg),
        Error::Locked(_) => LockedError::new_err(msg),
        Error::Corrupt { .. }
        | Error::MissingObject { .. }
        | Error::InvalidHead(_)
        | Error::Config { .. }
        | Error::UnsupportedFormat { .. } => CorruptError::new_err(msg),
        Error::NonFastForward { .. } | Error::RemoteMoved { .. } => {
            NonFastForwardError::new_err(msg)
        }
        Error::UnknownRemote(_) | Error::Remote { .. } | Error::Diverged { .. } => {
            RemoteError::new_err(msg)
        }
        Error::UnknownRevision(_)
        | Error::UnknownChunk { .. }
        | Error::AmbiguousRevision { .. }
        | Error::UnbornBranch(_)
        | Error::DetachedHead
        | Error::NotInHistory { .. }
        | Error::RevisionOutOfRange { .. } => RevisionError::new_err(msg),
        Error::InvalidInput(_)
        | Error::BadFile { .. }
        | Error::DuplicateId(_)
        | Error::MixedStaging(_)
        | Error::SpaceMismatch(_)
        | Error::InvalidBranchName { .. }
        | Error::RemoteExists(_)
        | Error::BranchExists(_)
        | Error::UnknownBranch(_)
        | Error::CurrentBranch(_)
        | Error::BranchNotMerged(_)
        | Error::IndexNotEmpty
        | Error::NothingToCommit
        | Error::NotFastForward { .. }
        | Error::EmptyMessage
        | Error::NoModel(_)
        | Error::Model { .. }
        | Error::AlreadyInitialized(_)
        | Error::InvalidObjectId(_) => InvalidInputError::new_err(msg),
        // I/O on the store's own files (inputs report as BadFile) and raw Arrow errors.
        Error::Io { .. } | Error::Arrow(_) => StemmaticError::new_err(msg),
    }
}

/// Wrap a numpy array's memory as an Arrow buffer without copying. The buffer holds a
/// reference to the array, so it stays alive (and unmoved) for as long as Arrow uses it.
fn numpy_values(array: &Bound<'_, PyArray2<f32>>) -> PyResult<ScalarBuffer<f32>> {
    if !array.is_c_contiguous() || !array.is_aligned() {
        return Err(InvalidInputError::new_err(
            "vectors must be a C-contiguous, aligned float32 array (np.ascontiguousarray)",
        ));
    }
    let len = array.len();
    if len == 0 {
        return Err(InvalidInputError::new_err("vectors is empty"));
    }
    let ptr = NonNull::new(array.data().cast::<u8>())
        .ok_or_else(|| InvalidInputError::new_err("vectors has no data"))?;
    let owner = Arc::new(AssertUnwindSafe(array.clone().unbind()));
    // SAFETY: `ptr` points to `len` f32s owned by the numpy array, which `owner` keeps alive
    // for the buffer's lifetime. The caller must not mutate the array while `add` runs
    // (documented on `Repo.add`); stemmatic only reads it.
    let buffer = unsafe { Buffer::from_custom_allocation(ptr, len * 4, owner) };
    Ok(ScalarBuffer::new(buffer, 0, len))
}

fn commit_dict<'py>(py: Python<'py>, id: ObjectId, c: &Commit) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let s = &c.space.space;
    d.set_item("id", id.to_hex())?;
    d.set_item(
        "parents",
        c.parents.iter().map(|p| p.to_hex()).collect::<Vec<_>>(),
    )?;
    d.set_item("message", &c.message)?;
    d.set_item("created_at", &c.created_at)?;
    d.set_item("rows", c.stats.count)?;
    d.set_item("dims", s.dims)?;
    d.set_item("dtype", &s.dtype)?;
    d.set_item("normalized", s.normalized)?;
    d.set_item("model", s.model.as_ref().map(|m| &m.name))?;
    d.set_item(
        "model_revision",
        s.model.as_ref().and_then(|m| m.revision.as_deref()),
    )?;
    d.set_item("segments", c.manifest.len())?;
    d.set_item("shards", c.shards.len())?;
    d.set_item("fingerprint", &c.space.fingerprint)?;
    d.set_item("chunker_fp", c.chunker.as_ref().map(|ch| &ch.fingerprint))?;
    Ok(d)
}

fn diff_dict<'py>(py: Python<'py>, r: &stemmatic_core::DiffReport) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("a", r.a.to_hex())?;
    d.set_item("b", r.b.to_hex())?;
    d.set_item("same_space", r.same_space)?;
    d.set_item("added", r.added)?;
    d.set_item("removed", r.removed)?;
    d.set_item("changed", r.changed)?;
    d.set_item("unchanged", r.unchanged)?;
    let drift = r
        .drift
        .as_ref()
        .map(|x| -> PyResult<_> {
            let dd = PyDict::new(py);
            dd.set_item("count", x.count)?;
            dd.set_item("mean", x.mean)?;
            dd.set_item("p50", x.p50)?;
            dd.set_item("p95", x.p95)?;
            dd.set_item("max", x.max)?;
            let moved: Vec<(&str, f32)> = x
                .most_moved
                .iter()
                .map(|m| (m.chunk_id.as_str(), m.distance))
                .collect();
            dd.set_item("most_moved", moved)?;
            Ok(dd)
        })
        .transpose()?;
    d.set_item("drift", drift)?;
    Ok(d)
}

fn promote_dict(py: Python<'_>, p: stemmatic_core::Promote) -> PyResult<Bound<'_, PyDict>> {
    let d = moved_dict(py, &p.branch, p.old, p.new)?;
    d.set_item("fast_forward", p.fast_forward)?;
    d.set_item("added", p.added)?;
    d.set_item("removed", p.removed)?;
    let lost: Vec<&str> = p.lost_hashes.iter().map(|k| k.name()).collect();
    d.set_item("lost_hashes", lost)?;
    Ok(d)
}

fn hash_hex(h: Option<[u8; 32]>) -> Option<String> {
    h.map(|h| ObjectId::from_bytes(h).to_hex())
}

fn add_options(patch: bool, threads: Option<usize>, store_text: bool) -> AddOptions {
    let defaults = AddOptions::default();
    AddOptions {
        patch,
        threads: threads.unwrap_or(defaults.threads),
        store_text,
        ..defaults
    }
}

/// The array owns Rust's buffer (no copy).
fn ids_and_vectors(py: Python<'_>, v: Vectors) -> PyResult<IdsAndVectors<'_>> {
    let rows = v.ids.len();
    let array = PyArray1::from_vec(py, v.values).reshape([rows, v.dims])?;
    Ok((v.ids, array))
}

/// A 64-character hex hash as 32 bytes.
fn parse_hash(hex: &str) -> PyResult<[u8; 32]> {
    hex.parse::<stemmatic_core::ObjectId>()
        .map(|id| *id.as_bytes())
        .map_err(|_| InvalidInputError::new_err(format!("{hex:?} is not 64 hex characters")))
}

/// Per-row lineage from optional `texts` / hex `text_hashes` / hex `source_hashes` (each
/// `rows` long).
fn lineage(
    rows: usize,
    texts: Option<Vec<Option<String>>>,
    text_hashes: Option<Vec<Option<String>>>,
    source_hashes: Option<Vec<Option<String>>>,
) -> PyResult<Vec<Lineage>> {
    if texts.is_none() && text_hashes.is_none() && source_hashes.is_none() {
        return Ok(Vec::new());
    }
    for (name, len) in [
        ("texts", texts.as_ref().map(Vec::len)),
        ("text_hashes", text_hashes.as_ref().map(Vec::len)),
        ("source_hashes", source_hashes.as_ref().map(Vec::len)),
    ] {
        if let Some(n) = len
            && n != rows
        {
            return Err(InvalidInputError::new_err(format!(
                "{name} has {n} entries for {rows} ids"
            )));
        }
    }
    let mut texts = texts.map(Vec::into_iter);
    let mut text_hashes = text_hashes.map(Vec::into_iter);
    let mut source_hashes = source_hashes.map(Vec::into_iter);
    let next_hash = |it: &mut Option<std::vec::IntoIter<Option<String>>>| {
        it.as_mut()
            .and_then(Iterator::next)
            .flatten()
            .map(|hex| parse_hash(&hex))
            .transpose()
    };
    (0..rows)
        .map(|_| {
            Ok(Lineage {
                text: texts.as_mut().and_then(Iterator::next).flatten(),
                text_hash: next_hash(&mut text_hashes)?,
                source_hash: next_hash(&mut source_hashes)?,
            })
        })
        .collect()
}

#[pyclass(module = "stemmatic._stemmatic", name = "Repo", frozen)]
struct Repo {
    store: Store,
}

#[pymethods]
impl Repo {
    #[staticmethod]
    fn init(path: PathBuf) -> PyResult<Self> {
        Store::init(&path)
            .map(|store| Self { store })
            .map_err(to_py)
    }

    /// Open the repository at or above `path`.
    #[staticmethod]
    fn open(path: PathBuf) -> PyResult<Self> {
        Store::discover(&path)
            .map(|store| Self { store })
            .map_err(to_py)
    }

    #[getter]
    fn root(&self) -> PathBuf {
        self.store.root().to_path_buf()
    }

    /// Stage `ids` with `vectors` (float32, C-contiguous, rows x dims). Returns
    /// (rows, shards). The array is read in place without copying; don't mutate it meanwhile.
    /// Optional lineage: `texts` (hashed; kept only with `store_text`) and `source_hashes`
    /// (64-char hex), each one per id.
    #[pyo3(signature = (ids, vectors, *, patch=false, threads=None, texts=None, source_hashes=None, store_text=false))]
    #[allow(clippy::too_many_arguments)]
    fn add(
        &self,
        py: Python<'_>,
        ids: Vec<String>,
        vectors: Bound<'_, PyArray2<f32>>,
        patch: bool,
        threads: Option<usize>,
        texts: Option<Vec<Option<String>>>,
        source_hashes: Option<Vec<Option<String>>>,
        store_text: bool,
    ) -> PyResult<(usize, usize)> {
        let dims = vectors.shape()[1];
        let values = numpy_values(&vectors)?;
        let opts = add_options(patch, threads, store_text);
        let lineage = lineage(ids.len(), texts, None, source_hashes)?;
        let store = &self.store;
        let report = py
            .detach(|| stemmatic_core::add_with_lineage(store, &ids, values, dims, lineage, &opts))
            .map_err(to_py)?;
        Ok((report.rows, report.shards.len()))
    }

    /// Stage a file: .npy/.safetensors (+ ids, default `<stem>.ids.txt`) or a .parquet/.arrow
    /// table. Returns (rows, shards).
    #[pyo3(signature = (path, *, ids=None, patch=false, threads=None, store_text=false))]
    fn add_file(
        &self,
        py: Python<'_>,
        path: PathBuf,
        ids: Option<PathBuf>,
        patch: bool,
        threads: Option<usize>,
        store_text: bool,
    ) -> PyResult<(usize, usize)> {
        let opts = add_options(patch, threads, store_text);
        let store = &self.store;
        let report = py
            .detach(|| stemmatic_core::add_file(store, &path, ids.as_deref(), &opts))
            .map_err(to_py)?;
        Ok((report.rows, report.shards.len()))
    }

    fn rm(&self, py: Python<'_>, ids: Vec<String>) -> PyResult<usize> {
        let store = &self.store;
        py.detach(|| stemmatic_core::rm(store, &ids)).map_err(to_py)
    }

    /// Discard all staged changes; returns whether anything was staged.
    fn reset(&self, py: Python<'_>) -> PyResult<bool> {
        let store = &self.store;
        py.detach(|| stemmatic_core::reset(store)).map_err(to_py)
    }

    /// Commit the staged changes; returns the commit id (hex).
    fn commit(&self, py: Python<'_>, message: String) -> PyResult<String> {
        let opts = CommitOptions {
            message,
            created_at: None,
        };
        let store = &self.store;
        py.detach(|| stemmatic_core::commit(store, &opts))
            .map(|id| id.to_hex())
            .map_err(to_py)
    }

    /// Configured remotes as `{name: url}`.
    fn remotes(&self) -> PyResult<std::collections::BTreeMap<String, String>> {
        self.store.remotes().map_err(to_py)
    }

    fn remote_add(&self, name: &str, url: &str) -> PyResult<()> {
        self.store.add_remote(name, url).map_err(to_py)
    }

    fn remote_remove(&self, name: &str) -> PyResult<()> {
        self.store.remove_remote(name).map_err(to_py)
    }

    /// The current branch's configured model as `(name, revision)`, or None.
    fn model(&self) -> PyResult<Option<(String, Option<String>)>> {
        let m = stemmatic_core::model(&self.store).map_err(to_py)?;
        Ok(m.map(|m| (m.name, m.revision)))
    }

    /// Configure the current branch's model (`NAME[@REV]`); returns `(name, revision)`.
    #[pyo3(signature = (model, *, local=false))]
    fn set_model(
        &self,
        py: Python<'_>,
        model: &str,
        local: bool,
    ) -> PyResult<(String, Option<String>)> {
        let store = &self.store;
        let model = Model::parse(model);
        let m = py
            .detach(|| stemmatic_core::set_model(store, model, local, &stemmatic_hf::HubModels))
            .map_err(to_py)?;
        Ok((m.name, m.revision))
    }

    /// Push `branch` (default: the current one) to `remote`; returns a report dict.
    #[pyo3(signature = (remote="origin", branch=None, force=false, progress=None))]
    fn push<'py>(
        &self,
        py: Python<'py>,
        remote: &str,
        branch: Option<String>,
        force: bool,
        progress: Option<Py<PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let store = &self.store;
        let branch = match branch {
            Some(b) => b,
            None => stemmatic_core::current_branch(store)
                .map_err(to_py)?
                .ok_or_else(|| to_py(Error::DetachedHead))?,
        };
        let target = connect(store, remote)?;
        let progress = progress.map(PyProgress::new);
        let r = py
            .detach(|| {
                stemmatic_core::push(store, remote, &*target, &branch, force, or_none(&progress))
            })
            .map_err(to_py)?;
        let d = moved_dict(py, &r.branch, r.old, r.new)?;
        d.set_item("objects", r.objects)?;
        d.set_item("bytes", r.bytes)?;
        Ok(d)
    }

    /// Fetch everything on `remote`'s branches (with `prune`, also delete tracking refs of
    /// branches gone from the remote); returns a report dict.
    #[pyo3(signature = (remote="origin", progress=None, prune=false))]
    fn fetch<'py>(
        &self,
        py: Python<'py>,
        remote: &str,
        progress: Option<Py<PyAny>>,
        prune: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let store = &self.store;
        let source = connect(store, remote)?;
        let progress = progress.map(PyProgress::new);
        let r = py
            .detach(|| stemmatic_core::fetch(store, remote, &*source, prune, or_none(&progress)))
            .map_err(to_py)?;
        fetch_dict(py, &r)
    }

    /// Fetch, then fast-forward the current branch; returns a report dict.
    #[pyo3(signature = (remote="origin", branch=None, progress=None))]
    fn pull<'py>(
        &self,
        py: Python<'py>,
        remote: &str,
        branch: Option<String>,
        progress: Option<Py<PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let store = &self.store;
        let source = connect(store, remote)?;
        let progress = progress.map(PyProgress::new);
        let r = py
            .detach(|| {
                stemmatic_core::pull(
                    store,
                    remote,
                    &*source,
                    branch.as_deref(),
                    or_none(&progress),
                )
            })
            .map_err(to_py)?;
        let d = moved_dict(py, &r.branch, r.old, r.new)?;
        d.set_item("fetch", fetch_dict(py, &r.fetch)?)?;
        Ok(d)
    }

    /// The current branch, or None when HEAD is detached.
    #[getter]
    fn head(&self) -> PyResult<Option<String>> {
        stemmatic_core::current_branch(&self.store).map_err(to_py)
    }

    /// Every branch as (name, commit id), sorted by name.
    fn branches(&self) -> PyResult<Vec<(String, String)>> {
        let list = stemmatic_core::branches(&self.store).map_err(to_py)?;
        Ok(list.into_iter().map(|(b, id)| (b, id.to_hex())).collect())
    }

    fn branch(&self, name: &str, start: &str) -> PyResult<String> {
        stemmatic_core::create_branch(&self.store, name, start)
            .map(|id| id.to_hex())
            .map_err(to_py)
    }

    fn delete_branch(&self, name: &str, force: bool) -> PyResult<String> {
        stemmatic_core::delete_branch(&self.store, name, force)
            .map(|id| id.to_hex())
            .map_err(to_py)
    }

    fn checkout<'py>(
        &self,
        py: Python<'py>,
        target: &str,
        create: bool,
        orphan: bool,
        force: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let co = if orphan {
            stemmatic_core::checkout_orphan(&self.store, target, force)
        } else {
            stemmatic_core::checkout(&self.store, target, create, force)
        }
        .map_err(to_py)?;
        let d = PyDict::new(py);
        d.set_item("branch", branch_of(co.head))?;
        d.set_item("commit", hex(co.commit))?;
        d.set_item("discarded_index", co.discarded_index)?;
        Ok(d)
    }

    /// Switch the current branch to `revision`'s vectors with one new commit; returns a dict.
    #[pyo3(signature = (revision, message=None))]
    fn promote<'py>(
        &self,
        py: Python<'py>,
        revision: &str,
        message: Option<String>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let opts = stemmatic_core::PromoteOptions {
            message,
            ..Default::default()
        };
        let p = stemmatic_core::promote(&self.store, revision, &opts).map_err(to_py)?;
        promote_dict(py, p)
    }

    /// Switch the current branch back to `revision` (in its first-parent history); returns a
    /// dict like `promote`.
    #[pyo3(signature = (revision, message=None))]
    fn rollback<'py>(
        &self,
        py: Python<'py>,
        revision: &str,
        message: Option<String>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let opts = stemmatic_core::PromoteOptions {
            message,
            ..Default::default()
        };
        let p = stemmatic_core::rollback(&self.store, revision, &opts).map_err(to_py)?;
        promote_dict(py, p)
    }

    /// Delete `branch` on `remote` and its tracking ref; returns the commit it pointed to.
    fn push_delete(&self, py: Python<'_>, remote: &str, branch: &str) -> PyResult<String> {
        let store = &self.store;
        let target = connect(store, remote)?;
        let old = py
            .detach(|| stemmatic_core::push_delete(store, remote, &*target, branch))
            .map_err(to_py)?;
        Ok(old.to_hex())
    }

    fn merge_ff_only<'py>(&self, py: Python<'py>, revision: &str) -> PyResult<Bound<'py, PyDict>> {
        let m = stemmatic_core::merge_ff_only(&self.store, revision).map_err(to_py)?;
        moved_dict(py, &m.branch, m.old, m.new)
    }

    fn status<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = stemmatic_core::status(&self.store).map_err(to_py)?;
        let d = PyDict::new(py);
        d.set_item("branch", branch_of(s.head))?;
        d.set_item("commit", hex(s.commit))?;
        d.set_item("new", s.staged.new)?;
        d.set_item("existing", s.staged.existing)?;
        d.set_item("deleted", s.staged.deleted)?;
        d.set_item("patch", s.patch)?;
        let upstreams: Vec<(String, String, usize, usize)> = s
            .upstreams
            .into_iter()
            .map(|u| (u.remote, u.commit.to_hex(), u.ahead, u.behind))
            .collect();
        d.set_item("upstreams", upstreams)?;
        Ok(d)
    }

    /// What to re-embed: compare chunks (ids + lineage, no vectors) with `revision`, or with
    /// nothing when `revision` is None and the branch has no commits yet.
    #[pyo3(signature = (ids, *, texts=None, text_hashes=None, source_hashes=None, revision=None))]
    fn plan<'py>(
        &self,
        py: Python<'py>,
        ids: Vec<String>,
        texts: Option<Vec<Option<String>>>,
        text_hashes: Option<Vec<Option<String>>>,
        source_hashes: Option<Vec<Option<String>>>,
        revision: Option<String>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let store = &self.store;
        let at = match revision {
            Some(rev) => Some(stemmatic_core::resolve(store, &rev).map_err(to_py)?),
            None => match stemmatic_core::resolve(store, "HEAD") {
                Ok(id) => Some(id),
                Err(Error::UnbornBranch(_)) => None,
                Err(e) => return Err(to_py(e)),
            },
        };
        let lineage = lineage(ids.len(), texts, text_hashes, source_hashes)?;
        let p = py
            .detach(|| stemmatic_core::plan(store, at, ids, lineage))
            .map_err(to_py)?;
        let d = PyDict::new(py);
        d.set_item("commit", hex(p.commit))?;
        d.set_item("new", p.new)?;
        d.set_item("stale", p.stale)?;
        d.set_item("deleted", p.deleted)?;
        d.set_item("unchanged", p.unchanged)?;
        let reason = match p.all_stale {
            Some(stemmatic_core::StaleAll::MissingHash(kind)) => Some(kind.name().to_owned()),
            Some(stemmatic_core::StaleAll::Unrecorded(kind)) => {
                Some(format!("unrecorded_{}", kind.name()))
            }
            None => None,
        };
        d.set_item("all_stale", reason)?;
        Ok(d)
    }

    /// The commit `revision` resolves to, as a dict.
    fn show<'py>(&self, py: Python<'py>, revision: &str) -> PyResult<Bound<'py, PyDict>> {
        let id = stemmatic_core::resolve(&self.store, revision).map_err(to_py)?;
        let c = Commit::read(&self.store, id).map_err(to_py)?;
        commit_dict(py, id, &c)
    }

    /// `chunk_id`'s record and vector in `revision`, or None if it isn't there.
    fn chunk<'py>(
        &self,
        py: Python<'py>,
        chunk_id: &str,
        revision: &str,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        let store = &self.store;
        let id = stemmatic_core::resolve(store, revision).map_err(to_py)?;
        let found = py
            .detach(|| {
                let commit = Commit::read(store, id)?;
                commit
                    .lookup(store, chunk_id)?
                    .map(|r| stemmatic_core::record_vector(store, &r).map(|v| (r, v)))
                    .transpose()
            })
            .map_err(to_py)?;
        let Some((r, v)) = found else {
            return Ok(None);
        };
        let d = PyDict::new(py);
        d.set_item("id", &r.chunk_id)?;
        d.set_item("commit", id.to_hex())?;
        d.set_item("shard", r.location.shard.to_hex())?;
        d.set_item("row", r.location.row)?;
        d.set_item("text_hash", hash_hex(r.text_hash))?;
        d.set_item("source_hash", hash_hex(r.source_hash))?;
        d.set_item("text", r.text)?;
        d.set_item("vector", PyArray1::from_vec(py, v))?;
        Ok(Some(d))
    }

    /// Commits from `revision` back where `chunk_id` changed, newest first, as dicts.
    fn chunk_history<'py>(
        &self,
        py: Python<'py>,
        chunk_id: &str,
        revision: &str,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let store = &self.store;
        let start = stemmatic_core::resolve(store, revision).map_err(to_py)?;
        let changes = py
            .detach(|| stemmatic_core::chunk_history(store, chunk_id, start))
            .map_err(to_py)?;
        changes
            .into_iter()
            .map(|ch| {
                let (kind, vector, text, source) = match ch.kind {
                    stemmatic_core::ChangeKind::Added => ("added", false, false, false),
                    stemmatic_core::ChangeKind::Deleted => ("deleted", false, false, false),
                    stemmatic_core::ChangeKind::Modified {
                        vector,
                        text,
                        source,
                    } => ("modified", vector, text, source),
                };
                let d = PyDict::new(py);
                d.set_item("commit", ch.commit.to_hex())?;
                d.set_item("kind", kind)?;
                d.set_item("vector_changed", vector)?;
                d.set_item("text_changed", text)?;
                d.set_item("source_changed", source)?;
                Ok(d)
            })
            .collect()
    }

    fn gc<'py>(&self, py: Python<'py>, dry_run: bool) -> PyResult<Bound<'py, PyDict>> {
        let store = &self.store;
        let r = py
            .detach(|| stemmatic_core::gc(store, dry_run))
            .map_err(to_py)?;
        let d = PyDict::new(py);
        let objects: Vec<(String, &str, u64)> = r
            .objects
            .iter()
            .map(|&((id, kind), bytes)| (id.to_hex(), kind.ext(), bytes))
            .collect();
        let skipped: Vec<(String, &str, &str)> = r
            .skipped
            .iter()
            .map(|((id, kind), why)| (id.to_hex(), kind.ext(), why.as_str()))
            .collect();
        d.set_item("objects", objects)?;
        d.set_item("skipped", skipped)?;
        d.set_item("tmp_files", r.tmp_files)?;
        d.set_item("tmp_bytes", r.tmp_bytes)?;
        d.set_item("dry_run", r.dry_run)?;
        Ok(d)
    }

    /// Compare revision `a` with `b` (see `stemmatic._repo.Repo.diff`).
    #[pyo3(signature = (a, b, *, top=10))]
    fn diff<'py>(
        &self,
        py: Python<'py>,
        a: &str,
        b: &str,
        top: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let store = &self.store;
        let (ia, ib) = (
            stemmatic_core::resolve(store, a).map_err(to_py)?,
            stemmatic_core::resolve(store, b).map_err(to_py)?,
        );
        let r = py
            .detach(|| stemmatic_core::diff(store, ia, ib, top))
            .map_err(to_py)?;
        diff_dict(py, &r)
    }

    fn resolve(&self, revision: &str) -> PyResult<String> {
        stemmatic_core::resolve(&self.store, revision)
            .map(|id| id.to_hex())
            .map_err(to_py)
    }

    /// History from `revision`, newest first, as dicts.
    #[pyo3(signature = (revision="HEAD", max_count=None))]
    fn log<'py>(
        &self,
        py: Python<'py>,
        revision: &str,
        max_count: Option<usize>,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let start = stemmatic_core::resolve(&self.store, revision).map_err(to_py)?;
        stemmatic_core::log(&self.store, start)
            .take(max_count.unwrap_or(usize::MAX))
            .map(|entry| {
                let (id, c) = entry.map_err(to_py)?;
                commit_dict(py, id, &c)
            })
            .collect()
    }

    /// (ids, vectors) of `revision`, in chunk_id order; the array owns Rust's buffer (no copy).
    #[pyo3(signature = (revision="HEAD"))]
    fn vectors<'py>(&self, py: Python<'py>, revision: &str) -> PyResult<IdsAndVectors<'py>> {
        let id = stemmatic_core::resolve(&self.store, revision).map_err(to_py)?;
        let store = &self.store;
        let v = py
            .detach(|| stemmatic_core::vectors(store, id))
            .map_err(to_py)?;
        ids_and_vectors(py, v)
    }

    /// `revision`'s (ids, vectors) in chunk_id order, `batch_rows` rows at a time.
    #[pyo3(signature = (revision="HEAD", batch_rows=65_536))]
    fn iter_vectors(
        &self,
        py: Python<'_>,
        revision: &str,
        batch_rows: usize,
    ) -> PyResult<VectorBatches> {
        let id = stemmatic_core::resolve(&self.store, revision).map_err(to_py)?;
        let store = &self.store;
        let inner = py
            .detach(|| stemmatic_core::vector_batches(store, id, batch_rows))
            .map_err(to_py)?;
        Ok(VectorBatches {
            rows: inner.rows(),
            dims: inner.dims(),
            inner: Mutex::new(inner),
        })
    }

    /// Write `revision` to `output` (.npy) and `ids` (text); returns the row count.
    fn export(
        &self,
        py: Python<'_>,
        revision: &str,
        output: PathBuf,
        ids: PathBuf,
    ) -> PyResult<usize> {
        let id = stemmatic_core::resolve(&self.store, revision).map_err(to_py)?;
        let store = &self.store;
        py.detach(|| stemmatic_core::export(store, id, &output, &ids))
            .map_err(to_py)
    }
}

/// Chunk ids and their vectors as a `(rows, dims)` array, in the same order.
type IdsAndVectors<'py> = (Vec<String>, Bound<'py, PyArray2<f32>>);

/// Iterator over a commit's (ids, vectors) batches; each array owns Rust's buffer (no copy).
/// Threads may share one: each batch goes to one of them.
#[pyclass(module = "stemmatic._stemmatic", name = "VectorBatches", frozen)]
struct VectorBatches {
    /// Rows in the commit, over all batches.
    #[pyo3(get)]
    rows: usize,
    #[pyo3(get)]
    dims: usize,
    /// Locked without the GIL, so a thread waiting for it doesn't block the one reading.
    inner: Mutex<stemmatic_core::VectorBatches>,
}

#[pymethods]
impl VectorBatches {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__<'py>(&self, py: Python<'py>) -> PyResult<Option<IdsAndVectors<'py>>> {
        // After a panic mid-read (a PanicException) the iterator stays usable.
        let next = || {
            self.inner
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .next()
        };
        let Some(batch) = py.detach(next).transpose().map_err(to_py)? else {
            return Ok(None);
        };
        ids_and_vectors(py, batch).map(Some)
    }
}

/// The `stem` console script: run the CLI with `argv` and return its exit code.
#[pyfunction]
fn run_cli(argv: Vec<String>) -> i32 {
    stemmatic_cli::run(argv)
}

#[pymodule]
fn _stemmatic(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add_class::<Repo>()?;
    m.add_class::<VectorBatches>()?;
    m.add_function(wrap_pyfunction!(run_cli, m)?)?;
    m.add("StemmaticError", py.get_type::<StemmaticError>())?;
    m.add("NotARepoError", py.get_type::<NotARepoError>())?;
    m.add("InvalidInputError", py.get_type::<InvalidInputError>())?;
    m.add("RevisionError", py.get_type::<RevisionError>())?;
    m.add("LockedError", py.get_type::<LockedError>())?;
    m.add("CorruptError", py.get_type::<CorruptError>())?;
    m.add("RemoteError", py.get_type::<RemoteError>())?;
    m.add("NonFastForwardError", py.get_type::<NonFastForwardError>())?;
    Ok(())
}
