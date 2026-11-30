//! Python bindings: the `qvr._qvr` extension module. The typed public API lives in
//! `python/qvr/`; this layer stays thin.

use std::panic::AssertUnwindSafe;
use std::path::PathBuf;
use std::ptr::NonNull;
use std::sync::Arc;

use arrow_buffer::{Buffer, ScalarBuffer};
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::create_exception;
use pyo3::exceptions::PyException;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use qvr_core::{AddOptions, Chunker, Commit, CommitOptions, Error, Lineage, Model, Store};

create_exception!(_qvr, QvrError, PyException, "Base class for qvr errors.");
create_exception!(_qvr, NotARepoError, QvrError, "No .qvr/ repository found.");
create_exception!(
    _qvr,
    InvalidInputError,
    QvrError,
    "Bad ids, vectors, files or space."
);
create_exception!(
    _qvr,
    RevisionError,
    QvrError,
    "Unknown, ambiguous or unborn revision."
);
create_exception!(
    _qvr,
    LockedError,
    QvrError,
    "Another qvr process holds the lock."
);
create_exception!(
    _qvr,
    CorruptError,
    QvrError,
    "A stored object failed validation."
);

create_exception!(
    _qvr,
    RemoteError,
    QvrError,
    "Unknown remote or a failed remote operation."
);

create_exception!(
    _qvr,
    NonFastForwardError,
    RemoteError,
    "The remote branch isn't an ancestor of the local one (fetch first, or force)."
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

impl qvr_core::Progress for PyProgress {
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

fn connect(store: &Store, name: &str) -> PyResult<Box<dyn qvr_core::Remote>> {
    qvr_hf::connect(&store.remote_url(name).map_err(to_py)?).map_err(to_py)
}

fn or_none(progress: &Option<PyProgress>) -> &dyn qvr_core::Progress {
    match progress {
        Some(p) => p,
        None => &qvr_core::NoProgress,
    }
}

fn hex(id: Option<qvr_core::ObjectId>) -> Option<String> {
    id.map(|id| id.to_hex())
}

fn fetch_dict<'py>(py: Python<'py>, r: &qvr_core::FetchReport) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let updated: Vec<(String, Option<String>, String)> = r
        .updated
        .iter()
        .map(|(b, old, new)| (b.clone(), hex(*old), new.to_hex()))
        .collect();
    d.set_item("updated", updated)?;
    d.set_item("objects", r.objects)?;
    d.set_item("bytes", r.bytes)?;
    Ok(d)
}

fn to_py(e: Error) -> PyErr {
    let msg = e.to_string();
    match e {
        Error::NotARepo(_) => NotARepoError::new_err(msg),
        Error::Locked(_) => LockedError::new_err(msg),
        Error::Corrupt { .. } => CorruptError::new_err(msg),
        Error::NonFastForward { .. } => NonFastForwardError::new_err(msg),
        Error::UnknownRemote(_) | Error::Remote { .. } | Error::Diverged { .. } => {
            RemoteError::new_err(msg)
        }
        Error::UnknownRevision(_)
        | Error::UnknownChunk { .. }
        | Error::AmbiguousRevision { .. }
        | Error::UnbornBranch(_)
        | Error::RevisionOutOfRange { .. } => RevisionError::new_err(msg),
        Error::InvalidInput(_)
        | Error::BadFile { .. }
        | Error::DuplicateId(_)
        | Error::SpaceMismatch { .. }
        | Error::InvalidBranchName(_)
        | Error::RemoteExists(_)
        | Error::BranchExists(_)
        | Error::UnknownBranch(_)
        | Error::CurrentBranch(_)
        | Error::BranchNotMerged(_)
        | Error::IndexNotEmpty
        | Error::UnknownEval(_)
        | Error::EvalExists(_)
        | Error::EvalSpaceMissing { .. } => InvalidInputError::new_err(msg),
        _ => QvrError::new_err(msg),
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
    // (documented on `Repo.add`); qvr only reads it.
    let buffer = unsafe { Buffer::from_custom_allocation(ptr, len * 4, owner) };
    Ok(ScalarBuffer::new(buffer, 0, len))
}

fn commit_dict<'py>(
    py: Python<'py>,
    id: qvr_core::ObjectId,
    c: &Commit,
) -> PyResult<Bound<'py, PyDict>> {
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
    d.set_item("model", s.model.as_ref().map(|m| m.name.clone()))?;
    d.set_item(
        "model_revision",
        s.model.as_ref().and_then(|m| m.revision.clone()),
    )?;
    d.set_item("segments", c.manifest.len())?;
    d.set_item("shards", c.shards.len())?;
    d.set_item("fingerprint", &c.space.fingerprint)?;
    d.set_item(
        "chunker_fp",
        c.chunker.as_ref().map(|ch| ch.fingerprint.clone()),
    )?;
    Ok(d)
}

/// The space fingerprint `key` names: a revision's (whose dims must be `dims`), or `key`
/// itself when it is a fingerprint and not a revision.
fn space_key(store: &Store, key: &str, dims: usize) -> PyResult<String> {
    match qvr_core::resolve(store, key) {
        Ok(id) => {
            let space = Commit::read(store, id).map_err(to_py)?.space;
            if space.space.dims != dims {
                return Err(InvalidInputError::new_err(format!(
                    "{key:?} has {} dims, its query vectors have {dims}",
                    space.space.dims
                )));
            }
            Ok(space.fingerprint)
        }
        Err(Error::UnknownRevision(_)) if qvr_core::eval::is_fingerprint(key) => Ok(key.into()),
        Err(Error::UnknownRevision(_)) => Err(InvalidInputError::new_err(format!(
            "{key:?} is neither a revision nor a space fingerprint"
        ))),
        Err(e) => Err(to_py(e)),
    }
}

/// An in-memory eval set from query ids, optional texts, and `(revision or fingerprint,
/// matrix)` pairs. Two keys naming the same space must carry identical vectors.
fn eval_set(
    store: &Store,
    name: String,
    query_ids: Vec<String>,
    texts: Option<Vec<Option<String>>>,
    vectors: Vec<(String, PyReadonlyArray2<'_, f32>)>,
    k: usize,
) -> PyResult<qvr_core::EvalSet> {
    let texts = match texts {
        Some(t) if t.len() != query_ids.len() => {
            return Err(InvalidInputError::new_err(format!(
                "{} texts for {} query ids",
                t.len(),
                query_ids.len()
            )));
        }
        Some(t) => t,
        None => vec![None; query_ids.len()],
    };
    let mut matrices = std::collections::BTreeMap::new();
    for (key, array) in vectors {
        let fp = space_key(store, &key, array.shape()[1])?;
        let rows: Vec<Vec<f32>> = array
            .as_array()
            .rows()
            .into_iter()
            .map(|r| r.to_vec())
            .collect();
        match matrices.get(&fp) {
            Some(seen) if *seen != rows => {
                return Err(InvalidInputError::new_err(format!(
                    "{key:?} names a space already given, with different vectors"
                )));
            }
            Some(_) => {}
            None => {
                matrices.insert(fp, rows);
            }
        }
    }
    Ok(qvr_core::EvalSet {
        name,
        k,
        queries: query_ids
            .into_iter()
            .zip(texts)
            .map(|(id, text)| qvr_core::EvalQuery { id, text })
            .collect(),
        vectors: matrices,
    })
}

fn diff_dict<'py>(py: Python<'py>, r: &qvr_core::DiffReport) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("a", r.a.to_hex())?;
    d.set_item("b", r.b.to_hex())?;
    d.set_item("same_space", r.same_space)?;
    d.set_item("added", r.added)?;
    d.set_item("removed", r.removed)?;
    d.set_item("reembedded", r.reembedded)?;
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
    let eval = r
        .eval
        .as_ref()
        .map(|e| -> PyResult<_> {
            let ed = PyDict::new(py);
            ed.set_item("name", &e.name)?;
            ed.set_item("k", e.k)?;
            ed.set_item("queries", e.queries)?;
            ed.set_item("jaccard", e.jaccard)?;
            ed.set_item("recall", e.recall)?;
            let changed = e
                .most_changed
                .iter()
                .map(|q| -> PyResult<_> {
                    let qd = PyDict::new(py);
                    qd.set_item("id", &q.id)?;
                    qd.set_item("text", &q.text)?;
                    qd.set_item("jaccard", q.jaccard)?;
                    qd.set_item("recall", q.recall)?;
                    qd.set_item("entered", &q.entered)?;
                    qd.set_item("left", &q.left)?;
                    Ok(qd)
                })
                .collect::<PyResult<Vec<_>>>()?;
            ed.set_item("most_changed", changed)?;
            Ok(ed)
        })
        .transpose()?;
    d.set_item("eval", eval)?;
    Ok(d)
}

fn hash_hex(h: Option<[u8; 32]>) -> Option<String> {
    h.map(|h| qvr_core::ObjectId::from_bytes(h).to_hex())
}

fn add_options(
    model: Option<String>,
    model_revision: Option<String>,
    normalized: bool,
    snapshot: bool,
    threads: Option<usize>,
    store_text: bool,
) -> AddOptions {
    let mut opts = AddOptions {
        model: model.map(|name| Model {
            name,
            revision: model_revision,
        }),
        normalized,
        snapshot,
        store_text,
        ..AddOptions::default()
    };
    if let Some(t) = threads {
        opts.threads = t;
    }
    opts
}

/// A 64-character hex hash as 32 bytes.
fn parse_hash(hex: &str) -> PyResult<[u8; 32]> {
    hex.parse::<qvr_core::ObjectId>()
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
        if len.is_some_and(|n| n != rows) {
            return Err(InvalidInputError::new_err(format!(
                "{name} has {} entries for {rows} ids",
                len.unwrap_or(0)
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

#[pyclass(module = "qvr._qvr", name = "Repo", frozen)]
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
    #[pyo3(signature = (ids, vectors, *, model=None, model_revision=None, normalized=false, snapshot=false, threads=None, texts=None, source_hashes=None, store_text=false))]
    #[allow(clippy::too_many_arguments)]
    fn add(
        &self,
        py: Python<'_>,
        ids: Vec<String>,
        vectors: Bound<'_, PyArray2<f32>>,
        model: Option<String>,
        model_revision: Option<String>,
        normalized: bool,
        snapshot: bool,
        threads: Option<usize>,
        texts: Option<Vec<Option<String>>>,
        source_hashes: Option<Vec<Option<String>>>,
        store_text: bool,
    ) -> PyResult<(usize, usize)> {
        let dims = vectors.shape()[1];
        let values = numpy_values(&vectors)?;
        let opts = add_options(
            model,
            model_revision,
            normalized,
            snapshot,
            threads,
            store_text,
        );
        let lineage = lineage(ids.len(), texts, None, source_hashes)?;
        let store = &self.store;
        let report = py
            .detach(|| qvr_core::add_with_lineage(store, &ids, values, dims, lineage, &opts))
            .map_err(to_py)?;
        Ok((report.rows, report.shards.len()))
    }

    /// Stage a file: .npy/.safetensors (+ ids, default `<stem>.ids.txt`) or a .parquet/.arrow
    /// table. Returns (rows, shards).
    #[pyo3(signature = (path, *, ids=None, model=None, model_revision=None, normalized=false, snapshot=false, threads=None, store_text=false))]
    #[allow(clippy::too_many_arguments)]
    fn add_file(
        &self,
        py: Python<'_>,
        path: PathBuf,
        ids: Option<PathBuf>,
        model: Option<String>,
        model_revision: Option<String>,
        normalized: bool,
        snapshot: bool,
        threads: Option<usize>,
        store_text: bool,
    ) -> PyResult<(usize, usize)> {
        let opts = add_options(
            model,
            model_revision,
            normalized,
            snapshot,
            threads,
            store_text,
        );
        let store = &self.store;
        let report = py
            .detach(|| qvr_core::add_file(store, &path, ids.as_deref(), &opts))
            .map_err(to_py)?;
        Ok((report.rows, report.shards.len()))
    }

    fn rm(&self, py: Python<'_>, ids: Vec<String>) -> PyResult<usize> {
        let store = &self.store;
        py.detach(|| qvr_core::rm(store, &ids)).map_err(to_py)
    }

    /// Commit the staged changes; returns the commit id (hex).
    #[pyo3(signature = (message, *, chunker_fp=None))]
    fn commit(
        &self,
        py: Python<'_>,
        message: String,
        chunker_fp: Option<String>,
    ) -> PyResult<String> {
        let opts = CommitOptions {
            message,
            chunker: chunker_fp.map(|fingerprint| Chunker {
                fingerprint,
                config: Default::default(),
            }),
            created_at: None,
        };
        let store = &self.store;
        py.detach(|| qvr_core::commit(store, &opts))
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
            None => match store.head().map_err(to_py)? {
                qvr_core::Head::Branch(b) => b,
                qvr_core::Head::Detached(_) => return Err(to_py(Error::DetachedHead)),
            },
        };
        let target = connect(store, remote)?;
        let progress = progress.map(PyProgress::new);
        let r = py
            .detach(|| qvr_core::push(store, remote, &*target, &branch, force, or_none(&progress)))
            .map_err(to_py)?;
        let d = PyDict::new(py);
        d.set_item("branch", &r.branch)?;
        d.set_item("old", hex(r.old))?;
        d.set_item("new", r.new.to_hex())?;
        d.set_item("objects", r.objects)?;
        d.set_item("bytes", r.bytes)?;
        Ok(d)
    }

    /// Fetch everything on `remote`'s branches; returns a report dict.
    #[pyo3(signature = (remote="origin", progress=None))]
    fn fetch<'py>(
        &self,
        py: Python<'py>,
        remote: &str,
        progress: Option<Py<PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let store = &self.store;
        let source = connect(store, remote)?;
        let progress = progress.map(PyProgress::new);
        let r = py
            .detach(|| qvr_core::fetch(store, remote, &*source, or_none(&progress)))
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
                qvr_core::pull(
                    store,
                    remote,
                    &*source,
                    branch.as_deref(),
                    or_none(&progress),
                )
            })
            .map_err(to_py)?;
        let d = PyDict::new(py);
        d.set_item("branch", &r.branch)?;
        d.set_item("old", hex(r.old))?;
        d.set_item("new", r.new.to_hex())?;
        d.set_item("fetch", fetch_dict(py, &r.fetch)?)?;
        Ok(d)
    }

    /// The current branch, or None when HEAD is detached.
    #[getter]
    fn head(&self) -> PyResult<Option<String>> {
        qvr_core::current_branch(&self.store).map_err(to_py)
    }

    /// Every branch as (name, commit id), sorted by name.
    fn branches(&self) -> PyResult<Vec<(String, String)>> {
        let list = qvr_core::branches(&self.store).map_err(to_py)?;
        Ok(list.into_iter().map(|(b, id)| (b, id.to_hex())).collect())
    }

    fn branch(&self, name: &str, start: &str) -> PyResult<String> {
        qvr_core::create_branch(&self.store, name, start)
            .map(|id| id.to_hex())
            .map_err(to_py)
    }

    fn delete_branch(&self, name: &str, force: bool) -> PyResult<String> {
        qvr_core::delete_branch(&self.store, name, force)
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
            qvr_core::checkout_orphan(&self.store, target, force)
        } else {
            qvr_core::checkout(&self.store, target, create, force)
        }
        .map_err(to_py)?;
        let d = PyDict::new(py);
        let branch = match &co.head {
            qvr_core::Head::Branch(b) => Some(b.clone()),
            qvr_core::Head::Detached(_) => None,
        };
        d.set_item("branch", branch)?;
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
        let opts = qvr_core::PromoteOptions {
            message,
            ..Default::default()
        };
        let p = qvr_core::promote(&self.store, revision, &opts).map_err(to_py)?;
        let d = PyDict::new(py);
        d.set_item("branch", p.branch)?;
        d.set_item("old", hex(p.old))?;
        d.set_item("new", p.new.to_hex())?;
        d.set_item("fast_forward", p.fast_forward)?;
        Ok(d)
    }

    /// Delete `branch` on `remote` and its tracking ref; returns the commit it pointed to.
    fn push_delete(&self, py: Python<'_>, remote: &str, branch: &str) -> PyResult<String> {
        let store = &self.store;
        let target = connect(store, remote)?;
        let old = py
            .detach(|| qvr_core::push_delete(store, remote, &*target, branch))
            .map_err(to_py)?;
        Ok(old.to_hex())
    }

    fn merge_ff_only<'py>(&self, py: Python<'py>, revision: &str) -> PyResult<Bound<'py, PyDict>> {
        let m = qvr_core::merge_ff_only(&self.store, revision).map_err(to_py)?;
        let d = PyDict::new(py);
        d.set_item("branch", m.branch)?;
        d.set_item("old", hex(m.old))?;
        d.set_item("new", m.new.to_hex())?;
        Ok(d)
    }

    fn status<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = qvr_core::status(&self.store).map_err(to_py)?;
        let d = PyDict::new(py);
        let branch = match &s.head {
            qvr_core::Head::Branch(b) => Some(b.clone()),
            qvr_core::Head::Detached(_) => None,
        };
        d.set_item("branch", branch)?;
        d.set_item("commit", hex(s.commit))?;
        d.set_item("new", s.staged.new)?;
        d.set_item("updated", s.staged.updated)?;
        d.set_item("deleted", s.staged.deleted)?;
        d.set_item("snapshot", s.snapshot)?;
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
    #[pyo3(signature = (ids, *, texts=None, text_hashes=None, source_hashes=None, model=None, model_revision=None, chunker_fp=None, revision=None))]
    #[allow(clippy::too_many_arguments)]
    fn plan<'py>(
        &self,
        py: Python<'py>,
        ids: Vec<String>,
        texts: Option<Vec<Option<String>>>,
        text_hashes: Option<Vec<Option<String>>>,
        source_hashes: Option<Vec<Option<String>>>,
        model: Option<String>,
        model_revision: Option<String>,
        chunker_fp: Option<String>,
        revision: Option<String>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let store = &self.store;
        let at = match revision {
            Some(rev) => Some(qvr_core::resolve(store, &rev).map_err(to_py)?),
            None => match qvr_core::resolve(store, "HEAD") {
                Ok(id) => Some(id),
                Err(Error::UnbornBranch(_)) => None,
                Err(e) => return Err(to_py(e)),
            },
        };
        let lineage = lineage(ids.len(), texts, text_hashes, source_hashes)?;
        let opts = qvr_core::PlanOptions {
            model: model.map(|name| Model {
                name,
                revision: model_revision,
            }),
            chunker_fp,
        };
        let p = py
            .detach(|| qvr_core::plan(store, at, ids, lineage, &opts))
            .map_err(to_py)?;
        let d = PyDict::new(py);
        d.set_item("commit", hex(p.commit))?;
        d.set_item("new", p.new)?;
        d.set_item("stale", p.stale)?;
        d.set_item("deleted", p.deleted)?;
        d.set_item("unchanged", p.unchanged)?;
        let reason = match p.all_stale {
            Some(qvr_core::StaleAll::Model { .. }) => Some("model"),
            Some(qvr_core::StaleAll::Chunker { .. }) => Some("chunker"),
            None => None,
        };
        d.set_item("all_stale", reason)?;
        Ok(d)
    }

    /// The commit `revision` resolves to, as a dict.
    fn show<'py>(&self, py: Python<'py>, revision: &str) -> PyResult<Bound<'py, PyDict>> {
        let id = qvr_core::resolve(&self.store, revision).map_err(to_py)?;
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
        let id = qvr_core::resolve(store, revision).map_err(to_py)?;
        let found = py
            .detach(|| {
                let commit = Commit::read(store, id)?;
                commit
                    .lookup(store, chunk_id)?
                    .map(|r| qvr_core::record_vector(store, &r).map(|v| (r, v)))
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
        let start = qvr_core::resolve(store, revision).map_err(to_py)?;
        let changes = py
            .detach(|| qvr_core::chunk_history(store, chunk_id, start))
            .map_err(to_py)?;
        changes
            .into_iter()
            .map(|ch| {
                let (kind, vector, text, source) = match ch.kind {
                    qvr_core::ChangeKind::Added => ("added", false, false, false),
                    qvr_core::ChangeKind::Deleted => ("deleted", false, false, false),
                    qvr_core::ChangeKind::Modified {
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
        let r = py.detach(|| qvr_core::gc(store, dry_run)).map_err(to_py)?;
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

    /// Store eval set `name`. `vectors` pairs a revision or a space fingerprint with that
    /// space's query matrix (one row per query id); a key is tried as a revision first.
    #[pyo3(signature = (name, query_ids, vectors, *, texts=None, k=10, force=false))]
    fn eval_save(
        &self,
        name: String,
        query_ids: Vec<String>,
        vectors: Vec<(String, PyReadonlyArray2<'_, f32>)>,
        texts: Option<Vec<Option<String>>>,
        k: usize,
        force: bool,
    ) -> PyResult<()> {
        let set = eval_set(&self.store, name, query_ids, texts, vectors, k)?;
        qvr_core::eval::save(&self.store, &set, force).map_err(to_py)?;
        Ok(())
    }

    /// Compare revision `a` with `b` (see `qvr._repo.Repo.diff`). Queries come from the saved
    /// eval set `eval`, or from `queries` (revision or fingerprint → matrix), not both.
    #[pyo3(signature = (a, b, *, eval=None, queries=None, query_ids=None, texts=None, k=None, top=10))]
    #[allow(clippy::too_many_arguments)]
    fn diff<'py>(
        &self,
        py: Python<'py>,
        a: &str,
        b: &str,
        eval: Option<String>,
        queries: Option<Vec<(String, PyReadonlyArray2<'_, f32>)>>,
        query_ids: Option<Vec<String>>,
        texts: Option<Vec<Option<String>>>,
        k: Option<usize>,
        top: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let store = &self.store;
        let (ia, ib) = (
            qvr_core::resolve(store, a).map_err(to_py)?,
            qvr_core::resolve(store, b).map_err(to_py)?,
        );
        let set = match (eval, queries) {
            (Some(_), Some(_)) => {
                return Err(InvalidInputError::new_err(
                    "pass an eval set or queries, not both",
                ));
            }
            (Some(name), None) => {
                let mut set = qvr_core::eval::load(store, &name).map_err(to_py)?;
                if let Some(k) = k {
                    set.k = k;
                }
                Some(set)
            }
            (None, Some(queries)) => {
                let n = queries.first().map_or(0, |(_, q)| q.shape()[0]);
                let ids = query_ids.unwrap_or_else(|| (0..n).map(|i| format!("q{i}")).collect());
                Some(eval_set(
                    store,
                    "queries".into(),
                    ids,
                    texts,
                    queries,
                    k.unwrap_or(10),
                )?)
            }
            (None, None) => None,
        };
        let r = py
            .detach(|| qvr_core::diff(store, ia, ib, set.as_ref(), top))
            .map_err(to_py)?;
        diff_dict(py, &r)
    }

    /// Names of the stored eval sets, sorted.
    fn evals(&self) -> PyResult<Vec<String>> {
        qvr_core::eval::list(&self.store).map_err(to_py)
    }

    /// Eval set `name` (or the file at that path) as a dict; vectors maps fingerprint → array.
    fn eval_load<'py>(&self, py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyDict>> {
        let set = qvr_core::eval::load(&self.store, name).map_err(to_py)?;
        let vectors = PyDict::new(py);
        for (fp, rows) in &set.vectors {
            let shape = [rows.len(), rows[0].len()];
            vectors.set_item(fp, PyArray1::from_vec(py, rows.concat()).reshape(shape)?)?;
        }
        let d = PyDict::new(py);
        d.set_item("name", &set.name)?;
        d.set_item("k", set.k)?;
        let (ids, texts): (Vec<String>, Vec<Option<String>>) =
            set.queries.into_iter().map(|q| (q.id, q.text)).unzip();
        d.set_item("query_ids", ids)?;
        d.set_item("texts", texts)?;
        d.set_item("vectors", vectors)?;
        Ok(d)
    }

    fn resolve(&self, revision: &str) -> PyResult<String> {
        qvr_core::resolve(&self.store, revision)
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
        let start = qvr_core::resolve(&self.store, revision).map_err(to_py)?;
        qvr_core::log(&self.store, start)
            .take(max_count.unwrap_or(usize::MAX))
            .map(|entry| {
                let (id, c) = entry.map_err(to_py)?;
                commit_dict(py, id, &c)
            })
            .collect()
    }

    /// (ids, vectors) of `revision`, in chunk_id order; the array owns Rust's buffer (no copy).
    #[pyo3(signature = (revision="HEAD"))]
    fn vectors<'py>(
        &self,
        py: Python<'py>,
        revision: &str,
    ) -> PyResult<(Vec<String>, Bound<'py, PyArray2<f32>>)> {
        let id = qvr_core::resolve(&self.store, revision).map_err(to_py)?;
        let store = &self.store;
        let v = py.detach(|| qvr_core::vectors(store, id)).map_err(to_py)?;
        let rows = v.ids.len();
        let array = PyArray1::from_vec(py, v.values).reshape([rows, v.dims])?;
        Ok((v.ids, array))
    }

    /// Write `revision` to `output` (.npy) and `ids` (text); returns the row count.
    fn export(
        &self,
        py: Python<'_>,
        revision: &str,
        output: PathBuf,
        ids: PathBuf,
    ) -> PyResult<usize> {
        let id = qvr_core::resolve(&self.store, revision).map_err(to_py)?;
        let store = &self.store;
        py.detach(|| qvr_core::export(store, id, &output, &ids))
            .map_err(to_py)
    }
}

/// The `qvr` console script: run the CLI with `argv` and return its exit code.
#[pyfunction]
fn run_cli(argv: Vec<String>) -> i32 {
    qvr_cli::run(argv)
}

#[pymodule]
fn _qvr(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add_class::<Repo>()?;
    m.add_function(wrap_pyfunction!(run_cli, m)?)?;
    m.add("QvrError", py.get_type::<QvrError>())?;
    m.add("NotARepoError", py.get_type::<NotARepoError>())?;
    m.add("InvalidInputError", py.get_type::<InvalidInputError>())?;
    m.add("RevisionError", py.get_type::<RevisionError>())?;
    m.add("LockedError", py.get_type::<LockedError>())?;
    m.add("CorruptError", py.get_type::<CorruptError>())?;
    m.add("RemoteError", py.get_type::<RemoteError>())?;
    m.add("NonFastForwardError", py.get_type::<NonFastForwardError>())?;
    Ok(())
}
