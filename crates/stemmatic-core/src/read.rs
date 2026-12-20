//! Read path: a commit's vectors in `chunk_id` order, and `.npy` + `ids.txt` export.
//!
//! [`vectors`] gathers rows in parallel from memory-mapped shards. [`export`] reads with
//! positioned reads and writes blocks in parallel at their own offsets: faulting a mapping in
//! from many threads serializes per process on Windows (M8: 56 s mapped vs 42 s positioned at
//! 10M x 1024). Every row's stored id is checked against the manifest, so a mismatched shard
//! is reported, not served.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use rayon::prelude::*;

use crate::commit::Commit;
use crate::error::{Error, IoContext, Result};
use crate::id::ObjectId;
use crate::index::Location;
use crate::ingest::read_exact_at;
use crate::manifest::{ManifestEntry, Record, Rows, Segment};
use crate::object::ObjectKind;
use crate::shard::Shard;
use crate::store::{IN_A_STORE, Store, in_a_store};

/// Bytes per export block: one worker reads and writes one block at a time.
const BLOCK_BYTES: usize = 16 << 20;

/// A commit's vectors, row-major, in `chunk_id` order.
#[derive(Debug)]
pub struct Vectors {
    pub ids: Vec<String>,
    pub values: Vec<f32>,
    pub dims: usize,
}

pub(crate) const MISSING_SHARD: &str = "shard missing from the commit's shard list";

pub(crate) fn corrupt_shard(store: &Store, id: ObjectId, message: impl Into<String>) -> Error {
    Error::Corrupt {
        path: store.object_path(id, ObjectKind::Arrow),
        message: message.into(),
    }
}

/// `loc`'s row in `shard`, checked: the row must exist and store `chunk_id`.
pub(crate) fn checked_row(
    store: &Store,
    shard: &Shard,
    chunk_id: &str,
    loc: Location,
) -> Result<usize> {
    let row = loc.row as usize;
    if row >= shard.rows() || shard.ids().value(row) != chunk_id {
        return Err(corrupt_shard(
            store,
            loc.shard,
            format!("row {row} does not hold {chunk_id:?}"),
        ));
    }
    Ok(row)
}

/// Open shard `id`, checking it holds `dims`-wide vectors.
pub(crate) fn open_shard(store: &Store, id: ObjectId, dims: usize) -> Result<Shard> {
    let shard = Shard::open(store, id)?;
    if shard.dims() != dims {
        let message = format!("shard has {} dims, commit has {dims}", shard.dims());
        return Err(corrupt_shard(store, id, message));
    }
    Ok(shard)
}

/// Open the shards a commit references, in parallel.
fn open_shards(store: &Store, commit: &Commit) -> Result<HashMap<ObjectId, Shard>> {
    let dims = commit.space.space.dims;
    commit
        .shards
        .par_iter()
        .map(|&id| Ok((id, open_shard(store, id, dims)?)))
        .collect()
}

/// The shard and row holding `chunk_id` at `loc`, checked as [`checked_row`] does.
fn locate<'a>(
    store: &Store,
    shards: &'a HashMap<ObjectId, Shard>,
    chunk_id: &str,
    loc: Location,
) -> Result<(&'a Shard, usize)> {
    let shard = shards
        .get(&loc.shard)
        .ok_or_else(|| corrupt_shard(store, loc.shard, MISSING_SHARD))?;
    Ok((shard, checked_row(store, shard, chunk_id, loc)?))
}

/// All vectors of `commit_id`, in `chunk_id` order.
pub fn vectors(store: &Store, commit_id: ObjectId) -> Result<Vectors> {
    let commit = Commit::read(store, commit_id)?;
    let dims = commit.space.space.dims;
    let records = commit.records(store)?;
    let shards = open_shards(store, &commit)?;
    let mut values = vec![0f32; records.len() * dims];
    values
        .par_chunks_mut(dims)
        .zip(records.par_iter())
        .try_for_each(|(dst, rec)| {
            let (shard, row) = locate(store, &shards, &rec.chunk_id, rec.location)?;
            dst.copy_from_slice(shard.vector(row));
            Ok::<_, Error>(())
        })?;
    Ok(Vectors {
        ids: records.into_iter().map(|r| r.chunk_id).collect(),
        values,
        dims,
    })
}

/// A commit's vectors in `chunk_id` order, `batch_rows` rows per item. Segments are decoded
/// one at a time and vectors read with positioned reads, so memory stays near one batch.
pub struct VectorBatches {
    store: Store,
    manifest: std::vec::IntoIter<ManifestEntry>,
    shards: HashMap<ObjectId, Shard>,
    dims: usize,
    rows: usize,
    batch_rows: usize,
    segment: Option<(Segment, usize)>,
}

/// `commit_id`'s vectors, `batch_rows` (≥ 1) rows at a time.
pub fn vector_batches(
    store: &Store,
    commit_id: ObjectId,
    batch_rows: usize,
) -> Result<VectorBatches> {
    if batch_rows == 0 {
        return Err(Error::InvalidInput("batch_rows must be at least 1".into()));
    }
    let commit = Commit::read(store, commit_id)?;
    Ok(VectorBatches {
        store: store.clone(),
        shards: open_shards(store, &commit)?,
        dims: commit.space.space.dims,
        rows: commit.stats.count as usize,
        batch_rows,
        manifest: commit.manifest.into_iter(),
        segment: None,
    })
}

impl VectorBatches {
    pub fn dims(&self) -> usize {
        self.dims
    }

    /// Rows in the commit (all batches together).
    pub fn rows(&self) -> usize {
        self.rows
    }

    fn next_batch(&mut self) -> Result<Option<Vectors>> {
        let (mut ids, mut locs) = (Vec::new(), Vec::new());
        while ids.len() < self.batch_rows {
            if self.segment.as_ref().is_none_or(|(s, pos)| *pos >= s.len()) {
                match self.manifest.next() {
                    Some(entry) => self.segment = Some((Segment::read(&self.store, entry.id)?, 0)),
                    None => break,
                }
            }
            let (segment, pos) = self.segment.as_mut().expect("loaded above");
            let end = segment.len().min(*pos + self.batch_rows - ids.len());
            for i in *pos..end {
                ids.push(segment.chunk_id(i).to_owned());
                locs.push(segment.location(i));
            }
            *pos = end;
        }
        if ids.is_empty() {
            return Ok(None);
        }

        let row_bytes = self.dims * 4;
        let mut values = vec![0f32; ids.len() * self.dims];
        // SAFETY: a byte view of the f32 buffer; any bytes are a valid f32. Shards store
        // little-endian f32, as `Shard::vectors` already assumes.
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(values.as_mut_ptr().cast::<u8>(), values.len() * 4)
        };
        let block_rows = (BLOCK_BYTES / row_bytes).max(1);
        let (store, shards) = (&self.store, &self.shards);
        bytes
            .par_chunks_mut(block_rows * row_bytes)
            .zip(ids.par_chunks(block_rows).zip(locs.par_chunks(block_rows)))
            .try_for_each_init(HashMap::new, |inputs, (buf, (ids, locs))| {
                let at = |i: usize| (ids[i].as_str(), locs[i]);
                read_runs(store, shards, ids.len(), at, row_bytes, inputs, buf)
            })?;
        Ok(Some(Vectors {
            ids,
            values,
            dims: self.dims,
        }))
    }
}

impl Iterator for VectorBatches {
    type Item = Result<Vectors>;

    fn next(&mut self) -> Option<Self::Item> {
        let next = self.next_batch().transpose();
        if matches!(next, Some(Err(_))) {
            self.manifest = Vec::new().into_iter(); // stop after an error
            self.segment = None;
        }
        next
    }
}

/// Write `commit_id`'s vectors to a `.npy` (C-order `<f4`, shape `(rows, dims)`) and its
/// ids to a text file, one per line, in the same order. Returns the row count.
///
/// Both are written to temp files beside them and renamed into place at the end, so an export
/// that fails or is killed while writing leaves the earlier files as they were. The `.npy` is
/// renamed first: it is the one another process may hold open (a memmap), and if that rename
/// fails the ids aren't touched; if the ids rename after it fails, the `.npy` is already new.
/// A path in a store's `.stem/`, or ids at the `.npy`'s own path, is refused.
pub fn export(store: &Store, commit_id: ObjectId, npy: &Path, ids: &Path) -> Result<usize> {
    export_blocks(store, commit_id, npy, ids, BLOCK_BYTES)
}

fn export_blocks(
    store: &Store,
    commit_id: ObjectId,
    npy: &Path,
    ids: &Path,
    block_bytes: usize,
) -> Result<usize> {
    check_outputs(npy, ids)?;
    let commit = Commit::read(store, commit_id)?;
    let records = commit.records(store)?;
    let shards = open_shards(store, &commit)?;

    let (npy_tmp, ids_tmp) = (temp_beside(npy), temp_beside(ids));
    let written = (|| {
        write_npy(
            store,
            &commit,
            &records,
            &shards,
            block_bytes,
            &npy_tmp,
            npy,
        )?;
        write_ids(&records, &ids_tmp, ids)?;
        fs::rename(&npy_tmp, npy).at(npy)?;
        fs::rename(&ids_tmp, ids).at(ids)
    })();
    if written.is_err() {
        let _ = fs::remove_file(&npy_tmp);
        let _ = fs::remove_file(&ids_tmp);
    }
    written.map(|()| records.len())
}

/// Refuse an output in a store's `.stem/` and ids written over the `.npy`. Folders are
/// resolved first, so another spelling (`x/../.stem/HEAD`) is caught too.
fn check_outputs(npy: &Path, ids: &Path) -> Result<()> {
    let (npy_at, ids_at) = (resolved(npy)?, resolved(ids)?);
    for (given, at) in [(npy, &npy_at), (ids, &ids_at)] {
        if in_a_store(at) {
            return Err(Error::InvalidInput(format!(
                "{} {IN_A_STORE}",
                given.display()
            )));
        }
    }
    let same = if cfg!(any(windows, target_os = "macos")) {
        npy_at.as_os_str().eq_ignore_ascii_case(&ids_at)
    } else {
        npy_at == ids_at
    };
    if same {
        return Err(Error::InvalidInput(format!(
            "ids and .npy are the same file: {}",
            ids.display()
        )));
    }
    Ok(())
}

/// `path` with its folder resolved (the folder must exist; the file need not).
fn resolved(path: &Path) -> Result<PathBuf> {
    let name = path
        .file_name()
        .ok_or_else(|| Error::InvalidInput(format!("{} is not a file path", path.display())))?;
    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    Ok(fs::canonicalize(dir).at(dir)?.join(name))
}

/// A fresh hidden temp path in `path`'s folder, so the final rename stays on one volume.
fn temp_beside(path: &Path) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    path.with_file_name(format!(".{name}.{}-{n}.tmp", std::process::id()))
}

/// The `.npy` at `tmp`; I/O errors name `npy`, the file being exported.
fn write_npy(
    store: &Store,
    commit: &Commit,
    records: &[Record],
    shards: &HashMap<ObjectId, Shard>,
    block_bytes: usize,
    tmp: &Path,
    npy: &Path,
) -> Result<()> {
    let dims = commit.space.space.dims;
    let row_bytes = dims * 4;
    let block_rows = (block_bytes / row_bytes).max(1);
    let header = npy_header(records.len(), dims);
    let file = File::create(tmp).at(npy)?;
    file.set_len((header.len() + records.len() * row_bytes) as u64)
        .at(npy)?;
    write_all_at(&file, &header, 0).at(npy)?;
    // Each worker keeps its own handles: positioned I/O on a shared handle queues.
    records
        .par_chunks(block_rows)
        .enumerate()
        .try_for_each_init(
            || {
                (
                    None::<File>,
                    HashMap::<ObjectId, File>::new(),
                    Vec::<u8>::new(),
                )
            },
            |(out, inputs, buf), (i, block)| {
                buf.resize(block.len() * row_bytes, 0);
                let at = |i: usize| (block[i].chunk_id.as_str(), block[i].location);
                read_runs(store, shards, block.len(), at, row_bytes, inputs, buf)?;
                let out = match out {
                    Some(f) => f,
                    None => out.insert(OpenOptions::new().write(true).open(tmp).at(npy)?),
                };
                let offset = header.len() + i * block_rows * row_bytes;
                write_all_at(out, buf, offset as u64).at(npy)
            },
        )?;
    file.sync_all().at(npy)
}

/// The ids file at `tmp`, one per line; I/O errors name `ids`.
fn write_ids(records: &[Record], tmp: &Path, ids: &Path) -> Result<()> {
    let mut text = BufWriter::new(File::create(tmp).at(ids)?);
    for r in records {
        text.write_all(r.chunk_id.as_bytes()).at(ids)?;
        text.write_all(b"\n").at(ids)?;
    }
    text.into_inner()
        .map_err(std::io::IntoInnerError::into_error)
        .and_then(|f| f.sync_all())
        .at(ids)
}

/// Fill `buf` with the vectors of rows `0..n` (little-endian f32, as stored), one positioned
/// read per run of consecutive rows in one shard. `at(i)` gives row `i`'s id and location.
fn read_runs<'a>(
    store: &Store,
    shards: &HashMap<ObjectId, Shard>,
    n: usize,
    at: impl Fn(usize) -> (&'a str, Location),
    row_bytes: usize,
    inputs: &mut HashMap<ObjectId, File>,
    buf: &mut [u8],
) -> Result<()> {
    let mut start = 0;
    while start < n {
        let (chunk_id, loc) = at(start);
        let (shard, first) = locate(store, shards, chunk_id, loc)?;
        let id = loc.shard;
        let mut end = start + 1;
        while end < n {
            let (chunk_id, loc) = at(end);
            if loc.shard != id || loc.row as usize != first + (end - start) {
                break;
            }
            locate(store, shards, chunk_id, loc)?;
            end += 1;
        }
        let path = store.object_path(id, ObjectKind::Arrow);
        let file = match inputs.entry(id) {
            Entry::Occupied(f) => f.into_mut(),
            Entry::Vacant(v) => v.insert(store.open_object(id, ObjectKind::Arrow)?),
        };
        let offset = shard.data_offset() + (first * row_bytes) as u64;
        read_exact_at(file, &mut buf[start * row_bytes..end * row_bytes], offset).at(&path)?;
        start = end;
    }
    Ok(())
}

/// Write all of `buf` at `offset` in `file`.
fn write_all_at(file: &File, mut buf: &[u8], mut offset: u64) -> std::io::Result<()> {
    while !buf.is_empty() {
        #[cfg(windows)]
        let n = std::os::windows::fs::FileExt::seek_write(file, buf, offset)?;
        #[cfg(unix)]
        let n = std::os::unix::fs::FileExt::write_at(file, buf, offset)?;
        if n == 0 {
            return Err(std::io::ErrorKind::WriteZero.into());
        }
        buf = &buf[n..];
        offset += n as u64;
    }
    Ok(())
}

/// A v1 `.npy` header, padded so the data starts on a 64-byte boundary.
fn npy_header(rows: usize, dims: usize) -> Vec<u8> {
    let dict = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({rows}, {dims}), }}");
    let unpadded = 10 + dict.len() + 1; // magic+version+len, dict, '\n'
    let padded = unpadded.div_ceil(64) * 64;
    let mut header = b"\x93NUMPY\x01\x00".to_vec();
    header.extend_from_slice(&((padded - 10) as u16).to_le_bytes());
    header.extend_from_slice(dict.as_bytes());
    header.resize(padded - 1, b' ');
    header.push(b'\n');
    header
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AddOptions, CommitOptions, Model, add, commit, resolve};

    /// A new store in `dir` with `main`'s model configured, ready for `add`.
    fn init(dir: &Path) -> Store {
        let store = Store::init(dir).unwrap();
        let model = Model::parse("test/model@r1");
        store.set_branch_model("main", Some(&model)).unwrap();
        store
    }

    fn add_rows(store: &Store, ns: &[usize], salt: f32) {
        let ids: Vec<String> = ns.iter().map(|n| format!("doc-{n:03}")).collect();
        let values: Vec<f32> = ns.iter().flat_map(|&n| [n as f32 + salt, -1.0]).collect();
        let opts = AddOptions {
            patch: true,
            rows_per_shard: Some(4),
            ..AddOptions::default()
        };
        add(store, &ids, values.into(), 2, &opts).unwrap();
        let opts = CommitOptions {
            message: "m".into(),
            created_at: Some(1),
        };
        commit(store, &opts).unwrap();
    }

    /// Blocks of 3 rows over shards of 4, with re-embedded rows breaking the runs: every
    /// block must land at its own offset with the right rows.
    #[test]
    fn small_blocks_cross_shards_and_broken_runs() {
        let dir = tempfile::tempdir().unwrap();
        let store = init(dir.path());
        add_rows(&store, &(0..23).collect::<Vec<_>>(), 0.0);
        add_rows(&store, &[3, 9, 10, 17], 0.5);
        let head = resolve(&store, "HEAD").unwrap();

        let (npy, ids) = (dir.path().join("out.npy"), dir.path().join("out.txt"));
        let rows = export_blocks(&store, head, &npy, &ids, 3 * 2 * 4).unwrap();
        assert_eq!(rows, 23);

        let v = vectors(&store, head).unwrap();
        let bytes = std::fs::read(&npy).unwrap();
        let data = &bytes[npy_header(23, 2).len()..];
        let want: Vec<u8> = v.values.iter().flat_map(|x| x.to_le_bytes()).collect();
        assert_eq!(data, want.as_slice());
        assert_eq!(v.values[3 * 2], 3.5, "re-embedded row exported");
        let text = std::fs::read_to_string(&ids).unwrap();
        assert_eq!(text.lines().collect::<Vec<_>>(), v.ids);
    }

    fn concat_batches(store: &Store, head: ObjectId, batch_rows: usize) -> (Vectors, Vec<usize>) {
        let batches = vector_batches(store, head, batch_rows).unwrap();
        let dims = batches.dims();
        let (mut ids, mut values, mut sizes) = (Vec::new(), Vec::new(), Vec::new());
        for b in batches {
            let b = b.unwrap();
            assert_eq!(b.values.len(), b.ids.len() * dims);
            sizes.push(b.ids.len());
            ids.extend(b.ids);
            values.extend(b.values);
        }
        (Vectors { ids, values, dims }, sizes)
    }

    #[test]
    fn batches_equal_vectors_for_any_batch_size() {
        let dir = tempfile::tempdir().unwrap();
        let store = init(dir.path());
        add_rows(&store, &(0..23).collect::<Vec<_>>(), 0.0);
        add_rows(&store, &[3, 9, 10, 17], 0.5);
        let head = resolve(&store, "HEAD").unwrap();
        let v = vectors(&store, head).unwrap();
        for batch_rows in [1, 3, 22, 23, 100] {
            let (got, sizes) = concat_batches(&store, head, batch_rows);
            assert_eq!((got.ids, got.values), (v.ids.clone(), v.values.clone()));
            let full = sizes.iter().filter(|&&s| s == batch_rows).count();
            assert!(
                full >= sizes.len() - 1,
                "only the last batch is short: {sizes:?}"
            );
        }
        assert!(vector_batches(&store, head, 0).is_err());
    }

    /// Batches span segment ends (more rows than `SEG_MAX`) and, with blocks of 16 MB at
    /// 1-d, cover many shards per read block.
    #[test]
    fn batches_cross_segments() {
        let dir = tempfile::tempdir().unwrap();
        let store = init(dir.path());
        let n = crate::manifest::SEG_MAX + 9_000;
        let ids: Vec<String> = (0..n).map(|i| format!("doc-{i:07}")).collect();
        let values: Vec<f32> = (0..n).map(|i| i as f32).collect();
        let opts = AddOptions {
            rows_per_shard: Some(20_000),
            ..AddOptions::default()
        };
        add(&store, &ids, values.into(), 1, &opts).unwrap();
        let opts = CommitOptions {
            message: "m".into(),
            ..CommitOptions::default()
        };
        commit(&store, &opts).unwrap();
        let head = resolve(&store, "HEAD").unwrap();
        assert!(Commit::read(&store, head).unwrap().manifest.len() >= 2);

        let v = vectors(&store, head).unwrap();
        let (got, sizes) = concat_batches(&store, head, 50_000);
        assert_eq!(sizes, [50_000, 50_000, 40_072]);
        assert_eq!((got.ids, got.values), (v.ids, v.values));
    }
}
