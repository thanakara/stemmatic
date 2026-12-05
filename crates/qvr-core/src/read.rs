//! Read path: a commit's vectors in `chunk_id` order, and `.npy` + `ids.txt` export.
//!
//! [`vectors`] gathers rows in parallel from memory-mapped shards. [`export`] reads with
//! positioned reads and writes blocks in parallel at their own offsets: faulting a mapping in
//! from many threads serializes per process on Windows (M8: 56 s mapped vs 42 s positioned at
//! 10M x 1024). Every row's stored id is checked against the manifest, so a mismatched shard
//! is reported, not served.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::Path;

use rayon::prelude::*;

use crate::commit::Commit;
use crate::error::{Error, IoContext, Result};
use crate::id::ObjectId;
use crate::ingest::read_exact_at;
use crate::manifest::Record;
use crate::object::ObjectKind;
use crate::shard::Shard;
use crate::store::Store;

/// Bytes per export block: one worker reads and writes one block at a time.
const BLOCK_BYTES: usize = 16 << 20;

/// A commit's vectors, row-major, in `chunk_id` order.
#[derive(Debug)]
pub struct Vectors {
    pub ids: Vec<String>,
    pub values: Vec<f32>,
    pub dims: usize,
}

/// Open the shards a commit references, in parallel.
fn open_shards(store: &Store, commit: &Commit) -> Result<HashMap<ObjectId, Shard>> {
    let dims = commit.space.space.dims;
    commit
        .shards
        .par_iter()
        .map(|&id| {
            let shard = Shard::open(store, id)?;
            if shard.dims() != dims {
                return Err(Error::Corrupt {
                    path: store.object_path(id, ObjectKind::Arrow),
                    message: format!("shard has {} dims, commit has {dims}", shard.dims()),
                });
            }
            Ok((id, shard))
        })
        .collect()
}

/// The shard and row holding `rec`, checked: the row must exist and store `rec.chunk_id`.
fn locate<'a>(
    store: &Store,
    shards: &'a HashMap<ObjectId, Shard>,
    rec: &Record,
) -> Result<(&'a Shard, usize)> {
    let loc = rec.location;
    let corrupt = |message: String| Error::Corrupt {
        path: store.object_path(loc.shard, ObjectKind::Arrow),
        message,
    };
    let shard = shards
        .get(&loc.shard)
        .ok_or_else(|| corrupt("shard missing from the commit's shard list".into()))?;
    let row = loc.row as usize;
    if row >= shard.rows() || shard.ids().value(row) != rec.chunk_id {
        return Err(corrupt(format!(
            "row {row} does not hold {:?}",
            rec.chunk_id
        )));
    }
    Ok((shard, row))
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
            let (shard, row) = locate(store, &shards, rec)?;
            dst.copy_from_slice(shard.vector(row));
            Ok::<_, Error>(())
        })?;
    Ok(Vectors {
        ids: records.into_iter().map(|r| r.chunk_id).collect(),
        values,
        dims,
    })
}

/// Write `commit_id`'s vectors to a `.npy` (C-order `<f4`, shape `(rows, dims)`) and its
/// ids to a text file, one per line, in the same order. Returns the row count.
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
    let commit = Commit::read(store, commit_id)?;
    let dims = commit.space.space.dims;
    let records = commit.records(store)?;
    let shards = open_shards(store, &commit)?;

    let row_bytes = dims * 4;
    let block_rows = (block_bytes / row_bytes).max(1);
    let header = npy_header(records.len(), dims);
    let file = File::create(npy).at(npy)?;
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
                read_runs(store, &shards, block, row_bytes, inputs, buf)?;
                let out = match out {
                    Some(f) => f,
                    None => out.insert(OpenOptions::new().write(true).open(npy).at(npy)?),
                };
                let offset = header.len() + i * block_rows * row_bytes;
                write_all_at(out, buf, offset as u64).at(npy)
            },
        )?;
    file.sync_all().at(npy)?;

    let mut text = BufWriter::new(File::create(ids).at(ids)?);
    for r in &records {
        text.write_all(r.chunk_id.as_bytes()).at(ids)?;
        text.write_all(b"\n").at(ids)?;
    }
    text.flush().at(ids)?;
    Ok(records.len())
}

/// Fill `buf` with `block`'s vectors (little-endian f32, as stored), one positioned read per
/// run of consecutive rows in one shard.
fn read_runs(
    store: &Store,
    shards: &HashMap<ObjectId, Shard>,
    block: &[Record],
    row_bytes: usize,
    inputs: &mut HashMap<ObjectId, File>,
    buf: &mut [u8],
) -> Result<()> {
    let mut start = 0;
    while start < block.len() {
        let (shard, first) = locate(store, shards, &block[start])?;
        let id = block[start].location.shard;
        let mut end = start + 1;
        while end < block.len() {
            let loc = block[end].location;
            if loc.shard != id || loc.row as usize != first + (end - start) {
                break;
            }
            locate(store, shards, &block[end])?;
            end += 1;
        }
        let path = store.object_path(id, ObjectKind::Arrow);
        let file = match inputs.entry(id) {
            Entry::Occupied(f) => f.into_mut(),
            Entry::Vacant(v) => v.insert(File::open(&path).at(&path)?),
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
    use crate::{AddOptions, CommitOptions, add, commit, resolve};

    fn add_rows(store: &Store, ns: &[usize], salt: f32) {
        let ids: Vec<String> = ns.iter().map(|n| format!("doc-{n:03}")).collect();
        let values: Vec<f32> = ns.iter().flat_map(|&n| [n as f32 + salt, -1.0]).collect();
        let opts = AddOptions {
            rows_per_shard: Some(4),
            ..AddOptions::default()
        };
        add(store, &ids, values.into(), 2, &opts).unwrap();
        let opts = CommitOptions {
            created_at: Some(1),
            ..CommitOptions::default()
        };
        commit(store, &opts).unwrap();
    }

    /// Blocks of 3 rows over shards of 4, with re-embedded rows breaking the runs: every
    /// block must land at its own offset with the right rows.
    #[test]
    fn small_blocks_cross_shards_and_broken_runs() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::init(dir.path()).unwrap();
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
}
