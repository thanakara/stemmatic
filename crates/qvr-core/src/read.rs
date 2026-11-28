//! Read path: a commit's vectors in `chunk_id` order, and `.npy` + `ids.txt` export.
//!
//! Each referenced shard is memory-mapped once; rows are gathered in parallel. Every row's
//! stored id is checked against the manifest, so a mismatched shard is reported, not served.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use rayon::prelude::*;

use crate::commit::Commit;
use crate::error::{Error, IoContext, Result};
use crate::id::ObjectId;
use crate::manifest::Record;
use crate::object::ObjectKind;
use crate::shard::Shard;
use crate::store::Store;

/// Rows gathered per batch when exporting (bounded memory for any size).
const EXPORT_BATCH: usize = 16_384;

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

/// Copy each record's vector into `out` (`records.len() * dims` floats).
fn gather(
    store: &Store,
    shards: &HashMap<ObjectId, Shard>,
    records: &[Record],
    dims: usize,
    out: &mut [f32],
) -> Result<()> {
    out.par_chunks_mut(dims)
        .zip(records.par_iter())
        .try_for_each(|(dst, rec)| {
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
            dst.copy_from_slice(shard.vector(row));
            Ok(())
        })
}

/// All vectors of `commit_id`, in `chunk_id` order.
pub fn vectors(store: &Store, commit_id: ObjectId) -> Result<Vectors> {
    let commit = Commit::read(store, commit_id)?;
    let dims = commit.space.space.dims;
    let records = commit.records(store)?;
    let shards = open_shards(store, &commit)?;
    let mut values = vec![0f32; records.len() * dims];
    gather(store, &shards, &records, dims, &mut values)?;
    Ok(Vectors {
        ids: records.into_iter().map(|r| r.chunk_id).collect(),
        values,
        dims,
    })
}

/// Write `commit_id`'s vectors to a `.npy` (C-order `<f4`, shape `(rows, dims)`) and its
/// ids to a text file, one per line, in the same order. Returns the row count.
pub fn export(store: &Store, commit_id: ObjectId, npy: &Path, ids: &Path) -> Result<usize> {
    let commit = Commit::read(store, commit_id)?;
    let dims = commit.space.space.dims;
    let records = commit.records(store)?;
    let shards = open_shards(store, &commit)?;

    let mut out = BufWriter::with_capacity(8 << 20, File::create(npy).at(npy)?);
    out.write_all(&npy_header(records.len(), dims)).at(npy)?;
    let mut floats = vec![0f32; EXPORT_BATCH * dims];
    let mut bytes = Vec::with_capacity(EXPORT_BATCH * dims * 4);
    for batch in records.chunks(EXPORT_BATCH) {
        let floats = &mut floats[..batch.len() * dims];
        gather(store, &shards, batch, dims, floats)?;
        bytes.clear();
        bytes.extend(floats.iter().flat_map(|x| x.to_le_bytes()));
        out.write_all(&bytes).at(npy)?;
    }
    out.into_inner()
        .map_err(std::io::IntoInnerError::into_error)
        .at(npy)?
        .sync_all()
        .at(npy)?;

    let mut text = BufWriter::new(File::create(ids).at(ids)?);
    for r in &records {
        text.write_all(r.chunk_id.as_bytes()).at(ids)?;
        text.write_all(b"\n").at(ids)?;
    }
    text.flush().at(ids)?;
    Ok(records.len())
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
