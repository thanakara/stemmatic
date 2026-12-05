//! Manifests: a commit's full record set, sorted by `chunk_id` and split into
//! content-defined segments (Design v1 §2.4).
//!
//! A record closes its segment when `u32::from_le_bytes(blake3(chunk_id)[0..4]) % 32768 == 0`
//! (after at least [`SEG_MIN`] records), or when the segment reaches [`SEG_MAX`]. Boundaries
//! depend only on the keys, so a small change rewrites only the segments it touches.

use std::collections::{HashMap, HashSet};
use std::io::Cursor;
use std::ops::Range;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::UInt32Type;
use arrow_array::{
    Array, BinaryArray, DictionaryArray, FixedSizeBinaryArray, RecordBatch, StringArray,
    UInt32Array,
};
use arrow_buffer::ScalarBuffer;
use arrow_ipc::reader::FileReader;
use arrow_ipc::writer::FileWriter;
use arrow_schema::{DataType, Field, Schema};
use arrow_select::concat::concat_batches;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::FORMAT_VERSION;
use crate::error::{Error, Result};
use crate::id::ObjectId;
use crate::index::Location;
use crate::object::ObjectKind;
use crate::store::Store;

pub const SEG_MIN: usize = 4_096;
pub const SEG_TARGET: u32 = 32_768;
pub const SEG_MAX: usize = 131_072;

/// One row of a commit: where `chunk_id`'s vector lives, plus optional lineage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Record {
    pub chunk_id: String,
    pub location: Location,
    pub text_hash: Option<[u8; 32]>,
    pub source_hash: Option<[u8; 32]>,
    pub text: Option<String>,
}

impl Record {
    pub fn new(chunk_id: String, location: Location) -> Self {
        Self {
            chunk_id,
            location,
            text_hash: None,
            source_hash: None,
            text: None,
        }
    }
}

/// A segment as listed in the commit JSON.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestEntry {
    pub id: ObjectId,
    /// First `chunk_id` in the segment.
    pub first: String,
    pub count: u64,
}

/// Whether `chunk_id` may close a segment (the content-defined rule, before min/max).
pub fn is_boundary(chunk_id: &str) -> bool {
    let h = blake3::hash(chunk_id.as_bytes());
    let b = h.as_bytes();
    u32::from_le_bytes([b[0], b[1], b[2], b[3]]).is_multiple_of(SEG_TARGET)
}

/// Split sorted records into segment ranges (the last one may be an open tail).
pub fn segment(records: &[Record]) -> Vec<Range<usize>> {
    let (mut ranges, tail) = segment_open(records);
    if tail < records.len() {
        ranges.push(tail..records.len());
    }
    ranges
}

/// Segments closed by the boundary rule, and where the open tail starts. The tail equals
/// `records.len()` when the last record closed a segment.
pub fn segment_open(records: &[Record]) -> (Vec<Range<usize>>, usize) {
    // Hashing every id is the costly part; do it in parallel, then scan sequentially.
    let boundary: Vec<bool> = records
        .par_iter()
        .map(|r| is_boundary(&r.chunk_id))
        .collect();
    let mut ranges = Vec::new();
    let mut start = 0;
    for (i, &is_b) in boundary.iter().enumerate() {
        let len = i + 1 - start;
        if len >= SEG_MAX || (len >= SEG_MIN && is_b) {
            ranges.push(start..i + 1);
            start = i + 1;
        }
    }
    (ranges, start)
}

/// The distinct shards a segment references (reads only its shard dictionary).
pub fn segment_shards(store: &Store, id: ObjectId) -> Result<HashSet<ObjectId>> {
    let path = store.object_path(id, ObjectKind::Arrow);
    let corrupt = |message: String| Error::Corrupt {
        path: path.clone(),
        message,
    };
    let reader = FileReader::try_new(Cursor::new(store.read(id, ObjectKind::Arrow)?), None)
        .map_err(|e| corrupt(format!("not a segment: {e}")))?;
    let mut out = HashSet::new();
    for batch in reader {
        let batch = batch.map_err(|e| corrupt(e.to_string()))?;
        let values = batch
            .column(1)
            .as_dictionary::<UInt32Type>()
            .values()
            .clone();
        let values = values.as_fixed_size_binary();
        out.extend(
            (0..values.len())
                .map(|i| ObjectId::from_bytes(values.value(i).try_into().expect("32 bytes"))),
        );
    }
    Ok(out)
}

#[derive(Serialize, Deserialize)]
struct Meta {
    format_version: u32,
    kind: String,
}

const META_KEY: &str = "stemmatic";

fn schema() -> Schema {
    let meta = Meta {
        format_version: FORMAT_VERSION,
        kind: "segment".into(),
    };
    Schema::new(vec![
        Field::new("chunk_id", DataType::Utf8, false),
        Field::new(
            "shard",
            DataType::Dictionary(
                Box::new(DataType::UInt32),
                Box::new(DataType::FixedSizeBinary(32)),
            ),
            false,
        ),
        Field::new("row", DataType::UInt32, false),
        Field::new("text_hash", DataType::Binary, true),
        Field::new("source_hash", DataType::Binary, true),
        Field::new("text", DataType::Utf8, true),
    ])
    .with_metadata([(
        META_KEY,
        serde_json::to_string(&meta).expect("meta serializes"),
    )])
}

/// Ordered rows a segment can be written from: decoded records, or a parent segment merged
/// with staged entries (commit), read in place.
pub trait Rows {
    fn chunk_id(&self, i: usize) -> &str;
    fn location(&self, i: usize) -> Location;
    fn text_hash(&self, i: usize) -> Option<&[u8; 32]>;
    fn source_hash(&self, i: usize) -> Option<&[u8; 32]>;
    fn text(&self, i: usize) -> Option<&str>;
}

impl Rows for [Record] {
    fn chunk_id(&self, i: usize) -> &str {
        &self[i].chunk_id
    }
    fn location(&self, i: usize) -> Location {
        self[i].location
    }
    fn text_hash(&self, i: usize) -> Option<&[u8; 32]> {
        self[i].text_hash.as_ref()
    }
    fn source_hash(&self, i: usize) -> Option<&[u8; 32]> {
        self[i].source_hash.as_ref()
    }
    fn text(&self, i: usize) -> Option<&str> {
        self[i].text.as_deref()
    }
}

/// Write one segment (deterministic bytes: dictionary in first-appearance order).
pub fn write_segment(store: &Store, records: &[Record]) -> Result<ManifestEntry> {
    Ok(write_segment_parts(store, &[(records, 0..records.len())])?.0)
}

/// [`write_segment`] of the concatenation of row ranges of `pieces`, without copying them
/// together. Also returns the shards the segment references.
pub fn write_segment_parts<R: Rows + ?Sized>(
    store: &Store,
    pieces: &[(&R, Range<usize>)],
) -> Result<(ManifestEntry, Vec<ObjectId>)> {
    let rows = || {
        pieces
            .iter()
            .flat_map(|(p, r)| r.clone().map(move |i| (*p, i)))
    };
    let first = rows()
        .next()
        .map(|(p, i)| p.chunk_id(i).to_owned())
        .ok_or_else(|| Error::InvalidInput("empty segment".into()))?;
    let count = pieces.iter().map(|(_, r)| r.len()).sum::<usize>();

    // Neighbouring rows mostly share a shard: look up only a change of shard.
    let mut dict: HashMap<ObjectId, u32> = HashMap::new();
    let mut dict_values: Vec<ObjectId> = Vec::new();
    let mut last: Option<(ObjectId, u32)> = None;
    let keys: UInt32Array = rows()
        .map(|(p, i)| {
            let shard = p.location(i).shard;
            match last {
                Some((s, k)) if s == shard => k,
                _ => {
                    let k = *dict.entry(shard).or_insert_with(|| {
                        dict_values.push(shard);
                        (dict_values.len() - 1) as u32
                    });
                    last = Some((shard, k));
                    k
                }
            }
        })
        .collect();
    let values = FixedSizeBinaryArray::try_from_iter(dict_values.iter().map(|s| s.as_bytes()))?;
    let shards = DictionaryArray::<UInt32Type>::try_new(keys, Arc::new(values))?;

    // Optional 32-byte hashes as variable-length binary: a null costs a 4-byte offset, where
    // `FixedSizeBinary(32)` would store 32 zero bytes per row.
    let hashes = |f: fn(&R, usize) -> Option<&[u8; 32]>| -> BinaryArray {
        rows().map(|(p, i)| f(p, i)).collect()
    };
    let schema = Arc::new(schema());
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from_iter_values(
                rows().map(|(p, i)| p.chunk_id(i)),
            )),
            Arc::new(shards),
            Arc::new(
                rows()
                    .map(|(p, i)| p.location(i).row)
                    .collect::<UInt32Array>(),
            ),
            Arc::new(hashes(R::text_hash)),
            Arc::new(hashes(R::source_hash)),
            Arc::new(rows().map(|(p, i)| p.text(i)).collect::<StringArray>()),
        ],
    )?;
    let mut bytes = Vec::new();
    let mut writer = FileWriter::try_new(&mut bytes, &schema)?;
    writer.write(&batch)?;
    writer.finish()?;
    drop(writer);
    let id = store.put(ObjectKind::Arrow, &bytes)?;
    let entry = ManifestEntry {
        id,
        first,
        count: count as u64,
    };
    Ok((entry, dict_values))
}

/// A decoded segment, kept as its Arrow columns: no allocation per row.
pub struct Segment {
    ids: StringArray,
    shard_keys: ScalarBuffer<u32>,
    shards: Vec<ObjectId>,
    rows: ScalarBuffer<u32>,
    text_hash: BinaryArray,
    source_hash: BinaryArray,
    text: StringArray,
}

impl Segment {
    pub fn read(store: &Store, id: ObjectId) -> Result<Self> {
        let path = store.object_path(id, ObjectKind::Arrow);
        let corrupt = |message: String| Error::Corrupt {
            path: path.clone(),
            message,
        };
        let bytes = store.read(id, ObjectKind::Arrow)?;
        let reader = FileReader::try_new(Cursor::new(bytes), None)
            .map_err(|e| corrupt(format!("not a segment: {e}")))?;
        let schema = Arc::new(schema());
        if reader.schema() != schema {
            return Err(corrupt("schema does not match a stemmatic segment".into()));
        }
        let batches = reader
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| corrupt(e.to_string()))?;
        // stemmatic writes one batch per segment; accept any number.
        let batch = match <[_; 1]>::try_from(batches) {
            Ok([batch]) => batch,
            Err(batches) => concat_batches(&schema, &batches)?,
        };

        let dict = batch.column(1).as_dictionary::<UInt32Type>();
        let values = dict.values().as_fixed_size_binary();
        let shards: Vec<ObjectId> = (0..values.len())
            .map(|i| ObjectId::from_bytes(values.value(i).try_into().expect("32 bytes")))
            .collect();
        let shard_keys = dict.keys().values().clone();
        if shard_keys.iter().any(|&k| k as usize >= shards.len()) {
            return Err(corrupt("shard key out of range".into()));
        }
        let text_hash = batch.column(3).as_binary::<i32>().clone();
        let source_hash = batch.column(4).as_binary::<i32>().clone();
        for hashes in [&text_hash, &source_hash] {
            if let Some(i) =
                (0..hashes.len()).find(|&i| hashes.is_valid(i) && hashes.value_length(i) != 32)
            {
                return Err(corrupt(format!("row {i}: hash is not 32 bytes")));
            }
        }
        Ok(Self {
            ids: batch.column(0).as_string::<i32>().clone(),
            shard_keys,
            shards,
            rows: batch
                .column(2)
                .as_primitive::<UInt32Type>()
                .values()
                .clone(),
            text_hash,
            source_hash,
            text: batch.column(5).as_string::<i32>().clone(),
        })
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// The distinct shards the segment references.
    pub fn shards(&self) -> &[ObjectId] {
        &self.shards
    }

    pub fn record(&self, i: usize) -> Record {
        Record {
            chunk_id: self.chunk_id(i).to_owned(),
            location: self.location(i),
            text_hash: self.text_hash(i).copied(),
            source_hash: self.source_hash(i).copied(),
            text: self.text(i).map(str::to_owned),
        }
    }
}

fn hash_at(a: &BinaryArray, i: usize) -> Option<&[u8; 32]> {
    a.is_valid(i)
        .then(|| a.value(i).try_into().expect("checked on read"))
}

impl Rows for Segment {
    fn chunk_id(&self, i: usize) -> &str {
        self.ids.value(i)
    }
    fn location(&self, i: usize) -> Location {
        Location {
            shard: self.shards[self.shard_keys[i] as usize],
            row: self.rows[i],
        }
    }
    fn text_hash(&self, i: usize) -> Option<&[u8; 32]> {
        hash_at(&self.text_hash, i)
    }
    fn source_hash(&self, i: usize) -> Option<&[u8; 32]> {
        hash_at(&self.source_hash, i)
    }
    fn text(&self, i: usize) -> Option<&str> {
        self.text.is_valid(i).then(|| self.text.value(i))
    }
}

pub fn read_segment(store: &Store, id: ObjectId) -> Result<Vec<Record>> {
    let segment = Segment::read(store, id)?;
    Ok((0..segment.len()).map(|i| segment.record(i)).collect())
}

/// All records of a manifest, in `chunk_id` order. Segments are decoded in parallel, a window
/// at a time, so memory stays near the result's size.
pub fn read_manifest(store: &Store, manifest: &[ManifestEntry]) -> Result<Vec<Record>> {
    let mut out = Vec::with_capacity(manifest.iter().map(|m| m.count as usize).sum());
    for window in manifest.chunks(2 * rayon::current_num_threads()) {
        let parts: Vec<Vec<Record>> = window
            .par_iter()
            .map(|entry| read_segment(store, entry.id))
            .collect::<Result<_>>()?;
        for part in parts {
            out.extend(part);
        }
    }
    Ok(out)
}
