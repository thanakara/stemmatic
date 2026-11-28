//! Manifests: a commit's full record set, sorted by `chunk_id` and split into
//! content-defined segments (Design v1 §2.4).
//!
//! A record closes its segment when `u32::from_le_bytes(blake3(chunk_id)[0..4]) % 32768 == 0`
//! (after at least [`SEG_MIN`] records), or when the segment reaches [`SEG_MAX`]. Boundaries
//! depend only on the keys, so a small change rewrites only the segments it touches.

use std::collections::HashMap;
use std::io::Cursor;
use std::ops::Range;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::UInt32Type;
use arrow_array::{
    Array, DictionaryArray, FixedSizeBinaryArray, RecordBatch, StringArray, UInt32Array,
};
use arrow_ipc::reader::FileReader;
use arrow_ipc::writer::FileWriter;
use arrow_schema::{DataType, Field, Schema};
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

fn is_boundary(chunk_id: &str) -> bool {
    let h = blake3::hash(chunk_id.as_bytes());
    let b = h.as_bytes();
    u32::from_le_bytes([b[0], b[1], b[2], b[3]]).is_multiple_of(SEG_TARGET)
}

/// Split sorted records into segment ranges.
pub fn segment(records: &[Record]) -> Vec<Range<usize>> {
    let mut ranges = Vec::new();
    let mut start = 0;
    for (i, r) in records.iter().enumerate() {
        let len = i + 1 - start;
        if len >= SEG_MAX || (len >= SEG_MIN && is_boundary(&r.chunk_id)) {
            ranges.push(start..i + 1);
            start = i + 1;
        }
    }
    if start < records.len() {
        ranges.push(start..records.len());
    }
    ranges
}

#[derive(Serialize, Deserialize)]
struct Meta {
    format_version: u32,
    kind: String,
}

const META_KEY: &str = "qvr";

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
        Field::new("text_hash", DataType::FixedSizeBinary(32), true),
        Field::new("source_hash", DataType::FixedSizeBinary(32), true),
        Field::new("text", DataType::Utf8, true),
    ])
    .with_metadata([(
        META_KEY,
        serde_json::to_string(&meta).expect("meta serializes"),
    )])
}

fn hashes(
    records: &[Record],
    f: impl Fn(&Record) -> Option<[u8; 32]>,
) -> Result<FixedSizeBinaryArray> {
    if records.iter().all(|r| f(r).is_none()) {
        return Ok(FixedSizeBinaryArray::new_null(32, records.len()));
    }
    Ok(FixedSizeBinaryArray::try_from_sparse_iter_with_size(
        records.iter().map(f),
        32,
    )?)
}

/// Write one segment (deterministic bytes: dictionary in first-appearance order).
pub fn write_segment(store: &Store, records: &[Record]) -> Result<ManifestEntry> {
    let first = records
        .first()
        .ok_or_else(|| Error::InvalidInput("empty segment".into()))?
        .chunk_id
        .clone();

    let mut dict: HashMap<ObjectId, u32> = HashMap::new();
    let mut dict_values: Vec<[u8; 32]> = Vec::new();
    let keys: UInt32Array = records
        .iter()
        .map(|r| {
            *dict.entry(r.location.shard).or_insert_with(|| {
                dict_values.push(*r.location.shard.as_bytes());
                (dict_values.len() - 1) as u32
            })
        })
        .collect();
    let values = FixedSizeBinaryArray::try_from_iter(dict_values.iter())?;
    let shards = DictionaryArray::<UInt32Type>::try_new(keys, Arc::new(values))?;

    let schema = Arc::new(schema());
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from_iter_values(
                records.iter().map(|r| r.chunk_id.as_str()),
            )),
            Arc::new(shards),
            Arc::new(
                records
                    .iter()
                    .map(|r| r.location.row)
                    .collect::<UInt32Array>(),
            ),
            Arc::new(hashes(records, |r| r.text_hash)?),
            Arc::new(hashes(records, |r| r.source_hash)?),
            Arc::new(
                records
                    .iter()
                    .map(|r| r.text.as_deref())
                    .collect::<StringArray>(),
            ),
        ],
    )?;
    let mut bytes = Vec::new();
    let mut writer = FileWriter::try_new(&mut bytes, &schema)?;
    writer.write(&batch)?;
    writer.finish()?;
    drop(writer);
    let id = store.put(ObjectKind::Arrow, &bytes)?;
    Ok(ManifestEntry {
        id,
        first,
        count: records.len() as u64,
    })
}

pub fn read_segment(store: &Store, id: ObjectId) -> Result<Vec<Record>> {
    let path = store.object_path(id, ObjectKind::Arrow);
    let corrupt = |message: String| Error::Corrupt {
        path: path.clone(),
        message,
    };
    let bytes = store.read(id, ObjectKind::Arrow)?;
    let reader = FileReader::try_new(Cursor::new(bytes), None)
        .map_err(|e| corrupt(format!("not a segment: {e}")))?;
    if reader.schema().as_ref() != &schema() {
        return Err(corrupt("schema does not match a qvr segment".into()));
    }
    let mut out = Vec::new();
    for batch in reader {
        let batch = batch.map_err(|e| corrupt(e.to_string()))?;
        let ids = batch.column(0).as_string::<i32>();
        let shards = batch.column(1).as_dictionary::<UInt32Type>();
        let shard_values = shards.values().as_fixed_size_binary();
        let rows = batch.column(2).as_primitive::<UInt32Type>();
        let text_hash = batch.column(3).as_fixed_size_binary();
        let source_hash = batch.column(4).as_fixed_size_binary();
        let text = batch.column(5).as_string::<i32>();
        let hash_at = |a: &FixedSizeBinaryArray, i: usize| {
            (!a.is_null(i)).then(|| a.value(i).try_into().expect("32 bytes"))
        };
        for i in 0..batch.num_rows() {
            let key = shards.keys().value(i) as usize;
            let shard = shard_values.value(key).try_into().expect("32 bytes");
            out.push(Record {
                chunk_id: ids.value(i).to_owned(),
                location: Location {
                    shard: ObjectId::from_bytes(shard),
                    row: rows.value(i),
                },
                text_hash: hash_at(text_hash, i),
                source_hash: hash_at(source_hash, i),
                text: (!text.is_null(i)).then(|| text.value(i).to_owned()),
            });
        }
    }
    Ok(out)
}

/// All records of a manifest, in `chunk_id` order.
pub fn read_manifest(store: &Store, manifest: &[ManifestEntry]) -> Result<Vec<Record>> {
    let mut out = Vec::with_capacity(manifest.iter().map(|m| m.count as usize).sum());
    for entry in manifest {
        out.extend(read_segment(store, entry.id)?);
    }
    Ok(out)
}
