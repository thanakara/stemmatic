//! Shards: write-once Arrow IPC files of `(chunk_id, vector)` rows (Design v1 §2.3).
//!
//! Uncompressed on purpose: floats barely compress, and uncompressed IPC can be memory-mapped
//! and read with no copy.

use std::fs::File;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::Float32Type;
use arrow_array::{Array, FixedSizeListArray, Float32Array, RecordBatch, StringArray};
use arrow_buffer::{Buffer, ScalarBuffer};
use arrow_ipc::convert::try_fb_to_schema;
use arrow_ipc::reader::{FileDecoder, read_footer_length};
use arrow_ipc::root_as_footer;
use arrow_ipc::writer::FileWriter;
use arrow_schema::{DataType, Field, Schema};
use memmap2::Mmap;
use serde::{Deserialize, Serialize};

use crate::FORMAT_VERSION;
use crate::error::{Error, IoContext, Result};
use crate::id::ObjectId;
use crate::object::{ObjectKind, ObjectWriter};
use crate::store::Store;

/// Target shard size (vector bytes). ~32k rows at 1024 dims.
pub const TARGET_BYTES: usize = 128 << 20;

/// Rows per shard for vectors of `dims` f32.
pub fn rows_per_shard(dims: usize) -> usize {
    (TARGET_BYTES / (dims * 4)).max(1)
}

/// Schema metadata, stored under the single key `stemmatic` as canonical JSON (fields in
/// alphabetical order).
///
/// Shard bytes must be deterministic, since the hash is the id. arrow-rs >= 60 keeps schema
/// metadata ordered (`BTreeMap`); older versions used a `HashMap`, whose order varies per
/// instance. A single key keeps the bytes independent of how any Arrow version orders it.
#[derive(Debug, PartialEq, Serialize, Deserialize)]
struct Meta {
    dims: usize,
    dtype: String,
    format_version: u32,
    kind: String,
}

const META_KEY: &str = "stemmatic";

fn item_field() -> Arc<Field> {
    Arc::new(Field::new("item", DataType::Float32, false))
}

fn schema(dims: usize) -> Schema {
    let meta = Meta {
        dims,
        dtype: "f32".into(),
        format_version: FORMAT_VERSION,
        kind: "shard".into(),
    };
    let fields = vec![
        Field::new("chunk_id", DataType::Utf8, false),
        Field::new(
            "vector",
            DataType::FixedSizeList(item_field(), dims as i32),
            false,
        ),
    ];
    Schema::new(fields).with_metadata([(
        META_KEY,
        serde_json::to_string(&meta).expect("meta serializes"),
    )])
}

/// Write one shard from `ids` and row-major `vectors` (`ids.len() * dims` floats).
/// Copies `vectors`; see [`write_values`] for the zero-copy path.
pub fn write<S: AsRef<str>>(
    store: &Store,
    ids: &[S],
    vectors: &[f32],
    dims: usize,
) -> Result<ObjectId> {
    write_values(store, ids, ScalarBuffer::from(vectors.to_vec()), dims)
}

/// Like [`write`], but takes an Arrow buffer (e.g. a slice of a memory-mapped `.npy`),
/// so the vectors are never copied before encoding. Same bytes, same id.
pub fn write_values<S: AsRef<str>>(
    store: &Store,
    ids: &[S],
    vectors: ScalarBuffer<f32>,
    dims: usize,
) -> Result<ObjectId> {
    if dims == 0 || dims > i32::MAX as usize {
        return Err(Error::InvalidInput(format!(
            "dims must be 1..2^31, got {dims}"
        )));
    }
    if ids.is_empty() {
        return Err(Error::InvalidInput("a shard needs at least one row".into()));
    }
    if vectors.len() != ids.len() * dims {
        return Err(Error::InvalidInput(format!(
            "{} ids x {dims} dims needs {} floats, got {}",
            ids.len(),
            ids.len() * dims,
            vectors.len()
        )));
    }

    let schema = Arc::new(schema(dims));
    let values = Float32Array::new(vectors, None);
    let list = FixedSizeListArray::try_new(item_field(), dims as i32, Arc::new(values), None)?;
    let ids = StringArray::from_iter_values(ids.iter().map(AsRef::as_ref));
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(ids), Arc::new(list)])?;

    let mut out = ObjectWriter::new(store, ObjectKind::Arrow)?;
    let mut writer = FileWriter::try_new(&mut out, &schema)?;
    writer.write(&batch)?;
    writer.finish()?;
    drop(writer);
    out.finish()
}

/// A memory-mapped shard. Ids and vectors are borrowed straight from the mapping.
#[derive(Debug)]
pub struct Shard {
    batch: RecordBatch,
    dims: usize,
    /// File offset of row 0's vector.
    data_offset: u64,
}

impl Shard {
    pub fn open(store: &Store, id: ObjectId) -> Result<Self> {
        let path = store.object_path(id, ObjectKind::Arrow);
        let file = File::open(&path).at(&path)?;
        // SAFETY: objects are write-once and never modified in place (Design §2.1). stemmatic only
        // creates files by rename, so the mapped bytes cannot change while mapped.
        let mmap = unsafe { Mmap::map(&file) }.at(&path)?;
        let buffer = Buffer::from(bytes::Bytes::from_owner(mmap));
        let (batch, dims) = decode(&buffer).map_err(|message| Error::Corrupt {
            path: path.clone(),
            message,
        })?;
        let mut shard = Self {
            batch,
            dims,
            data_offset: 0,
        };
        // Zero-copy decode: the vectors point into the mapping, so their offset is the file's.
        shard.data_offset = (shard.vectors().as_ptr() as usize - buffer.as_ptr() as usize) as u64;
        Ok(shard)
    }

    /// Where row 0's vector starts in the shard file (rows follow, `dims * 4` bytes each), for
    /// reading a few rows with positioned reads instead of faulting the mapping in.
    pub fn data_offset(&self) -> u64 {
        self.data_offset
    }

    pub fn rows(&self) -> usize {
        self.batch.num_rows()
    }

    pub fn dims(&self) -> usize {
        self.dims
    }

    pub fn ids(&self) -> &StringArray {
        self.batch.column(0).as_string()
    }

    /// All vectors, row-major (`rows * dims` floats).
    pub fn vectors(&self) -> &[f32] {
        let list = self.batch.column(1).as_fixed_size_list();
        let values = list.values().as_primitive::<Float32Type>().values();
        &values[list.offset() * self.dims..][..list.len() * self.dims]
    }

    pub fn vector(&self, row: usize) -> &[f32] {
        &self.vectors()[row * self.dims..][..self.dims]
    }
}

/// Parse and validate an IPC file buffer as a shard. Never panics on bad input.
fn decode(buffer: &Buffer) -> std::result::Result<(RecordBatch, usize), String> {
    const TRAILER: usize = 10; // footer length (4) + "ARROW1" (6)
    let n = buffer.len();
    if n < TRAILER + 8 {
        return Err(format!("too short for an Arrow IPC file ({n} bytes)"));
    }
    let trailer: [u8; TRAILER] = buffer[n - TRAILER..].try_into().expect("10 bytes");
    let footer_len = read_footer_length(trailer).map_err(|e| e.to_string())?;
    let footer_start = (n - TRAILER)
        .checked_sub(footer_len)
        .ok_or("footer length exceeds file")?;
    let footer =
        root_as_footer(&buffer[footer_start..n - TRAILER]).map_err(|e| format!("footer: {e}"))?;
    let schema = try_fb_to_schema(footer.schema().ok_or("missing schema")?)
        .map_err(|e| format!("schema: {e}"))?;

    let meta: Meta = schema
        .metadata()
        .get(META_KEY)
        .ok_or("missing stemmatic metadata")
        .and_then(|json| serde_json::from_str(json).map_err(|_| "bad stemmatic metadata"))?;
    if meta.kind != "shard" || meta.dtype != "f32" || meta.format_version != FORMAT_VERSION {
        return Err(format!("unsupported shard metadata {meta:?}"));
    }
    if schema != self::schema(meta.dims) {
        return Err("schema does not match a stemmatic shard".into());
    }

    let blocks = footer.recordBatches().ok_or("missing record batches")?;
    if blocks.len() != 1 {
        return Err(format!("expected 1 record batch, found {}", blocks.len()));
    }
    let block = blocks.get(0);
    let offset = usize::try_from(block.offset()).map_err(|_| "negative block offset")?;
    let len = usize::try_from(block.bodyLength()).map_err(|_| "negative body length")?
        + usize::try_from(block.metaDataLength()).map_err(|_| "negative metadata length")?;
    if offset.checked_add(len).is_none_or(|end| end > footer_start) {
        return Err("record batch block out of bounds".into());
    }

    // require_alignment: misaligned data would be silently copied; for a mapped shard that
    // means corruption, not something to paper over.
    let decoder = FileDecoder::new(Arc::new(schema), footer.version()).with_require_alignment(true);
    let batch = decoder
        .read_record_batch(block, &buffer.slice_with_length(offset, len))
        .map_err(|e| format!("record batch: {e}"))?
        .ok_or("empty record batch")?;
    Ok((batch, meta.dims))
}
