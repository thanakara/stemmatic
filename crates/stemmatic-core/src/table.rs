//! Tables for `add`: ids, vectors and optional lineage in one `.parquet` or Arrow IPC file.
//!
//! Tables are streamed a batch at a time with only the needed columns decoded: ids and
//! lineage in one pass ([`Table::read_chunks`]), vectors in another ([`vector_batches`]), so
//! `add` never holds a table's vectors whole.

use std::fs::File;
use std::path::Path;

use arrow_array::cast::AsArray;
use arrow_array::types::Float32Type;
use arrow_array::{Array, ArrayRef, RecordBatch};
use arrow_buffer::ScalarBuffer;
use arrow_schema::{DataType, Schema};

use crate::error::{IoContext, Result, bad_file};
use crate::id::ObjectId;
use crate::index::Lineage;

type Msg<T> = std::result::Result<T, String>;

/// Record batches, one at a time.
type Batches = Box<dyn Iterator<Item = Result<RecordBatch>> + Send>;

/// A table's vectors, one batch at a time, row-major.
pub type VectorBatches = Box<dyn Iterator<Item = Result<ScalarBuffer<f32>>> + Send>;

const ID: [&str; 2] = ["id", "chunk_id"];
const VECTOR: [&str; 3] = ["vector", "embedding", "embeddings"];
const LINEAGE: [&str; 3] = ["text", "text_hash", "source_hash"];

/// Ids, vectors and optional lineage read from a `.parquet` or Arrow IPC (`.arrow`,
/// `.feather`, `.ipc`) file.
///
/// Columns, by name: `id` (or `chunk_id`), `vector` (or `embedding`/`embeddings`) as a
/// list or fixed-size list of float32, and optional `text`, `text_hash`, `source_hash`
/// (32-byte binary or 64-char hex).
#[derive(Debug)]
pub struct Table {
    pub ids: Vec<String>,
    pub vectors: ScalarBuffer<f32>,
    pub dims: usize,
    /// Empty if the file has no lineage columns, else one entry per row.
    pub lineage: Vec<Lineage>,
}

/// The first of `names` that `schema` has.
fn find<'a>(schema: &Schema, names: &[&'a str]) -> Option<&'a str> {
    names.iter().copied().find(|n| schema.index_of(n).is_ok())
}

/// Stream `path`'s batches, decoding only the columns `pick` names (from the file's schema).
/// Returns the picked names; look columns up in each batch by name.
fn open(
    path: &Path,
    pick: impl FnOnce(&Schema) -> Msg<Vec<String>>,
) -> Result<(Vec<String>, Batches)> {
    let bad = bad_file(path);
    let file = File::open(path).input(path)?;
    match path.extension().and_then(|e| e.to_str()) {
        Some("parquet") => {
            use parquet::arrow::ProjectionMask;
            use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
            use parquet::errors::ParquetError;
            let unreadable = |e: ParquetError| bad(format!("not a readable parquet file: {e}"));
            let builder = ParquetRecordBatchReaderBuilder::try_new(file).map_err(unreadable)?;
            let schema = builder.schema().clone();
            let names = pick(&schema).map_err(&bad)?;
            let roots = names.iter().filter_map(|n| schema.index_of(n).ok());
            let mask = ProjectionMask::roots(builder.parquet_schema(), roots);
            let reader = builder.with_projection(mask).build().map_err(unreadable)?;
            Ok((names, batches(path, reader)))
        }
        Some("arrow" | "feather" | "ipc") => {
            use arrow_ipc::reader::FileReader;
            let open = |projection| {
                FileReader::try_new(File::open(path).input(path)?, projection)
                    .map_err(|e| bad(format!("not an Arrow IPC file: {e}")))
            };
            let schema = open(None)?.schema();
            let names = pick(&schema).map_err(&bad)?;
            let indices = names
                .iter()
                .filter_map(|n| schema.index_of(n).ok())
                .collect();
            let reader = open(Some(indices))?;
            Ok((names, batches(path, reader)))
        }
        _ => Err(bad("expected .parquet, .arrow, .feather or .ipc".into())),
    }
}

/// A reader's batches, each error naming the file.
fn batches(
    path: &Path,
    reader: impl Iterator<Item = std::result::Result<RecordBatch, arrow_schema::ArrowError>>
    + Send
    + 'static,
) -> Batches {
    let bad = bad_file(path);
    Box::new(reader.map(move |b| b.map_err(|e| bad(e.to_string()))))
}

impl Table {
    /// Ids, vectors and lineage, all in memory (tests and small tables; `add` streams).
    pub fn read(path: &Path) -> Result<Self> {
        let mut table = Self::read_chunks(path)?;
        let (dims, batches) = vector_batches(path)?;
        let mut values = Vec::with_capacity(table.ids.len() * dims);
        for batch in batches {
            values.extend_from_slice(&batch?);
        }
        if values.len() != table.ids.len() * dims {
            return Err(bad_file(path)(format!(
                "{} vector rows for {} ids",
                values.len() / dims,
                table.ids.len()
            )));
        }
        table.vectors = values.into();
        table.dims = dims;
        Ok(table)
    }

    /// Ids and lineage only (vectors aren't decoded). `dims` is 0 and `vectors` empty.
    pub fn read_chunks(path: &Path) -> Result<Self> {
        let bad = bad_file(path);
        let (names, batches) = open(path, |schema| {
            let id = find(schema, &ID).ok_or("missing an `id` (or `chunk_id`) column")?;
            let lineage = LINEAGE.iter().filter(|n| schema.index_of(n).is_ok());
            Ok(std::iter::once(&id)
                .chain(lineage)
                .map(|n| (*n).to_owned())
                .collect())
        })?;
        let has = |n: &str| names.iter().any(|m| m == n);
        let has_lineage = names.len() > 1;

        let (mut ids, mut lineage) = (Vec::new(), Vec::new());
        for batch in batches {
            let batch = batch?;
            let col = |n: &str| batch.column_by_name(n).expect("projected column");
            for id in strings(col(&names[0]), "id").map_err(&bad)? {
                ids.push(id.ok_or_else(|| bad("`id` has nulls".into()))?);
            }
            if has_lineage {
                let texts = has("text")
                    .then(|| strings(col("text"), "text"))
                    .transpose();
                let th = has("text_hash").then(|| hashes(col("text_hash"), "text_hash"));
                let sh = has("source_hash").then(|| hashes(col("source_hash"), "source_hash"));
                let (texts, th, sh) = (
                    texts.map_err(&bad)?,
                    th.transpose().map_err(&bad)?,
                    sh.transpose().map_err(&bad)?,
                );
                for r in 0..batch.num_rows() {
                    lineage.push(Lineage {
                        text: texts.as_ref().and_then(|t| t[r].clone()),
                        text_hash: th.as_ref().and_then(|h| h[r]),
                        source_hash: sh.as_ref().and_then(|h| h[r]),
                    });
                }
            }
        }
        if ids.is_empty() {
            return Err(bad("the table has no rows".into()));
        }
        Ok(Self {
            ids,
            vectors: ScalarBuffer::from(Vec::new()),
            dims: 0,
            lineage,
        })
    }
}

/// The vector column of a table, a batch at a time (zero-copy slices of each batch), and its
/// width. Errors on a missing or non-float32 column, nulls, or a width that changes.
pub fn vector_batches(path: &Path) -> Result<(usize, VectorBatches)> {
    let bad = bad_file(path);
    let (names, mut batches) = open(path, |schema| {
        let name = find(schema, &VECTOR).ok_or("missing a `vector` (or `embedding`) column")?;
        Ok(vec![name.to_owned()])
    })?;
    let name = names[0].clone();
    let column = move |batch: &RecordBatch| {
        batch
            .column_by_name(&name)
            .expect("projected column")
            .clone()
    };
    let first = loop {
        match batches.next().transpose()? {
            Some(b) if b.num_rows() > 0 => break b,
            Some(_) => {}
            None => return Err(bad("the table has no rows".into())),
        }
    };
    let (dims, values) = batch_vectors(&column(&first)).map_err(&bad)?;
    let rest = batches.map(move |batch| {
        let batch = batch?;
        if batch.num_rows() == 0 {
            return Ok(ScalarBuffer::from(Vec::new()));
        }
        let (d, values) = batch_vectors(&column(&batch)).map_err(&bad)?;
        if d != dims {
            return Err(bad(format!(
                "vector width changes between batches ({dims} vs {d})"
            )));
        }
        Ok(values)
    });
    Ok((dims, Box::new(std::iter::once(Ok(values)).chain(rest))))
}

/// A string column (Utf8, LargeUtf8 or Utf8View) as optional owned strings.
fn strings(col: &ArrayRef, name: &str) -> Msg<Vec<Option<String>>> {
    let get = |i: usize, s: &str| (!col.is_null(i)).then(|| s.to_owned());
    Ok(match col.data_type() {
        DataType::Utf8 => {
            let a = col.as_string::<i32>();
            (0..a.len()).map(|i| get(i, a.value(i))).collect()
        }
        DataType::LargeUtf8 => {
            let a = col.as_string::<i64>();
            (0..a.len()).map(|i| get(i, a.value(i))).collect()
        }
        DataType::Utf8View => {
            let a = col.as_string_view();
            (0..a.len()).map(|i| get(i, a.value(i))).collect()
        }
        t => return Err(format!("`{name}` must be a string column, found {t}")),
    })
}

/// Row lengths and the covered child values of a variable-size list column.
fn list_parts(col: &ArrayRef) -> (Vec<usize>, ArrayRef) {
    fn parts<O: arrow_array::OffsetSizeTrait>(
        l: &arrow_array::GenericListArray<O>,
    ) -> (Vec<usize>, ArrayRef) {
        let offsets = l.value_offsets();
        let (start, end) = (offsets[0].as_usize(), offsets[l.len()].as_usize());
        let lens = offsets
            .windows(2)
            .map(|w| (w[1] - w[0]).as_usize())
            .collect();
        (lens, l.values().slice(start, end - start))
    }
    match col.data_type() {
        DataType::List(_) => parts(col.as_list::<i32>()),
        _ => parts(col.as_list::<i64>()),
    }
}

/// A (fixed-size) list<float32> column's rows, row-major (no copy), and the row width.
fn batch_vectors(col: &ArrayRef) -> Msg<(usize, ScalarBuffer<f32>)> {
    if col.null_count() > 0 {
        return Err("`vector` has null rows".into());
    }
    let (values, dims) = match col.data_type() {
        DataType::FixedSizeList(_, d) => {
            let list = col.as_fixed_size_list();
            let d = *d as usize;
            (list.values().slice(list.offset() * d, list.len() * d), d)
        }
        DataType::List(_) | DataType::LargeList(_) => {
            let (lens, values) = list_parts(col);
            let d = lens.first().copied().unwrap_or(0);
            if let Some(row) = lens.iter().position(|&n| n != d) {
                return Err(format!(
                    "row {row} has {} values; earlier rows have {d}",
                    lens[row]
                ));
            }
            (values, d)
        }
        t => return Err(format!("`vector` must be a list of float32, found {t}")),
    };
    if dims == 0 {
        return Err("vectors are empty".into());
    }
    if values.data_type() != &DataType::Float32 {
        return Err(format!(
            "`vector` values are {}; cast to float32 first",
            values.data_type()
        ));
    }
    let floats = values.as_primitive::<Float32Type>();
    if floats.null_count() > 0 {
        return Err("`vector` contains null values".into());
    }
    Ok((dims, floats.values().clone()))
}

/// A hash column: 32-byte (fixed-size) binary, or 64-char hex strings.
fn hashes(col: &ArrayRef, name: &str) -> Msg<Vec<Option<[u8; 32]>>> {
    let bytes = |b: &[u8]| -> Msg<[u8; 32]> {
        b.try_into()
            .map_err(|_| format!("`{name}` values must be 32 bytes, found {}", b.len()))
    };
    let present = |i: usize| !col.is_null(i);
    match col.data_type() {
        DataType::FixedSizeBinary(32) => {
            let a = col.as_fixed_size_binary();
            (0..a.len())
                .map(|i| present(i).then(|| bytes(a.value(i))).transpose())
                .collect()
        }
        DataType::Binary => {
            let a = col.as_binary::<i32>();
            (0..a.len())
                .map(|i| present(i).then(|| bytes(a.value(i))).transpose())
                .collect()
        }
        DataType::LargeBinary => {
            let a = col.as_binary::<i64>();
            (0..a.len())
                .map(|i| present(i).then(|| bytes(a.value(i))).transpose())
                .collect()
        }
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => strings(col, name)?
            .into_iter()
            .map(|s| {
                s.map(|hex| {
                    hex.parse::<ObjectId>()
                        .map(|id| *id.as_bytes())
                        .map_err(|_| format!("`{name}`: {hex:?} is not 64 hex characters"))
                })
                .transpose()
            })
            .collect(),
        t => Err(format!(
            "`{name}` must be 32-byte binary or hex strings, found {t}"
        )),
    }
}
