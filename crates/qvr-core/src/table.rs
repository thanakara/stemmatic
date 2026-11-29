//! Tables for `add`: ids, vectors and optional lineage in one `.parquet` or Arrow IPC file.

use std::fs::File;
use std::path::Path;

use arrow_array::cast::AsArray;
use arrow_array::types::Float32Type;
use arrow_array::{Array, ArrayRef, RecordBatch};
use arrow_buffer::ScalarBuffer;
use arrow_schema::DataType;

use crate::error::{Error, IoContext, Result};
use crate::id::ObjectId;
use crate::index::Lineage;

type Msg<T> = std::result::Result<T, String>;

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

impl Table {
    pub fn read(path: &Path) -> Result<Self> {
        Self::read_impl(path, true)
    }

    /// Ids and lineage only, for `plan`: there is no vector column to read, and any present is
    /// ignored. `dims` is 0 and `vectors` empty.
    pub fn read_chunks(path: &Path) -> Result<Self> {
        Self::read_impl(path, false)
    }

    fn read_impl(path: &Path, with_vectors: bool) -> Result<Self> {
        let bad = |message: String| Error::BadFile {
            path: path.to_path_buf(),
            message,
        };
        let file = File::open(path).at(path)?;
        let batches: Vec<RecordBatch> = match path.extension().and_then(|e| e.to_str()) {
            Some("parquet") => {
                parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file)
                    .and_then(|b| b.build())
                    .map_err(|e| bad(format!("not a readable parquet file: {e}")))?
                    .collect::<std::result::Result<_, _>>()?
            }
            Some("arrow" | "feather" | "ipc") => arrow_ipc::reader::FileReader::try_new(file, None)
                .map_err(|e| bad(format!("not an Arrow IPC file: {e}")))?
                .collect::<std::result::Result<_, _>>()?,
            _ => return Err(bad("expected .parquet, .arrow, .feather or .ipc".into())),
        };
        Self::from_batches(&batches, with_vectors).map_err(bad)
    }

    fn from_batches(batches: &[RecordBatch], with_vectors: bool) -> Msg<Self> {
        let first = batches.first().ok_or("the table has no rows")?;
        let schema = first.schema();
        let find = |names: &[&str]| names.iter().find_map(|n| schema.index_of(n).ok());
        let id_col = find(&["id", "chunk_id"]).ok_or("missing an `id` (or `chunk_id`) column")?;
        let vec_col = with_vectors
            .then(|| {
                find(&["vector", "embedding", "embeddings"])
                    .ok_or("missing a `vector` (or `embedding`) column")
            })
            .transpose()?;
        let text_col = find(&["text"]);
        let text_hash_col = find(&["text_hash"]);
        let source_hash_col = find(&["source_hash"]);
        let has_lineage = text_col.or(text_hash_col).or(source_hash_col).is_some();

        let (mut ids, mut values, mut lineage, mut dims) = (Vec::new(), Vec::new(), Vec::new(), 0);
        for batch in batches {
            let col = |i: usize| batch.column(i);
            for id in strings(col(id_col), "id")? {
                ids.push(id.ok_or("`id` has nulls")?);
            }
            if let Some(vec_col) = vec_col {
                let d = append_vectors(col(vec_col), &mut values)?;
                if dims != 0 && d != dims {
                    return Err(format!(
                        "vector width changes between batches ({dims} vs {d})"
                    ));
                }
                dims = d;
            }
            if has_lineage {
                let texts = text_col.map(|i| strings(col(i), "text")).transpose()?;
                let th = text_hash_col
                    .map(|i| hashes(col(i), "text_hash"))
                    .transpose()?;
                let sh = source_hash_col
                    .map(|i| hashes(col(i), "source_hash"))
                    .transpose()?;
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
            return Err("the table has no rows".into());
        }
        Ok(Self {
            ids,
            vectors: values.into(),
            dims,
            lineage,
        })
    }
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

/// Append a (fixed-size) list<float32> column's rows to `out`; returns the row width.
fn append_vectors(col: &ArrayRef, out: &mut Vec<f32>) -> Msg<usize> {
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
    out.extend_from_slice(floats.values());
    Ok(dims)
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
