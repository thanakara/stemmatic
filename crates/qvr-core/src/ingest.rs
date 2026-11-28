//! Input files for `add`: `.npy` vectors (memory-mapped, no copy) and an ids sidecar.

use std::collections::HashMap;
use std::fs::{self, File};
use std::path::Path;

use arrow_buffer::{Buffer, ScalarBuffer};
use memmap2::Mmap;

use crate::error::{Error, IoContext, Result};

const NPY_MAGIC: &[u8] = b"\x93NUMPY";

/// A 2-D little-endian float32 `.npy` file, memory-mapped.
///
/// The values are an Arrow buffer over the mapping, so shards can be built from row
/// ranges without copying the input.
#[derive(Debug)]
pub struct NpyF32 {
    values: ScalarBuffer<f32>,
    rows: usize,
    dims: usize,
}

impl NpyF32 {
    pub fn open(path: &Path) -> Result<Self> {
        let bad = |message: String| Error::BadFile {
            path: path.to_path_buf(),
            message,
        };
        let file = File::open(path).at(path)?;
        // SAFETY: the mapping is read-only. If another process modifies the input file
        // while qvr reads it, values may be torn (as with any reader), but memory safety
        // does not depend on the contents.
        let mmap = unsafe { Mmap::map(&file) }.at(path)?;
        let (header, data_offset) = split_header(&mmap).map_err(bad)?;
        let (rows, dims) = parse_header(header).map_err(bad)?;

        let data_len = rows
            .checked_mul(dims)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| bad(format!("shape ({rows}, {dims}) overflows")))?;
        let actual = mmap.len() - data_offset;
        if actual != data_len {
            return Err(bad(format!(
                "expected {data_len} data bytes for shape ({rows}, {dims}), found {actual}"
            )));
        }
        if !(mmap.as_ptr() as usize + data_offset).is_multiple_of(align_of::<f32>()) {
            return Err(bad(format!(
                "data offset {data_offset} is not 4-byte aligned"
            )));
        }
        let buffer = Buffer::from(bytes::Bytes::from_owner(mmap));
        let values = ScalarBuffer::new(
            buffer.slice_with_length(data_offset, data_len),
            0,
            rows * dims,
        );
        Ok(Self { values, rows, dims })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn dims(&self) -> usize {
        self.dims
    }

    /// All values, row-major.
    pub fn values(&self) -> &[f32] {
        &self.values
    }

    /// Zero-copy view of rows `start..start + len`.
    pub fn rows_buffer(&self, start: usize, len: usize) -> ScalarBuffer<f32> {
        self.values.slice(start * self.dims, len * self.dims)
    }
}

/// Split a `.npy` file into its header text and the offset where data starts.
fn split_header(file: &[u8]) -> std::result::Result<(&str, usize), String> {
    if !file.starts_with(NPY_MAGIC) || file.len() < 10 {
        return Err("not a .npy file (bad magic)".into());
    }
    let (len_bytes, start) = match file[6] {
        1 => (2, 10),
        2 | 3 => (4, 12),
        v => return Err(format!("unsupported .npy version {v}.{}", file[7])),
    };
    let header_len = if len_bytes == 2 {
        u16::from_le_bytes([file[8], file[9]]) as usize
    } else {
        let b = file.get(8..12).ok_or("truncated header")?;
        u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize
    };
    let end = start + header_len;
    let header = file.get(start..end).ok_or("truncated header")?;
    let header = std::str::from_utf8(header).map_err(|_| "header is not UTF-8")?;
    Ok((header, end))
}

/// Parse the header dict (`{'descr': '<f4', 'fortran_order': False, 'shape': (r, d), }`)
/// and return the 2-D shape. Accepts only little-endian float32 in C order.
fn parse_header(header: &str) -> std::result::Result<(usize, usize), String> {
    let field = |key: &str| -> std::result::Result<&str, String> {
        let at = ["'", "\""]
            .iter()
            .find_map(|q| header.find(&format!("{q}{key}{q}")))
            .ok_or_else(|| format!("header has no {key:?}"))?;
        let rest = &header[at + key.len() + 2..];
        let rest = rest
            .trim_start()
            .strip_prefix(':')
            .ok_or("malformed header")?;
        Ok(rest.trim_start())
    };

    let descr = field("descr")?;
    let quote = descr.chars().next().filter(|c| matches!(c, '\'' | '"'));
    let descr = quote
        .and_then(|q| descr[1..].split(q).next())
        .ok_or("malformed descr")?;
    if !matches!(descr, "<f4" | "=f4") || cfg!(target_endian = "big") {
        return Err(format!(
            "expected little-endian float32 ('<f4'), found {descr:?}"
        ));
    }

    let fortran = field("fortran_order")?;
    if fortran.starts_with("True") {
        return Err("Fortran-order arrays are not supported; use np.ascontiguousarray".into());
    }
    if !fortran.starts_with("False") {
        return Err("malformed fortran_order".into());
    }

    let shape = field("shape")?;
    let inner = shape
        .strip_prefix('(')
        .and_then(|s| s.split(')').next())
        .ok_or("malformed shape")?;
    let dims: Vec<usize> = inner
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse().map_err(|_| format!("bad shape entry {s:?}")))
        .collect::<std::result::Result<_, _>>()?;
    match dims[..] {
        [rows, dims] if rows > 0 && dims > 0 => Ok((rows, dims)),
        [_, _] => Err("array is empty".into()),
        _ => Err(format!(
            "expected a 2-D array (rows, dims), found shape ({inner})"
        )),
    }
}

/// Chunk ids from a text sidecar: one per line, UTF-8, LF or CRLF, optional BOM.
#[derive(Debug)]
pub struct Ids {
    text: String,
    /// Byte ranges of each id in `text`.
    spans: Vec<(usize, usize)>,
}

impl Ids {
    /// Read and validate: exactly `expected` ids, each non-empty and unique.
    pub fn read(path: &Path, expected: usize) -> Result<Self> {
        let bad = |message: String| Error::BadFile {
            path: path.to_path_buf(),
            message,
        };
        let bytes = fs::read(path).at(path)?;
        let text = String::from_utf8(bytes)
            .map_err(|e| bad(format!("not UTF-8 (byte {})", e.utf8_error().valid_up_to())))?;
        let body_start = if text.starts_with('\u{feff}') { 3 } else { 0 };

        let mut spans = Vec::with_capacity(expected);
        let mut seen: HashMap<&str, usize> = HashMap::with_capacity(expected);
        let mut pos = body_start;
        let body = &text[body_start..];
        let body = body.strip_suffix('\n').unwrap_or(body);
        let lines = body.split('\n').filter(|_| !body.is_empty());
        for (i, line) in lines.enumerate() {
            let id = line.strip_suffix('\r').unwrap_or(line);
            let lineno = i + 1;
            if id.is_empty() {
                return Err(bad(format!("line {lineno}: empty id")));
            }
            if let Some(first) = seen.insert(id, lineno) {
                return Err(bad(format!(
                    "line {lineno}: duplicate id {id:?} (first on line {first})"
                )));
            }
            spans.push((pos, pos + id.len()));
            pos += line.len() + 1;
        }
        if spans.len() != expected {
            return Err(bad(format!("{} ids for {expected} vectors", spans.len())));
        }
        drop(seen);
        Ok(Self { text, spans })
    }

    pub fn len(&self) -> usize {
        self.spans.len()
    }

    pub fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }

    pub fn get(&self, i: usize) -> &str {
        let (start, end) = self.spans[i];
        &self.text[start..end]
    }

    /// Ids `start..start + len`, borrowed.
    pub fn slice(&self, start: usize, len: usize) -> Vec<&str> {
        (start..start + len).map(|i| self.get(i)).collect()
    }
}
