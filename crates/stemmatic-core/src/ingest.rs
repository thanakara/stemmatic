//! Input files for `add`: `.npy` / `.safetensors` float32 matrices, read a row range at a
//! time, plus an ids sidecar. Tables with ids and lineage inside live in [`crate::table`].

use std::collections::HashMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};

use arrow_buffer::ScalarBuffer;

use crate::error::{IoContext, Result, bad_file};

const NPY_MAGIC: &[u8] = b"\x93NUMPY";

/// A 2-D little-endian float32 matrix in a `.npy` or `.safetensors` file.
///
/// Only the header is read on open; [`MatrixFile::read_rows`] reads a row range with
/// positioned reads. With an input bigger than RAM, that is markedly faster than faulting a
/// memory mapping in page by page (M8 ingest experiment), and there is no mapping to unmap.
#[derive(Debug)]
pub struct MatrixFile {
    path: PathBuf,
    /// Byte offset of the first value.
    offset: u64,
    rows: usize,
    dims: usize,
}

/// Fill `buf` from `offset` in `file`.
pub(crate) fn read_exact_at(
    file: &File,
    mut buf: &mut [u8],
    mut offset: u64,
) -> std::io::Result<()> {
    while !buf.is_empty() {
        #[cfg(windows)]
        let n = std::os::windows::fs::FileExt::seek_read(file, buf, offset)?;
        #[cfg(unix)]
        let n = std::os::unix::fs::FileExt::read_at(file, buf, offset)?;
        if n == 0 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        buf = &mut buf[n..];
        offset += n as u64;
    }
    Ok(())
}

/// The first `n` bytes of `file` (fewer if the file is shorter).
fn read_prefix(path: &Path, file: &File, len: u64, n: usize) -> Result<Vec<u8>> {
    let mut buf = vec![0u8; n.min(usize::try_from(len).unwrap_or(usize::MAX))];
    read_exact_at(file, &mut buf, 0).input(path)?;
    Ok(buf)
}

impl MatrixFile {
    /// Open by extension: `.safetensors`, otherwise `.npy`.
    pub fn open(path: &Path) -> Result<Self> {
        match path.extension().and_then(|e| e.to_str()) {
            Some("safetensors") => Self::open_safetensors(path),
            _ => Self::open_npy(path),
        }
    }

    /// A safetensors file's `embeddings` tensor (or its only tensor): F32, 2-D.
    pub fn open_safetensors(path: &Path) -> Result<Self> {
        let bad = bad_file(path);
        let file = File::open(path).input(path)?;
        let file_len = file.metadata().input(path)?.len();
        let header_len = read_prefix(path, &file, file_len, 8)?
            .get(..8)
            .map(|b| u64::from_le_bytes(b.try_into().expect("8 bytes")) as usize)
            .ok_or_else(|| bad("not a safetensors file (too short)".into()))?;
        let header_end = 8usize.saturating_add(header_len);
        let prefix = read_prefix(path, &file, file_len, header_end)?;
        let header = prefix
            .get(8..header_end)
            .ok_or_else(|| bad("truncated safetensors header".into()))?;
        let header: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(header)
            .map_err(|e| bad(format!("bad safetensors header: {e}")))?;
        let tensors: Vec<&String> = header.keys().filter(|k| *k != "__metadata__").collect();
        let name = if header.contains_key("embeddings") {
            "embeddings"
        } else if let [only] = tensors[..] {
            only.as_str()
        } else {
            return Err(bad(format!(
                "expected a tensor named \"embeddings\" (or exactly one tensor), found {tensors:?}"
            )));
        };
        let t = &header[name];
        let dtype = t["dtype"].as_str().unwrap_or("?");
        if dtype != "F32" {
            return Err(bad(format!("tensor {name:?} is {dtype}; expected F32")));
        }
        // Two entries, every one a non-negative integer; anything else is refused, not dropped.
        let pair = |key: &str| -> Option<[usize; 2]> {
            let int = |v: &serde_json::Value| usize::try_from(v.as_u64()?).ok();
            match t[key].as_array()?.as_slice() {
                [a, b] => Some([int(a)?, int(b)?]),
                _ => None,
            }
        };
        let shape = &t["shape"];
        let (rows, dims) = match pair("shape") {
            Some([r, d]) if r > 0 && d > 0 => (r, d),
            _ => {
                return Err(bad(format!(
                    "tensor {name:?} must be 2-D and non-empty, shape {shape}"
                )));
            }
        };
        let bytes = rows
            .checked_mul(dims)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| bad(format!("tensor {name:?} shape {shape} overflows")))?;
        // Offsets count from the end of the header; checked, so none wraps into the header.
        let data = 8 + header_len as u64;
        let (start, end) = match pair("data_offsets") {
            Some([begin, end]) if begin <= end => {
                (data.checked_add(begin as u64), data.checked_add(end as u64))
            }
            _ => (None, None),
        };
        let (Some(start), Some(end)) = (start, end) else {
            return Err(bad(format!("tensor {name:?} has bad data_offsets")));
        };
        if end - start != bytes as u64 || end > file_len {
            return Err(bad(format!(
                "tensor {name:?} data does not match shape ({rows}, {dims})"
            )));
        }
        Ok(Self {
            path: path.to_path_buf(),
            offset: start,
            rows,
            dims,
        })
    }

    pub fn open_npy(path: &Path) -> Result<Self> {
        let bad = bad_file(path);
        let file = File::open(path).input(path)?;
        let file_len = file.metadata().input(path)?.len();
        // The header length sits in bytes 8..12 (8..10 for v1); then read the whole header.
        let (_, end) = header_bounds(&read_prefix(path, &file, file_len, 12)?).map_err(&bad)?;
        let prefix = read_prefix(path, &file, file_len, end)?;
        let (header, data_offset) = split_header(&prefix).map_err(&bad)?;
        let (rows, dims) = parse_header(header).map_err(&bad)?;

        let data_len = rows
            .checked_mul(dims)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| bad(format!("shape ({rows}, {dims}) overflows")))?;
        let actual = file_len - data_offset as u64;
        if actual != data_len as u64 {
            return Err(bad(format!(
                "expected {data_len} data bytes for shape ({rows}, {dims}), found {actual}"
            )));
        }
        Ok(Self {
            path: path.to_path_buf(),
            offset: data_offset as u64,
            rows,
            dims,
        })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn dims(&self) -> usize {
        self.dims
    }

    /// Rows `start..start + len`, row-major, read from the file (one handle per call, so
    /// concurrent calls don't queue behind each other).
    pub fn read_rows(&self, start: usize, len: usize) -> Result<ScalarBuffer<f32>> {
        assert!(
            start + len <= self.rows,
            "rows {start}..{} of {}",
            start + len,
            self.rows
        );
        let mut values = vec![0f32; len * self.dims];
        // SAFETY: every byte pattern is a valid f32, and u8 has alignment 1.
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(values.as_mut_ptr().cast::<u8>(), values.len() * 4)
        };
        let at = self.offset + (start * self.dims * 4) as u64;
        let file = File::open(&self.path).input(&self.path)?;
        read_exact_at(&file, bytes, at).input(&self.path)?;
        Ok(values.into())
    }
}

/// Where a `.npy` header's text starts and ends, from the file's first 12 bytes.
fn header_bounds(file: &[u8]) -> std::result::Result<(usize, usize), String> {
    if !file.starts_with(NPY_MAGIC) || file.len() < 10 {
        return Err("not a .npy file (bad magic)".into());
    }
    let (start, header_len) = match file[6] {
        1 => (10, u16::from_le_bytes([file[8], file[9]]) as usize),
        2 | 3 => {
            let b = file.get(8..12).ok_or("truncated header")?;
            (12, u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize)
        }
        v => return Err(format!("unsupported .npy version {v}.{}", file[7])),
    };
    Ok((start, start + header_len))
}

/// Split a `.npy` file into its header text and the offset where data starts.
fn split_header(file: &[u8]) -> std::result::Result<(&str, usize), String> {
    let (start, end) = header_bounds(file)?;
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
        let ids = Self::parse(path, expected)?;
        if ids.len() != expected {
            let message = format!("{} ids for {expected} vectors", ids.len());
            return Err(bad_file(path)(message));
        }
        Ok(ids)
    }

    /// Every id in the file, each non-empty and unique, however many (`rm --from`).
    pub fn read_all(path: &Path) -> Result<Self> {
        Self::parse(path, 0)
    }

    fn parse(path: &Path, capacity: usize) -> Result<Self> {
        let bad = bad_file(path);
        let bytes = fs::read(path).input(path)?;
        let text = String::from_utf8(bytes)
            .map_err(|e| bad(format!("not UTF-8 (byte {})", e.utf8_error().valid_up_to())))?;
        let body_start = if text.starts_with('\u{feff}') { 3 } else { 0 };

        let mut spans = Vec::with_capacity(capacity);
        let mut seen: HashMap<&str, usize> = HashMap::with_capacity(capacity);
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
