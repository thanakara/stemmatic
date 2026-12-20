//! The staging index `.stem/index`: rows added or removed since the last commit (Design §2.6).
//!
//! Entries are kept sorted by `chunk_id` and unique, so `commit` can merge them with the
//! parent manifest in one linear pass. The index is replaced atomically on every change.

use std::cmp::Ordering;
use std::fs;
use std::io::{Cursor, ErrorKind};
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::UInt32Type;
use arrow_array::{
    Array, BinaryArray, FixedSizeBinaryArray, RecordBatch, StringArray, UInt32Array,
};
use arrow_ipc::reader::FileReader;
use arrow_ipc::writer::FileWriter;
use arrow_schema::{DataType, Field, Schema};
use serde::{Deserialize, Serialize};

use crate::FORMAT_VERSION;
use crate::error::{Error, IoContext, Result};
use crate::id::ObjectId;
use crate::store::Store;

/// The model that produced a set of vectors.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Model {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
}

impl Model {
    /// `NAME` or `NAME@REVISION` (split at the last `@`; an empty side keeps the whole as name).
    pub fn parse(spec: &str) -> Self {
        match spec.rsplit_once('@') {
            Some((name, revision)) if !name.is_empty() && !revision.is_empty() => Self {
                name: name.into(),
                revision: Some(revision.into()),
            },
            _ => Self {
                name: spec.into(),
                revision: None,
            },
        }
    }
}

/// `NAME@REVISION`, or `NAME` without one.
impl std::fmt::Display for Model {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.revision {
            Some(r) => write!(f, "{}@{r}", self.name),
            None => f.write_str(&self.name),
        }
    }
}

/// An embedding space: one per commit, fixed per branch (Decisions, 2026-11-28).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Space {
    pub dims: usize,
    pub dtype: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<Model>,
    pub normalized: bool,
}

impl Space {
    pub fn f32(dims: usize, model: Option<Model>, normalized: bool) -> Self {
        Self {
            dims,
            dtype: "f32".into(),
            model,
            normalized,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Location {
    pub shard: ObjectId,
    pub row: u32,
}

/// Where a chunk came from (all optional). Stored per record in the manifest.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Lineage {
    /// blake3 of the chunk text (computed by `add` when `text` is given).
    pub text_hash: Option<[u8; 32]>,
    /// blake3 of the source document, as supplied by the caller.
    pub source_hash: Option<[u8; 32]>,
    /// The chunk text itself; kept only with `AddOptions::store_text`.
    pub text: Option<String>,
}

impl Lineage {
    /// Set `text_hash = blake3(text)` when there is text but no hash. `add` and `plan` both
    /// use this, so their hashes always agree.
    pub fn fill_text_hash(&mut self) {
        if let (None, Some(text)) = (self.text_hash, &self.text) {
            self.text_hash = Some(*blake3::hash(text.as_bytes()).as_bytes());
        }
    }
}

/// `lineage` must be empty or have one entry per id.
pub(crate) fn check_lineage_len(lineage: &[Lineage], ids: usize) -> Result<()> {
    if !lineage.is_empty() && lineage.len() != ids {
        return Err(Error::InvalidInput(format!(
            "{} lineage entries for {ids} ids",
            lineage.len()
        )));
    }
    Ok(())
}

/// A staged change: a new location (+ lineage) for `chunk_id`, or `None` to delete it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Staged {
    pub chunk_id: String,
    pub location: Option<Location>,
    /// Boxed: most rows have none, and an inline `Lineage` would cost ~96 bytes each.
    pub lineage: Option<Box<Lineage>>,
}

#[derive(Debug, Default)]
pub struct Index {
    pub space: Option<Space>,
    /// The staged changes are a patch (`add --patch`, `rm`): rows not staged stay. Otherwise
    /// the staged adds are the whole set, and on commit everything else is deleted. Fixed by
    /// the first change staged.
    pub patch: bool,
    entries: Vec<Staged>,
}

#[derive(Serialize, Deserialize)]
struct Meta {
    format_version: u32,
    kind: String,
    /// `!Index::patch`: the key predates the whole set as the default.
    snapshot: bool,
    space: Option<Space>,
}

const META_KEY: &str = "stemmatic";
const FILE: &str = "index";

fn schema(meta: &Meta) -> Schema {
    Schema::new(vec![
        Field::new("chunk_id", DataType::Utf8, false),
        Field::new("shard", DataType::FixedSizeBinary(32), true),
        Field::new("row", DataType::UInt32, true),
        Field::new("text_hash", DataType::Binary, true),
        Field::new("source_hash", DataType::Binary, true),
        Field::new("text", DataType::Utf8, true),
    ])
    .with_metadata([(
        META_KEY,
        serde_json::to_string(meta).expect("meta serializes"),
    )])
}

impl Index {
    /// Sorted by `chunk_id`, unique.
    pub fn entries(&self) -> &[Staged] {
        &self.entries
    }

    /// Take the staged entries (sorted, unique), consuming the index.
    pub(crate) fn into_entries(self) -> Vec<Staged> {
        self.entries
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Load `.stem/index`, or an empty index if there is none.
    pub fn load(store: &Store) -> Result<Self> {
        let path = store.root().join(FILE);
        let bytes = match fs::read(&path) {
            Ok(b) => b,
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(Self::default()),
            Err(e) => return Err(e).at(&path),
        };
        let corrupt = |message: String| Error::Corrupt {
            path: path.clone(),
            message,
        };
        let reader = FileReader::try_new(Cursor::new(bytes), None)
            .map_err(|e| corrupt(format!("not an index: {e}")))?;
        let meta: Meta = reader
            .schema()
            .metadata()
            .get(META_KEY)
            .and_then(|json| serde_json::from_str(json).ok())
            .ok_or_else(|| corrupt("missing or bad stemmatic metadata".into()))?;
        if meta.kind != "index" || meta.format_version != FORMAT_VERSION {
            return Err(corrupt(format!(
                "unsupported index (kind {}, format {})",
                meta.kind, meta.format_version
            )));
        }

        // Lineage columns arrived after the first indexes; tolerate their absence. Otherwise
        // the columns are exactly stemmatic's (by name and type), so reading them can't panic.
        let expected = schema(&meta);
        let fields = reader.schema().fields().clone();
        let matches = |n: usize| {
            fields.len() == n
                && fields
                    .iter()
                    .zip(expected.fields())
                    .all(|(f, e)| f.name() == e.name() && f.data_type() == e.data_type())
        };
        if !matches(3) && !matches(6) {
            return Err(corrupt("columns don't match a stemmatic index".into()));
        }

        let mut entries: Vec<Staged> = Vec::new();
        for batch in reader {
            let batch = batch.map_err(|e| corrupt(e.to_string()))?;
            let ids = batch.column(0).as_string::<i32>();
            let shards = batch.column(1).as_fixed_size_binary();
            let rows = batch.column(2).as_primitive::<UInt32Type>();
            if ids.null_count() > 0 {
                return Err(corrupt("a null chunk_id".into()));
            }
            // Skip per-row work entirely when no row has lineage (the common case).
            let any_lineage = batch.num_columns() == 6
                && (3..6).any(|c| batch.column(c).null_count() < batch.num_rows());
            let lineage = any_lineage.then(|| {
                (
                    batch.column(3).as_binary::<i32>(),
                    batch.column(4).as_binary::<i32>(),
                    batch.column(5).as_string::<i32>(),
                )
            });
            let hash = |a: &BinaryArray, i: usize| -> Result<Option<[u8; 32]>> {
                (!a.is_null(i))
                    .then(|| {
                        a.value(i)
                            .try_into()
                            .map_err(|_| corrupt("a lineage hash that isn't 32 bytes".into()))
                    })
                    .transpose()
            };
            for i in 0..batch.num_rows() {
                let chunk_id = ids.value(i);
                if let Some(last) = entries.last()
                    && last.chunk_id.as_str() >= chunk_id
                {
                    return Err(corrupt(format!(
                        "chunk ids not sorted and unique ({:?} before {chunk_id:?})",
                        last.chunk_id
                    )));
                }
                if shards.is_null(i) != rows.is_null(i) {
                    return Err(corrupt(format!(
                        "{chunk_id:?} has a shard or a row, not both"
                    )));
                }
                let location = (!shards.is_null(i)).then(|| Location {
                    shard: ObjectId::from_bytes(shards.value(i).try_into().expect("32 bytes")),
                    row: rows.value(i),
                });
                let lineage = match lineage {
                    Some((th, sh, tx)) => Some(Lineage {
                        text_hash: hash(th, i)?,
                        source_hash: hash(sh, i)?,
                        text: (!tx.is_null(i)).then(|| tx.value(i).to_owned()),
                    })
                    .filter(|l| *l != Lineage::default())
                    .map(Box::new),
                    None => None,
                };
                entries.push(Staged {
                    chunk_id: chunk_id.to_owned(),
                    location,
                    lineage,
                });
            }
        }
        Ok(Self {
            space: meta.space,
            patch: !meta.snapshot,
            entries,
        })
    }

    /// Remove `.stem/index` without reading it, so an unreadable one goes too. Returns whether
    /// there was one (`save` never writes an empty index).
    pub(crate) fn discard(store: &Store) -> Result<bool> {
        let path = store.root().join(FILE);
        match fs::remove_file(&path) {
            Ok(()) => Ok(true),
            Err(e) if e.kind() == ErrorKind::NotFound => Ok(false),
            Err(e) => Err(e).at(&path),
        }
    }

    /// Replace `.stem/index` atomically (or remove it when nothing is staged).
    pub fn save(&self, store: &Store) -> Result<()> {
        if self.is_empty() {
            Self::discard(store)?;
            return Ok(());
        }
        let path = store.root().join(FILE);
        let meta = Meta {
            format_version: FORMAT_VERSION,
            kind: "index".into(),
            snapshot: !self.patch,
            space: self.space.clone(),
        };
        let schema = Arc::new(schema(&meta));
        let ids = StringArray::from_iter_values(self.entries.iter().map(|e| e.chunk_id.as_str()));
        let shards = FixedSizeBinaryArray::try_from_sparse_iter_with_size(
            self.entries
                .iter()
                .map(|e| e.location.map(|l| *l.shard.as_bytes())),
            32,
        )?;
        let rows: UInt32Array = self
            .entries
            .iter()
            .map(|e| e.location.map(|l| l.row))
            .collect();
        let hashes = |f: fn(&Lineage) -> Option<[u8; 32]>| -> BinaryArray {
            self.entries
                .iter()
                .map(|e| e.lineage.as_deref().and_then(f).map(|h| h.to_vec()))
                .collect()
        };
        let texts: StringArray = self
            .entries
            .iter()
            .map(|e| e.lineage.as_ref().and_then(|l| l.text.as_deref()))
            .collect();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(ids),
                Arc::new(shards),
                Arc::new(rows),
                Arc::new(hashes(|l| l.text_hash)),
                Arc::new(hashes(|l| l.source_hash)),
                Arc::new(texts),
            ],
        )?;
        let mut bytes = Vec::new();
        let mut writer = FileWriter::try_new(&mut bytes, &schema)?;
        writer.write(&batch)?;
        writer.finish()?;
        drop(writer);
        store.write_atomic(&path, &bytes)
    }

    /// Fix the staged space on first use; reject a different one afterwards. `holder` names
    /// the existing space in the error (`branch main is`, `staged vectors are`).
    pub(crate) fn check_space(&mut self, space: &Space, holder: &str) -> Result<()> {
        match &self.space {
            None => {
                self.space = Some(space.clone());
                Ok(())
            }
            Some(staged) if staged == space => Ok(()),
            Some(staged) => Err(space_mismatch(holder, staged, space)),
        }
    }

    /// The first change fixes whether the staging is a patch; `what` (`this add`, `rm`) of the
    /// other kind is refused afterwards. On a branch with no commits (`born` false) both kinds
    /// commit the same rows, so there they mix.
    pub(crate) fn check_patch(&mut self, patch: bool, what: &str, born: bool) -> Result<()> {
        let kind = |patch| if patch { "a patch" } else { "a whole set" };
        if self.is_empty() {
            self.patch = patch;
        } else if born && patch != self.patch {
            return Err(Error::MixedStaging(format!(
                "staged changes are {}; {what} is {}",
                kind(self.patch),
                kind(patch)
            )));
        }
        Ok(())
    }

    /// Merge `new` (unique ids, any order) into the index; `new` wins on equal ids.
    pub(crate) fn stage(&mut self, mut new: Vec<Staged>) -> Result<()> {
        new.sort_unstable_by(|a, b| a.chunk_id.cmp(&b.chunk_id));
        if let Some(w) = new.windows(2).find(|w| w[0].chunk_id == w[1].chunk_id) {
            return Err(Error::DuplicateId(w[0].chunk_id.clone()));
        }
        let old = std::mem::take(&mut self.entries);
        let mut merged = Vec::with_capacity(old.len() + new.len());
        let (mut old, mut new) = (old.into_iter().peekable(), new.into_iter().peekable());
        loop {
            let take_new = match (old.peek(), new.peek()) {
                (Some(o), Some(n)) => match o.chunk_id.cmp(&n.chunk_id) {
                    Ordering::Less => false,
                    Ordering::Equal => {
                        old.next();
                        true
                    }
                    Ordering::Greater => true,
                },
                (Some(_), None) => false,
                (None, Some(_)) => true,
                (None, None) => break,
            };
            merged.push(if take_new { new.next() } else { old.next() }.expect("peeked"));
        }
        self.entries = merged;
        Ok(())
    }
}

/// `holder` followed by what `have` is, in the fields where it differs from `other`:
/// `branch main is normalized`, `staged vectors are model m1, 384-d`.
pub(crate) fn space_mismatch(holder: &str, have: &Space, other: &Space) -> Error {
    let mut parts = Vec::new();
    if have.model != other.model {
        parts.push(describe_model(have.model.as_ref()));
    }
    if have.dims != other.dims {
        parts.push(format!("{}-d", have.dims));
    }
    if have.dtype != other.dtype {
        parts.push(have.dtype.clone());
    }
    if have.normalized != other.normalized {
        parts.push(
            if have.normalized {
                "normalized"
            } else {
                "not normalized"
            }
            .into(),
        );
    }
    Error::SpaceMismatch(format!("{holder} {}", parts.join(", ")))
}

/// `model NAME@REV`, or `without a model`.
pub(crate) fn describe_model(model: Option<&Model>) -> String {
    model.map_or_else(|| "without a model".into(), |m| format!("model {m}"))
}
