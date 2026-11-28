//! Commits: canonical JSON objects naming a manifest (Design v1 §2.5).
//!
//! The commit id is the blake3 of its canonical JSON: object keys sorted byte-wise, no
//! whitespace, UTF-8. Canonicalisation is done here, not left to `serde_json`'s map order.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::FORMAT_VERSION;
use crate::error::{Error, Result};
use crate::id::ObjectId;
use crate::index::{Index, Space};
use crate::manifest::{self, ManifestEntry, Record};
use crate::object::ObjectKind;
use crate::refs::Head;
use crate::store::Store;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Chunker {
    pub fingerprint: String,
    #[serde(default)]
    pub config: Value,
}

/// The embedding space plus a fingerprint of it (blake3 of the space's canonical JSON).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommitSpace {
    #[serde(flatten)]
    pub space: Space,
    pub fingerprint: String,
}

impl From<Space> for CommitSpace {
    fn from(space: Space) -> Self {
        let json = canonical_json(&serde_json::to_value(&space).expect("space serializes"));
        Self {
            fingerprint: blake3::hash(json.as_bytes()).to_hex().to_string(),
            space,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Stats {
    pub count: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Commit {
    pub format_version: u32,
    pub parents: Vec<ObjectId>,
    pub message: String,
    pub created_at: String,
    pub space: CommitSpace,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chunker: Option<Chunker>,
    pub manifest: Vec<ManifestEntry>,
    /// Every shard the manifest references, sorted.
    pub shards: Vec<ObjectId>,
    pub stats: Stats,
}

impl Commit {
    pub fn read(store: &Store, id: ObjectId) -> Result<Self> {
        let bytes = store.read(id, ObjectKind::Json)?;
        let commit: Self = serde_json::from_slice(&bytes).map_err(|e| Error::Corrupt {
            path: store.object_path(id, ObjectKind::Json),
            message: format!("bad commit JSON: {e}"),
        })?;
        if commit.format_version != FORMAT_VERSION {
            return Err(Error::UnsupportedFormat {
                found: commit.format_version,
                supported: FORMAT_VERSION,
            });
        }
        Ok(commit)
    }

    /// Canonical bytes (what the id hashes).
    pub fn to_canonical_json(&self) -> String {
        canonical_json(&serde_json::to_value(self).expect("commit serializes"))
    }

    pub fn records(&self, store: &Store) -> Result<Vec<Record>> {
        manifest::read_manifest(store, &self.manifest)
    }
}

#[derive(Debug, Clone, Default)]
pub struct CommitOptions {
    pub message: String,
    pub chunker: Option<Chunker>,
    /// Unix seconds; defaults to now. Fixed in tests for reproducible ids.
    pub created_at: Option<u64>,
}

/// The current branch and the commit it points to (if any).
pub fn branch_tip(store: &Store) -> Result<(String, Option<ObjectId>)> {
    match store.head()? {
        Head::Branch(branch) => {
            let tip = store.read_ref(&branch)?;
            Ok((branch, tip))
        }
        Head::Detached(_) => Err(Error::DetachedHead),
    }
}

/// Commit the staged index onto the current branch.
pub fn commit(store: &Store, opts: &CommitOptions) -> Result<ObjectId> {
    let _lock = store.lock()?;
    let index = Index::load(store)?;
    if index.is_empty() {
        return Err(Error::NothingToCommit);
    }
    let (branch, parent_id) = branch_tip(store)?;
    let parent = parent_id.map(|id| Commit::read(store, id)).transpose()?;

    let space = match (&index.space, &parent) {
        (Some(staged), Some(p)) if *staged != p.space.space => {
            return Err(Error::SpaceMismatch {
                staged: format!("{staged:?}"),
                adding: format!("{:?} (branch {branch})", p.space.space),
            });
        }
        (Some(staged), _) => staged.clone(),
        (None, Some(p)) => p.space.space.clone(),
        (None, None) => return Err(Error::NothingToCommit),
    };

    let base = match (&parent, index.snapshot) {
        (Some(p), false) => p.records(store)?,
        _ => Vec::new(),
    };
    let records = merge(base, &index);

    let ranges = manifest::segment(&records);
    let manifest: Vec<ManifestEntry> = ranges
        .par_iter()
        .map(|r| manifest::write_segment(store, &records[r.clone()]))
        .collect::<Result<_>>()?;
    let mut shards: Vec<ObjectId> = records.iter().map(|r| r.location.shard).collect();
    shards.par_sort_unstable();
    shards.dedup();

    let commit = Commit {
        format_version: FORMAT_VERSION,
        parents: parent_id.into_iter().collect(),
        message: opts.message.clone(),
        created_at: rfc3339(opts.created_at.unwrap_or_else(now_unix)),
        space: space.into(),
        chunker: opts.chunker.clone(),
        manifest,
        shards,
        stats: Stats {
            count: records.len() as u64,
        },
    };
    let id = store.put(ObjectKind::Json, commit.to_canonical_json().as_bytes())?;
    store.write_ref(&branch, id)?;
    Index::default().save(store)?; // clears the index
    tracing::info!(%id, records = records.len(), "committed");
    Ok(id)
}

/// Apply the staged entries to the parent's records (both sorted by `chunk_id`).
fn merge(base: Vec<Record>, index: &Index) -> Vec<Record> {
    let staged = index.entries();
    let mut out = Vec::with_capacity(base.len() + staged.len());
    let mut base = base.into_iter().peekable();
    for s in staged {
        while base.peek().is_some_and(|b| b.chunk_id < s.chunk_id) {
            out.push(base.next().expect("peeked"));
        }
        if base.peek().is_some_and(|b| b.chunk_id == s.chunk_id) {
            base.next(); // replaced or deleted
        }
        if let Some(location) = s.location {
            out.push(Record::new(s.chunk_id.clone(), location));
        }
    }
    out.extend(base);
    out
}

/// JSON with object keys sorted byte-wise and no whitespace.
pub fn canonical_json(value: &Value) -> String {
    fn write(v: &Value, out: &mut String) {
        match v {
            Value::Object(map) => {
                let mut keys: Vec<&String> = map.keys().collect();
                keys.sort_unstable();
                out.push('{');
                for (i, k) in keys.into_iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push_str(&serde_json::to_string(k).expect("string serializes"));
                    out.push(':');
                    write(&map[k], out);
                }
                out.push('}');
            }
            Value::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write(item, out);
                }
                out.push(']');
            }
            scalar => out.push_str(&serde_json::to_string(scalar).expect("scalar serializes")),
        }
    }
    let mut out = String::new();
    write(value, &mut out);
    out
}

fn now_unix() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// `YYYY-MM-DDTHH:MM:SSZ` from Unix seconds (civil-from-days, H. Hinnant).
pub fn rfc3339(secs: u64) -> String {
    let (days, rem) = ((secs / 86_400) as i64, secs % 86_400);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        rem / 3_600,
        rem % 3_600 / 60,
        rem % 60
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfc3339_known_dates() {
        assert_eq!(rfc3339(0), "1970-01-01T00:00:00Z");
        assert_eq!(rfc3339(951_782_400), "2000-02-29T00:00:00Z");
        assert_eq!(rfc3339(1_700_000_000), "2023-11-14T22:13:20Z");
    }

    #[test]
    fn canonical_json_sorts_keys_and_strips_whitespace() {
        let v: Value =
            serde_json::from_str(r#"{ "b": [1, {"z": 0, "a": "é"}], "a": null }"#).unwrap();
        assert_eq!(canonical_json(&v), r#"{"a":null,"b":[1,{"a":"é","z":0}]}"#);
    }
}
