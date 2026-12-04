//! Commits: canonical JSON objects naming a manifest (Design v1 §2.5).
//!
//! The commit id is the blake3 of its canonical JSON: object keys sorted byte-wise, no
//! whitespace, UTF-8. Canonicalisation is done here, not left to `serde_json`'s map order.

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::fs::File;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tracing::debug_span;

use crate::FORMAT_VERSION;
use crate::error::{Error, IoContext, Result};
use crate::id::ObjectId;
use crate::index::{Index, Location, Space, Staged, space_mismatch};
use crate::ingest::read_exact_at;
use crate::manifest::{self, ManifestEntry, Record};
use crate::object::ObjectKind;
use crate::refs::Head;
use crate::shard::Shard;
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
    let index = debug_span!("load_index").in_scope(|| Index::load(store))?;
    if index.is_empty() {
        return Err(Error::NothingToCommit);
    }
    let (branch, parent_id) = branch_tip(store)?;
    let parent = parent_id.map(|id| Commit::read(store, id)).transpose()?;

    let space = match (&index.space, &parent) {
        (Some(staged), Some(p)) if *staged != p.space.space => {
            return Err(space_mismatch(
                &format!("branch {branch} is"),
                &p.space.space,
                staged,
            ));
        }
        (Some(staged), _) => staged.clone(),
        (None, Some(p)) => p.space.space.clone(),
        (None, None) => return Err(Error::NothingToCommit),
    };

    let snapshot = index.snapshot;
    let mut staged = index.into_entries();
    let (manifest, shards) = match &parent {
        Some(p) if !snapshot && !p.manifest.is_empty() => incremental(store, p, staged)?,
        Some(p) => {
            let mut pairs = Vec::new();
            replaced(&p.records(store)?, &mut staged, &mut pairs);
            keep_identical(store, pairs)?;
            full(store, merge(Vec::new(), staged))?
        }
        None => full(store, merge(Vec::new(), staged))?,
    };
    let count = manifest.iter().map(|m| m.count).sum::<u64>();

    let commit = Commit {
        format_version: FORMAT_VERSION,
        parents: parent_id.into_iter().collect(),
        message: opts.message.clone(),
        created_at: rfc3339(opts.created_at.unwrap_or_else(now_unix)),
        space: space.into(),
        chunker: opts.chunker.clone(),
        manifest,
        shards,
        stats: Stats { count },
    };
    let id = store.put(ObjectKind::Json, commit.to_canonical_json().as_bytes())?;
    store.write_ref(&branch, id)?;
    debug_span!("clear_index").in_scope(|| Index::default().save(store))?;
    tracing::info!(%id, records = count, "committed");
    Ok(id)
}

/// Segment and write all `records`; returns the manifest and the sorted shard list.
#[tracing::instrument(level = "debug", skip_all, fields(records = records.len()))]
fn full(store: &Store, records: Vec<Record>) -> Result<(Vec<ManifestEntry>, Vec<ObjectId>)> {
    let manifest = manifest::segment(&records)
        .par_iter()
        .map(|r| manifest::write_segment(store, &records[r.clone()]))
        .collect::<Result<_>>()?;
    Ok((manifest, sorted_shards(&records)))
}

/// Distinct shards of `records`, sorted (few shards, many rows: a set beats a full sort).
fn sorted_shards(records: &[Record]) -> Vec<ObjectId> {
    let set: HashSet<ObjectId> = records
        .par_chunks(65_536)
        .map(|c| c.iter().map(|r| r.location.shard).collect::<HashSet<_>>())
        .reduce(HashSet::new, |mut a, b| {
            a.extend(b);
            a
        });
    let mut shards: Vec<ObjectId> = set.into_iter().collect();
    shards.sort_unstable();
    shards
}

/// Apply `staged` to the parent's manifest, decoding only the segments it touches.
///
/// Parent segments with no staged ids are reused as-is. A touched segment is merged and
/// re-segmented; if the new boundaries don't line up with the end of the original segment,
/// the following segments are pulled in until they do. Once aligned, the rest of the stream
/// segments exactly as before, so the result equals a full re-segmentation.
#[tracing::instrument(level = "debug", skip_all, fields(staged = staged.len()))]
fn incremental(
    store: &Store,
    parent: &Commit,
    staged: Vec<Staged>,
) -> Result<(Vec<ManifestEntry>, Vec<ObjectId>)> {
    enum Slot {
        Reused(ManifestEntry),
        New(usize), // index into `fresh`
    }
    let segs = &parent.manifest;

    // Split the staged entries by the parent segment whose key range holds them.
    let mut staged = staged.into_iter().peekable();
    let mut per_seg: Vec<Vec<Staged>> = segs
        .iter()
        .enumerate()
        .map(|(j, _)| {
            let upper = segs.get(j + 1).map(|s| s.first.as_str());
            let mut mine = Vec::new();
            while let Some(s) = staged.next_if(|s| upper.is_none_or(|u| s.chunk_id.as_str() < u)) {
                mine.push(s);
            }
            mine
        })
        .collect();

    // Decode the touched segments in parallel up front; spill-over ones are read on demand.
    let touched = per_seg.iter().filter(|m| !m.is_empty()).count();
    let mut decoded: Vec<Option<Vec<Record>>> = debug_span!("decode", touched, of = segs.len())
        .in_scope(|| {
            segs.par_iter()
                .zip(per_seg.par_iter())
                .map(|(seg, mine)| {
                    (!mine.is_empty())
                        .then(|| manifest::read_segment(store, seg.id))
                        .transpose()
                })
                .collect::<Result<_>>()
        })?;
    let mut pairs = Vec::new();
    for (mine, old) in per_seg.iter_mut().zip(&decoded) {
        if let Some(old) = old {
            replaced(old, mine, &mut pairs);
        }
    }
    keep_identical(store, pairs)?;

    let merging = debug_span!("merge").entered();
    let mut slots: Vec<Slot> = Vec::with_capacity(segs.len() + 1);
    let mut fresh: Vec<Vec<Record>> = Vec::new(); // new segments, written in parallel below
    let mut reused: Vec<ObjectId> = Vec::new();
    let mut rewritten_old: HashSet<ObjectId> = HashSet::new(); // shards of decoded segments
    let mut pending: Vec<Record> = Vec::new();
    for (j, seg) in segs.iter().enumerate() {
        let mine = std::mem::take(&mut per_seg[j]);
        if mine.is_empty() && pending.is_empty() {
            slots.push(Slot::Reused(seg.clone()));
            reused.push(seg.id);
            continue;
        }
        let old = match decoded[j].take() {
            Some(old) => old,
            None => manifest::read_segment(store, seg.id)?,
        };
        add_shards(&mut rewritten_old, &old);
        pending.extend(merge(old, mine));
        let (closed, tail) = manifest::segment_open(&pending);
        let open = pending.split_off(tail);
        let mut closed_part = std::mem::replace(&mut pending, open);
        // `closed` ranges tile 0..tail; cut them off from the back.
        let mut chunks: Vec<Vec<Record>> = closed
            .iter()
            .rev()
            .map(|r| closed_part.split_off(r.start))
            .collect();
        chunks.reverse();
        for chunk in chunks {
            slots.push(Slot::New(fresh.len()));
            fresh.push(chunk);
        }
    }
    if !pending.is_empty() {
        slots.push(Slot::New(fresh.len()));
        fresh.push(pending);
    }
    drop(merging);

    let mut written: HashSet<ObjectId> = HashSet::new();
    for recs in &fresh {
        add_shards(&mut written, recs);
    }
    let entries: Vec<ManifestEntry> = debug_span!("write_segments", segments = fresh.len())
        .in_scope(|| {
            fresh
                .par_iter()
                .map(|recs| manifest::write_segment(store, recs))
                .collect::<Result<_>>()
        })?;
    let out: Vec<ManifestEntry> = slots
        .into_iter()
        .map(|slot| match slot {
            Slot::Reused(entry) => entry,
            Slot::New(i) => entries[i].clone(),
        })
        .collect();

    // A parent shard can only drop out if a rewritten segment referenced it; keep it if a
    // reused segment still does.
    let _shards = debug_span!("shard_list").entered();
    let candidates: HashSet<ObjectId> = rewritten_old.difference(&written).copied().collect();
    let mut still_used: HashSet<ObjectId> = HashSet::new();
    if !candidates.is_empty() {
        for id in reused {
            let shards = manifest::segment_shards(store, id)?;
            still_used.extend(shards.intersection(&candidates).copied());
            if still_used.len() == candidates.len() {
                break;
            }
        }
    }
    let mut shards: Vec<ObjectId> = parent
        .shards
        .iter()
        .copied()
        .filter(|s| !candidates.contains(s) || still_used.contains(s))
        .chain(written)
        .collect();
    shards.sort_unstable();
    shards.dedup();
    Ok((out, shards))
}

/// Add the shards `records` use to `set`. Neighbouring records mostly share a shard, so only
/// a change of shard is hashed (10M inserts would cost ~0.3 s).
fn add_shards(set: &mut HashSet<ObjectId>, records: &[Record]) {
    let mut last = None;
    for r in records {
        if last != Some(r.location.shard) {
            last = Some(r.location.shard);
            set.insert(r.location.shard);
        }
    }
}

/// Collect the staged adds that replace a `base` record at another location, as (staged
/// location, base location). Both lists are sorted by `chunk_id`.
fn replaced<'a>(
    base: &[Record],
    staged: &'a mut [Staged],
    out: &mut Vec<(&'a mut Location, Location)>,
) {
    let mut base = base.iter().peekable();
    for s in staged {
        while base.next_if(|b| b.chunk_id < s.chunk_id).is_some() {}
        if let (Some(b), Some(location)) = (base.peek(), s.location.as_mut())
            && b.chunk_id == s.chunk_id
            && b.location != *location
        {
            out.push((location, b.location));
        }
    }
}

/// Re-adding a chunk with identical vector bytes keeps its old location, so an unchanged
/// re-add stores nothing new: the fresh shard's copy goes unreferenced (`gc` removes it once no
/// row of that shard is used). Lineage still comes from the add.
#[tracing::instrument(level = "debug", skip_all, fields(pairs = pairs.len()))]
fn keep_identical(store: &Store, pairs: Vec<(&mut Location, Location)>) -> Result<()> {
    if pairs.is_empty() {
        return Ok(());
    }
    // Where each shard's vectors start (opening maps only the footer; no vector is touched).
    let ids: HashSet<ObjectId> = pairs.iter().flat_map(|(n, o)| [n.shard, o.shard]).collect();
    let layout: HashMap<ObjectId, (u64, usize, usize)> = ids
        .into_par_iter()
        .map(|id| {
            let s = Shard::open(store, id)?;
            Ok((id, (s.data_offset(), s.rows(), s.dims() * 4)))
        })
        .collect::<Result<_>>()?;
    // Read the two vectors of each pair with positioned reads: faulting thousands of scattered
    // mapped pages in is serialized per process on Windows (~2.2 s for 100k pairs at 10M, at
    // any thread count). Each worker keeps its own handles; reads on a shared one queue.
    let read = |files: &mut HashMap<ObjectId, File>, loc: Location, buf: &mut Vec<u8>| {
        let path = store.object_path(loc.shard, ObjectKind::Arrow);
        let (offset, rows, row_bytes) = layout[&loc.shard];
        if loc.row as usize >= rows {
            return Err(Error::Corrupt {
                path,
                message: format!("no row {}", loc.row),
            });
        }
        let file = match files.entry(loc.shard) {
            Entry::Occupied(f) => f.into_mut(),
            Entry::Vacant(v) => v.insert(File::open(&path).at(&path)?),
        };
        buf.resize(row_bytes, 0);
        read_exact_at(file, buf, offset + (loc.row as usize * row_bytes) as u64).at(&path)
    };
    pairs.into_par_iter().try_for_each_init(
        || (HashMap::new(), Vec::new(), Vec::new()),
        |(files, x, y), (new, old)| {
            read(files, *new, x)?;
            read(files, old, y)?;
            if x == y {
                *new = old;
            }
            Ok(())
        },
    )
}

/// Apply staged entries to records (both sorted by `chunk_id`), moving strings, not cloning.
fn merge(base: Vec<Record>, staged: Vec<Staged>) -> Vec<Record> {
    let mut out = Vec::with_capacity(base.len() + staged.len());
    let mut base = base.into_iter().peekable();
    for s in staged {
        while let Some(b) = base.next_if(|b| b.chunk_id < s.chunk_id) {
            out.push(b);
        }
        base.next_if(|b| b.chunk_id == s.chunk_id); // replaced or deleted
        if let Some(location) = s.location {
            let l = s.lineage.map(|l| *l).unwrap_or_default();
            out.push(Record {
                chunk_id: s.chunk_id,
                location,
                text_hash: l.text_hash,
                source_hash: l.source_hash,
                text: l.text,
            });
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

pub(crate) fn now_unix() -> u64 {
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
