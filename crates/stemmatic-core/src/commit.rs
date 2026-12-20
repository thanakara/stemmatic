//! Commits: canonical JSON objects naming a manifest (Design v1 §2.5).
//!
//! The commit id is the blake3 of its canonical JSON: object keys sorted byte-wise, no
//! whitespace, UTF-8. Canonicalisation is done here, not left to `serde_json`'s map order.

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::ops::Range;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tracing::debug_span;

use crate::FORMAT_VERSION;
use crate::error::{Error, IoContext, Result};
use crate::id::ObjectId;
use crate::index::{Index, Lineage, Location, Space, Staged, space_mismatch};
use crate::ingest::read_exact_at;
use crate::manifest::{self, ManifestEntry, Record, Rows, SEG_MAX, SEG_MIN, Segment};
use crate::object::ObjectKind;
use crate::read::corrupt_shard;
use crate::refs::Head;
use crate::shard::{self, Shard};
use crate::store::Store;

/// A chunker fingerprint, as earlier versions recorded it. Read only: `commit` no longer
/// writes one (row hashes already show what chunking changed).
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
    /// Only in commits made by earlier versions; promote and rollback carry it over.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chunker: Option<Chunker>,
    pub manifest: Vec<ManifestEntry>,
    /// Every shard the manifest references, sorted.
    pub shards: Vec<ObjectId>,
    pub stats: Stats,
}

impl Commit {
    /// Read commit `id`, after checking its bytes hash to `id`: a damaged commit is an error, not
    /// wrong rows or a history that loops (a commit can't name itself as an ancestor).
    pub fn read(store: &Store, id: ObjectId) -> Result<Self> {
        let bytes = store.read(id, ObjectKind::Json)?;
        let corrupt = |message: String| Error::Corrupt {
            path: store.object_path(id, ObjectKind::Json),
            message,
        };
        if ObjectId::of(&bytes) != id {
            return Err(corrupt("bytes don't match the commit id".into()));
        }
        let commit: Self =
            serde_json::from_slice(&bytes).map_err(|e| corrupt(format!("bad commit JSON: {e}")))?;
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

/// git's default cleanup: trailing whitespace off every line (a CRLF's `\r` too), and no
/// leading or trailing blank lines. A message with nothing left is refused.
pub(crate) fn clean_message(message: &str) -> Result<String> {
    let lines: Vec<&str> = message.lines().map(str::trim_end).collect();
    let start = lines.iter().position(|l| !l.is_empty());
    let end = lines.iter().rposition(|l| !l.is_empty());
    match (start, end) {
        (Some(start), Some(end)) => Ok(lines[start..=end].join("\n")),
        _ => Err(Error::EmptyMessage),
    }
}

/// Commit the staged index onto the current branch.
pub fn commit(store: &Store, opts: &CommitOptions) -> Result<ObjectId> {
    let message = clean_message(&opts.message)?;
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

    let patch = index.patch;
    let mut staged = index.into_entries();
    let (manifest, shards) = match &parent {
        Some(p) if patch && !p.manifest.is_empty() => incremental(store, p, staged)?,
        // A whole set (or an empty parent) keeps no parent row: the adds are all there is.
        parent => {
            if let Some(p) = parent {
                let mut pairs = Vec::new();
                let base = p.records(store)?;
                let base_iter = base.iter().map(|r| (r.chunk_id.as_str(), r.location));
                replaced(base_iter, &mut staged, &mut pairs);
                keep_identical(store, pairs)?;
            }
            let kept = parent.as_ref().map_or(&[][..], |p| &p.shards[..]);
            compact(store, kept, staged.iter_mut().collect())?;
            full(store, added_records(staged))?
        }
    };
    let count = manifest.iter().map(|m| m.count).sum::<u64>();

    let commit = Commit {
        format_version: FORMAT_VERSION,
        parents: parent_id.into_iter().collect(),
        message,
        created_at: rfc3339(opts.created_at.unwrap_or_else(now_unix)),
        space: space.into(),
        chunker: None,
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

/// A row of a [`Part`]: a row of the parent segment, or a staged add.
#[derive(Clone, Copy)]
enum Src {
    Old(u32),
    New(u32),
}

/// A parent segment with the staged entries applied, read in place: the merged row order and
/// whether each row may close a segment. No record is built.
struct Part {
    old: Segment,
    mine: Vec<Staged>,
    order: Vec<Src>,
    boundary: Vec<bool>,
}

impl Part {
    fn new(old: Segment, mine: Vec<Staged>) -> Self {
        let n = old.len();
        let mut order = Vec::with_capacity(n + mine.len());
        let mut b = 0;
        for (k, s) in mine.iter().enumerate() {
            while b < n && old.chunk_id(b) < s.chunk_id.as_str() {
                order.push(Src::Old(b as u32));
                b += 1;
            }
            if b < n && old.chunk_id(b) == s.chunk_id {
                b += 1; // replaced or deleted
            }
            if s.location.is_some() {
                order.push(Src::New(k as u32));
            }
        }
        order.extend((b..n).map(|i| Src::Old(i as u32)));
        let mut part = Self {
            old,
            mine,
            order,
            boundary: Vec::new(),
        };
        part.boundary = (0..part.order.len())
            .map(|i| manifest::is_boundary(part.chunk_id(i)))
            .collect();
        part
    }

    fn len(&self) -> usize {
        self.order.len()
    }

    fn lineage(&self, k: u32) -> Option<&Lineage> {
        self.mine[k as usize].lineage.as_deref()
    }
}

impl Rows for Part {
    fn chunk_id(&self, i: usize) -> &str {
        match self.order[i] {
            Src::Old(r) => self.old.chunk_id(r as usize),
            Src::New(k) => &self.mine[k as usize].chunk_id,
        }
    }
    fn location(&self, i: usize) -> Location {
        match self.order[i] {
            Src::Old(r) => self.old.location(r as usize),
            Src::New(k) => self.mine[k as usize].location.expect("adds only"),
        }
    }
    fn text_hash(&self, i: usize) -> Option<&[u8; 32]> {
        match self.order[i] {
            Src::Old(r) => self.old.text_hash(r as usize),
            Src::New(k) => self.lineage(k)?.text_hash.as_ref(),
        }
    }
    fn source_hash(&self, i: usize) -> Option<&[u8; 32]> {
        match self.order[i] {
            Src::Old(r) => self.old.source_hash(r as usize),
            Src::New(k) => self.lineage(k)?.source_hash.as_ref(),
        }
    }
    fn text(&self, i: usize) -> Option<&str> {
        match self.order[i] {
            Src::Old(r) => self.old.text(r as usize),
            Src::New(k) => self.lineage(k)?.text.as_deref(),
        }
    }
}

/// Apply `staged` to the parent's manifest, decoding only the segments it touches.
///
/// Parent segments with no staged ids are reused as-is. Touched segments are merged in
/// parallel, then one pass over their boundary flags re-cuts them; if a cut doesn't line up
/// with the end of a parent segment, the following segments are pulled in until one does.
/// Once aligned, the rest of the stream segments exactly as before, so the result equals a
/// full re-segmentation. New segments are written in parallel from slices of the parts.
#[tracing::instrument(level = "debug", skip_all, fields(staged = staged.len()))]
fn incremental(
    store: &Store,
    parent: &Commit,
    staged: Vec<Staged>,
) -> Result<(Vec<ManifestEntry>, Vec<ObjectId>)> {
    /// A new segment is one or more (part, record range) pieces, in order.
    type Pieces = Vec<(usize, Range<usize>)>;
    enum Slot {
        Reused(ManifestEntry),
        New(Pieces),
    }
    let segs = &parent.manifest;

    // Split the staged entries by the parent segment whose key range holds them.
    let mut staged = staged.into_iter().peekable();
    let mut per_seg: Vec<Vec<Staged>> = (0..segs.len())
        .map(|j| {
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
    let decoded: Vec<Option<Segment>> =
        debug_span!("decode", touched, of = segs.len()).in_scope(|| {
            segs.par_iter()
                .zip(per_seg.par_iter())
                .map(|(seg, mine)| {
                    (!mine.is_empty())
                        .then(|| Segment::read(store, seg.id))
                        .transpose()
                })
                .collect::<Result<_>>()
        })?;
    let pairs: Vec<_> = per_seg
        .par_iter_mut()
        .zip(decoded.par_iter())
        .flat_map_iter(|(mine, old)| {
            let mut pairs = Vec::new();
            if let Some(old) = old {
                let base = (0..old.len()).map(|i| (old.chunk_id(i), old.location(i)));
                replaced(base, mine, &mut pairs);
            }
            pairs
        })
        .collect();
    keep_identical(store, pairs)?;
    compact(
        store,
        &parent.shards,
        per_seg.iter_mut().flatten().collect(),
    )?;

    let merging = debug_span!("merge").entered();
    let mut parts: Vec<Option<Part>> = decoded
        .into_par_iter()
        .zip(per_seg.into_par_iter())
        .map(|(old, mine)| old.map(|old| Part::new(old, mine)))
        .collect();
    // Re-cut with the boundary rule; `len` counts the records of the open segment.
    let mut slots: Vec<Slot> = Vec::with_capacity(segs.len() + 1);
    let mut open: Pieces = Vec::new();
    let mut len = 0;
    for (j, seg) in segs.iter().enumerate() {
        let part = match &mut parts[j] {
            Some(part) => part,
            None if len == 0 => {
                slots.push(Slot::Reused(seg.clone()));
                continue;
            }
            // The open segment runs on into an untouched one: pull it in.
            spill => spill.insert(Part::new(Segment::read(store, seg.id)?, Vec::new())),
        };
        let mut start = 0;
        for (i, &boundary) in part.boundary.iter().enumerate() {
            len += 1;
            if len >= SEG_MAX || (len >= SEG_MIN && boundary) {
                open.push((j, start..i + 1));
                slots.push(Slot::New(std::mem::take(&mut open)));
                (start, len) = (i + 1, 0);
            }
        }
        if start < part.len() {
            open.push((j, start..part.len()));
        }
    }
    if !open.is_empty() {
        slots.push(Slot::New(open));
    }
    drop(merging);

    let piece = |(j, r): &(usize, Range<usize>)| {
        (parts[*j].as_ref().expect("cut parts are merged"), r.clone())
    };
    let fresh: Vec<Vec<(&Part, Range<usize>)>> = slots
        .iter()
        .filter_map(|s| match s {
            Slot::New(pieces) => Some(pieces.iter().map(piece).collect()),
            Slot::Reused(_) => None,
        })
        .collect();
    let (entries, written): (Vec<ManifestEntry>, Vec<Vec<ObjectId>>) =
        debug_span!("write_segments", segments = fresh.len()).in_scope(|| {
            fresh
                .par_iter()
                .map(|pieces| manifest::write_segment_parts(store, pieces))
                .collect::<Result<Vec<_>>>()
                .map(|v| v.into_iter().unzip())
        })?;
    let written: HashSet<ObjectId> = written.into_iter().flatten().collect();
    drop(fresh);
    let rewritten_old: HashSet<ObjectId> = parts
        .iter()
        .flatten()
        .flat_map(|p| p.old.shards().iter().copied())
        .collect();
    drop(parts);

    let mut reused: Vec<ObjectId> = Vec::new();
    let mut entries = entries.into_iter();
    let out: Vec<ManifestEntry> = slots
        .into_iter()
        .map(|slot| match slot {
            Slot::Reused(entry) => {
                reused.push(entry.id);
                entry
            }
            Slot::New(_) => entries.next().expect("one entry per new segment"),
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

/// Collect the staged adds that replace a `base` record at another location, as (staged
/// location, base location). `base` yields (chunk_id, location); both are sorted by `chunk_id`.
fn replaced<'a, 'b>(
    base: impl Iterator<Item = (&'b str, Location)>,
    staged: &'a mut [Staged],
    out: &mut Vec<(&'a mut Location, Location)>,
) {
    let mut base = base.peekable();
    for s in staged {
        while base.next_if(|(id, _)| *id < s.chunk_id.as_str()).is_some() {}
        if let (Some(&(id, old)), Some(location)) = (base.peek(), s.location.as_mut())
            && id == s.chunk_id
            && old != *location
        {
            out.push((location, old));
        }
    }
}

/// Re-adding a chunk with identical vector bytes keeps its old location, so an unchanged
/// re-add stores nothing new: the fresh shard's copy goes unreferenced (`gc` removes it once no
/// row of that shard is used). Lineage still comes from the add.
#[tracing::instrument(level = "debug", skip_all, fields(pairs = pairs.len()))]
fn keep_identical(store: &Store, mut pairs: Vec<(&mut Location, Location)>) -> Result<()> {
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
    // any thread count). Each chunk of pairs keeps its own handles (reads on a shared one
    // queue); opening files is slow on Windows, so chunks are few and large.
    let read = |files: &mut HashMap<ObjectId, File>, loc: Location, buf: &mut Vec<u8>| {
        let path = || store.object_path(loc.shard, ObjectKind::Arrow);
        let (offset, rows, row_bytes) = layout[&loc.shard];
        if loc.row as usize >= rows {
            return Err(corrupt_shard(
                store,
                loc.shard,
                format!("no row {}", loc.row),
            ));
        }
        let file = match files.entry(loc.shard) {
            Entry::Occupied(f) => f.into_mut(),
            Entry::Vacant(v) => v.insert(store.open_object(loc.shard, ObjectKind::Arrow)?),
        };
        buf.resize(row_bytes, 0);
        match read_exact_at(file, buf, offset + (loc.row as usize * row_bytes) as u64) {
            Ok(()) => Ok(()),
            Err(e) => Err(e).at(&path()),
        }
    };
    let chunk = pairs.len().div_ceil(4 * rayon::current_num_threads());
    pairs.par_chunks_mut(chunk).try_for_each(|chunk| {
        let (mut files, mut x, mut y) = (HashMap::new(), Vec::new(), Vec::new());
        for (new, old) in chunk {
            read(&mut files, **new, &mut x)?;
            read(&mut files, *old, &mut y)?;
            if x == y {
                **new = *old;
            }
        }
        Ok(())
    })
}

/// Rewrite each staged shard that has dead rows with its live rows only, in their order, and
/// move the staged locations to the new shard. A row dies when an identical re-add kept the
/// parent's copy, or a later add or rm in the same staging replaced it; without this, push
/// would upload the dead rows and gc could never free them. Shards in `kept` (the parent's)
/// are left alone, and a staged shard with no live row is simply no longer referenced: gc
/// removes the old shards.
#[tracing::instrument(level = "debug", skip_all)]
fn compact(store: &Store, kept: &[ObjectId], mut staged: Vec<&mut Staged>) -> Result<()> {
    // Live rows per shard; staged rows of one shard mostly come in runs, so count runs.
    let live = staged
        .par_chunks(65_536)
        .map(|chunk| {
            let mut live: HashMap<ObjectId, usize> = HashMap::new();
            let mut run: Option<(ObjectId, usize)> = None;
            for loc in chunk.iter().filter_map(|s| s.location) {
                match &mut run {
                    Some((shard, n)) if *shard == loc.shard => *n += 1,
                    run => {
                        if let Some((shard, n)) = run.replace((loc.shard, 1)) {
                            *live.entry(shard).or_default() += n;
                        }
                    }
                }
            }
            if let Some((shard, n)) = run {
                *live.entry(shard).or_default() += n;
            }
            live
        })
        .reduce(HashMap::new, |mut a, b| {
            for (shard, n) in b {
                *a.entry(shard).or_default() += n;
            }
            a
        });
    let partly_dead: HashMap<ObjectId, Shard> = live
        .into_par_iter()
        .filter(|(id, _)| kept.binary_search(id).is_err())
        .filter_map(|(id, n)| match Shard::open(store, id) {
            Ok(shard) => (n < shard.rows()).then_some(Ok((id, shard))),
            Err(e) => Some(Err(e)),
        })
        .collect::<Result<_>>()?;
    if partly_dead.is_empty() {
        return Ok(());
    }

    // The live (row, staged index) pairs of each partly dead shard, in row order.
    let mut rows: HashMap<ObjectId, Vec<(u32, usize)>> = HashMap::new();
    for (i, s) in staged.iter().enumerate() {
        if let Some(loc) = s.location
            && partly_dead.contains_key(&loc.shard)
        {
            rows.entry(loc.shard).or_default().push((loc.row, i));
        }
    }
    let moved: Vec<(ObjectId, Vec<(u32, usize)>)> = rows
        .into_par_iter()
        .map(|(id, mut rows)| {
            rows.sort_unstable();
            let shard = &partly_dead[&id];
            let ids: Vec<&str> = rows
                .iter()
                .map(|&(_, i)| staged[i].chunk_id.as_str())
                .collect();
            let values = read_rows(store, id, shard, rows.iter().map(|&(row, _)| row))?;
            let new = shard::write_values(store, &ids, values.into(), shard.dims())?;
            Ok((new, rows))
        })
        .collect::<Result<_>>()?;
    for (new, rows) in moved {
        for (row, (_, i)) in rows.into_iter().enumerate() {
            staged[i].location = Some(Location {
                shard: new,
                row: row as u32,
            });
        }
    }
    Ok(())
}

/// The vectors of `rows` (ascending) of `shard`, one positioned read per run of consecutive rows.
fn read_rows(
    store: &Store,
    id: ObjectId,
    shard: &Shard,
    rows: impl ExactSizeIterator<Item = u32>,
) -> Result<Vec<f32>> {
    let path = store.object_path(id, ObjectKind::Arrow);
    let file = store.open_object(id, ObjectKind::Arrow)?;
    let row_bytes = shard.dims() * 4;
    let mut values = vec![0f32; rows.len() * shard.dims()];
    // SAFETY: a byte view of the f32 buffer; any bytes are a valid f32. Shards store
    // little-endian f32, as `Shard::vectors` already assumes.
    let bytes = unsafe {
        std::slice::from_raw_parts_mut(values.as_mut_ptr().cast::<u8>(), values.len() * 4)
    };
    let mut rows = rows.peekable();
    let mut at = 0;
    while let Some(first) = rows.next() {
        let mut n = 1;
        while rows.next_if_eq(&(first + n)).is_some() {
            n += 1;
        }
        if (first + n) as usize > shard.rows() {
            return Err(corrupt_shard(
                store,
                id,
                format!("no row {}", first + n - 1),
            ));
        }
        let len = n as usize * row_bytes;
        let offset = shard.data_offset() + first as u64 * row_bytes as u64;
        read_exact_at(&file, &mut bytes[at..at + len], offset).at(&path)?;
        at += len;
    }
    Ok(values)
}

/// The staged adds as records (deletes dropped), moving strings, not cloning.
fn added_records(staged: Vec<Staged>) -> Vec<Record> {
    let mut out = Vec::with_capacity(staged.len());
    for s in staged {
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
