//! Lineage: one chunk's record in a commit, and the commits where it changed.
//!
//! A lookup decodes only the manifest segment whose key range covers the chunk (found by binary
//! search on `manifest[].first`). History walks first parents and skips a commit when its
//! covering segment is the same object as its parent's, since identical segments hold
//! identical records. A chunk counts as re-embedded only when its vector bytes changed: a new
//! location with the same vector (re-adding unchanged data) isn't a change. Text counts as
//! changed only when `text_hash` does, whether or not the text itself was stored.

use crate::commit::Commit;
use crate::error::{Error, Result};
use crate::id::ObjectId;
use crate::manifest::{self, ManifestEntry, Record};
use crate::object::ObjectKind;
use crate::rev;
use crate::shard::Shard;
use crate::store::Store;

impl Commit {
    /// The segment whose key range would hold `chunk_id` (`None` if it sorts before them all).
    fn covering(&self, chunk_id: &str) -> Option<&ManifestEntry> {
        let after = self
            .manifest
            .partition_point(|e| e.first.as_str() <= chunk_id);
        after.checked_sub(1).map(|i| &self.manifest[i])
    }

    /// `chunk_id`'s record in this commit, decoding a single segment.
    pub fn lookup(&self, store: &Store, chunk_id: &str) -> Result<Option<Record>> {
        let Some(entry) = self.covering(chunk_id) else {
            return Ok(None);
        };
        let mut records = manifest::read_segment(store, entry.id)?;
        Ok(records
            .binary_search_by(|r| r.chunk_id.as_str().cmp(chunk_id))
            .ok()
            .map(|i| records.swap_remove(i)))
    }
}

/// The vector a record points to, read from its (memory-mapped) shard.
pub fn record_vector(store: &Store, record: &Record) -> Result<Vec<f32>> {
    let loc = record.location;
    let shard = Shard::open(store, loc.shard)?;
    let row = loc.row as usize;
    if row >= shard.rows() || shard.ids().value(row) != record.chunk_id {
        return Err(Error::Corrupt {
            path: store.object_path(loc.shard, ObjectKind::Arrow),
            message: format!("row {row} does not hold {:?}", record.chunk_id),
        });
    }
    Ok(shard.vector(row).to_vec())
}

/// How a chunk differs between a commit and its parent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChangeKind {
    Added,
    Deleted,
    /// Still present; at least one of the flags is set.
    Modified {
        vector: bool,
        text: bool,
        source: bool,
    },
}

/// One commit in a chunk's history where the chunk changed.
#[derive(Debug, Clone, PartialEq)]
pub struct ChunkChange {
    pub commit: ObjectId,
    pub kind: ChangeKind,
    /// The record as of this commit (`None` when deleted).
    pub record: Option<Record>,
}

/// Commits from `start` back to the root (first parents) where `chunk_id` was added, deleted,
/// re-embedded or had its text/source hash change, newest first.
pub fn chunk_history(store: &Store, chunk_id: &str, start: ObjectId) -> Result<Vec<ChunkChange>> {
    let mut out = Vec::new();
    let mut log = rev::log(store, start).peekable();
    while let Some(entry) = log.next() {
        let (id, commit) = entry?;
        let parent = match log.peek() {
            Some(Ok((_, p))) => Some(p),
            Some(Err(_)) => return Err(log.next().expect("peeked").unwrap_err()),
            None => None,
        };
        let mine = commit.covering(chunk_id);
        if let (Some(p), Some(m)) = (parent, mine)
            && p.covering(chunk_id).is_some_and(|e| e.id == m.id)
        {
            continue; // same segment object: the chunk can't have changed
        }
        let now = commit.lookup(store, chunk_id)?;
        let before = parent
            .map(|p| p.lookup(store, chunk_id))
            .transpose()?
            .flatten();
        let kind = match (&before, &now) {
            (None, None) => continue,
            (None, Some(_)) => ChangeKind::Added,
            (Some(_), None) => ChangeKind::Deleted,
            (Some(b), Some(n)) => {
                let vector = b.location != n.location && !same_vector(store, b, n)?;
                // The hash, not the stored text: `--store-text` on one side only isn't a change.
                let text = b.text_hash != n.text_hash;
                let source = b.source_hash != n.source_hash;
                if !(vector || text || source) {
                    continue;
                }
                ChangeKind::Modified {
                    vector,
                    text,
                    source,
                }
            }
        };
        out.push(ChunkChange {
            commit: id,
            kind,
            record: now,
        });
    }
    Ok(out)
}

/// Whether two records point to bit-identical vectors.
fn same_vector(store: &Store, a: &Record, b: &Record) -> Result<bool> {
    let (a, b) = (record_vector(store, a)?, record_vector(store, b)?);
    Ok(a.len() == b.len() && a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()))
}
