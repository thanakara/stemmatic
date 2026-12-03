//! `plan` (what to re-embed) and `status` (what is staged, and where the branch stands).
//!
//! `plan` compares a candidate chunk set (ids plus text/source hashes, no vectors) with a
//! commit. qvr stays out of chunking, so the caller runs their chunker and hands over the
//! result. A chunk is new (id not in the commit), deleted (in the commit, not in the input) or
//! stale (in both, but a hash differs or is known on one side only). If the model or chunker
//! fingerprint changed (both sides known and different), every kept chunk is stale; so it is
//! when the input lacks a hash kind the commit records, and `all_stale` then says which.

use std::collections::{HashSet, VecDeque};

use crate::commit::Commit;
use crate::error::{Error, Result};
use crate::id::ObjectId;
use crate::index::{Index, Lineage, Model, Space};
use crate::manifest;
use crate::refs::Head;
use crate::store::Store;

#[derive(Debug, Clone, Default)]
pub struct PlanOptions {
    /// The model the chunks will be embedded with.
    pub model: Option<Model>,
    /// Fingerprint of the chunker that produced them.
    pub chunker_fp: Option<String>,
}

/// A lineage hash `plan` compares.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HashKind {
    Text,
    Source,
}

impl HashKind {
    /// The column name: `text_hash` or `source_hash`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Text => "text_hash",
            Self::Source => "source_hash",
        }
    }
}

/// Why every chunk is stale.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StaleAll {
    Model {
        was: Model,
        now: Model,
    },
    Chunker {
        was: String,
        now: String,
    },
    /// The input has no hash of this kind at all, but the commit records one. A missing hash
    /// never counts as unchanged, so every kept chunk is stale (e.g. a pipeline that stopped
    /// emitting `source_hash`).
    MissingHash(HashKind),
}

/// What to re-embed: ids sorted in each list.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Plan {
    /// The commit compared against (`None` on an unborn branch: everything is new).
    pub commit: Option<ObjectId>,
    pub new: Vec<String>,
    pub stale: Vec<String>,
    pub deleted: Vec<String>,
    pub unchanged: usize,
    pub all_stale: Option<StaleAll>,
}

/// Plan against `at` (`None`: nothing committed yet). `lineage` is empty or one entry per id;
/// text without a hash is hashed exactly as `add` does.
pub fn plan(
    store: &Store,
    at: Option<ObjectId>,
    ids: Vec<String>,
    mut lineage: Vec<Lineage>,
    opts: &PlanOptions,
) -> Result<Plan> {
    if !lineage.is_empty() && lineage.len() != ids.len() {
        return Err(Error::InvalidInput(format!(
            "{} lineage entries for {} ids",
            lineage.len(),
            ids.len()
        )));
    }
    lineage.resize(ids.len(), Lineage::default());
    let mut input: Vec<(String, Lineage)> = ids
        .into_iter()
        .zip(lineage)
        .map(|(id, mut l)| {
            l.fill_text_hash();
            (id, l)
        })
        .collect();
    input.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    if let Some(w) = input.windows(2).find(|w| w[0].0 == w[1].0) {
        return Err(Error::DuplicateId(w[0].0.clone()));
    }

    let mut out = Plan {
        commit: at,
        ..Plan::default()
    };
    let Some(at) = at else {
        out.new = input.into_iter().map(|(id, _)| id).collect();
        return Ok(out);
    };
    let commit = Commit::read(store, at)?;
    out.all_stale = stale_all(&commit, opts);
    let input_has = [
        input.iter().any(|(_, l)| l.text_hash.is_some()),
        input.iter().any(|(_, l)| l.source_hash.is_some()),
    ];
    let mut kept_has = [false; 2]; // the commit records the kind for some kept chunk

    let mut records = commit.records(store)?.into_iter().peekable();
    for (id, l) in input {
        while let Some(r) = records.next_if(|r| r.chunk_id < id) {
            out.deleted.push(r.chunk_id);
        }
        match records.next_if(|r| r.chunk_id == id) {
            None => out.new.push(id),
            Some(r) => {
                kept_has[0] |= r.text_hash.is_some();
                kept_has[1] |= r.source_hash.is_some();
                let same = r.text_hash == l.text_hash && r.source_hash == l.source_hash;
                if same && out.all_stale.is_none() {
                    out.unchanged += 1;
                } else {
                    out.stale.push(id);
                }
            }
        }
    }
    out.deleted.extend(records.map(|r| r.chunk_id));
    if out.all_stale.is_none() && out.unchanged == 0 && !out.stale.is_empty() {
        out.all_stale = [HashKind::Text, HashKind::Source]
            .into_iter()
            .zip(input_has.into_iter().zip(kept_has))
            .find(|&(_, (input, kept))| !input && kept)
            .map(|(kind, _)| StaleAll::MissingHash(kind));
    }
    Ok(out)
}

fn stale_all(commit: &Commit, opts: &PlanOptions) -> Option<StaleAll> {
    if let (Some(was), Some(now)) = (&commit.space.space.model, &opts.model) {
        let revs_differ = matches!((&was.revision, &now.revision), (Some(a), Some(b)) if a != b);
        if was.name != now.name || revs_differ {
            return Some(StaleAll::Model {
                was: was.clone(),
                now: now.clone(),
            });
        }
    }
    match (&commit.chunker, &opts.chunker_fp) {
        (Some(was), Some(now)) if was.fingerprint != *now => Some(StaleAll::Chunker {
            was: was.fingerprint.clone(),
            now: now.clone(),
        }),
        _ => None,
    }
}

/// What committing the index would change, relative to HEAD.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StagedCounts {
    pub new: usize,
    pub updated: usize,
    pub deleted: usize,
}

impl StagedCounts {
    pub fn is_empty(&self) -> bool {
        self.new == 0 && self.updated == 0 && self.deleted == 0
    }
}

/// How a branch compares with its remote-tracking ref `<remote>/<branch>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Upstream {
    pub remote: String,
    pub commit: ObjectId,
    pub ahead: usize,
    pub behind: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Status {
    pub head: Head,
    /// The commit HEAD points to (`None` on an unborn branch).
    pub commit: Option<ObjectId>,
    pub staged: StagedCounts,
    pub snapshot: bool,
    /// The space of the staged rows, when anything is staged.
    pub space: Option<Space>,
    pub upstreams: Vec<Upstream>,
}

/// The current branch, staged changes and ahead/behind counts for every remote that tracks
/// this branch. Only the manifest segments the staged ids fall in are decoded.
pub fn status(store: &Store) -> Result<Status> {
    let head = store.head()?;
    let commit = match &head {
        Head::Branch(b) => store.read_ref(b)?,
        Head::Detached(id) => Some(*id),
    };
    let index = Index::load(store)?;
    let parent = commit.map(|id| Commit::read(store, id)).transpose()?;

    let entries = index.entries();
    let ids: Vec<&str> = entries.iter().map(|e| e.chunk_id.as_str()).collect();
    let present = match &parent {
        Some(p) => present(store, p, &ids)?,
        None => vec![false; ids.len()],
    };
    let mut staged = StagedCounts::default();
    for (e, &here) in entries.iter().zip(&present) {
        match (e.location.is_some(), here) {
            (true, true) => staged.updated += 1,
            (true, false) => staged.new += 1,
            (false, true) => staged.deleted += 1,
            (false, false) => {} // deleting an id HEAD doesn't have changes nothing
        }
    }
    if index.snapshot {
        // Every HEAD row that isn't re-added goes.
        let count = parent.as_ref().map_or(0, |p| p.stats.count as usize);
        staged.deleted = count - staged.updated;
    }

    let mut upstreams = Vec::new();
    if let (Head::Branch(branch), Some(local)) = (&head, commit) {
        for remote in store.remotes()?.into_keys() {
            if let Some(theirs) = store.read_remote_ref(&remote, branch)? {
                let (mine, other) = (ancestors(store, local)?, ancestors(store, theirs)?);
                upstreams.push(Upstream {
                    remote,
                    commit: theirs,
                    ahead: mine.difference(&other).count(),
                    behind: other.difference(&mine).count(),
                });
            }
        }
    }
    Ok(Status {
        head,
        commit,
        staged,
        snapshot: index.snapshot,
        space: (!index.is_empty()).then_some(index.space).flatten(),
        upstreams,
    })
}

/// For sorted `ids`, whether each is in `commit`, decoding only the segments they fall in.
fn present(store: &Store, commit: &Commit, ids: &[&str]) -> Result<Vec<bool>> {
    let segs = &commit.manifest;
    let mut out = vec![false; ids.len()];
    let mut i = 0;
    while i < ids.len() {
        let seg = segs.partition_point(|e| e.first.as_str() <= ids[i]);
        if seg == 0 {
            i += 1; // sorts before the first segment
            continue;
        }
        let upper = segs.get(seg).map(|e| e.first.as_str());
        let end = i + ids[i..].partition_point(|id| upper.is_none_or(|u| *id < u));
        let records = manifest::read_segment(store, segs[seg - 1].id)?;
        for (k, slot) in out.iter_mut().enumerate().take(end).skip(i) {
            *slot = records
                .binary_search_by(|r| r.chunk_id.as_str().cmp(ids[k]))
                .is_ok();
        }
        i = end;
    }
    Ok(out)
}

/// `tip` and every ancestor we have locally.
fn ancestors(store: &Store, tip: ObjectId) -> Result<HashSet<ObjectId>> {
    let mut seen = HashSet::new();
    let mut queue = VecDeque::from([tip]);
    while let Some(id) = queue.pop_front() {
        if seen.insert(id) && store.has(id, crate::object::ObjectKind::Json) {
            queue.extend(Commit::read(store, id)?.parents);
        }
    }
    Ok(seen)
}
