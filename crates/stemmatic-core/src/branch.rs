//! Branches: list (with how each relates to the current branch and its upstreams), create,
//! delete, checkout (HEAD only: there is no working tree) and fast-forward merge. One branch
//! per embedding space is the intended use (Design §2.5).

use std::collections::HashSet;
use std::fs;
use std::io::ErrorKind;
use std::path::Path;

use crate::FORMAT_VERSION;
use crate::commit::{Commit, clean_message, now_unix, rfc3339};
use crate::config::follow_tip;
use crate::error::{Error, IoContext, Result};
use crate::history::History;
use crate::id::ObjectId;
use crate::index::Index;
use crate::manifest::Record;
use crate::object::ObjectKind;
use crate::plan::{HashKind, Upstream};
use crate::refs::{
    Head, empty_ref_dir, nested_refs, read_ref_file, remove_ref_file, validate_branch,
};
use crate::remote::is_ancestor;
use crate::rev::resolve;
use crate::store::Store;

/// Every local branch with its commit, sorted by name.
pub fn branches(store: &Store) -> Result<Vec<(String, ObjectId)>> {
    scan_refs(&store.root().join("refs/heads"))
}

/// Every ref file below `dir` as (`/`-joined relative name, commit), sorted by name. Names that
/// aren't valid branch names (such as stray editor files) are skipped. A directory below `dir`
/// with no ref in it is an error ([`empty_ref_dir`]): it may be a ref that became a directory,
/// and leaving it out would drop that branch's commits from gc's roots.
pub(crate) fn scan_refs(dir: &Path) -> Result<Vec<(String, ObjectId)>> {
    /// Whether `dir` holds a ref.
    fn walk(dir: &Path, prefix: &str, out: &mut Vec<(String, ObjectId)>) -> Result<bool> {
        let entries = match fs::read_dir(dir) {
            Ok(entries) => entries,
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(false),
            Err(e) => return Err(e).at(dir),
        };
        let mut found = false;
        for entry in entries {
            let entry = entry.at(dir)?;
            let path = entry.path();
            let name = format!("{prefix}{}", entry.file_name().to_string_lossy());
            if validate_branch(&name).is_err() {
                continue;
            }
            if entry.file_type().at(&path)?.is_dir() {
                if !walk(&path, &format!("{name}/"), out)? {
                    return Err(empty_ref_dir(path));
                }
                found = true;
            } else if let Some(id) = read_ref_file(&path)? {
                out.push((name, id));
                found = true;
            }
        }
        Ok(found)
    }
    let mut out = Vec::new();
    walk(dir, "", &mut out)?;
    out.sort_unstable();
    Ok(out)
}

/// How a branch's tip relates to the current branch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Relation {
    /// The latest promote or rollback on the current branch's first-parent history took this
    /// tip's vectors (a later rollback or promote of another branch makes it `Contained`).
    Promoted,
    /// The tip is in the current branch's history (fast-forwarded into it, or left behind).
    Contained,
}

/// One local branch, as `stem branch` lists it.
#[derive(Debug, Clone)]
pub struct BranchInfo {
    pub name: String,
    pub current: bool,
    /// The tip and its commit; `None` for the current branch before its first commit.
    pub tip: Option<(ObjectId, Commit)>,
    /// `None` for the current branch itself, for unrelated branches and when HEAD is detached.
    pub relation: Option<Relation>,
    /// The branch compared with `<remote>/<name>`, for each remote with that tracking ref (as
    /// of the last fetch: the remote isn't contacted).
    pub upstreams: Vec<Upstream>,
}

/// Every local branch (an unborn current branch first, then by name) with its tip commit, its
/// relation to the current branch and its upstreams. Reads each commit in the history once.
pub fn branch_list(store: &Store) -> Result<Vec<BranchInfo>> {
    let current = current_branch(store)?;
    let current_tip = match &current {
        Some(b) => store.read_ref(b)?,
        None => None,
    };
    let mut history = History::new(store);
    let mut contained = HashSet::new();
    let mut promoted = None;
    if let Some(tip) = current_tip {
        contained = history.ancestors(tip)?;
        promoted = history.promoted(tip, &contained)?;
    }
    let remotes: Vec<String> = store.remotes()?.into_keys().collect();

    let mut out = Vec::new();
    if let Some(b) = &current
        && current_tip.is_none()
    {
        out.push(BranchInfo {
            name: b.clone(),
            current: true,
            tip: None,
            relation: None,
            upstreams: Vec::new(),
        });
    }
    for (name, tip) in branches(store)? {
        let is_current = current.as_deref() == Some(name.as_str());
        let commit = Commit::read(store, tip)?;
        let relation = if is_current {
            None
        } else if promoted == Some(tip) {
            Some(Relation::Promoted)
        } else if contained.contains(&tip) {
            Some(Relation::Contained)
        } else {
            None
        };
        out.push(BranchInfo {
            upstreams: history.upstreams(&remotes, &name, tip)?,
            tip: Some((tip, commit)),
            name,
            current: is_current,
            relation,
        });
    }
    Ok(out)
}

/// The current branch, or `None` when HEAD is detached.
pub fn current_branch(store: &Store) -> Result<Option<String>> {
    Ok(match store.head()? {
        Head::Branch(b) => Some(b),
        Head::Detached(_) => None,
    })
}

/// Every branch name in use: the refs, plus HEAD's branch while it is unborn.
pub(crate) fn branch_names(store: &Store) -> Result<Vec<String>> {
    let mut names: Vec<String> = branches(store)?.into_iter().map(|(b, _)| b).collect();
    if let Some(current) = current_branch(store)?
        && !names.contains(&current)
    {
        names.push(current);
    }
    Ok(names)
}

/// Refuse a name for a new branch: invalid, taken, or one whose ref file would clash with
/// another branch's (`model` and `model/x`) or shadow a remote's tracking refs (`origin/x`).
fn check_new_branch(store: &Store, name: &str) -> Result<()> {
    validate_branch(name)?;
    let invalid = |reason: String| Error::InvalidBranchName {
        name: name.to_owned(),
        reason,
    };
    let first = name.split('/').next().unwrap_or(name);
    if store.remotes()?.contains_key(first) {
        return Err(invalid(format!("{first:?} is a remote")));
    }
    if let Some(other) = branch_names(store)?
        .into_iter()
        .find(|b| nested_refs(name, b))
    {
        return Err(invalid(format!("branch {other:?} exists")));
    }
    if store.read_ref(name)?.is_some() {
        return Err(Error::BranchExists(name.to_owned()));
    }
    Ok(())
}

/// Create `name` at revision `start`.
pub fn create_branch(store: &Store, name: &str, start: &str) -> Result<ObjectId> {
    validate_branch(name)?;
    let _lock = store.lock()?;
    check_new_branch(store, name)?;
    let id = resolve(store, start)?;
    store.write_ref(name, id)?;
    follow_tip(store, name, id)?;
    Ok(id)
}

/// Delete `name`. Refuses the current branch, and (unless `force`) a branch whose commit isn't
/// reachable from HEAD or from any other branch, since that would orphan its commits.
pub fn delete_branch(store: &Store, name: &str, force: bool) -> Result<ObjectId> {
    let _lock = store.lock()?;
    let id = store
        .read_ref(name)?
        .ok_or_else(|| Error::UnknownBranch(name.to_owned()))?;
    if current_branch(store)?.as_deref() == Some(name) {
        return Err(Error::CurrentBranch(name.to_owned()));
    }
    if !force {
        let mut others: Vec<ObjectId> = branches(store)?
            .into_iter()
            .filter(|(b, _)| b != name)
            .map(|(_, id)| id)
            .collect();
        if let Head::Detached(head) = store.head()? {
            others.push(head);
        }
        let mut merged = false;
        for other in others {
            if is_ancestor(store, id, other)? {
                merged = true;
                break;
            }
        }
        if !merged {
            return Err(Error::BranchNotMerged(name.to_owned()));
        }
    }
    remove_ref_file(&store.root().join("refs/heads"), name)?;
    store.remove_branch_config(name)?;
    Ok(id)
}

/// Where a checkout left HEAD.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Checkout {
    pub head: Head,
    /// The commit HEAD now points to (`None` on an unborn branch).
    pub commit: Option<ObjectId>,
    /// Staged changes were discarded (`force`).
    pub discarded_index: bool,
}

/// Point HEAD at `target`: a branch name gives a branch, any other revision detaches. With
/// `create`, make branch `target` at the current HEAD first (`checkout -b`), which also works
/// on an unborn branch. Otherwise staged changes belong to the branch they were staged on, so
/// a non-empty index is refused unless `force`, which discards it.
pub fn checkout(store: &Store, target: &str, create: bool, force: bool) -> Result<Checkout> {
    let _lock = store.lock()?;
    let (head, commit) = if create {
        check_new_branch(store, target)?;
        let start = match resolve(store, "HEAD") {
            Ok(id) => Some(id),
            Err(Error::UnbornBranch(_)) => None,
            Err(e) => return Err(e),
        };
        (Head::Branch(target.to_owned()), start)
    } else if let Ok(Some(id)) = store.read_ref(target) {
        (Head::Branch(target.to_owned()), Some(id))
    } else {
        (Head::Detached(resolve(store, target)?), None)
    };
    let commit = commit.or(match head {
        Head::Detached(id) => Some(id),
        Head::Branch(_) => None,
    });

    // `-b` starts at the current commit, so the staged changes stay valid and carry over.
    let switching = !create && store.head()? != head;
    let discard = switching && !Index::load(store)?.is_empty();
    if discard && !force {
        return Err(Error::IndexNotEmpty);
    }
    if create {
        match commit {
            Some(id) => {
                store.write_ref(target, id)?;
                follow_tip(store, target, id)?;
            }
            // Unborn: nothing to start from but the current branch's configured model.
            None => {
                if let Head::Branch(current) = store.head()? {
                    store.set_branch_model(target, store.branch_model(&current)?.as_ref())?;
                }
            }
        }
    }
    if discard {
        Index::default().save(store)?;
    }
    leave_unborn(store, &head)?;
    store.set_head(&head)?;
    Ok(Checkout {
        head,
        commit,
        discarded_index: discard,
    })
}

/// Before HEAD moves to `next`: an unborn branch it leaves never had a commit, so its model
/// goes (`branch -D` can't reach a branch without a ref). The user's own keys stay.
fn leave_unborn(store: &Store, next: &Head) -> Result<()> {
    if let Head::Branch(current) = store.head()?
        && !matches!(next, Head::Branch(b) if *b == current)
        && store.read_ref(&current)?.is_none()
    {
        store.set_branch_model(&current, None)?;
    }
    Ok(())
}

/// Put HEAD on a new, unborn branch `name` (`checkout --orphan`). Its first commit has no
/// parent and may use any embedding space, which is how a branch for another model starts.
pub fn checkout_orphan(store: &Store, name: &str, force: bool) -> Result<Checkout> {
    validate_branch(name)?;
    let _lock = store.lock()?;
    check_new_branch(store, name)?;
    let discard = !Index::load(store)?.is_empty();
    if discard && !force {
        return Err(Error::IndexNotEmpty);
    }
    if discard {
        Index::default().save(store)?;
    }
    // A model left by an earlier unborn branch of this name doesn't carry over.
    store.set_branch_model(name, None)?;
    let head = Head::Branch(name.to_owned());
    leave_unborn(store, &head)?;
    store.set_head(&head)?;
    Ok(Checkout {
        head,
        commit: None,
        discarded_index: discard,
    })
}

/// What `merge --ff-only` did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Merge {
    pub branch: String,
    pub old: Option<ObjectId>,
    pub new: ObjectId,
}

impl Merge {
    pub fn up_to_date(&self) -> bool {
        self.old == Some(self.new)
    }
}

/// Fast-forward the current branch to `rev`. Already containing `rev` is a no-op; diverged
/// history is refused (stemmatic has no true merges). Refused while changes are staged, like
/// [`pull`](crate::pull): they were staged against the old tip.
pub fn merge_ff_only(store: &Store, rev: &str) -> Result<Merge> {
    let _lock = store.lock()?;
    let Head::Branch(branch) = store.head()? else {
        return Err(Error::DetachedHead);
    };
    if !Index::load(store)?.is_empty() {
        return Err(Error::IndexNotEmpty);
    }
    let theirs = resolve(store, rev)?;
    let old = store.read_ref(&branch)?;
    let new = match old {
        Some(ours) if ours == theirs || is_ancestor(store, theirs, ours)? => ours,
        Some(ours) if !is_ancestor(store, ours, theirs)? => {
            return Err(Error::NotFastForward {
                branch,
                target: rev.to_owned(),
            });
        }
        _ => {
            store.write_ref(&branch, theirs)?;
            follow_tip(store, &branch, theirs)?;
            theirs
        }
    };
    Ok(Merge { branch, old, new })
}

#[derive(Debug, Clone, Default)]
pub struct PromoteOptions {
    /// Defaults to `promote <short id>` / `rollback <short id>` of the commit switched to.
    pub message: Option<String>,
    /// Unix seconds; defaults to now. Fixed in tests for reproducible ids.
    pub created_at: Option<u64>,
}

/// What `promote` did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Promote {
    pub branch: String,
    pub old: Option<ObjectId>,
    pub new: ObjectId,
    /// The branch moved to `rev` itself (same lineage, or unborn); no commit was written.
    pub fast_forward: bool,
    /// Chunk ids the branch gained: in `new`, not in `old` (all of them on an unborn branch).
    pub added: usize,
    /// Chunk ids the branch lost: in `old`, not in `new`. Promote replaces the whole set.
    pub removed: usize,
    /// Hash kinds `old` records (for some chunk) and `new` doesn't (for any): promoting a
    /// candidate added without lineage costs the branch its lineage.
    pub lost_hashes: Vec<HashKind>,
}

impl Promote {
    pub fn up_to_date(&self) -> bool {
        self.old == Some(self.new)
    }
}

/// Switch the current branch to `rev`'s content (e.g. a better model's branch) without
/// rewriting its history: one new commit with `rev`'s manifest, space and chunker, whose
/// parents are the branch tip and `rev` (just the tip when `rev` is already in its history,
/// which is how a promotion is rolled back). Nothing is merged: the branch ends up with exactly
/// `rev`'s vectors, and it only moves forward, so pushes and other clones' pulls fast-forward.
///
/// An unborn branch, or a tip that is an ancestor of `rev`, simply fast-forwards. Promoting
/// content the branch already has does nothing. The result counts the chunk ids the branch
/// gained and lost, since a candidate embedded from an older corpus silently drops newer ids.
pub fn promote(store: &Store, rev: &str, opts: &PromoteOptions) -> Result<Promote> {
    switch_to(store, rev, opts, false)
}

/// Go back to `rev`'s content: [`promote`] restricted to the current branch's first-parent
/// history (its own tips, including earlier promotions), so a candidate branch can't be
/// switched to by mistake. Like promoting `main~N`, the new commit's only parent is the tip.
pub fn rollback(store: &Store, rev: &str, opts: &PromoteOptions) -> Result<Promote> {
    switch_to(store, rev, opts, true)
}

fn switch_to(store: &Store, rev: &str, opts: &PromoteOptions, rollback: bool) -> Result<Promote> {
    let message = opts.message.as_deref().map(clean_message).transpose()?;
    let _lock = store.lock()?;
    let Head::Branch(branch) = store.head()? else {
        return Err(Error::DetachedHead);
    };
    if !Index::load(store)?.is_empty() {
        return Err(Error::IndexNotEmpty);
    }
    let theirs = resolve(store, rev)?;
    let old = store.read_ref(&branch)?;
    if rollback && !on_first_parent_chain(store, old, theirs)? {
        return Err(Error::NotInHistory {
            rev: rev.to_owned(),
            branch,
        });
    }
    let b = Commit::read(store, theirs)?;
    let ours = match old {
        Some(ours) if ours != theirs && !is_ancestor(store, ours, theirs)? => ours,
        _ => {
            let fast_forward = old != Some(theirs);
            let a = old.map(|id| Commit::read(store, id)).transpose()?;
            let (added, removed, lost_hashes) = compare(store, a.as_ref(), &b)?;
            if fast_forward {
                store.write_ref(&branch, theirs)?;
                follow_tip(store, &branch, theirs)?;
            }
            return Ok(Promote {
                branch,
                old,
                new: theirs,
                fast_forward,
                added,
                removed,
                lost_hashes,
            });
        }
    };

    let a = Commit::read(store, ours)?;
    if a.space == b.space && a.manifest == b.manifest && a.chunker == b.chunker {
        return Ok(Promote {
            branch,
            old,
            new: ours,
            fast_forward: false,
            added: 0,
            removed: 0,
            lost_hashes: Vec::new(),
        });
    }
    let (added, removed, lost_hashes) = compare(store, Some(&a), &b)?;
    let mut parents = vec![ours];
    if !is_ancestor(store, theirs, ours)? {
        parents.push(theirs);
    }
    let message = message.unwrap_or_else(|| {
        let verb = if rollback { "rollback" } else { "promote" };
        format!("{verb} {}", theirs.short())
    });
    let commit = Commit {
        format_version: FORMAT_VERSION,
        parents,
        message,
        created_at: rfc3339(opts.created_at.unwrap_or_else(now_unix)),
        space: b.space,
        chunker: b.chunker,
        manifest: b.manifest,
        shards: b.shards,
        stats: b.stats,
    };
    let new = store.put(ObjectKind::Json, commit.to_canonical_json().as_bytes())?;
    store.write_ref(&branch, new)?;
    store.set_branch_model(&branch, commit.space.space.model.as_ref())?;
    tracing::info!(%new, %theirs, "promoted");
    Ok(Promote {
        branch,
        old,
        new,
        fast_forward: false,
        added,
        removed,
        lost_hashes,
    })
}

/// Whether `target` is `tip` or one of its first parents, all the way back.
fn on_first_parent_chain(store: &Store, tip: Option<ObjectId>, target: ObjectId) -> Result<bool> {
    let mut next = tip;
    while let Some(id) = next {
        if id == target {
            return Ok(true);
        }
        next = Commit::read(store, id)?.parents.first().copied();
    }
    Ok(false)
}

/// (ids only in `new`, ids only in `old`, hash kinds only `old` records): one merge-join over
/// the two sorted manifests.
fn compare(
    store: &Store,
    old: Option<&Commit>,
    new: &Commit,
) -> Result<(usize, usize, Vec<HashKind>)> {
    let Some(old) = old else {
        return Ok((new.stats.count as usize, 0, Vec::new()));
    };
    if old.manifest == new.manifest {
        return Ok((0, 0, Vec::new()));
    }
    let (a, b) = rayon::join(|| old.records(store), || new.records(store));
    let (a, b) = (a?, b?);
    let records = |rs: &[Record], kind| {
        rs.iter().any(|r| match kind {
            HashKind::Text => r.text_hash.is_some(),
            HashKind::Source => r.source_hash.is_some(),
        })
    };
    let lost = [HashKind::Text, HashKind::Source]
        .into_iter()
        .filter(|&kind| records(&a, kind) && !records(&b, kind))
        .collect();
    let (mut i, mut j, mut common) = (0, 0, 0);
    while i < a.len() && j < b.len() {
        match a[i].chunk_id.cmp(&b[j].chunk_id) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                common += 1;
                i += 1;
                j += 1;
            }
        }
    }
    Ok((b.len() - common, a.len() - common, lost))
}
