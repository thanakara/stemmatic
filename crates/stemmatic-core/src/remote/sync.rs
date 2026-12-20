//! push / fetch / pull, written once against [`Remote`].
//!
//! Push is two phases (Design §6): one upload of every missing object (data before commits),
//! then the ref update on its own. The remote ref is read first and a non-fast-forward is
//! refused unless forced. Every object is checked against its id before it is sent. Fetch
//! lists the remote once, downloads the commits it lacks, walks them locally, then downloads
//! the missing data, so its cost doesn't grow with history depth.

use std::collections::{HashSet, VecDeque};

use rayon::prelude::*;

use super::{NoProgress, ObjectRef, Progress, Remote, local_size, reachable};
use crate::commit::Commit;
use crate::error::{Error, Result};
use crate::id::ObjectId;
use crate::index::Index;
use crate::object::ObjectKind;
use crate::refs::{Head, nested_refs};
use crate::store::Store;

/// What a push did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PushReport {
    pub branch: String,
    /// The remote branch before the push (`None` if it didn't exist).
    pub old: Option<ObjectId>,
    pub new: ObjectId,
    /// Objects uploaded and their total size.
    pub objects: usize,
    pub bytes: u64,
}

impl PushReport {
    pub fn up_to_date(&self) -> bool {
        self.old == Some(self.new)
    }
}

/// What a fetch did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FetchReport {
    /// Remote branches whose tracking ref moved: `(branch, old, new)`.
    pub updated: Vec<(String, Option<ObjectId>, ObjectId)>,
    /// Tracking refs whose branch is gone from the remote: `(branch, last known commit)`.
    pub gone: Vec<(String, ObjectId)>,
    /// The branches of `gone` whose tracking ref was deleted: all of them with `prune`; else
    /// those in the way of a remote branch's (`x` once the remote has `x/y`, or the reverse).
    pub pruned: Vec<String>,
    pub objects: usize,
    pub bytes: u64,
}

/// What a pull did to the local branch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PullReport {
    pub branch: String,
    pub old: Option<ObjectId>,
    pub new: ObjectId,
    pub fetch: FetchReport,
}

impl PullReport {
    pub fn up_to_date(&self) -> bool {
        self.old == Some(self.new)
    }
}

/// Push local `branch` to `remote` (named `name`, for the tracking ref). The remote branch
/// moves only from the commit read at the start: if another push moved it meanwhile, this one
/// is refused, `force` included (force replaces what it read, not what it never saw).
#[tracing::instrument(level = "debug", skip(store, remote, progress))]
pub fn push(
    store: &Store,
    name: &str,
    remote: &dyn Remote,
    branch: &str,
    force: bool,
    progress: &dyn Progress,
) -> Result<PushReport> {
    let Some(new) = store.read_ref(branch)? else {
        return Err(if store.head()? == Head::Branch(branch.to_owned()) {
            Error::UnbornBranch(branch.to_owned())
        } else {
            Error::UnknownBranch(branch.to_owned())
        });
    };
    clear_tracking_path(store, name, remote, branch)?;
    let old = remote.read_ref(branch)?;
    let mut report = PushReport {
        branch: branch.to_owned(),
        old,
        new,
        objects: 0,
        bytes: 0,
    };
    if old == Some(new) {
        store.write_remote_ref(name, branch, new)?;
        return Ok(report);
    }
    if let Some(old) = old
        && !force
        && !is_ancestor(store, old, new)?
    {
        return Err(Error::NonFastForward {
            remote: name.to_owned(),
            branch: branch.to_owned(),
        });
    }

    let have = remote.list_objects()?;
    let missing = reachable(
        store,
        &[new],
        |id| have.contains(&(id, ObjectKind::Json)),
        |obj| !have.contains(&obj),
    )?;
    if !missing.is_empty() {
        missing
            .par_iter()
            .try_for_each(|&(id, kind)| store.verify_object(id, kind))?;
        report.objects = missing.len();
        report.bytes = local_size(store, &missing)?;
        remote.put_objects(store, &missing, progress)?;
    }
    if !remote.put_ref(branch, old, new, old.is_none())? {
        return Err(moved(name, branch));
    }
    store.write_remote_ref(name, branch, new)?;
    Ok(report)
}

/// Delete `branch` on `remote` (named `name`) and its tracking ref `<name>/<branch>`; returns the
/// commit it pointed to. Objects stay on the remote. Other clones keep their tracking ref until
/// they fetch with `prune`.
#[tracing::instrument(level = "debug", skip(store, remote))]
pub fn push_delete(
    store: &Store,
    name: &str,
    remote: &dyn Remote,
    branch: &str,
) -> Result<ObjectId> {
    let old = remote
        .read_ref(branch)?
        .ok_or_else(|| no_remote_branch(name, branch))?;
    if !remote.delete_ref(branch, old)? {
        return Err(moved(name, branch));
    }
    store.delete_remote_ref(name, branch)?;
    Ok(old)
}

/// Push writes tracking ref `<name>/<branch>` once the remote has moved, so make sure it can
/// before: a nested tracking ref (`x` for `x/y`, or the reverse) whose branch is gone from the
/// remote is deleted; one whose branch is still there refuses the push.
fn clear_tracking_path(store: &Store, name: &str, remote: &dyn Remote, branch: &str) -> Result<()> {
    for (other, _) in store.remote_refs(name)? {
        if !nested_refs(&other, branch) {
            continue;
        }
        if remote.read_ref(&other)?.is_some() {
            return Err(Error::InvalidBranchName {
                name: branch.to_owned(),
                reason: format!("branch {other:?} exists on {name}"),
            });
        }
        store.delete_remote_ref(name, &other)?;
    }
    Ok(())
}

/// Download everything reachable from the remote's branches and update `refs/remotes/<name>/*`.
/// With `prune`, also delete the tracking refs of branches gone from the remote (local branches
/// are never touched); without it they are kept, unless one is in the way of a remote
/// branch's. All are listed in [`FetchReport::gone`], the deleted ones in `pruned`.
///
/// Holds the writer lock: downloaded objects stay unreferenced until the tracking refs move at
/// the end, and `gc` (which takes the same lock) must not see them in between.
#[tracing::instrument(level = "debug", skip(store, remote, progress))]
pub fn fetch(
    store: &Store,
    name: &str,
    remote: &dyn Remote,
    prune: bool,
    progress: &dyn Progress,
) -> Result<FetchReport> {
    let _lock = store.lock()?;
    fetch_locked(store, name, remote, prune, progress)
}

/// [`fetch`] for a caller that already holds the writer lock.
fn fetch_locked(
    store: &Store,
    name: &str,
    remote: &dyn Remote,
    prune: bool,
    progress: &dyn Progress,
) -> Result<FetchReport> {
    let refs = remote.list_refs()?;
    let mut report = FetchReport::default();
    // Prune first: it also frees a name like `model/` for a new remote branch `model`.
    for (branch, id) in store.remote_refs(name)? {
        if !refs.iter().any(|(b, _)| *b == branch) {
            if prune || refs.iter().any(|(b, _)| nested_refs(b, &branch)) {
                store.delete_remote_ref(name, &branch)?;
                report.pruned.push(branch.clone());
            }
            report.gone.push((branch, id));
        }
    }
    if refs.is_empty() {
        return Ok(report);
    }
    let available = remote.list_objects()?;

    // Commits are small: take every one we lack, then walk the history locally.
    let commits: Vec<ObjectRef> = available
        .iter()
        .copied()
        .filter(|&(id, kind)| kind == ObjectKind::Json && !store.has(id, kind))
        .collect();
    remote.get_objects(store, &commits, &NoProgress)?;

    let missing = |id: ObjectId, kind: ObjectKind| Error::Remote {
        remote: name.to_owned(),
        message: format!("object {} ({}) is missing on the remote", id, kind.ext()),
    };
    // Every commit the remote has is here now, so one the walk can't find isn't on it either.
    let tips: Vec<ObjectId> = refs.iter().map(|&(_, id)| id).collect();
    let data = reachable(store, &tips, |_| false, |(id, kind)| !store.has(id, kind)).map_err(
        |e| match e {
            Error::MissingObject { id, kind, .. } => missing(id, kind),
            e => e,
        },
    )?;
    if let Some(&(id, kind)) = data.iter().find(|obj| !available.contains(obj)) {
        return Err(missing(id, kind));
    }
    remote.get_objects(store, &data, progress)?;
    report.objects = commits.len() + data.len();
    report.bytes = local_size(store, &commits)? + local_size(store, &data)?;

    for (branch, id) in refs {
        let old = store.read_remote_ref(name, &branch)?;
        if old != Some(id) {
            store.write_remote_ref(name, &branch, id)?;
            report.updated.push((branch, old, id));
        }
    }
    Ok(report)
}

/// Fetch, then fast-forward the current branch to `<name>/<branch>` (default: the same name).
/// Diverged history is refused (no merges: `promote` takes theirs). Refused while changes are
/// staged: they were staged against the old tip, and committing them after the move would undo
/// what was pulled.
#[tracing::instrument(level = "debug", skip(store, remote, progress))]
pub fn pull(
    store: &Store,
    name: &str,
    remote: &dyn Remote,
    branch: Option<&str>,
    progress: &dyn Progress,
) -> Result<PullReport> {
    let Head::Branch(local) = store.head()? else {
        return Err(Error::DetachedHead);
    };
    let _lock = store.lock()?;
    if !Index::load(store)?.is_empty() {
        return Err(Error::IndexNotEmpty);
    }
    let fetch = fetch_locked(store, name, remote, false, progress)?;
    let theirs_name = branch.unwrap_or(&local).to_owned();
    // A branch gone from the remote keeps its tracking ref (no prune), but isn't there to pull.
    let theirs = match store.read_remote_ref(name, &theirs_name)? {
        Some(id) if !fetch.gone.iter().any(|(b, _)| *b == theirs_name) => id,
        _ => return Err(no_remote_branch(name, &theirs_name)),
    };

    let old = store.read_ref(&local)?;
    let new = match old {
        Some(ours) if ours == theirs || is_ancestor(store, theirs, ours)? => ours,
        Some(ours) if !is_ancestor(store, ours, theirs)? => {
            return Err(Error::Diverged {
                branch: local,
                upstream: format!("{name}/{theirs_name}"),
            });
        }
        _ => {
            store.write_ref(&local, theirs)?;
            crate::config::follow_tip(store, &local, theirs)?;
            theirs
        }
    };
    Ok(PullReport {
        branch: local,
        old,
        new,
        fetch,
    })
}

/// Whether `ancestor` is `descendant` or one of its (transitive) parents, using local commits
/// only: a commit we don't have can't be proven to be an ancestor.
pub fn is_ancestor(store: &Store, ancestor: ObjectId, descendant: ObjectId) -> Result<bool> {
    if !store.has(ancestor, ObjectKind::Json) {
        return Ok(false);
    }
    let mut seen = HashSet::new();
    let mut queue = VecDeque::from([descendant]);
    while let Some(id) = queue.pop_front() {
        if id == ancestor {
            return Ok(true);
        }
        if seen.insert(id) && store.has(id, ObjectKind::Json) {
            queue.extend(Commit::read(store, id)?.parents);
        }
    }
    Ok(false)
}

fn moved(remote: &str, branch: &str) -> Error {
    Error::RemoteMoved {
        remote: remote.to_owned(),
        branch: branch.to_owned(),
    }
}

fn no_remote_branch(remote: &str, branch: &str) -> Error {
    Error::Remote {
        remote: remote.to_owned(),
        message: format!("no branch {branch:?} on the remote"),
    }
}
