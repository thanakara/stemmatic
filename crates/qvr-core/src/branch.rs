//! Branches: list, create, delete, checkout (HEAD only: there is no working tree) and
//! fast-forward merge. One branch per embedding space is the intended use (Design §2.5).

use std::fs;
use std::io::ErrorKind;
use std::path::Path;

use crate::error::{Error, IoContext, Result};
use crate::id::ObjectId;
use crate::index::Index;
use crate::refs::{Head, validate_branch};
use crate::remote::is_ancestor;
use crate::rev::resolve;
use crate::store::Store;

/// Every local branch with its commit, sorted by name.
pub fn branches(store: &Store) -> Result<Vec<(String, ObjectId)>> {
    scan_refs(&store.root().join("refs/heads"))
}

/// Every ref file below `dir` as (`/`-joined relative name, commit), sorted by name. Names that
/// aren't valid branch names (such as stray editor files) are skipped.
pub(crate) fn scan_refs(dir: &Path) -> Result<Vec<(String, ObjectId)>> {
    fn walk(dir: &Path, prefix: &str, out: &mut Vec<(String, ObjectId)>) -> Result<()> {
        let entries = match fs::read_dir(dir) {
            Ok(entries) => entries,
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(e).at(dir),
        };
        for entry in entries {
            let entry = entry.at(dir)?;
            let path = entry.path();
            let name = format!("{prefix}{}", entry.file_name().to_string_lossy());
            if entry.file_type().at(&path)?.is_dir() {
                walk(&path, &format!("{name}/"), out)?;
            } else if validate_branch(&name).is_ok() {
                let text = fs::read_to_string(&path).at(&path)?;
                out.push((name, text.trim_end().parse()?));
            }
        }
        Ok(())
    }
    let mut out = Vec::new();
    walk(dir, "", &mut out)?;
    out.sort_unstable();
    Ok(out)
}

/// The current branch, or `None` when HEAD is detached.
pub fn current_branch(store: &Store) -> Result<Option<String>> {
    Ok(match store.head()? {
        Head::Branch(b) => Some(b),
        Head::Detached(_) => None,
    })
}

/// Create `name` at revision `start`.
pub fn create_branch(store: &Store, name: &str, start: &str) -> Result<ObjectId> {
    validate_branch(name)?;
    let _lock = store.lock()?;
    if store.read_ref(name)?.is_some() {
        return Err(Error::BranchExists(name.to_owned()));
    }
    let id = resolve(store, start)?;
    store.write_ref(name, id)?;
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
    let path = store.root().join("refs/heads").join(name);
    fs::remove_file(&path).at(&path)?;
    // Drop now-empty parent directories of a nested name (`model/a` → `model/`).
    let heads = store.root().join("refs/heads");
    let mut dir = path.parent();
    while let Some(d) = dir.filter(|d| *d != heads) {
        if fs::remove_dir(d).is_err() {
            break;
        }
        dir = d.parent();
    }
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
        validate_branch(target)?;
        if store.read_ref(target)?.is_some() {
            return Err(Error::BranchExists(target.to_owned()));
        }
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
    if create && let Some(id) = commit {
        store.write_ref(target, id)?;
    }
    if discard {
        Index::default().save(store)?;
    }
    store.set_head(&head)?;
    Ok(Checkout {
        head,
        commit,
        discarded_index: discard,
    })
}

/// Put HEAD on a new, unborn branch `name` (`checkout --orphan`). Its first commit has no
/// parent and may use any embedding space, which is how a branch for another model starts.
pub fn checkout_orphan(store: &Store, name: &str, force: bool) -> Result<Checkout> {
    validate_branch(name)?;
    let _lock = store.lock()?;
    if store.read_ref(name)?.is_some() {
        return Err(Error::BranchExists(name.to_owned()));
    }
    let discard = !Index::load(store)?.is_empty();
    if discard && !force {
        return Err(Error::IndexNotEmpty);
    }
    if discard {
        Index::default().save(store)?;
    }
    let head = Head::Branch(name.to_owned());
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
/// history is refused (qvr has no true merges).
pub fn merge_ff_only(store: &Store, rev: &str) -> Result<Merge> {
    let _lock = store.lock()?;
    let Head::Branch(branch) = store.head()? else {
        return Err(Error::DetachedHead);
    };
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
            theirs
        }
    };
    Ok(Merge { branch, old, new })
}
