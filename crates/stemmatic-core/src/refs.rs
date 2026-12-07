//! HEAD and branch refs: the only mutable files besides the index.

use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use crate::error::{Error, IoContext, Result};
use crate::id::ObjectId;
use crate::store::Store;

const REF_PREFIX: &str = "ref: refs/heads/";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Head {
    /// On a branch (which may not have a commit yet).
    Branch(String),
    /// Detached at a commit.
    Detached(ObjectId),
}

impl Store {
    pub fn head(&self) -> Result<Head> {
        let path = self.root().join("HEAD");
        let text = fs::read_to_string(&path).at(&path)?;
        let line = text.trim_end();
        if let Some(branch) = line.strip_prefix(REF_PREFIX) {
            validate_branch(branch).map_err(|_| Error::InvalidHead(line.to_owned()))?;
            Ok(Head::Branch(branch.to_owned()))
        } else {
            line.parse()
                .map(Head::Detached)
                .map_err(|_| Error::InvalidHead(line.to_owned()))
        }
    }

    pub fn set_head(&self, head: &Head) -> Result<()> {
        let text = match head {
            Head::Branch(branch) => {
                validate_branch(branch)?;
                format!("{REF_PREFIX}{branch}\n")
            }
            Head::Detached(id) => format!("{id}\n"),
        };
        self.write_atomic(&self.root().join("HEAD"), text.as_bytes())
    }

    /// Commit a branch points to, or `None` if the branch has no commits yet.
    pub fn read_ref(&self, branch: &str) -> Result<Option<ObjectId>> {
        validate_branch(branch)?;
        read_ref_file(&self.root().join("refs/heads").join(branch))
    }

    /// Last known commit of `branch` on `remote` (updated by fetch and push).
    pub fn read_remote_ref(&self, remote: &str, branch: &str) -> Result<Option<ObjectId>> {
        let dir = self.remote_refs_dir(remote)?;
        validate_branch(branch)?;
        read_ref_file(&dir.join(branch))
    }

    pub fn write_remote_ref(&self, remote: &str, branch: &str, id: ObjectId) -> Result<()> {
        let dir = self.remote_refs_dir(remote)?;
        validate_branch(branch)?;
        self.write_ref_file(&dir.join(branch), id)
    }

    /// Every tracking ref of `remote` as (branch, last known commit), sorted by branch.
    pub fn remote_refs(&self, remote: &str) -> Result<Vec<(String, ObjectId)>> {
        crate::branch::scan_refs(&self.remote_refs_dir(remote)?)
    }

    /// Forget `<remote>/<branch>`, e.g. after the branch was deleted on the remote.
    pub fn delete_remote_ref(&self, remote: &str, branch: &str) -> Result<()> {
        let dir = self.remote_refs_dir(remote)?;
        validate_branch(branch)?;
        remove_ref_file(&dir, branch)
    }

    /// Point `branch` at `id`, atomically.
    pub fn write_ref(&self, branch: &str, id: ObjectId) -> Result<()> {
        validate_branch(branch)?;
        self.write_ref_file(&self.root().join("refs/heads").join(branch), id)
    }

    /// `refs/remotes/<remote>`, after checking the remote name.
    fn remote_refs_dir(&self, remote: &str) -> Result<PathBuf> {
        validate_remote(remote)?;
        Ok(self.root().join("refs/remotes").join(remote))
    }

    fn write_ref_file(&self, path: &Path, id: ObjectId) -> Result<()> {
        self.write_atomic(path, format!("{id}\n").as_bytes())
    }
}

/// The commit in ref file `path`, or `None` if there is no such file.
pub(crate) fn read_ref_file(path: &Path) -> Result<Option<ObjectId>> {
    match fs::read_to_string(path) {
        Ok(text) => text.trim_end().parse().map(Some),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e).at(path),
    }
}

/// Delete ref `name` below `dir` (missing is fine), then the directories a nested name leaves
/// empty (`model/a` → `model/`).
pub(crate) fn remove_ref_file(dir: &Path, name: &str) -> Result<()> {
    let path = dir.join(name);
    match fs::remove_file(&path) {
        Ok(()) => {}
        Err(e) if e.kind() == ErrorKind::NotFound => {}
        Err(e) => return Err(e).at(&path),
    }
    let mut parent = path.parent();
    while let Some(d) = parent.filter(|d| *d != dir) {
        if fs::remove_dir(d).is_err() {
            break;
        }
        parent = d.parent();
    }
    Ok(())
}

/// A remote name is a single branch-name component (no `/`).
pub(crate) fn validate_remote(name: &str) -> Result<()> {
    if name.contains('/') || validate_branch(name).is_err() {
        return Err(Error::InvalidInput(format!("invalid remote name {name:?}")));
    }
    Ok(())
}

/// A conservative subset of git's rules: `/`-separated components of `[A-Za-z0-9._-]`,
/// none empty, none starting with `.` or `-`, none ending in `.lock`.
pub(crate) fn validate_branch(name: &str) -> Result<()> {
    let ok = !name.is_empty()
        && name.split('/').all(|c| {
            !c.is_empty()
                && !c.starts_with(['.', '-'])
                && !c.ends_with(".lock")
                && c.chars()
                    .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-'))
        });
    if ok {
        Ok(())
    } else {
        Err(Error::InvalidBranchName(name.to_owned()))
    }
}

#[cfg(test)]
mod tests {
    use super::validate_branch;

    #[test]
    fn branch_names() {
        for good in ["main", "model/bge-m3", "v1.2_rc", "a/b/c"] {
            assert!(validate_branch(good).is_ok(), "{good}");
        }
        for bad in [
            "", "/main", "main/", "a//b", ".hidden", "-x", "a/../b", "x.lock", "sp ace", "é",
        ] {
            assert!(validate_branch(bad).is_err(), "{bad}");
        }
    }
}
