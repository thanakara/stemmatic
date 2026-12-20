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
        read_ref_named(&self.heads_dir(), branch)
    }

    /// Last known commit of `branch` on `remote` (updated by fetch and push).
    pub fn read_remote_ref(&self, remote: &str, branch: &str) -> Result<Option<ObjectId>> {
        read_ref_named(&self.remote_refs_dir(remote)?, branch)
    }

    pub fn write_remote_ref(&self, remote: &str, branch: &str, id: ObjectId) -> Result<()> {
        let dir = self.remote_refs_dir(remote)?;
        validate_branch(branch)?;
        self.write_ref_file(&join_slashed(&dir, branch), id)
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
        self.write_ref_file(&join_slashed(&self.heads_dir(), branch), id)
    }

    /// `refs/heads`.
    pub(crate) fn heads_dir(&self) -> PathBuf {
        join_slashed(self.root(), "refs/heads")
    }

    /// `refs/remotes`.
    pub(crate) fn remotes_dir(&self) -> PathBuf {
        join_slashed(self.root(), "refs/remotes")
    }

    /// `refs/remotes/<remote>`, after checking the remote name.
    fn remote_refs_dir(&self, remote: &str) -> Result<PathBuf> {
        validate_remote(remote)?;
        Ok(self.remotes_dir().join(remote))
    }

    fn write_ref_file(&self, path: &Path, id: ObjectId) -> Result<()> {
        self.write_atomic(path, format!("{id}\n").as_bytes())
    }
}

/// `dir` joined with each `/`-separated component of `rel` (a ref name, an object key), so a
/// path shown in an error uses one separator throughout (`refs\heads\model\a` on Windows).
pub(crate) fn join_slashed(dir: &Path, rel: &str) -> PathBuf {
    let mut path = dir.to_path_buf();
    path.extend(rel.split('/'));
    path
}

/// The commit in ref `branch` below `dir`, found by its exact spelling ([`find_ref`]).
pub(crate) fn read_ref_named(dir: &Path, branch: &str) -> Result<Option<ObjectId>> {
    validate_branch(branch)?;
    match find_ref(dir, branch)? {
        Some(path) => read_ref_file(&path),
        None => Ok(None),
    }
}

/// The commit in ref file `path`, or `None` if there is no such file: nothing there, a file
/// where a parent directory would be, or a directory of refs (`model` while `model/x` exists).
/// A directory with no ref in it is an error ([`empty_ref_dir`]).
pub(crate) fn read_ref_file(path: &Path) -> Result<Option<ObjectId>> {
    match fs::read_to_string(path) {
        Ok(text) => text
            .trim_end()
            .parse()
            .map(Some)
            .map_err(|_| Error::Corrupt {
                path: path.to_path_buf(),
                message: "doesn't hold a commit id".into(),
            }),
        Err(e) if matches!(e.kind(), ErrorKind::NotFound | ErrorKind::NotADirectory) => Ok(None),
        Err(_) if path.is_dir() => {
            if crate::branch::scan_refs(path)?.is_empty() {
                return Err(empty_ref_dir(path.to_path_buf()));
            }
            Ok(None)
        }
        Err(e) => Err(e).at(path),
    }
}

/// A directory with no ref in it where a ref or a directory of refs belongs: a ref damaged
/// into a directory (its commit is unknown), or one a crash left behind when deleting `x/y`.
pub(crate) fn empty_ref_dir(path: PathBuf) -> Error {
    Error::Corrupt {
        path,
        message: "a directory with no refs in it".into(),
    }
}

/// Delete ref `name` below `dir` (missing is fine), then the directories a nested name leaves
/// empty (`model/a` → `model/`).
pub(crate) fn remove_ref_file(dir: &Path, name: &str) -> Result<()> {
    let path = join_slashed(dir, name);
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

/// Whether ref files `a` and `b` can't both exist: one names a directory of the other (`model`
/// and `model/x`).
pub(crate) fn nested_refs(a: &str, b: &str) -> bool {
    let under = |a: &str, b: &str| a.strip_prefix(b).is_some_and(|r| r.starts_with('/'));
    under(a, b) || under(b, a)
}

/// `dir` joined with ref name `rel` if each component is there spelled exactly so, `None` if
/// one is missing. A component there in another case is an error: on a case-insensitive file
/// system (Windows, macOS, a network share) `Main` would open `main`. Directories of refs are
/// small, so each component is looked up in a listing of its parent.
pub(crate) fn find_ref(dir: &Path, rel: &str) -> Result<Option<PathBuf>> {
    let mut path = dir.to_path_buf();
    for (i, component) in rel.split('/').enumerate() {
        let entries = match fs::read_dir(&path) {
            Ok(entries) => entries,
            Err(_) if !path.is_dir() => return Ok(None),
            Err(e) => return Err(e).at(&path),
        };
        let mut other_case = None;
        let mut exact = false;
        for entry in entries {
            let name = entry.at(&path)?.file_name();
            if name == component {
                exact = true;
                break;
            }
            if name.eq_ignore_ascii_case(component) {
                other_case = Some(name);
            }
        }
        if !exact {
            return match other_case {
                Some(name) => {
                    let mut existing: Vec<String> =
                        rel.split('/').take(i).map(str::to_owned).collect();
                    existing.push(name.to_string_lossy().into_owned());
                    Err(Error::InvalidBranchName {
                        name: rel.to_owned(),
                        reason: format!("{:?} exists", existing.join("/")),
                    })
                }
                None => Ok(None),
            };
        }
        path.push(component);
    }
    Ok(Some(path))
}

/// A remote name is a single branch-name component (no `/`): one a store already has (see
/// [`validate_branch`]).
pub(crate) fn validate_remote(name: &str) -> Result<()> {
    remote_check(name, false)
}

/// A name for a new remote (see [`validate_new_branch`]).
pub(crate) fn validate_new_remote(name: &str) -> Result<()> {
    remote_check(name, true)
}

fn remote_check(name: &str, new: bool) -> Result<()> {
    let reason = if name.contains('/') {
        Some("\"/\" is not allowed".to_owned())
    } else {
        name_problem(name, "remote", new)
    };
    match reason {
        Some(reason) => Err(invalid_remote(name, &reason)),
        None => Ok(()),
    }
}

pub(crate) fn invalid_remote(name: &str, reason: &str) -> Error {
    Error::InvalidInput(format!("invalid remote name {name:?}: {reason}"))
}

/// A name a ref may already have: a conservative subset of git's rules, as stemmatic has always
/// accepted them (so a store from 0.11 keeps its branches): `/`-separated components of
/// `[A-Za-z0-9._-]`, none empty, none starting with `.` or `-`, none ending in `.lock`. On
/// Windows also none ending in `.` and none a device name, which can't be files there.
pub(crate) fn validate_branch(name: &str) -> Result<()> {
    branch_check(name, false)
}

/// A name for a new branch: also lowercase, none ending in `.` and none a Windows device name
/// on any system, so it is the same ref on every file system and in a bucket.
pub(crate) fn validate_new_branch(name: &str) -> Result<()> {
    branch_check(name, true)
}

fn branch_check(name: &str, new: bool) -> Result<()> {
    match name_problem(name, "branch", new) {
        Some(reason) => Err(Error::InvalidBranchName {
            name: name.to_owned(),
            reason,
        }),
        None => Ok(()),
    }
}

/// Why `name` can't be a `kind` (branch or remote) name, if it can't; `new` for a name being
/// created.
fn name_problem(name: &str, kind: &str, new: bool) -> Option<String> {
    if name.is_empty() {
        return Some("empty".to_owned());
    }
    if new && name.bytes().any(|b| b.is_ascii_uppercase()) {
        return Some(format!("{kind} names are lowercase"));
    }
    let portable = new || cfg!(windows);
    name.split('/').find_map(|c| {
        let bad_char = c
            .chars()
            .find(|&ch| !(ch.is_ascii_alphanumeric() || "._-".contains(ch)));
        Some(if c.is_empty() {
            "empty component".to_owned()
        } else if let Some(ch) = bad_char {
            format!("\"{ch}\" is not allowed")
        } else if c.starts_with(['.', '-']) {
            format!("{c:?} starts with \"{}\"", &c[..1])
        } else if c.ends_with(".lock") {
            format!("{c:?} ends with \".lock\"")
        } else if portable && c.ends_with('.') {
            format!("{c:?} ends with \".\"")
        } else if portable && is_device_name(c) {
            format!("{c:?} is a Windows device name")
        } else {
            return None;
        })
    })
}

/// `nul`, `con`, `com1`, …, in any case and also with an extension (`nul.txt`): Windows opens
/// the device.
fn is_device_name(component: &str) -> bool {
    let stem = component.split('.').next().unwrap_or(component);
    let stem = stem.to_ascii_lowercase();
    let stem = stem.as_str();
    matches!(stem, "con" | "prn" | "aux" | "nul")
        || ["com", "lpt"].iter().any(|p| {
            stem.strip_prefix(p)
                .is_some_and(|n| n.len() == 1 && matches!(n.as_bytes()[0], b'1'..=b'9'))
        })
}

#[cfg(test)]
mod tests {
    use super::{validate_branch, validate_new_branch, validate_new_remote, validate_remote};

    #[test]
    fn branch_names() {
        for good in [
            "main",
            "model/bge-m3",
            "v1.2_rc",
            "a/b/c",
            "null",
            "com10",
            "console",
        ] {
            assert!(validate_new_branch(good).is_ok(), "{good}");
            assert!(validate_branch(good).is_ok(), "{good}");
        }
        for bad in [
            "", "/main", "main/", "a//b", ".hidden", "-x", "a/../b", "x.lock", "sp ace", "é",
        ] {
            assert!(validate_new_branch(bad).is_err(), "{bad}");
            assert!(validate_branch(bad).is_err(), "{bad}");
        }
        // Names 0.11 could create: never new, still read (on Windows, not those it can't hold).
        for old in ["Main", "HEAD", "exp/A"] {
            assert!(validate_new_branch(old).is_err(), "{old}");
            assert!(validate_branch(old).is_ok(), "{old}");
        }
        for old in ["main.", "a./b", "nul", "a/con", "lpt1.txt", "com9", "NUL"] {
            assert!(validate_new_branch(old).is_err(), "{old}");
            assert_eq!(validate_branch(old).is_ok(), cfg!(not(windows)), "{old}");
        }
        assert!(validate_new_remote("Origin").is_err());
        assert!(validate_remote("Origin").is_ok());
    }

    #[test]
    fn one_reason_per_rule() {
        let reason = |name| validate_new_branch(name).unwrap_err().to_string();
        assert_eq!(
            reason("Main"),
            r#"invalid branch name "Main": branch names are lowercase"#
        );
        assert_eq!(reason(""), r#"invalid branch name "": empty"#);
        assert_eq!(
            reason("a//b"),
            r#"invalid branch name "a//b": empty component"#
        );
        assert_eq!(
            reason("a b"),
            r#"invalid branch name "a b": " " is not allowed"#
        );
        assert_eq!(
            reason("a/.b"),
            r#"invalid branch name "a/.b": ".b" starts with ".""#
        );
        assert_eq!(
            reason("-b"),
            r#"invalid branch name "-b": "-b" starts with "-""#
        );
        assert_eq!(
            reason("x.lock"),
            r#"invalid branch name "x.lock": "x.lock" ends with ".lock""#
        );
        assert_eq!(
            reason("main."),
            r#"invalid branch name "main.": "main." ends with ".""#
        );
        assert_eq!(
            reason("m/nul"),
            r#"invalid branch name "m/nul": "nul" is a Windows device name"#
        );
        let remote = |name| validate_new_remote(name).unwrap_err().to_string();
        assert_eq!(
            remote("Origin"),
            r#"invalid input: invalid remote name "Origin": remote names are lowercase"#
        );
        assert_eq!(
            remote("a/b"),
            r#"invalid input: invalid remote name "a/b": "/" is not allowed"#
        );
    }
}
