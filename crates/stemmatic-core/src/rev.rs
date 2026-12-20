//! Revisions and history.
//!
//! `<base>[~n]`, where `<base>` is `HEAD`, a branch name, or a commit hash or unique prefix
//! (at least 4 hex characters). `~` alone means `~1`. Branch names win over hash prefixes,
//! as in git. `~n` follows first parents.

use std::fs;
use std::io::ErrorKind;

use crate::commit::Commit;
use crate::error::{Error, IoContext, Result};
use crate::id::ObjectId;
use crate::object::ObjectKind;
use crate::refs::Head;
use crate::store::Store;

pub const MIN_PREFIX: usize = 4;

/// Resolve a revision to a commit id.
pub fn resolve(store: &Store, rev: &str) -> Result<ObjectId> {
    let unknown = || Error::UnknownRevision(rev.to_owned());
    let (base, back) = match rev.split_once('~') {
        None => (rev, 0),
        Some((base, "")) => (base, 1),
        Some((base, n)) => (base, n.parse().map_err(|_| unknown())?),
    };
    let mut id = resolve_base(store, base)?;
    for step in 0..back {
        let commit = Commit::read(store, id)?;
        id = *commit.parents.first().ok_or(Error::RevisionOutOfRange {
            rev: rev.to_owned(),
            wanted: back,
            available: step,
        })?;
    }
    Ok(id)
}

fn resolve_base(store: &Store, base: &str) -> Result<ObjectId> {
    if base == "HEAD" {
        return match store.head()? {
            Head::Branch(branch) => store.read_ref(&branch)?.ok_or(Error::UnbornBranch(branch)),
            Head::Detached(id) => Ok(id),
        };
    }
    // A name that can't be a branch is no branch here: it may still be a hash prefix.
    let or_none = |read| match read {
        Err(Error::InvalidBranchName { .. }) => Ok(None),
        read => read,
    };
    // A branch shadows a hash prefix.
    if let Some(id) = or_none(store.read_ref(base))? {
        return Ok(id);
    }
    if let Some((remote, branch)) = base.split_once('/')
        && store.remotes()?.contains_key(remote)
        && let Some(id) = or_none(store.read_remote_ref(remote, branch))?
    {
        return Ok(id);
    }
    let is_hex = (MIN_PREFIX..=ObjectId::HEX_LEN).contains(&base.len())
        && base.bytes().all(|b| b.is_ascii_hexdigit());
    if is_hex {
        resolve_prefix(store, &base.to_ascii_lowercase())
    } else {
        Err(Error::UnknownRevision(base.to_owned()))
    }
}

/// Find the unique commit whose id starts with `prefix` (lowercase hex, >= 4 chars).
fn resolve_prefix(store: &Store, prefix: &str) -> Result<ObjectId> {
    let unknown = || Error::UnknownRevision(prefix.to_owned());
    if prefix.len() == ObjectId::HEX_LEN {
        let id: ObjectId = prefix.parse()?;
        return if store.has(id, ObjectKind::Json) {
            Ok(id)
        } else {
            Err(unknown())
        };
    }
    let dir = store.root().join("objects").join(&prefix[..2]);
    let entries = match fs::read_dir(&dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == ErrorKind::NotFound => return Err(unknown()),
        Err(e) => return Err(e).at(&dir),
    };
    let mut matches = Vec::new();
    for entry in entries {
        let name = entry.at(&dir)?.file_name();
        let Some(rest) = name.to_str().and_then(|n| n.strip_suffix(".json")) else {
            continue;
        };
        if rest.starts_with(&prefix[2..]) {
            matches.push(format!("{}{rest}", &prefix[..2]));
        }
    }
    match matches.len() {
        0 => Err(unknown()),
        1 => matches[0].parse(),
        count => Err(Error::AmbiguousRevision {
            prefix: prefix.to_owned(),
            count,
        }),
    }
}

/// History from `start` back to the root, following first parents.
pub fn log(store: &Store, start: ObjectId) -> Log<'_> {
    Log {
        store,
        next: Some(start),
    }
}

pub struct Log<'s> {
    store: &'s Store,
    next: Option<ObjectId>,
}

impl Iterator for Log<'_> {
    type Item = Result<(ObjectId, Commit)>;

    fn next(&mut self) -> Option<Self::Item> {
        let id = self.next.take()?;
        Some(Commit::read(self.store, id).map(|commit| {
            self.next = commit.parents.first().copied();
            (id, commit)
        }))
    }
}
