//! Remotes: the transport-neutral [`Remote`] trait, a local-directory implementation, and the
//! object-graph walk that decides what to send or fetch.
//!
//! A remote holds the same tree as a store minus `config.toml`, `index` and `tmp/`
//! (Design §2.2): `objects/<h[0:2]>/<h[2:]>.<ext>`, `refs/heads/<branch>`, `HEAD`.

mod local;
mod sync;

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::{self, File};
use std::io;
use std::path::Path;

pub use local::LocalRemote;
pub use sync::{FetchReport, PullReport, PushReport, fetch, is_ancestor, pull, push, push_delete};

use crate::commit::Commit;
use crate::error::{Error, IoContext, Result};
use crate::id::ObjectId;
use crate::object::ObjectKind;
use crate::store::Store;

/// An object as seen by a remote: its id plus kind (which picks the file extension).
pub type ObjectRef = (ObjectId, ObjectKind);

/// Transfer progress. All methods default to no-ops; implementations must not block.
pub trait Progress: Send + Sync {
    fn start(&self, _files: usize, _bytes: u64) {}
    fn advance(&self, _bytes: u64) {}
    fn finish(&self) {}
}

/// A [`Progress`] that reports nothing.
pub struct NoProgress;

impl Progress for NoProgress {}

/// Where pushes go and fetches come from. Every call may be a network round trip, so the sync
/// logic makes as few as possible: one listing, one object transfer, one ref update.
pub trait Remote: Send + Sync {
    /// Every object on the remote (one listing of `objects/`).
    fn list_objects(&self) -> Result<HashSet<ObjectRef>>;
    /// Every branch on the remote with its commit.
    fn list_refs(&self) -> Result<Vec<(String, ObjectId)>>;
    /// Commit `branch` points to on the remote, or `None` if it doesn't exist.
    fn read_ref(&self, branch: &str) -> Result<Option<ObjectId>>;
    /// Upload `objects` from `store` ([`reachable`] order: data, then commits parents first).
    /// Commits must land in that order, so an interrupted upload never leaves a commit on the
    /// remote without its data or its parents.
    fn put_objects(
        &self,
        store: &Store,
        objects: &[ObjectRef],
        progress: &dyn Progress,
    ) -> Result<()>;
    /// Point `branch` at `new` if it still points to `old` (`None`: it doesn't exist) or
    /// already to `new`; also write `HEAD` (to `branch`) when `set_head` and none exists.
    /// `Ok(false)`: the branch moved since `old` was read, and nothing was written.
    fn put_ref(
        &self,
        branch: &str,
        old: Option<ObjectId>,
        new: ObjectId,
        set_head: bool,
    ) -> Result<bool>;
    /// Delete `branch` if it still points to `old` (a missing one is fine); `Ok(false)`: it
    /// moved, and nothing was deleted. Its objects stay on the remote.
    fn delete_ref(&self, branch: &str, old: ObjectId) -> Result<bool>;
    /// Download `objects` into `store`, verifying each against its id.
    fn get_objects(
        &self,
        store: &Store,
        objects: &[ObjectRef],
        progress: &dyn Progress,
    ) -> Result<()>;
}

/// Remote-relative path of an object: `objects/<h[0:2]>/<h[2:]>.<ext>` (always `/`).
pub fn object_key((id, kind): ObjectRef) -> String {
    let hex = id.to_hex();
    format!("objects/{}/{}.{}", &hex[..2], &hex[2..], kind.ext())
}

/// Inverse of [`object_key`] for the part below `objects/` (`<h[0:2]>/<h[2:]>.<ext>`).
pub fn parse_object_key(rest: &str) -> Option<ObjectRef> {
    let (fan, file) = rest.split_once('/')?;
    let (tail, ext) = file.rsplit_once('.')?;
    if fan.len() != 2 {
        return None;
    }
    let kind = match ext {
        "arrow" => ObjectKind::Arrow,
        "json" => ObjectKind::Json,
        _ => return None,
    };
    Some((format!("{fan}{tail}").parse().ok()?, kind))
}

/// All objects under `dir` (an `objects/` directory); a missing directory is empty.
pub(crate) fn scan_objects(dir: &Path) -> Result<HashSet<ObjectRef>> {
    let mut out = HashSet::new();
    let fans = match fs::read_dir(dir) {
        Ok(fans) => fans,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(out),
        Err(e) => return Err(e).at(dir),
    };
    for fan in fans {
        let fan = fan.at(dir)?;
        if !fan.file_type().at(&fan.path())?.is_dir() {
            continue;
        }
        let fan_path = fan.path();
        for entry in fs::read_dir(&fan_path).at(&fan_path)? {
            let entry = entry.at(&fan_path)?;
            // Only files are objects: a directory named like one would be skipped by push.
            if !entry.file_type().at(&entry.path())?.is_file() {
                continue;
            }
            let name = entry.file_name();
            let key = format!(
                "{}/{}",
                fan.file_name().to_string_lossy(),
                name.to_string_lossy()
            );
            out.extend(parse_object_key(&key));
        }
    }
    Ok(out)
}

fn hash_file(path: &Path) -> Result<ObjectId> {
    let mut hasher = blake3::Hasher::new();
    hasher.update_reader(File::open(path).at(path)?).at(path)?;
    Ok(hasher.finalize().into())
}

fn local_size(store: &Store, objects: &[ObjectRef]) -> Result<u64> {
    objects.iter().try_fold(0, |sum, &(id, kind)| {
        let path = store.object_path(id, kind);
        Ok(sum + fs::metadata(&path).at(&path)?.len())
    })
}

impl Store {
    /// Every object in the store.
    pub fn list_objects(&self) -> Result<HashSet<ObjectRef>> {
        scan_objects(&self.root().join("objects"))
    }

    /// Check that object `id`'s bytes still hash to `id`. Push checks everything it sends: a
    /// damaged local copy must not reach the remote, where fetch would refuse it for good.
    pub fn verify_object(&self, id: ObjectId, kind: ObjectKind) -> Result<()> {
        let path = self.object_path(id, kind);
        if hash_file(&path)? != id {
            return Err(Error::Corrupt {
                path,
                message: "bytes don't match the object id".into(),
            });
        }
        Ok(())
    }

    /// Move a downloaded file at `src` (inside `.stem/tmp/`) into `objects/`, after checking
    /// that its blake3 hash is `id`. On a mismatch, `src` is deleted and nothing is stored.
    pub fn import_object(&self, src: &Path, id: ObjectId, kind: ObjectKind) -> Result<()> {
        let dest = self.object_path(id, kind);
        if hash_file(src)? != id {
            let _ = fs::remove_file(src);
            return Err(Error::Corrupt {
                path: dest,
                message: "downloaded bytes don't match the object id".into(),
            });
        }
        if dest.is_file() {
            return fs::remove_file(src).at(src);
        }
        let parent = dest.parent().expect("object path has a parent");
        fs::create_dir_all(parent).at(parent)?;
        if let Err(e) = fs::rename(src, &dest) {
            if !dest.is_file() {
                return Err(e).at(&dest);
            }
            fs::remove_file(src).at(src)?;
        }
        Ok(())
    }
}

/// Objects reachable from `tips` (every parent, every manifest segment, every shard) that
/// `need` says are missing, ordered shards → segments → commits (every commit after its
/// parents), so uploading in order never exposes a commit before its data or its history.
///
/// The walk doesn't descend past commits where `stop` is true: a remote that has a commit
/// has its whole history, because pushes always send history before the commits using it.
pub fn reachable(
    store: &Store,
    tips: &[ObjectId],
    stop: impl Fn(ObjectId) -> bool,
    need: impl Fn(ObjectRef) -> bool,
) -> Result<Vec<ObjectRef>> {
    let mut seen = HashSet::new();
    let mut queue: VecDeque<ObjectId> = tips.iter().copied().collect();
    let (mut shards, mut segments) = (Vec::new(), Vec::new());
    // Walked commits: their parents, and whether `need` wants the commit itself.
    let mut walked: HashMap<ObjectId, (Vec<ObjectId>, bool)> = HashMap::new();
    let mut data_seen = HashSet::new();
    while let Some(id) = queue.pop_front() {
        if !seen.insert(id) || stop(id) {
            continue;
        }
        let commit = Commit::read(store, id)?;
        for &shard in &commit.shards {
            let obj = (shard, ObjectKind::Arrow);
            if data_seen.insert(shard) && need(obj) {
                shards.push(obj);
            }
        }
        for entry in &commit.manifest {
            let obj = (entry.id, ObjectKind::Arrow);
            if data_seen.insert(entry.id) && need(obj) {
                segments.push(obj);
            }
        }
        queue.extend(commit.parents.iter().copied());
        walked.insert(id, (commit.parents, need((id, ObjectKind::Json))));
    }
    shards.extend(segments);
    shards.extend(
        parents_first(tips, &walked)
            .into_iter()
            .filter(|id| walked[id].1)
            .map(|id| (id, ObjectKind::Json)),
    );
    Ok(shards)
}

/// The commits of `walked` reachable from `tips`, each after all of its parents (a depth-first
/// post-order, iterative so a long history can't overflow the stack).
fn parents_first(
    tips: &[ObjectId],
    walked: &HashMap<ObjectId, (Vec<ObjectId>, bool)>,
) -> Vec<ObjectId> {
    let mut order = Vec::with_capacity(walked.len());
    let mut entered = HashSet::new();
    // `(id, true)` marks a commit whose parents are all placed: it goes next.
    let mut stack: Vec<(ObjectId, bool)> = tips.iter().map(|&id| (id, false)).collect();
    while let Some((id, parents_placed)) = stack.pop() {
        if parents_placed {
            order.push(id);
            continue;
        }
        let Some((parents, _)) = walked.get(&id) else {
            continue; // stopped: already on the remote
        };
        if entered.insert(id) {
            stack.push((id, true));
            stack.extend(parents.iter().map(|&p| (p, false)));
        }
    }
    order
}
