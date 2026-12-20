//! `gc`: delete objects nothing can reach (Design §2.1: a crash or an uncommitted `add` leaves
//! unreferenced objects behind, never a broken ref).
//!
//! Live = everything reachable from every local branch, every remote-tracking ref and a
//! detached HEAD, plus the shards the staging index points to. Everything else in `objects/`
//! is garbage. The whole run holds the writer lock, which every object writer also takes, so
//! nothing can become reachable halfway through. A dry run computes the same list and stops.

use std::collections::HashSet;
use std::fs;
use std::io::ErrorKind;
use std::path::Path;
use std::time::{Duration, SystemTime};

use crate::branch::scan_refs;
use crate::error::{IoContext, Result};
use crate::id::ObjectId;
use crate::index::Index;
use crate::object::ObjectKind;
use crate::refs::Head;
use crate::remote::{ObjectRef, reachable};
use crate::store::Store;

/// `tmp/` files younger than this are left alone: they may belong to a write in progress
/// (small ref and config writes don't take the lock).
pub const TMP_GRACE: Duration = Duration::from_secs(3600);

/// What `gc` removed (or, on a dry run, would remove).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GcReport {
    /// Unreachable objects with their sizes, sorted by id.
    pub objects: Vec<(ObjectRef, u64)>,
    /// Objects that couldn't be deleted (on Windows, a file another process has mapped), with
    /// the reason. A later `gc` retries them.
    pub skipped: Vec<(ObjectRef, String)>,
    /// Abandoned temp files removed from `tmp/`, and their total size.
    pub tmp_files: usize,
    pub tmp_bytes: u64,
    pub dry_run: bool,
}

impl GcReport {
    /// Bytes freed (or that would be freed) by deleted objects.
    pub fn bytes(&self) -> u64 {
        self.objects.iter().map(|&(_, size)| size).sum()
    }
}

/// Delete every unreachable object (or only list them with `dry_run`).
#[tracing::instrument(level = "debug", skip(store))]
pub fn gc(store: &Store, dry_run: bool) -> Result<GcReport> {
    let _lock = store.lock()?;
    let mut report = GcReport {
        objects: garbage(store)?,
        dry_run,
        ..GcReport::default()
    };
    (report.tmp_files, report.tmp_bytes) = sweep_tmp(&store.root().join("tmp"), dry_run)?;
    if dry_run {
        return Ok(report);
    }
    for &((id, kind), _) in &report.objects {
        let path = store.object_path(id, kind);
        match fs::remove_file(&path) {
            Ok(()) => {}
            Err(e) if e.kind() == ErrorKind::NotFound => {}
            Err(e) => {
                tracing::warn!(%id, error = %e, "could not delete object");
                report.skipped.push(((id, kind), e.to_string()));
            }
        }
        // Drop the fan-out directory once it's empty (fails harmlessly otherwise).
        if let Some(fan) = path.parent() {
            let _ = fs::remove_dir(fan);
        }
    }
    let skipped: HashSet<ObjectRef> = report.skipped.iter().map(|&(obj, _)| obj).collect();
    report.objects.retain(|(obj, _)| !skipped.contains(obj));
    tracing::info!(
        objects = report.objects.len(),
        bytes = report.bytes(),
        skipped = report.skipped.len(),
        "gc done"
    );
    Ok(report)
}

/// Commits every ref points to: local branches, remote-tracking refs, and a detached HEAD. A
/// ref file that can't be read, or a ref of HEAD's branch that can't, is an error, never a
/// branch left out.
fn roots(store: &Store) -> Result<Vec<ObjectId>> {
    let mut refs = scan_refs(&store.heads_dir())?;
    // One scan per remote: a remote's own directory may be empty (all its branches deleted).
    let remotes = store.remotes_dir();
    match fs::read_dir(&remotes) {
        Ok(entries) => {
            for entry in entries {
                let entry = entry.at(&remotes)?;
                if entry.file_type().at(&entry.path())?.is_dir() {
                    refs.extend(scan_refs(&entry.path())?);
                }
            }
        }
        Err(e) if e.kind() == ErrorKind::NotFound => {}
        Err(e) => return Err(e).at(&remotes),
    }
    let mut roots: Vec<ObjectId> = refs.into_iter().map(|(_, id)| id).collect();
    match store.head()? {
        Head::Detached(id) => roots.push(id),
        // In the scan already; read on its own so that one that can't be read (a directory
        // with no refs in it, which the scan skips) is an error, not an unborn branch.
        Head::Branch(branch) => {
            store.read_ref(&branch)?;
        }
    }
    Ok(roots)
}

/// Unreachable objects with their sizes, sorted by id.
fn garbage(store: &Store) -> Result<Vec<(ObjectRef, u64)>> {
    let mut live: HashSet<ObjectRef> = reachable(store, &roots(store)?, |_| false, |_| true)?
        .into_iter()
        .collect();
    live.extend(
        Index::load(store)?
            .entries()
            .iter()
            .filter_map(|e| e.location)
            .map(|l| (l.shard, ObjectKind::Arrow)),
    );
    let mut out = store
        .list_objects()?
        .into_iter()
        .filter(|obj| !live.contains(obj))
        .map(|obj| {
            let path = store.object_path(obj.0, obj.1);
            Ok((obj, fs::metadata(&path).at(&path)?.len()))
        })
        .collect::<Result<Vec<_>>>()?;
    out.sort_unstable_by_key(|&((id, kind), _)| (id, kind.ext()));
    Ok(out)
}

/// Remove the files in `dir` (a store's or a local remote's `tmp/`) older than [`TMP_GRACE`],
/// left by crashed or killed processes; returns how many and their total size.
pub(crate) fn sweep_tmp(dir: &Path, dry_run: bool) -> Result<(usize, u64)> {
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok((0, 0)),
        Err(e) => return Err(e).at(dir),
    };
    let (mut files, mut bytes) = (0, 0);
    let now = SystemTime::now();
    for entry in entries {
        let entry = entry.at(dir)?;
        let meta = match entry.metadata() {
            Ok(meta) => meta,
            // Renamed or removed since the listing: another push's temp file landing.
            Err(e) if e.kind() == ErrorKind::NotFound => continue,
            Err(e) => return Err(e).at(&entry.path()),
        };
        let old = meta
            .modified()
            .ok()
            .and_then(|m| now.duration_since(m).ok())
            .is_some_and(|age| age >= TMP_GRACE);
        if !meta.is_file() || !old {
            continue;
        }
        if dry_run || fs::remove_file(entry.path()).is_ok() {
            files += 1;
            bytes += meta.len();
        }
    }
    Ok((files, bytes))
}
