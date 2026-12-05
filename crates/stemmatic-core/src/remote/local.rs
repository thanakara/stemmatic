//! A remote that is a plain directory (a NAS, a USB drive, or a tempdir in tests).

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use rayon::prelude::*;

use super::{ObjectRef, Progress, Remote, object_key, scan_objects};
use crate::error::{IoContext, Result};
use crate::id::ObjectId;
use crate::refs::{remove_ref_file, validate_branch};
use crate::store::Store;

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone)]
pub struct LocalRemote {
    root: PathBuf,
}

impl LocalRemote {
    /// A remote rooted at `root`; the directory is created on the first push.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Write `dest` atomically: stage in `<root>/tmp/`, then rename over.
    fn place(&self, dest: &Path, fill: impl FnOnce(&Path) -> io::Result<()>) -> Result<()> {
        let tmp_dir = self.root.join("tmp");
        fs::create_dir_all(&tmp_dir).at(&tmp_dir)?;
        let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp = tmp_dir.join(format!("{}-{n}.tmp", std::process::id()));
        fill(&tmp).at(&tmp)?;
        let parent = dest.parent().expect("remote path has a parent");
        fs::create_dir_all(parent).at(parent)?;
        fs::rename(&tmp, dest).at(dest).inspect_err(|_| {
            let _ = fs::remove_file(&tmp);
        })
    }

    fn read_id(path: &Path) -> Result<Option<ObjectId>> {
        match fs::read_to_string(path) {
            Ok(text) => text.trim_end().parse().map(Some),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e).at(path),
        }
    }
}

impl Remote for LocalRemote {
    fn list_objects(&self) -> Result<std::collections::HashSet<ObjectRef>> {
        scan_objects(&self.root.join("objects"))
    }

    fn list_refs(&self) -> Result<Vec<(String, ObjectId)>> {
        fn walk(dir: &Path, prefix: &str, out: &mut Vec<(String, ObjectId)>) -> Result<()> {
            let entries = match fs::read_dir(dir) {
                Ok(entries) => entries,
                Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
                Err(e) => return Err(e).at(dir),
            };
            for entry in entries {
                let entry = entry.at(dir)?;
                let name = format!("{prefix}{}", entry.file_name().to_string_lossy());
                if entry.file_type().at(&entry.path())?.is_dir() {
                    walk(&entry.path(), &format!("{name}/"), out)?;
                } else if let Some(id) = LocalRemote::read_id(&entry.path())? {
                    out.push((name, id));
                }
            }
            Ok(())
        }
        let mut out = Vec::new();
        walk(&self.root.join("refs/heads"), "", &mut out)?;
        out.sort();
        Ok(out)
    }

    fn read_ref(&self, branch: &str) -> Result<Option<ObjectId>> {
        validate_branch(branch)?;
        Self::read_id(&self.root.join("refs/heads").join(branch))
    }

    fn put_objects(
        &self,
        store: &Store,
        objects: &[ObjectRef],
        progress: &dyn Progress,
    ) -> Result<()> {
        let sizes = objects
            .iter()
            .map(|&(id, kind)| {
                let path = store.object_path(id, kind);
                Ok(fs::metadata(&path).at(&path)?.len())
            })
            .collect::<Result<Vec<u64>>>()?;
        progress.start(objects.len(), sizes.iter().sum());
        // Data objects in parallel, then commits, so a partial copy never shows a commit
        // without its data.
        let split = objects
            .iter()
            .position(|&(_, kind)| kind == crate::ObjectKind::Json)
            .unwrap_or(objects.len());
        for part in [&objects[..split], &objects[split..]] {
            part.par_iter().try_for_each(|&obj| -> Result<()> {
                let dest = self.root.join(object_key(obj));
                if dest.is_file() {
                    return Ok(());
                }
                let src = store.object_path(obj.0, obj.1);
                self.place(&dest, |tmp| fs::copy(&src, tmp).map(|_| ()))?;
                progress.advance(fs::metadata(&dest).map_or(0, |m| m.len()));
                Ok(())
            })?;
        }
        progress.finish();
        Ok(())
    }

    fn put_ref(&self, branch: &str, id: ObjectId, set_head: bool) -> Result<()> {
        validate_branch(branch)?;
        let path = self.root.join("refs/heads").join(branch);
        self.place(&path, |tmp| fs::write(tmp, format!("{id}\n")))?;
        let head = self.root.join("HEAD");
        if set_head && !head.exists() {
            self.place(&head, |tmp| {
                fs::write(tmp, format!("ref: refs/heads/{branch}\n"))
            })?;
        }
        Ok(())
    }

    fn delete_ref(&self, branch: &str) -> Result<()> {
        validate_branch(branch)?;
        remove_ref_file(&self.root.join("refs/heads"), branch)
    }

    fn get_objects(
        &self,
        store: &Store,
        objects: &[ObjectRef],
        progress: &dyn Progress,
    ) -> Result<()> {
        let sizes: u64 = objects
            .iter()
            .map(|&obj| fs::metadata(self.root.join(object_key(obj))).map_or(0, |m| m.len()))
            .sum();
        progress.start(objects.len(), sizes);
        objects
            .par_iter()
            .try_for_each(|&(id, kind)| -> Result<()> {
                let src = self.root.join(object_key((id, kind)));
                let tmp = store.tmp_path();
                let bytes = fs::copy(&src, &tmp).at(&src)?;
                store.import_object(&tmp, id, kind)?;
                progress.advance(bytes);
                Ok(())
            })?;
        progress.finish();
        Ok(())
    }
}
