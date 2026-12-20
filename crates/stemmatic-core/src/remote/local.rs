//! A remote that is a plain directory (a NAS, a USB drive, or a tempdir in tests).

use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use rayon::prelude::*;

use super::{ObjectRef, Progress, Remote, local_size, object_key, scan_objects};
use crate::branch::scan_refs;
use crate::error::{Error, IoContext, Result};
use crate::gc::sweep_tmp;
use crate::id::ObjectId;
use crate::object::ObjectKind;
use crate::refs::{join_slashed, read_ref_named, remove_ref_file};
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

    fn heads(&self) -> PathBuf {
        join_slashed(&self.root, "refs/heads")
    }

    fn head_path(&self, branch: &str) -> PathBuf {
        join_slashed(&self.heads(), branch)
    }

    fn object_path(&self, obj: ObjectRef) -> PathBuf {
        join_slashed(&self.root, &object_key(obj))
    }

    /// Hold `<root>/lock` while a ref is read and replaced, so two pushes can't both see the
    /// old value. An OS lock (released on crash), waited for: it's held for one read and rename.
    fn lock(&self) -> Result<File> {
        fs::create_dir_all(&self.root).at(&self.root)?;
        let path = self.root.join("lock");
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(false)
            .open(&path)
            .at(&path)?;
        file.lock().at(&path)?;
        Ok(file)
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
}

impl Remote for LocalRemote {
    fn list_objects(&self) -> Result<HashSet<ObjectRef>> {
        scan_objects(&self.root.join("objects"))
    }

    /// Fetch starts here, so a remote that doesn't exist (never pushed to, or a typo) or is a
    /// file is an error, not an empty remote. Push doesn't list: its first one creates it.
    fn list_refs(&self) -> Result<Vec<(String, ObjectId)>> {
        let fail = |message: &str| Error::Remote {
            remote: self.root.display().to_string(),
            message: message.to_owned(),
        };
        match fs::metadata(&self.root) {
            Ok(meta) if meta.is_dir() => scan_refs(&self.heads()),
            Ok(_) => Err(fail("not a directory")),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Err(fail("no such directory")),
            Err(e) => Err(e).at(&self.root),
        }
    }

    fn read_ref(&self, branch: &str) -> Result<Option<ObjectId>> {
        read_ref_named(&self.heads(), branch)
    }

    fn put_objects(
        &self,
        store: &Store,
        objects: &[ObjectRef],
        progress: &dyn Progress,
    ) -> Result<()> {
        // Partial copies of a killed push stay in `tmp/` (nothing else reads them): the next
        // upload removes those older than gc's grace, which another push's can't be: they are
        // written by streaming, since `fs::copy` keeps the source's mtime on Windows.
        sweep_tmp(&self.root.join("tmp"), false)?;
        progress.start(objects.len(), local_size(store, objects)?);
        let copy = |&obj: &ObjectRef| -> Result<()> {
            let dest = self.object_path(obj);
            if dest.is_file() {
                return Ok(());
            }
            let src = store.object_path(obj.0, obj.1);
            self.place(&dest, |tmp| {
                io::copy(&mut File::open(&src)?, &mut File::create(tmp)?).map(|_| ())
            })?;
            progress.advance(fs::metadata(&dest).map_or(0, |m| m.len()));
            Ok(())
        };
        // Data objects in parallel, then commits one by one in order (parents first), so a
        // partial copy never shows a commit without its data or its history.
        let split = objects
            .iter()
            .position(|&(_, kind)| kind == ObjectKind::Json)
            .unwrap_or(objects.len());
        objects[..split].par_iter().try_for_each(copy)?;
        objects[split..].iter().try_for_each(copy)?;
        progress.finish();
        Ok(())
    }

    fn put_ref(
        &self,
        branch: &str,
        old: Option<ObjectId>,
        new: ObjectId,
        set_head: bool,
    ) -> Result<bool> {
        let _lock = self.lock()?;
        let current = read_ref_named(&self.heads(), branch)?;
        if current != old && current != Some(new) {
            return Ok(false);
        }
        self.place(&self.head_path(branch), |tmp| {
            fs::write(tmp, format!("{new}\n"))
        })?;
        let head = self.root.join("HEAD");
        if set_head && !head.exists() {
            self.place(&head, |tmp| {
                fs::write(tmp, format!("ref: refs/heads/{branch}\n"))
            })?;
        }
        Ok(true)
    }

    fn delete_ref(&self, branch: &str, old: ObjectId) -> Result<bool> {
        let _lock = self.lock()?;
        match read_ref_named(&self.heads(), branch)? {
            Some(id) if id != old => Ok(false),
            _ => remove_ref_file(&self.heads(), branch).map(|()| true),
        }
    }

    fn get_objects(
        &self,
        store: &Store,
        objects: &[ObjectRef],
        progress: &dyn Progress,
    ) -> Result<()> {
        let sizes: u64 = objects
            .iter()
            .map(|&obj| fs::metadata(self.object_path(obj)).map_or(0, |m| m.len()))
            .sum();
        progress.start(objects.len(), sizes);
        objects
            .par_iter()
            .try_for_each(|&(id, kind)| -> Result<()> {
                let src = self.object_path((id, kind));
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
