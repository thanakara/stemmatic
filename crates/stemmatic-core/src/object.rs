//! Write-once, content-addressed objects.
//!
//! Bytes stream into a temp file while being hashed, then the file is fsync'd and renamed
//! to `objects/<h[0:2]>/<h[2:]>.<ext>`. Writing an object that already exists is a no-op.

use std::fs::{self, File};
use std::io::{self, BufWriter, Read, Write};
use std::path::PathBuf;

use crate::error::{Error, IoContext, Result};
use crate::id::ObjectId;
use crate::store::Store;

const WRITE_BUF: usize = 1 << 20;
/// Writes at least this big are hashed concurrently with the file write.
const PARALLEL_HASH_MIN: usize = 8 << 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ObjectKind {
    /// Shards and manifest segments (Arrow IPC).
    Arrow,
    /// Commits (canonical JSON).
    Json,
}

impl ObjectKind {
    pub fn ext(self) -> &'static str {
        match self {
            Self::Arrow => "arrow",
            Self::Json => "json",
        }
    }
}

/// Streams an object to disk, hashing in the same pass. Call [`ObjectWriter::finish`];
/// dropping an unfinished (or failed) writer discards the temp file.
pub struct ObjectWriter<'s> {
    store: &'s Store,
    kind: ObjectKind,
    tmp: PathBuf,
    file: Option<BufWriter<File>>,
    hasher: blake3::Hasher,
    done: bool,
}

impl<'s> ObjectWriter<'s> {
    pub fn new(store: &'s Store, kind: ObjectKind) -> Result<Self> {
        let tmp = store.tmp_path();
        let file = File::create(&tmp).at(&tmp)?;
        Ok(Self {
            store,
            kind,
            tmp,
            file: Some(BufWriter::with_capacity(WRITE_BUF, file)),
            hasher: blake3::Hasher::new(),
            done: false,
        })
    }

    /// Flush, fsync and move into place. Returns the object's id.
    #[tracing::instrument(level = "debug", skip(self), fields(kind = ?self.kind))]
    pub fn finish(mut self) -> Result<ObjectId> {
        let file = self.file.take().expect("finish called once");
        let file = file
            .into_inner()
            .map_err(io::IntoInnerError::into_error)
            .at(&self.tmp)?;
        file.sync_all().at(&self.tmp)?;
        drop(file);

        let id = ObjectId::from(self.hasher.finalize());
        let dest = self.store.object_path(id, self.kind);
        if dest.is_file() {
            fs::remove_file(&self.tmp).at(&self.tmp)?;
            self.done = true;
            return Ok(id);
        }
        let parent = dest.parent().expect("object path has a parent");
        fs::create_dir_all(parent).at(parent)?;
        if let Err(e) = fs::rename(&self.tmp, &dest) {
            // Another writer may have stored the same content first; that's success.
            if !dest.is_file() {
                return Err(e).at(&dest);
            }
            fs::remove_file(&self.tmp).at(&self.tmp)?;
        }
        self.done = true;
        Ok(id)
    }
}

impl Write for ObjectWriter<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let file = self.file.as_mut().expect("write after finish");
        if buf.len() >= PARALLEL_HASH_MIN {
            // Big writes (shard bodies): hash on a helper thread while the bytes hit the disk.
            let hasher = &mut self.hasher;
            return std::thread::scope(|s| {
                let hashing = s.spawn(|| {
                    hasher.update(buf);
                });
                let written = file.write_all(buf);
                hashing.join().expect("hasher thread panicked");
                written.map(|()| buf.len())
            });
        }
        let n = file.write(buf)?;
        self.hasher.update(&buf[..n]);
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file.as_mut().map_or(Ok(()), Write::flush)
    }
}

impl Drop for ObjectWriter<'_> {
    fn drop(&mut self) {
        if !self.done {
            drop(self.file.take());
            let _ = fs::remove_file(&self.tmp);
        }
    }
}

impl Store {
    /// Store `bytes` as an object (no-op if it already exists).
    pub fn put(&self, kind: ObjectKind, bytes: &[u8]) -> Result<ObjectId> {
        let id = ObjectId::of(bytes);
        if self.has(id, kind) {
            return Ok(id);
        }
        let mut writer = ObjectWriter::new(self, kind)?;
        writer.write_all(bytes).at(&self.object_path(id, kind))?;
        writer.finish()
    }

    pub fn read(&self, id: ObjectId, kind: ObjectKind) -> Result<Vec<u8>> {
        let mut file = self.open_object(id, kind)?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)
            .at(&self.object_path(id, kind))?;
        Ok(bytes)
    }

    /// Open object `id`; one that isn't there is [`Error::MissingObject`].
    pub fn open_object(&self, id: ObjectId, kind: ObjectKind) -> Result<File> {
        let path = self.object_path(id, kind);
        match File::open(&path) {
            Ok(file) => Ok(file),
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                Err(Error::MissingObject { id, kind, path })
            }
            Err(e) => Err(e).at(&path),
        }
    }
}
