//! Single-writer lock: everything that writes objects or moves refs (`add`, `rm`, `commit`,
//! branch operations, `fetch`/`pull`, `gc`) holds `.stem/lock` exclusively.
//!
//! This is an OS file lock (released when the handle closes, including on crash), not
//! "the file exists", so a stale lock file never blocks anyone.

use std::fs::{File, OpenOptions, TryLockError};

use crate::error::{Error, IoContext, Result};
use crate::store::Store;

/// Held for as long as it lives.
#[derive(Debug)]
pub struct WriteLock {
    _file: File,
}

impl Store {
    /// Take the writer lock, failing fast if another process holds it.
    pub fn lock(&self) -> Result<WriteLock> {
        let path = self.root().join("lock");
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(false)
            .open(&path)
            .at(&path)?;
        match file.try_lock() {
            Ok(()) => Ok(WriteLock { _file: file }),
            Err(TryLockError::WouldBlock) => Err(Error::Locked(path)),
            Err(TryLockError::Error(e)) => Err(e).at(&path),
        }
    }
}
