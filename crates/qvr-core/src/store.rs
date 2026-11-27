//! The local `.qvr/` store: layout, config, discovery, atomic small-file writes.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use crate::FORMAT_VERSION;
use crate::error::{Error, IoContext, Result};
use crate::id::ObjectId;
use crate::object::ObjectKind;

/// Name of the store directory inside a working directory.
pub const DIR: &str = ".qvr";
const DEFAULT_BRANCH: &str = "main";

#[derive(Debug, Serialize, Deserialize)]
struct Config {
    format_version: u32,
}

#[derive(Debug)]
pub struct Store {
    root: PathBuf,
}

impl Store {
    /// Create `.qvr/` in `workdir`, with HEAD on an unborn `main` branch.
    #[tracing::instrument(level = "debug")]
    pub fn init(workdir: &Path) -> Result<Self> {
        let root = workdir.join(DIR);
        if root.exists() {
            return Err(Error::AlreadyInitialized(root));
        }
        for dir in ["objects", "refs/heads", "tmp"] {
            let path = root.join(dir);
            fs::create_dir_all(&path).at(&path)?;
        }
        let store = Self { root };
        let config = toml::to_string(&Config {
            format_version: FORMAT_VERSION,
        })
        .expect("config serializes");
        store.write_atomic(&store.root.join("config.toml"), config.as_bytes())?;
        store.write_atomic(
            &store.root.join("HEAD"),
            format!("ref: refs/heads/{DEFAULT_BRANCH}\n").as_bytes(),
        )?;
        Ok(store)
    }

    /// Open the store in `workdir` (no parent search).
    #[tracing::instrument(level = "debug")]
    pub fn open(workdir: &Path) -> Result<Self> {
        let root = workdir.join(DIR);
        if !root.is_dir() {
            return Err(Error::NotARepo(workdir.to_path_buf()));
        }
        let path = root.join("config.toml");
        let text = fs::read_to_string(&path).at(&path)?;
        let config: Config = toml::from_str(&text).map_err(|e| Error::Config {
            path: path.clone(),
            message: e.message().to_owned(),
        })?;
        if config.format_version != FORMAT_VERSION {
            return Err(Error::UnsupportedFormat {
                found: config.format_version,
                supported: FORMAT_VERSION,
            });
        }
        Ok(Self { root })
    }

    /// Open the nearest store at or above `start`, like git does.
    pub fn discover(start: &Path) -> Result<Self> {
        start
            .ancestors()
            .find(|dir| dir.join(DIR).is_dir())
            .map_or_else(|| Err(Error::NotARepo(start.to_path_buf())), Self::open)
    }

    /// Path of the `.qvr/` directory.
    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn object_path(&self, id: ObjectId, kind: ObjectKind) -> PathBuf {
        let hex = id.to_hex();
        self.root
            .join("objects")
            .join(&hex[..2])
            .join(format!("{}.{}", &hex[2..], kind.ext()))
    }

    pub fn has(&self, id: ObjectId, kind: ObjectKind) -> bool {
        self.object_path(id, kind).is_file()
    }

    /// A fresh path in `.qvr/tmp/`, unique within this process.
    pub(crate) fn tmp_path(&self) -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        self.root
            .join("tmp")
            .join(format!("{}-{n}.tmp", std::process::id()))
    }

    /// Replace `path` with `bytes` atomically: temp file → fsync → rename.
    pub(crate) fn write_atomic(&self, path: &Path, bytes: &[u8]) -> Result<()> {
        let tmp = self.tmp_path();
        let mut file = File::create(&tmp).at(&tmp)?;
        file.write_all(bytes).at(&tmp)?;
        file.sync_all().at(&tmp)?;
        drop(file);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).at(parent)?;
        }
        fs::rename(&tmp, path).at(path)
    }
}
