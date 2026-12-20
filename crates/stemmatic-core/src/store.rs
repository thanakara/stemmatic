//! The local `.stem/` store: layout, config, discovery, atomic small-file writes.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use crate::FORMAT_VERSION;
use crate::error::{Error, IoContext, Result};
use crate::id::ObjectId;
use crate::index::Model;
use crate::object::ObjectKind;

/// Name of the store directory inside a working directory.
pub const DIR: &str = ".stem";
const DEFAULT_BRANCH: &str = "main";

/// `.stem/config.toml`. Each table keeps the keys stemmatic doesn't use (`extra`), so users can
/// note their own settings there (such as the chunker a branch was made with): every config
/// write puts them back. Comments are not kept.
#[derive(Debug, Serialize, Deserialize)]
struct Config {
    format_version: u32,
    /// Named remotes; omitted from the file when empty, so v1 stores stay byte-identical.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    remotes: BTreeMap<String, RemoteConfig>,
    /// Per-branch settings (`[branch."<name>"]`), local like remotes: never pushed.
    #[serde(default, rename = "branch", skip_serializing_if = "BTreeMap::is_empty")]
    branches: BTreeMap<String, BranchConfig>,
    #[serde(flatten)]
    extra: toml::Table,
}

#[derive(Debug, Serialize, Deserialize)]
struct RemoteConfig {
    url: String,
    #[serde(flatten)]
    extra: toml::Table,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct BranchConfig {
    /// `NAME@REVISION` (or a bare name, copied as is from a tip that recorded no revision).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    model: Option<String>,
    #[serde(flatten)]
    extra: toml::Table,
}

#[derive(Debug, Clone)]
pub struct Store {
    root: PathBuf,
}

impl Store {
    /// Create `.stem/` in `workdir`, with HEAD on an unborn `main` branch. A `.gitignore` of
    /// `*` keeps the store out of a git repository around it (it is not part of the format).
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
        store.write_config(&Config {
            format_version: FORMAT_VERSION,
            remotes: BTreeMap::new(),
            branches: BTreeMap::new(),
            extra: toml::Table::new(),
        })?;
        store.write_atomic(
            &store.root.join("HEAD"),
            format!("ref: refs/heads/{DEFAULT_BRANCH}\n").as_bytes(),
        )?;
        store.write_atomic(&store.root.join(".gitignore"), b"*\n")?;
        Ok(store)
    }

    /// Open the store in `workdir` (no parent search).
    #[tracing::instrument(level = "debug")]
    pub fn open(workdir: &Path) -> Result<Self> {
        let root = workdir.join(DIR);
        if !root.is_dir() {
            return Err(Error::NotARepo(workdir.to_path_buf()));
        }
        let store = Self { root };
        let config = store.read_config()?;
        if config.format_version != FORMAT_VERSION {
            return Err(Error::UnsupportedFormat {
                found: config.format_version,
                supported: FORMAT_VERSION,
            });
        }
        // Copy tools drop empty directories, and every write stages in `tmp/`. Best effort:
        // a read-only store still opens for reading.
        let _ = fs::create_dir_all(store.root.join("tmp"));
        Ok(store)
    }

    fn read_config(&self) -> Result<Config> {
        let path = self.root.join("config.toml");
        let text = fs::read_to_string(&path).at(&path)?;
        toml::from_str(&text).map_err(|e| Error::Config {
            path,
            message: e.message().to_owned(),
        })
    }

    fn write_config(&self, config: &Config) -> Result<()> {
        let text = toml::to_string(config).expect("config serializes");
        self.write_atomic(&self.root.join("config.toml"), text.as_bytes())
    }

    /// Configured remotes as `name -> url`, sorted by name.
    pub fn remotes(&self) -> Result<BTreeMap<String, String>> {
        let remotes = self.read_config()?.remotes;
        Ok(remotes.into_iter().map(|(name, r)| (name, r.url)).collect())
    }

    /// URL of the remote `name`, ready to connect to: a relative local path is resolved against
    /// the folder holding `.stem/` (not the process's current directory).
    pub fn remote_url(&self, name: &str) -> Result<String> {
        let url = self
            .remotes()?
            .remove(name)
            .ok_or_else(|| Error::UnknownRemote(name.to_owned()))?;
        let bad = |message: String| Error::Config {
            path: self.root.join("config.toml"),
            message: format!("remote {name:?}: {message}"),
        };
        if url.trim().is_empty() {
            return Err(bad("url is empty".into()));
        }
        match self.local_remote_path(&url) {
            Some(path) => match store_problem(&path) {
                Some(problem) => Err(bad(format!("url {url:?} {problem}"))),
                None => Ok(path.to_string_lossy().into_owned()),
            },
            None => Ok(url),
        }
    }

    /// The directory a local remote url (a path or `file://`) names, a relative one joined to
    /// the folder holding `.stem/`; `None` for other schemes (`hf://`).
    fn local_remote_path(&self, url: &str) -> Option<PathBuf> {
        let path = url.strip_prefix("file://").unwrap_or(url);
        if path.contains("://") {
            return None;
        }
        let joined = self.root.parent().unwrap_or(Path::new("")).join(path);
        // Normalized for messages (on Windows also `..` and `/`); lexical, no I/O.
        Some(std::path::absolute(&joined).unwrap_or(joined))
    }

    pub fn add_remote(&self, name: &str, url: &str) -> Result<()> {
        crate::refs::validate_new_remote(name)?;
        if url.trim().is_empty() {
            return Err(Error::InvalidInput("remote url is empty".into()));
        }
        if let Some(problem) = self
            .local_remote_path(url)
            .as_deref()
            .and_then(store_problem)
        {
            return Err(Error::InvalidInput(format!("remote url {url:?} {problem}")));
        }
        let _lock = self.lock()?;
        let mut config = self.read_config()?;
        if config.remotes.contains_key(name) {
            return Err(Error::RemoteExists(name.to_owned()));
        }
        // `<remote>/<branch>` must not read as a local branch.
        if let Some(branch) = crate::branch::branch_names(self)?
            .into_iter()
            .find(|b| b.split('/').next() == Some(name))
        {
            let reason = format!("branch {branch:?} exists");
            return Err(crate::refs::invalid_remote(name, &reason));
        }
        config.remotes.insert(
            name.to_owned(),
            RemoteConfig {
                url: url.to_owned(),
                extra: toml::Table::new(),
            },
        );
        self.write_config(&config)
    }

    /// Remove the remote `name` and its tracking refs.
    pub fn remove_remote(&self, name: &str) -> Result<()> {
        let _lock = self.lock()?;
        let mut config = self.read_config()?;
        if config.remotes.remove(name).is_none() {
            return Err(Error::UnknownRemote(name.to_owned()));
        }
        self.write_config(&config)?;
        let dir = self.remotes_dir().join(name);
        match fs::remove_dir_all(&dir) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e).at(&dir),
            _ => Ok(()),
        }
    }

    /// The model configured for `branch`, if any.
    pub(crate) fn branch_model(&self, branch: &str) -> Result<Option<Model>> {
        let config = self.read_config()?;
        let model = config.branches.get(branch).and_then(|b| b.model.as_deref());
        Ok(model.map(Model::parse))
    }

    /// Set (or with `None`, remove) `branch`'s model; the section's other keys stay. Writes
    /// nothing when it is unchanged.
    pub(crate) fn set_branch_model(&self, branch: &str, model: Option<&Model>) -> Result<()> {
        let mut config = self.read_config()?;
        let new = model.map(ToString::to_string);
        let section = config.branches.get(branch);
        if section.and_then(|b| b.model.as_ref()) == new.as_ref() {
            return Ok(());
        }
        let section = config.branches.entry(branch.to_owned()).or_default();
        section.model = new;
        if section.model.is_none() && section.extra.is_empty() {
            config.branches.remove(branch);
        }
        self.write_config(&config)
    }

    /// Drop `branch`'s section, the user's keys included: the branch is gone. Writes nothing
    /// when there is none.
    pub(crate) fn remove_branch_config(&self, branch: &str) -> Result<()> {
        let mut config = self.read_config()?;
        if config.branches.remove(branch).is_none() {
            return Ok(());
        }
        self.write_config(&config)
    }

    /// Open the nearest store at or above `start`, like git does.
    pub fn discover(start: &Path) -> Result<Self> {
        start
            .ancestors()
            .find(|dir| dir.join(DIR).is_dir())
            .map_or_else(|| Err(Error::NotARepo(start.to_path_buf())), Self::open)
    }

    /// Path of the `.stem/` directory.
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

    /// A fresh path in `.stem/tmp/`, unique within this process.
    pub fn tmp_path(&self) -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        self.root
            .join("tmp")
            .join(format!("{}-{n}.tmp", std::process::id()))
    }

    /// Replace `path` with `bytes` atomically: temp file → fsync → rename.
    pub(crate) fn write_atomic(&self, path: &Path, bytes: &[u8]) -> Result<()> {
        let tmp = self.tmp_path();
        let written = (|| {
            let mut file = File::create(&tmp).at(&tmp)?;
            file.write_all(bytes).at(&tmp)?;
            file.sync_all().at(&tmp)?;
            drop(file);
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent).at(parent)?;
            }
            fs::rename(&tmp, path).at(path)
        })();
        if written.is_err() {
            let _ = fs::remove_file(&tmp);
        }
        written
    }
}

pub(crate) const IN_A_STORE: &str = "is in a store (.stem/)";

/// `path` is a `.stem/` folder or below one (any case: Windows and macOS ignore it).
pub(crate) fn in_a_store(path: &Path) -> bool {
    path.components()
        .any(|c| c.as_os_str().eq_ignore_ascii_case(DIR))
}

/// Why the local directory `path` can't be a remote: it is in a store (a `.stem/` folder or
/// below one), or it holds one. Pushing there would move the store's refs under it.
fn store_problem(path: &Path) -> Option<&'static str> {
    if in_a_store(path) {
        Some(IN_A_STORE)
    } else if path.join(DIR).is_dir() {
        Some("holds a store (.stem/)")
    } else {
        None
    }
}
