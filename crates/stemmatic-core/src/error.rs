use std::path::{Path, PathBuf};

use crate::id::ObjectId;
use crate::object::ObjectKind;

pub type Result<T, E = Error> = std::result::Result<T, E>;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{}: {source}", path.display())]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("not a stemmatic repository (no .stem/ in {} or any parent)", .0.display())]
    NotARepo(PathBuf),
    #[error("already a stemmatic repository: {}", .0.display())]
    AlreadyInitialized(PathBuf),
    #[error("unsupported format version {found} (this version supports {supported})")]
    UnsupportedFormat { found: u32, supported: u32 },
    #[error("invalid config {}: {message}", path.display())]
    Config { path: PathBuf, message: String },
    #[error("invalid object id {0:?}")]
    InvalidObjectId(String),
    #[error("invalid branch name {name:?}: {reason}")]
    InvalidBranchName { name: String, reason: String },

    #[error("unknown remote {0:?}")]
    UnknownRemote(String),

    #[error("remote {0:?} already exists")]
    RemoteExists(String),

    /// `remote` is a remote's name, or its url or path where the name isn't known.
    #[error("remote {remote}: {message}")]
    Remote { remote: String, message: String },

    /// A model that can't be configured: not on the Hub, a revision that doesn't resolve, no
    /// access, or a local model without a revision.
    #[error("model {model:?}: {message}")]
    Model { model: String, message: String },

    #[error("rejected: {remote}/{branch} is not an ancestor of the local branch")]
    NonFastForward { remote: String, branch: String },

    #[error("rejected: {branch} on {remote} changed while this push ran")]
    RemoteMoved { remote: String, branch: String },

    #[error("{branch} and {upstream} have diverged; only fast-forward pulls are supported")]
    Diverged { branch: String, upstream: String },

    #[error("{branch} and {target} have diverged; only fast-forward merges are supported")]
    NotFastForward { branch: String, target: String },
    #[error("{rev} is not in {branch}'s first-parent history (promote switches to any revision)")]
    NotInHistory { rev: String, branch: String },

    #[error("branch {0:?} already exists")]
    BranchExists(String),
    #[error("no branch {0:?}")]
    UnknownBranch(String),
    #[error("cannot delete the current branch {0:?}")]
    CurrentBranch(String),
    #[error("branch {0:?} is not merged into any other branch")]
    BranchNotMerged(String),
    #[error("there are staged changes")]
    IndexNotEmpty,

    #[error("invalid HEAD: {0:?}")]
    InvalidHead(String),
    #[error("repository is locked by another stemmatic process ({})", .0.display())]
    Locked(PathBuf),
    #[error("invalid input: {0}")]
    InvalidInput(String),
    #[error("{}: {message}", path.display())]
    BadFile { path: PathBuf, message: String },
    #[error("unknown revision {0:?}")]
    UnknownRevision(String),
    #[error("ambiguous revision {prefix:?}: matches {count} commits; use more characters")]
    AmbiguousRevision { prefix: String, count: usize },
    #[error("branch {0:?} has no commits yet")]
    UnbornBranch(String),
    #[error(
        "revision {rev:?} goes back {wanted} commits, but history has only {available} before it"
    )]
    RevisionOutOfRange {
        rev: String,
        wanted: usize,
        available: usize,
    },
    #[error("no chunk {chunk_id:?} in {rev}")]
    UnknownChunk { chunk_id: String, rev: String },
    #[error("nothing to commit (no staged changes)")]
    NothingToCommit,
    #[error("empty commit message")]
    EmptyMessage,
    #[error("not on a branch (HEAD is detached)")]
    DetachedHead,
    #[error("branch {0:?} has no model configured")]
    NoModel(String),
    #[error("duplicate chunk id {0:?}")]
    DuplicateId(String),
    /// A whole-set add and a patch (`add --patch`, `rm`) in one staging.
    #[error("{0}")]
    MixedStaging(String),
    /// What the existing side is, in the fields that differ: `branch main is normalized`.
    #[error("embedding space mismatch: {0}")]
    SpaceMismatch(String),
    #[error("corrupt {}: {message}", path.display())]
    Corrupt { path: PathBuf, message: String },
    /// An object something points to is not in the store (Python: CorruptError).
    #[error("object {} is missing", path.display())]
    MissingObject {
        id: ObjectId,
        kind: ObjectKind,
        path: PathBuf,
    },
    /// Building or writing the store's own Arrow data (input files report as BadFile).
    #[error(transparent)]
    Arrow(#[from] arrow_schema::ArrowError),
}

pub(crate) fn bad_file(path: &Path) -> impl Fn(String) -> Error + use<> {
    let path = path.to_path_buf();
    move |message| Error::BadFile {
        path: path.clone(),
        message,
    }
}

/// Attach the path an I/O error happened on.
pub(crate) trait IoContext<T> {
    fn at(self, path: &Path) -> Result<T>;
    /// For a file the caller gave (an input to add, an ids file): a [`Error::BadFile`] with
    /// the same text as [`IoContext::at`], so a missing input is bad input, not a store failure.
    fn input(self, path: &Path) -> Result<T>;
}

impl<T> IoContext<T> for std::io::Result<T> {
    fn at(self, path: &Path) -> Result<T> {
        self.map_err(|source| Error::Io {
            path: path.to_path_buf(),
            source,
        })
    }

    fn input(self, path: &Path) -> Result<T> {
        self.map_err(|source| bad_file(path)(source.to_string()))
    }
}
