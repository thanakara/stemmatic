use std::path::{Path, PathBuf};

pub type Result<T, E = Error> = std::result::Result<T, E>;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{}: {source}", path.display())]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("not a qvr repository (no .qvr/ in {} or any parent)", .0.display())]
    NotARepo(PathBuf),
    #[error("already a qvr repository: {}", .0.display())]
    AlreadyInitialized(PathBuf),
    #[error("unsupported format version {found} (this qvr supports {supported})")]
    UnsupportedFormat { found: u32, supported: u32 },
    #[error("invalid config {}: {message}", path.display())]
    Config { path: PathBuf, message: String },
    #[error("invalid object id {0:?}")]
    InvalidObjectId(String),
    #[error("invalid branch name {0:?}")]
    InvalidBranchName(String),

    #[error("unknown remote {0:?}")]
    UnknownRemote(String),

    #[error("remote {0:?} already exists")]
    RemoteExists(String),

    #[error("remote {remote:?}: {message}")]
    Remote { remote: String, message: String },

    #[error(
        "rejected: {remote}/{branch} is not an ancestor of the local branch (fetch first, or --force)"
    )]
    NonFastForward { remote: String, branch: String },

    #[error("{branch} and {upstream} have diverged; only fast-forward pulls are supported")]
    Diverged { branch: String, upstream: String },

    #[error("{branch} and {target} have diverged; only fast-forward merges are supported")]
    NotFastForward { branch: String, target: String },

    #[error("branch {0:?} already exists")]
    BranchExists(String),
    #[error("no branch {0:?}")]
    UnknownBranch(String),
    #[error("cannot delete the current branch {0:?}")]
    CurrentBranch(String),
    #[error("branch {0:?} is not merged into any other branch (use -D to delete it anyway)")]
    BranchNotMerged(String),
    #[error("staged changes would be lost; commit them first, or use --force to discard them")]
    IndexNotEmpty,

    #[error("invalid HEAD: {0:?}")]
    InvalidHead(String),
    #[error("repository is locked by another qvr process ({})", .0.display())]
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
    #[error("no eval set {0:?} (see `qvr eval list`)")]
    UnknownEval(String),
    #[error("eval set {0:?} already exists (use --force to replace it)")]
    EvalExists(String),
    #[error(
        "eval set {eval:?} has no query vectors for space {fingerprint:.12} ({space}); embed its queries with that model and save them"
    )]
    EvalSpaceMissing {
        eval: String,
        fingerprint: String,
        space: String,
    },
    #[error("no chunk {chunk_id:?} in {rev}")]
    UnknownChunk { chunk_id: String, rev: String },
    #[error("nothing to commit (no staged changes)")]
    NothingToCommit,
    #[error("HEAD is detached; check out a branch to commit")]
    DetachedHead,
    #[error("duplicate chunk id {0:?}")]
    DuplicateId(String),
    #[error("embedding space mismatch: staged {staged}, adding {adding}")]
    SpaceMismatch { staged: String, adding: String },
    #[error("corrupt object {}: {message}", path.display())]
    Corrupt { path: PathBuf, message: String },
    #[error(transparent)]
    Arrow(#[from] arrow_schema::ArrowError),
}

/// Attach the path an I/O error happened on.
pub(crate) trait IoContext<T> {
    fn at(self, path: &Path) -> Result<T>;
}

impl<T> IoContext<T> for std::io::Result<T> {
    fn at(self, path: &Path) -> Result<T> {
        self.map_err(|source| Error::Io {
            path: path.to_path_buf(),
            source,
        })
    }
}
