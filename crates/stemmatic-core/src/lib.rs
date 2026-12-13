//! stemmatic-core: on-disk format, local store, ingest, and remote sync for stemmatic.
//!
//! Format v1 is specified in the project design (Design v1, §2).

mod add;
mod branch;
pub mod commit;
mod config;
mod diff;
mod error;
mod gc;
mod history;
mod id;
pub mod index;
pub mod ingest;
mod lock;
pub mod manifest;
mod object;
mod plan;
pub mod read;
mod refs;
pub mod remote;
pub mod rev;
pub mod shard;
mod show;
mod store;
pub mod table;
mod view;

pub use add::{
    AddOptions, AddReport, add, add_file, add_matrix, add_with_lineage, default_threads, rm,
    sibling_ids,
};
pub use branch::{
    BranchInfo, Checkout, Merge, Promote, PromoteOptions, Relation, branch_list, branches,
    checkout, checkout_orphan, create_branch, current_branch, delete_branch, merge_ff_only,
    promote, rollback,
};
pub use commit::{Chunker, Commit, CommitOptions, commit};
pub use config::{ModelResolver, model, set_model};
pub use diff::{DiffReport, Drift, Moved, diff};
pub use error::{Error, Result};
pub use gc::{GcReport, TMP_GRACE, gc};
pub use id::ObjectId;
pub use index::{Index, Lineage, Location, Model, Space, Staged};
pub use lock::WriteLock;
pub use manifest::{ManifestEntry, Record};
pub use object::{ObjectKind, ObjectWriter};
pub use plan::{
    HashKind, Plan, PlanOptions, StagedCounts, StaleAll, Status, Upstream, plan, status,
};
pub use read::{VectorBatches, Vectors, export, vector_batches, vectors};
pub use refs::Head;
pub use remote::{
    FetchReport, LocalRemote, NoProgress, ObjectRef, Progress, PullReport, PushReport, Remote,
    fetch, is_ancestor, pull, push, push_delete, reachable,
};
pub use rev::{log, resolve};
pub use shard::Shard;
pub use show::{ChangeKind, ChunkChange, chunk_history, record_vector};
pub use store::{DIR, Store};
pub use view::{CommitView, dot};

/// On-disk format version written by this crate.
pub const FORMAT_VERSION: u32 = 1;
