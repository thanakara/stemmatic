//! qvr-core: on-disk format, local store, ingest, and remote sync for qvr.
//!
//! Format v1 is specified in the project design (Design v1, §2).

mod error;
mod id;
pub mod ingest;
mod lock;
mod object;
mod refs;
pub mod shard;
mod store;

pub use error::{Error, Result};
pub use id::ObjectId;
pub use lock::WriteLock;
pub use object::{ObjectKind, ObjectWriter};
pub use refs::Head;
pub use shard::Shard;
pub use store::{DIR, Store};

/// On-disk format version written by this crate.
pub const FORMAT_VERSION: u32 = 1;
