//! qvr-core: on-disk format, local store, ingest, and remote sync for qvr.
//!
//! Format v1 is specified in the project design; this crate implements it.

/// On-disk format version written by this crate.
pub const FORMAT_VERSION: u32 = 1;
