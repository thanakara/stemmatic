//! Push / pull throughput against a real HF bucket (M2 R8). Network-bound: run in release
//! (hf-xet's hashing is ~4x slower in debug), on a quiet connection.
//!
//! Steps, under a throwaway `stemmatic-bench/<ts>` prefix that is deleted afterwards:
//! full push → unchanged push → re-embed 1% (every 100th id) and push → fresh pull elsewhere.

use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

use anyhow::{Result, ensure};
use serde::Serialize;
use stemmatic_core::{AddOptions, CommitOptions, Progress, Store, add, commit, pull, push};
use stemmatic_hf::{HfRemote, HfUrl};

use crate::data;

#[derive(Serialize)]
pub struct Step {
    pub seconds: f64,
    pub objects: usize,
    /// Logical object bytes moved (Xet dedup/compression may put fewer on the wire).
    pub bytes: u64,
    pub mbit_s: f64,
}

impl Step {
    fn new(seconds: f64, objects: usize, bytes: u64) -> Self {
        let mbit_s = if seconds > 0.0 {
            bytes as f64 * 8.0 / 1e6 / seconds
        } else {
            0.0
        };
        Self {
            seconds,
            objects,
            bytes,
            mbit_s,
        }
    }
}

#[derive(Serialize)]
pub struct RemoteResult {
    pub url: String,
    pub rows: usize,
    pub dims: usize,
    pub payload_bytes: u64,
    pub full_push: Step,
    pub unchanged_push: Step,
    pub incr_rows: usize,
    pub incr_push: Step,
    pub fresh_pull: Step,
    /// The pulled store has exactly the pushed objects (each blake3-verified on import).
    pub verified: bool,
    pub deleted_remote_files: usize,
}

/// Logs transfer progress to stderr every 10%.
struct Log {
    what: &'static str,
    state: Mutex<(u64, u64, u64)>, // (total, done, next report)
}

impl Log {
    fn new(what: &'static str) -> Self {
        Self {
            what,
            state: Mutex::new((0, 0, 0)),
        }
    }
}

impl Progress for Log {
    fn start(&self, files: usize, bytes: u64) {
        *self.state.lock().unwrap() = (bytes, 0, bytes / 10);
        eprintln!(
            "  {}: {files} objects, {:.1} MB",
            self.what,
            bytes as f64 / 1e6
        );
    }
    fn advance(&self, bytes: u64) {
        let mut s = self.state.lock().unwrap();
        s.1 += bytes;
        if s.0 > 0 && s.1 >= s.2 {
            eprintln!("  {}: {:.0}%", self.what, 100.0 * s.1 as f64 / s.0 as f64);
            s.2 += s.0 / 10;
        }
    }
}

fn add_commit(store: &Store, ids: &[String], vecs: Vec<f32>, dims: usize, t: u64) -> Result<()> {
    let opts = AddOptions {
        normalized: Some(true),
        ..AddOptions::default()
    };
    add(store, ids, vecs.into(), dims, &opts)?;
    let opts = CommitOptions {
        message: format!("bench {t}"),
        created_at: Some(t),
        ..CommitOptions::default()
    };
    commit(store, &opts)?;
    Ok(())
}

pub fn run(
    dir: &Path,
    bucket: &str,
    seed: u64,
    rows: usize,
    dims: usize,
    keep: bool,
) -> Result<RemoteResult> {
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_secs();
    let url = format!("hf://buckets/{bucket}/stemmatic-bench/{ts}");
    let remote = HfRemote::open(HfUrl::parse(&url)?)?;
    let work = dir.join(format!("remote-{ts}"));
    let (a_dir, b_dir) = (work.join("a"), work.join("b"));
    std::fs::create_dir_all(&a_dir)?;
    std::fs::create_dir_all(&b_dir)?;
    let a = Store::init(&a_dir)?;
    let b = Store::init(&b_dir)?;

    eprintln!("building {rows} x {dims} in {}", a_dir.display());
    let ids: Vec<String> = (0..rows).map(|i| format!("doc-{i:08}")).collect();
    add_commit(&a, &ids, data::vectors(seed, rows, dims), dims, 1)?;

    let outcome = (|| -> Result<RemoteResult> {
        eprintln!("full push to {url}");
        let t = Instant::now();
        let r = push(&a, "origin", &remote, "main", false, &Log::new("push"))?;
        let full_push = Step::new(t.elapsed().as_secs_f64(), r.objects, r.bytes);

        let t = Instant::now();
        let r = push(&a, "origin", &remote, "main", false, &Log::new("push"))?;
        ensure!(r.up_to_date(), "second push should be a no-op");
        let unchanged_push = Step::new(t.elapsed().as_secs_f64(), r.objects, r.bytes);

        let incr_ids: Vec<String> = ids.iter().step_by(100).cloned().collect();
        let incr_rows = incr_ids.len();
        add_commit(
            &a,
            &incr_ids,
            data::vectors(seed + 1, incr_rows, dims),
            dims,
            2,
        )?;
        eprintln!("1% re-embed push ({incr_rows} rows)");
        let t = Instant::now();
        let r = push(&a, "origin", &remote, "main", false, &Log::new("push"))?;
        let incr_push = Step::new(t.elapsed().as_secs_f64(), r.objects, r.bytes);

        eprintln!("fresh pull into {}", b_dir.display());
        let t = Instant::now();
        let p = pull(&b, "origin", &remote, None, &Log::new("pull"))?;
        let fresh_pull = Step::new(t.elapsed().as_secs_f64(), p.fetch.objects, p.fetch.bytes);
        let verified = p.new == r.new && b.list_objects()? == a.list_objects()?;

        Ok(RemoteResult {
            url: url.clone(),
            rows,
            dims,
            payload_bytes: (rows * dims * 4) as u64,
            full_push,
            unchanged_push,
            incr_rows,
            incr_push,
            fresh_pull,
            verified,
            deleted_remote_files: 0,
        })
    })();

    let deleted = if keep { 0 } else { remote.delete_all()? };
    eprintln!("cleanup: deleted {deleted} remote files under {url}");
    if !keep {
        drop((a, b));
        let _ = std::fs::remove_dir_all(&work);
    }
    let mut result = outcome?;
    result.deleted_remote_files = deleted;
    Ok(result)
}
