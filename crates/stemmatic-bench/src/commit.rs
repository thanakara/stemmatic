//! `commit` cost by change shape: a full commit, then 1% / 0.1% changes spread over the id space,
//! grouped into "documents", or in one contiguous run, each on its own branch off the same base;
//! last, the whole set re-added with ~85% of its rows unchanged.
//!
//! Commits use a fixed `created_at`, so the same inputs give the same commit ids: comparing the
//! ids of two builds checks that a commit change kept the output byte for byte.

use std::collections::{BTreeSet, HashSet};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Result, ensure};
use arrow_buffer::ScalarBuffer;
use serde::Serialize;
use stemmatic_core::{
    AddOptions, Commit, CommitOptions, ObjectId, Shard, Store, add, checkout, checkout_orphan,
    commit,
};
use tracing::Subscriber;
use tracing::span::{Attributes, Id};
use tracing_subscriber::layer::{Context, SubscriberExt};
use tracing_subscriber::registry::LookupSpan;
use tracing_subscriber::util::SubscriberInitExt;
use tracing_subscriber::{Layer, registry};

use crate::add::{fresh_dir, id};
use crate::data::{self, SplitMix64};
use crate::diff::{configure, init_store};
use crate::raw::median;

/// 2026-01-01T00:00:00Z: a fixed commit time keeps ids reproducible across runs and builds.
const CREATED_AT: u64 = 1_767_225_600;
const SPAN_TARGET: &str = "stemmatic_core::commit";

#[derive(Serialize)]
pub struct CommitCase {
    pub case: String,
    pub rows: usize,
    /// Parent segments the commit did not reuse (None for the full commit).
    pub touched: Option<usize>,
    pub parent_segments: usize,
    /// Segments in the new manifest that the parent doesn't have.
    pub written: usize,
    /// Rows in the shards the parent doesn't reference (all shards for the full commit).
    pub new_shard_rows: usize,
    pub median_s: f64,
    pub min_s: f64,
    pub commit: String,
    /// Median milliseconds per commit span, in the order they first closed.
    pub phases_ms: Vec<(String, f64)>,
}

#[derive(Serialize)]
pub struct CommitResult {
    pub rows: usize,
    pub dims: usize,
    pub repeats: usize,
    pub cases: Vec<CommitCase>,
}

/// Records how long each `stemmatic_core::commit` span was open.
#[derive(Clone, Default)]
struct Phases(Arc<Mutex<Vec<(&'static str, Duration)>>>);

impl Phases {
    fn take(&self) -> Vec<(&'static str, Duration)> {
        std::mem::take(&mut *self.0.lock().expect("phases lock"))
    }
}

impl<S: Subscriber + for<'a> LookupSpan<'a>> Layer<S> for Phases {
    fn on_new_span(&self, _: &Attributes<'_>, id: &Id, ctx: Context<'_, S>) {
        if let Some(span) = ctx.span(id)
            && span.metadata().target() == SPAN_TARGET
        {
            span.extensions_mut().insert(Instant::now());
        }
    }

    fn on_close(&self, id: Id, ctx: Context<'_, S>) {
        if let Some(span) = ctx.span(&id)
            && let Some(start) = span.extensions().get::<Instant>()
        {
            let entry = (span.name(), start.elapsed());
            self.0.lock().expect("phases lock").push(entry);
        }
    }
}

/// The changed row numbers per case: about 1% (or 0.1%) of `rows`.
fn cases(rows: usize, seed: u64) -> Vec<(&'static str, Vec<usize>)> {
    // "Documents" of 100 consecutive chunks; 1% of them, picked at random.
    let docs = rows / 100;
    let mut rng = SplitMix64::new(seed ^ 0xd0c5);
    let mut picked = BTreeSet::new();
    while picked.len() < (docs / 100).max(1) {
        picked.insert((rng.next_u64() % docs as u64) as usize);
    }
    let start = rows / 2;
    vec![
        ("every-100th", (0..rows).step_by(100).collect()),
        ("every-1000th", (0..rows).step_by(1000).collect()),
        (
            "1% docs x 100",
            picked.iter().flat_map(|d| d * 100..d * 100 + 100).collect(),
        ),
        ("contiguous 1%", (start..start + rows / 100).collect()),
    ]
}

/// Median duration per phase name across repeats, in first-seen order.
fn phase_medians(runs: &[Vec<(&'static str, Duration)>]) -> Vec<(String, f64)> {
    let mut names: Vec<&'static str> = Vec::new();
    for (name, _) in runs.iter().flatten() {
        if !names.contains(name) {
            names.push(name);
        }
    }
    names
        .into_iter()
        .map(|name| {
            let per_run = runs
                .iter()
                .map(|r| {
                    let d: Duration = r.iter().filter(|(n, _)| *n == name).map(|(_, d)| *d).sum();
                    d.as_secs_f64() * 1e3
                })
                .collect();
            (name.to_owned(), median(per_run))
        })
        .collect()
}

pub fn run(
    dir: &Path,
    seed: u64,
    dims: usize,
    rows: usize,
    repeats: usize,
) -> Result<CommitResult> {
    ensure!(
        rows >= 10_000 && repeats >= 1,
        "need --rows >= 10000 and --repeats >= 1"
    );
    let phases = Phases::default();
    registry().with(phases.clone()).try_init()?;

    let work = dir.join(format!("commit-{rows}x{dims}"));
    fresh_dir(&work)?;
    let store = init_store(&work, "bench/a")?;
    let opts = AddOptions::default();
    let patch = AddOptions {
        patch: true,
        ..AddOptions::default()
    };
    let ids: Vec<String> = (0..rows).map(id).collect();
    let base: ScalarBuffer<f32> = data::vectors(seed, rows, dims).into();
    let message = |case: &str| CommitOptions {
        message: case.to_owned(),
        created_at: Some(CREATED_AT),
    };

    println!("commit {rows} x {dims}: median of {repeats} (min); phases in ms");
    let mut out = Vec::new();

    // Full commit: main first (the base every other case branches from), then orphans.
    let (mut times, mut runs, mut base_id) = (Vec::new(), Vec::new(), None);
    for r in 0..repeats {
        if r > 0 {
            checkout_orphan(&store, &format!("full-{r}"), false)?;
            configure(&store, "bench/a")?;
        }
        add(&store, &ids, base.clone(), dims, &opts)?;
        phases.take();
        let t = Instant::now();
        let id = commit(&store, &message("full"))?;
        times.push(t.elapsed().as_secs_f64());
        runs.push(phases.take());
        ensure!(
            *base_id.get_or_insert(id) == id,
            "full commit ids differ across repeats"
        );
    }
    let base_id = base_id.expect("repeats >= 1");
    let parent = Commit::read(&store, base_id)?;
    out.push(report(
        &store, "full", rows, None, &parent, &parent, base_id, times, &runs,
    )?);

    for (case, picked) in cases(rows, seed) {
        let case_ids: Vec<&str> = picked.iter().map(|&i| ids[i].as_str()).collect();
        let fresh: ScalarBuffer<f32> = data::vectors(seed ^ 0x1, picked.len(), dims).into();
        let (mut times, mut runs, mut case_id) = (Vec::new(), Vec::new(), None);
        for r in 0..repeats {
            checkout(&store, "main", false, false)?;
            let branch = format!("{}-{r}", case.replace(['%', ' '], "-"));
            checkout(&store, &branch, true, false)?;
            add(&store, &case_ids, fresh.clone(), dims, &patch)?;
            phases.take();
            let t = Instant::now();
            let id = commit(&store, &message(case))?;
            times.push(t.elapsed().as_secs_f64());
            runs.push(phases.take());
            ensure!(
                *case_id.get_or_insert(id) == id,
                "{case}: commit ids differ across repeats"
            );
        }
        let id = case_id.expect("repeats >= 1");
        let new = Commit::read(&store, id)?;
        out.push(report(
            &store,
            case,
            picked.len(),
            Some(touched(&parent, &new)),
            &parent,
            &new,
            id,
            times,
            &runs,
        )?);
    }

    // The whole set again, 3 rows in every 20 re-embedded: ~85% of the staged rows are
    // identical to the parent's.
    drop(base);
    let case = "85% same";
    let changed: Vec<usize> = (0..rows).filter(|i| i % 20 < 3).collect();
    let mut whole = data::vectors(seed, rows, dims);
    let fresh = data::vectors(seed ^ 0x2, changed.len(), dims);
    for (k, &i) in changed.iter().enumerate() {
        whole[i * dims..][..dims].copy_from_slice(&fresh[k * dims..][..dims]);
    }
    drop(fresh);
    let whole: ScalarBuffer<f32> = whole.into();
    let (mut times, mut runs, mut case_id) = (Vec::new(), Vec::new(), None);
    for r in 0..repeats {
        checkout(&store, "main", false, false)?;
        checkout(&store, &format!("85-same-{r}"), true, false)?;
        add(&store, &ids, whole.clone(), dims, &opts)?;
        phases.take();
        let t = Instant::now();
        let id = commit(&store, &message(case))?;
        times.push(t.elapsed().as_secs_f64());
        runs.push(phases.take());
        ensure!(
            *case_id.get_or_insert(id) == id,
            "{case}: commit ids differ across repeats"
        );
    }
    let id = case_id.expect("repeats >= 1");
    let new = Commit::read(&store, id)?;
    out.push(report(
        &store,
        case,
        changed.len(),
        Some(touched(&parent, &new)),
        &parent,
        &new,
        id,
        times,
        &runs,
    )?);

    drop(store);
    std::fs::remove_dir_all(&work)?;
    Ok(CommitResult {
        rows,
        dims,
        repeats,
        cases: out,
    })
}

/// Parent segments `new` doesn't reuse.
fn touched(parent: &Commit, new: &Commit) -> usize {
    let reused: HashSet<ObjectId> = new.manifest.iter().map(|e| e.id).collect();
    parent
        .manifest
        .iter()
        .filter(|e| !reused.contains(&e.id))
        .count()
}

#[allow(clippy::too_many_arguments)]
fn report(
    store: &Store,
    case: &str,
    rows: usize,
    touched: Option<usize>,
    parent: &Commit,
    new: &Commit,
    id: ObjectId,
    times: Vec<f64>,
    runs: &[Vec<(&'static str, Duration)>],
) -> Result<CommitCase> {
    let old: HashSet<ObjectId> = parent.manifest.iter().map(|e| e.id).collect();
    let written = if touched.is_none() {
        new.manifest.len()
    } else {
        new.manifest.iter().filter(|e| !old.contains(&e.id)).count()
    };
    let mut shard_rows = 0;
    for s in &new.shards {
        if touched.is_none() || parent.shards.binary_search(s).is_err() {
            shard_rows += Shard::open(store, *s)?.rows();
        }
    }
    let min_s = times.iter().copied().fold(f64::INFINITY, f64::min);
    let c = CommitCase {
        case: case.to_owned(),
        rows,
        touched,
        parent_segments: parent.manifest.len(),
        written,
        new_shard_rows: shard_rows,
        median_s: median(times),
        min_s,
        commit: id.to_string()[..12].to_owned(),
        phases_ms: phase_medians(runs),
    };
    let touched = c
        .touched
        .map_or_else(|| "-".to_owned(), |t| format!("{t}/{}", c.parent_segments));
    let phases: Vec<String> = c
        .phases_ms
        .iter()
        .map(|(n, ms)| format!("{n} {ms:.0}"))
        .collect();
    println!(
        "{:<14} {:>8} rows  touched {:>7}  written {:>4}  new shard rows {:>8}  {:>6.3} s ({:.3})  {}  {}",
        c.case,
        c.rows,
        touched,
        c.written,
        c.new_shard_rows,
        c.median_s,
        c.min_s,
        c.commit,
        phases.join(" · ")
    );
    Ok(c)
}
