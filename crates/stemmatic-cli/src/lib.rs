//! The `stem` command line. [`run`] never exits the process, so the Python package can call
//! it as its console entry point.

use std::ffi::OsString;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use clap::{Parser, Subcommand};
use stemmatic_core::ingest::Ids;
use stemmatic_core::{
    AddOptions, Commit, CommitOptions, Error, Head, Model, Store, add_file, commit, export, log,
    resolve, rm, sibling_ids,
};

#[derive(Parser)]
#[command(
    name = "stem",
    version,
    about = "Version control for embeddings",
    after_help = "Logs go to stderr when STEM_LOG is set, e.g. STEM_LOG=debug or STEM_LOG=stemmatic_core=info."
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Create an empty repository (.stem/) in DIR (default: current directory).
    Init { dir: Option<PathBuf> },
    /// Stage vectors: .npy / .safetensors (float32 rows x dims, ids from a sidecar), or
    /// .parquet / .arrow tables (id + vector columns, optional text/text_hash/source_hash).
    ///
    /// By default the adds staged together are the whole set: on commit, rows none of them has
    /// are deleted. With --patch only FILE's ids change; rm is a patch too, and the two kinds
    /// don't mix in one staging.
    ///
    /// The rows get the branch's model (`stem config model`). Normalization is detected: all
    /// rows unit length means normalized; most but not all is refused, as is a NaN or
    /// infinite value. A normalized branch takes unit-length rows only; one that isn't
    /// takes any rows.
    Add {
        file: PathBuf,
        /// Ids for .npy/.safetensors, one per line (default: <file stem>.ids.txt next to FILE).
        #[arg(long)]
        ids: Option<PathBuf>,
        /// The rows replace or extend their own ids only; all other rows stay.
        #[arg(long)]
        patch: bool,
        /// Keep a table's `text` column in the manifest (by default only its hash is kept).
        #[arg(long)]
        store_text: bool,
        /// Writer threads (default: min(8, CPUs)).
        #[arg(long)]
        threads: Option<usize>,
    },
    /// Stage deletion of chunk ids (a patch).
    Rm {
        ids: Vec<String>,
        /// Also read ids from a file, one per line (read like add's ids file).
        #[arg(long)]
        from: Option<PathBuf>,
    },
    /// Discard all staged changes, e.g. a whole set added without --patch. Commits and
    /// branches stay as they are.
    Reset,
    /// Record the staged changes as a new commit on the current branch.
    Commit {
        /// Commit message, cleaned up as git does (an empty one is refused).
        #[arg(short, long)]
        message: String,
    },
    /// Show the current branch, staged changes and how it compares with each remote.
    ///
    /// Staged changes are counted by id: existing ids are ones HEAD already has, and their
    /// vectors are compared with HEAD's at commit.
    Status,
    /// Compare a chunk table (id + text, text_hash or source_hash; no vectors) with a commit,
    /// and list which chunks are new, stale (need re-embedding) or deleted.
    Plan {
        chunks: PathBuf,
        /// Revision to compare with (default: HEAD; nothing committed means all new).
        #[arg(long)]
        at: Option<String>,
        /// Write new.txt, stale.txt and deleted.txt (one id per line) to this directory.
        #[arg(short, long)]
        output: Option<PathBuf>,
    },
    /// Show history (newest first).
    Log {
        #[arg(default_value = "HEAD")]
        revision: String,
        #[arg(long)]
        oneline: bool,
        /// Show at most N commits.
        #[arg(short = 'n', long)]
        max_count: Option<usize>,
    },
    /// Show a commit, or a chunk's record and lineage. TARGET is tried as a revision first,
    /// then as a chunk id.
    Show {
        #[arg(default_value = "HEAD")]
        target: String,
        /// Revision to look the chunk up in (implies a chunk id).
        #[arg(long)]
        at: Option<String>,
        /// Also list the commits where the chunk changed (implies a chunk id).
        #[arg(long)]
        history: bool,
        /// TARGET is a chunk id, even if it also names a revision.
        #[arg(long)]
        chunk: bool,
    },
    /// Compare revision A with B: added / removed / changed chunks (vector bytes differ), and
    /// cosine drift when both are in the same embedding space.
    Diff {
        a: String,
        #[arg(default_value = "HEAD")]
        b: String,
        /// List at most N most-moved chunks.
        #[arg(long, default_value_t = 10)]
        top: usize,
        /// Print the report as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Write a revision's vectors to a .npy file plus an ids file (same order).
    ///
    /// Both are written beside their targets and renamed into place at the end, so an export
    /// that fails part way leaves the earlier files as they were.
    Export {
        #[arg(default_value = "HEAD")]
        revision: String,
        #[arg(short, long)]
        output: PathBuf,
        /// Ids output (default: <output stem>.ids.txt).
        #[arg(long)]
        ids: Option<PathBuf>,
    },
    /// List branches under a heading per embedding space (current marked `*`), create NAME at
    /// START, or delete with -d / -D. Notes only exceptions: a branch promoted to or contained
    /// in the current one, and one out of sync with its remote (as of the last fetch).
    Branch {
        name: Option<String>,
        /// Also show each tip's sha and subject, every upstream, and the full space.
        #[arg(short, long, conflicts_with = "name")]
        verbose: bool,
        /// List remote-tracking refs instead.
        #[arg(short, long, conflicts_with = "name")]
        remotes: bool,
        /// Print the current branch's name (nothing when HEAD is detached).
        #[arg(long, conflicts_with_all = ["name", "verbose", "remotes"])]
        show_current: bool,
        /// Revision the new branch starts at.
        #[arg(default_value = "HEAD")]
        start: String,
        /// Delete NAME (refused if its commits are on no other branch).
        #[arg(short = 'd', long, requires = "name")]
        delete: bool,
        /// Delete NAME even if unmerged.
        #[arg(short = 'D', requires = "name", conflicts_with = "delete")]
        force_delete: bool,
    },
    /// Point HEAD at a branch, or detach it at any other revision.
    Checkout {
        target: String,
        /// Create branch TARGET at the current commit first (staged changes carry over).
        #[arg(short = 'b', conflicts_with = "orphan")]
        create: bool,
        /// Start a new branch with no commits and no model (e.g. for another embedding model).
        #[arg(long)]
        orphan: bool,
        /// Discard staged changes instead of refusing.
        #[arg(short, long)]
        force: bool,
    },
    /// Fast-forward the current branch to REVISION. Refused while changes are staged.
    Merge {
        revision: String,
        /// Required: only fast-forward merges are supported.
        #[arg(long)]
        ff_only: bool,
    },
    /// Switch the current branch to REVISION's vectors (e.g. a better model's branch) with one
    /// new commit. History is kept, so the branch pushes and pulls as a fast-forward.
    Promote {
        revision: String,
        /// Commit message (default: `promote <id>`, REVISION's short commit id).
        #[arg(short, long)]
        message: Option<String>,
    },
    /// Switch the current branch back to REVISION's vectors (e.g. HEAD~1, before a promote) with
    /// one new commit. REVISION must be in the branch's first-parent history.
    Rollback {
        revision: String,
        /// Commit message (default: `rollback <id>`, REVISION's short commit id).
        #[arg(short, long)]
        message: Option<String>,
    },
    /// Delete objects no branch, remote-tracking ref, HEAD or staged change can reach.
    Gc {
        /// List what would be deleted, and delete nothing.
        #[arg(short = 'n', long)]
        dry_run: bool,
    },
    /// Settings of the current branch.
    Config {
        #[command(subcommand)]
        setting: ConfigSetting,
    },
    /// Manage remotes (with no subcommand: list them as `name<TAB>url`).
    Remote {
        #[command(subcommand)]
        action: Option<RemoteAction>,
    },
    /// Upload a branch's missing objects, then move the remote branch (fast-forward only).
    Push {
        #[arg(default_value = "origin")]
        remote: String,
        /// Branch to push (default: the current branch).
        branch: Option<String>,
        /// Overwrite the remote branch even if it isn't an ancestor of the local one.
        #[arg(short, long)]
        force: bool,
        /// Delete BRANCH on the remote instead (its objects stay).
        #[arg(short, long, requires = "branch", conflicts_with = "force")]
        delete: bool,
    },
    /// Download everything on the remote's branches and update `<remote>/<branch>`.
    Fetch {
        #[arg(default_value = "origin")]
        remote: String,
        /// Also delete `<remote>/<branch>` for branches gone from the remote (local branches
        /// stay).
        #[arg(short, long)]
        prune: bool,
    },
    /// Fetch, then fast-forward the current branch to `<remote>/<branch>`. Refused while
    /// changes are staged.
    Pull {
        #[arg(default_value = "origin")]
        remote: String,
        /// Remote branch to pull (default: the current branch's name).
        branch: Option<String>,
    },
}

#[derive(Subcommand)]
enum ConfigSetting {
    /// Print the branch's model, or set it as NAME[@REVISION].
    ///
    /// A Hugging Face Hub model is pinned to the full commit sha of REVISION (default: its
    /// default branch). The token for gated or private models comes from HF_TOKEN or
    /// `hf auth login`. Once the branch has commits, any other model or revision is refused.
    /// A new branch takes its start commit's model; an orphan starts with none.
    Model {
        model: Option<String>,
        /// A model not on the Hub: kept as given; REVISION is required.
        #[arg(long, requires = "model")]
        local: bool,
    },
}

#[derive(Subcommand)]
enum RemoteAction {
    /// Add a remote: hf://buckets/<user>/<bucket>[/<prefix>] or a local directory (a relative
    /// path is from the folder holding .stem/).
    Add { name: String, url: String },
    /// Remove a remote and its tracking refs.
    Remove { name: String },
}

/// Parse `args` (including the program name) and run; returns the exit code.
pub fn run<I, T>(args: I) -> i32
where
    I: IntoIterator<Item = T>,
    T: Into<OsString> + Clone,
{
    let cli = match Cli::try_parse_from(args) {
        Ok(cli) => cli,
        Err(e) => {
            let _ = e.print();
            return e.exit_code();
        }
    };
    init_logging();
    match execute(cli.command) {
        Ok(()) => 0,
        Err(e) => {
            let mut said = e.to_string();
            eprintln!("error: {said}");
            // A cause the message already carries (an I/O error's OS text) isn't repeated.
            let mut source = std::error::Error::source(&e);
            while let Some(cause) = source {
                let text = cause.to_string();
                if !said.contains(&text) {
                    eprintln!("  caused by: {text}");
                    said.push_str(&text);
                }
                source = cause.source();
            }
            if let Error::Diverged { upstream, .. } = &e {
                eprintln!(
                    "To take theirs: stem promote {upstream}, then redo your changes and push."
                );
            }
            1
        }
    }
}

/// Logs on stderr, filtered by `STEM_LOG` (tracing `EnvFilter` syntax); silent when unset.
fn init_logging() {
    let Some(spec) = std::env::var_os("STEM_LOG").filter(|s| !s.is_empty()) else {
        return;
    };
    let filter = match tracing_subscriber::EnvFilter::try_new(spec.to_string_lossy()) {
        Ok(filter) => filter,
        Err(e) => {
            eprintln!("warning: ignoring STEM_LOG: {e}");
            return;
        }
    };
    // Span close events carry the span's duration (e.g. commit phases at debug level).
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_span_events(tracing_subscriber::fmt::format::FmtSpan::CLOSE)
        .with_writer(std::io::stderr)
        .try_init();
}

fn open() -> stemmatic_core::Result<Store> {
    Store::discover(&std::env::current_dir().map_err(|source| Error::Io {
        path: ".".into(),
        source,
    })?)
}

/// A transfer progress bar on stderr; indicatif draws nothing when stderr isn't a terminal.
struct Bar(indicatif::ProgressBar);

impl Bar {
    fn new() -> Self {
        let bar = indicatif::ProgressBar::hidden();
        bar.set_style(
            indicatif::ProgressStyle::with_template(
                "{msg} [{bar:30}] {bytes}/{total_bytes} {bytes_per_sec} eta {eta}",
            )
            .expect("valid template")
            .progress_chars("=> "),
        );
        Self(bar)
    }
}

impl stemmatic_core::Progress for Bar {
    fn start(&self, files: usize, bytes: u64) {
        self.0
            .set_draw_target(indicatif::ProgressDrawTarget::stderr());
        self.0.reset();
        self.0.set_length(bytes);
        self.0.set_message(format!("{files} objects"));
    }
    fn advance(&self, bytes: u64) {
        self.0.inc(bytes);
    }
    fn finish(&self) {
        self.0.finish_and_clear();
    }
}

fn connect(store: &Store, name: &str) -> stemmatic_core::Result<Box<dyn stemmatic_core::Remote>> {
    stemmatic_hf::connect(&store.remote_url(name)?)
}

/// A commit's model (`name@rev`), or its width when no model was recorded.
fn model_name(c: &Commit) -> String {
    match &c.space.space.model {
        Some(m) => m.to_string(),
        None => format!("{}-d vectors", c.space.space.dims),
    }
}

/// After a fast-forward (pull, merge, promote) from `old` to `new`: say so when the branch's
/// model changed.
fn model_change(
    store: &Store,
    branch: &str,
    old: Option<stemmatic_core::ObjectId>,
    new: stemmatic_core::ObjectId,
) -> stemmatic_core::Result<()> {
    let Some(old) = old.filter(|&old| old != new) else {
        return Ok(());
    };
    let (a, b) = (
        model_name(&Commit::read(store, old)?),
        model_name(&Commit::read(store, new)?),
    );
    if a != b {
        println!("{branch}: model changed {a} -> {b} (embed queries with the new model)");
    }
    Ok(())
}

/// `old..new`, or `new branch at new`.
fn moved(old: Option<stemmatic_core::ObjectId>, new: stemmatic_core::ObjectId) -> String {
    match old {
        Some(old) => format!("{}..{}", old.short(), new.short()),
        None => format!("new branch at {}", new.short()),
    }
}

fn size(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut value = bytes as f64;
    let mut unit = 0;
    while value >= 1024.0 && unit + 1 < UNITS.len() {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{bytes} B")
    } else {
        format!("{value:.1} {}", UNITS[unit])
    }
}

/// `promote` / `rollback`: both replace the whole set, so say which ids that cost or brought.
fn switch_to(
    revision: &str,
    message: Option<String>,
    rollback: bool,
) -> stemmatic_core::Result<()> {
    let store = open()?;
    let opts = stemmatic_core::PromoteOptions {
        message,
        ..Default::default()
    };
    let (p, done) = if rollback {
        (
            stemmatic_core::rollback(&store, revision, &opts)?,
            "rolled back to",
        )
    } else {
        (
            stemmatic_core::promote(&store, revision, &opts)?,
            "promoted",
        )
    };
    if p.up_to_date() {
        println!("{}: already has {revision}'s vectors", p.branch);
    } else {
        let delta = if p.old.is_some() {
            format!("; +{} / -{} ids vs {}", p.added, p.removed, p.branch)
        } else {
            String::new()
        };
        let how = if p.fast_forward {
            format!("fast-forward{delta}")
        } else {
            let model = model_name(&Commit::read(&store, p.new)?);
            format!("{done} {revision}; now {model}{delta}")
        };
        println!("{}: {} ({how})", p.branch, moved(p.old, p.new));
        if p.fast_forward {
            model_change(&store, &p.branch, p.old, p.new)?;
        }
    }
    for kind in &p.lost_hashes {
        println!("note: {revision} records no {}", kind.name());
    }
    Ok(())
}

fn execute(command: Command) -> stemmatic_core::Result<()> {
    match command {
        Command::Push {
            remote,
            branch,
            force,
            delete,
        } => {
            let store = open()?;
            let branch = match branch {
                Some(b) => b,
                None => stemmatic_core::current_branch(&store)?.ok_or(Error::DetachedHead)?,
            };
            let target = connect(&store, &remote)?;
            if delete {
                let old = stemmatic_core::push_delete(&store, &remote, &*target, &branch)?;
                println!("{remote}/{branch}: deleted (was {})", old.short());
                return Ok(());
            }
            let r = stemmatic_core::push(&store, &remote, &*target, &branch, force, &Bar::new())?;
            if r.up_to_date() {
                println!("{remote}/{branch}: up to date");
            } else {
                let forced = if force { " (forced)" } else { "" };
                println!(
                    "{remote}/{branch}: {}{forced} ({} objects, {})",
                    moved(r.old, r.new),
                    r.objects,
                    size(r.bytes)
                );
            }
        }
        Command::Fetch { remote, prune } => {
            let store = open()?;
            let source = connect(&store, &remote)?;
            let r = stemmatic_core::fetch(&store, &remote, &*source, prune, &Bar::new())?;
            for (branch, old, new) in &r.updated {
                println!("{remote}/{branch}: {}", moved(*old, *new));
            }
            for (branch, id) in &r.gone {
                if r.pruned.contains(branch) {
                    println!(
                        "{remote}/{branch}: deleted (gone from the remote; was {})",
                        id.short()
                    );
                } else {
                    println!(
                        "{remote}/{branch}: gone from the remote (stem fetch --prune deletes it)"
                    );
                }
            }
            if !r.updated.is_empty() {
                println!("fetched {} objects ({})", r.objects, size(r.bytes));
            } else if r.gone.is_empty() {
                println!("{remote}: up to date");
            }
        }
        Command::Pull { remote, branch } => {
            let store = open()?;
            let source = connect(&store, &remote)?;
            let r =
                stemmatic_core::pull(&store, &remote, &*source, branch.as_deref(), &Bar::new())?;
            if r.up_to_date() {
                println!("{}: up to date", r.branch);
            } else {
                println!(
                    "{}: {} (fast-forward; fetched {} objects, {})",
                    r.branch,
                    moved(r.old, r.new),
                    r.fetch.objects,
                    size(r.fetch.bytes)
                );
                model_change(&store, &r.branch, r.old, r.new)?;
            }
        }
        Command::Promote { revision, message } => switch_to(&revision, message, false)?,
        Command::Rollback { revision, message } => switch_to(&revision, message, true)?,
        Command::Branch {
            name,
            verbose,
            remotes,
            show_current,
            start,
            delete,
            force_delete,
        } => {
            let store = open()?;
            match name {
                None if show_current => {
                    if let Some(b) = stemmatic_core::current_branch(&store)? {
                        println!("{b}");
                    }
                }
                Some(name) if delete || force_delete => {
                    let id = stemmatic_core::delete_branch(&store, &name, force_delete)?;
                    println!("Deleted branch {name} (was {})", id.short());
                }
                Some(name) => {
                    let id = stemmatic_core::create_branch(&store, &name, &start)?;
                    println!("Created branch {name} at {}", id.short());
                }
                None if remotes => {
                    let mut rows = Vec::new();
                    for remote in store.remotes()?.into_keys() {
                        for (b, id) in store.remote_refs(&remote)? {
                            rows.push(Row {
                                current: false,
                                name: format!("{remote}/{b}"),
                                tip: Some((id, Commit::read(&store, id)?)),
                                notes: Vec::new(),
                            });
                        }
                    }
                    print_branches(&rows, verbose);
                }
                None => print_branches(&branch_rows(&store, verbose)?, verbose),
            }
        }
        Command::Checkout {
            target,
            create,
            orphan,
            force,
        } => {
            let store = open()?;
            let co = if orphan {
                stemmatic_core::checkout_orphan(&store, &target, force)?
            } else {
                stemmatic_core::checkout(&store, &target, create, force)?
            };
            if co.discarded_index {
                println!("Discarded staged changes");
            }
            match (&co.head, co.commit) {
                (Head::Branch(b), Some(id)) if create => {
                    println!("Switched to a new branch {b} at {}", id.short());
                }
                (Head::Branch(b), Some(id)) => println!("Switched to branch {b} at {}", id.short()),
                (Head::Branch(b), None) => {
                    println!("Switched to a new branch {b} (no commits yet)")
                }
                (Head::Detached(id), _) => println!("HEAD is now detached at {}", id.short()),
            }
        }
        Command::Merge { revision, ff_only } => {
            if !ff_only {
                return Err(Error::InvalidInput(
                    "only fast-forward merges are supported; pass --ff-only".into(),
                ));
            }
            let store = open()?;
            let m = stemmatic_core::merge_ff_only(&store, &revision)?;
            if m.up_to_date() {
                println!("{}: already up to date", m.branch);
            } else {
                println!("{}: {} (fast-forward)", m.branch, moved(m.old, m.new));
                model_change(&store, &m.branch, m.old, m.new)?;
            }
        }
        Command::Gc { dry_run } => {
            let r = stemmatic_core::gc(&open()?, dry_run)?;
            let verb = if dry_run { "would remove" } else { "removed" };
            if dry_run {
                for &((id, kind), bytes) in &r.objects {
                    println!("{id} {} {}", kind.ext(), size(bytes));
                }
            }
            println!("{verb} {} object(s), {}", r.objects.len(), size(r.bytes()));
            if r.tmp_files > 0 {
                println!("{verb} {} temp file(s), {}", r.tmp_files, size(r.tmp_bytes));
            }
            for ((id, kind), reason) in &r.skipped {
                eprintln!("skipped {id} {}: {reason}", kind.ext());
            }
        }
        Command::Diff { a, b, top, json } => {
            let store = open()?;
            let (ia, ib) = (resolve(&store, &a)?, resolve(&store, &b)?);
            let r = stemmatic_core::diff(&store, ia, ib, top)?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&r).expect("report serializes")
                );
            } else {
                print_diff(&store, &a, &b, &r)?;
            }
        }
        Command::Config {
            setting: ConfigSetting::Model { model, local },
        } => {
            let store = open()?;
            let model = match model {
                Some(spec) => Some(stemmatic_core::set_model(
                    &store,
                    Model::parse(&spec),
                    local,
                    &stemmatic_hf::HubModels,
                )?),
                None => stemmatic_core::model(&store)?,
            };
            if let Some(m) = model {
                println!("{m}");
            }
        }
        Command::Remote { action } => {
            let store = open()?;
            match action {
                Some(RemoteAction::Add { name, url }) => store.add_remote(&name, &url)?,
                Some(RemoteAction::Remove { name }) => store.remove_remote(&name)?,
                None => {
                    for (name, url) in store.remotes()? {
                        println!("{name}\t{url}");
                    }
                }
            }
        }
        Command::Init { dir } => {
            let dir = dir.unwrap_or_else(|| ".".into());
            let store = Store::init(&dir)?;
            let root = std::path::absolute(store.root()).unwrap_or_else(|_| store.root().into());
            println!(
                "Initialized empty stemmatic repository in {}",
                root.display()
            );
        }
        Command::Add {
            file,
            ids,
            patch,
            store_text,
            threads,
        } => {
            let store = open()?;
            let mut opts = AddOptions {
                patch,
                store_text,
                ..AddOptions::default()
            };
            if let Some(t) = threads {
                opts.threads = t;
            }
            let start = Instant::now();
            let report = add_file(&store, &file, ids.as_deref(), &opts)?;
            let dims = report.dims;
            let secs = start.elapsed().as_secs_f64();
            let gb = (report.rows * dims * 4) as f64 / 1e9;
            println!(
                "staged {} rows x {dims} dims in {} shard(s): {gb:.2} GB in {secs:.2} s ({:.2} GB/s)",
                report.rows,
                report.shards.len(),
                gb / secs.max(1e-9)
            );
        }
        Command::Rm { mut ids, from } => {
            if let Some(path) = from {
                let from = Ids::read_all(&path)?;
                ids.extend(from.slice(0, from.len()).into_iter().map(String::from));
            }
            if ids.is_empty() {
                return Err(Error::InvalidInput("no ids given".into()));
            }
            let n = rm(&open()?, &ids)?;
            println!("staged {n} deletion(s)");
        }
        Command::Reset => {
            if stemmatic_core::reset(&open()?)? {
                println!("Discarded staged changes");
            }
        }
        Command::Commit { message } => {
            let store = open()?;
            let opts = CommitOptions {
                message,
                created_at: None,
            };
            let id = commit(&store, &opts)?;
            let c = Commit::read(&store, id)?;
            let branch = stemmatic_core::current_branch(&store)?.unwrap_or_else(|| "HEAD".into());
            println!("[{branch} {}] {}", id.short(), subject(&c.message));
            println!(
                " {} rows, {} segment(s), {} shard(s)",
                c.stats.count,
                c.manifest.len(),
                c.shards.len()
            );
        }
        Command::Log {
            revision,
            oneline,
            max_count,
        } => {
            let store = open()?;
            let start = resolve(&store, &revision)?;
            for entry in log(&store, start).take(max_count.unwrap_or(usize::MAX)) {
                let (id, c) = entry?;
                print_commit(&id, &c, oneline);
            }
        }
        Command::Status => {
            let store = open()?;
            let s = stemmatic_core::status(&store)?;
            match (&s.head, s.commit) {
                (Head::Branch(b), Some(id)) => println!("On branch {b}, commit {}", id.short()),
                (Head::Branch(b), None) => println!("On branch {b} (no commits yet)"),
                (Head::Detached(id), _) => println!("HEAD detached at {}", id.short()),
            }
            if let Head::Branch(b) = &s.head {
                for up in &s.upstreams {
                    // status never contacts the remote: it compares with the tracking ref.
                    println!("{}/{b} (as of last fetch): {}", up.remote, sync_state(up));
                }
            }
            let st = &s.staged;
            if st.is_empty() {
                println!("Nothing staged");
            } else {
                let kind = if s.patch { "patch" } else { "whole set" };
                println!(
                    "Staged ({kind}): {} new, {} existing, {} deleted",
                    st.new, st.existing, st.deleted
                );
                if let Some(space) = &s.space {
                    println!("  space: {}", describe_space(space));
                }
            }
        }
        Command::Plan { chunks, at, output } => {
            let store = open()?;
            let rev = at.as_deref().unwrap_or("HEAD");
            let commit = match resolve(&store, rev) {
                Ok(id) => Some(id),
                Err(Error::UnbornBranch(_)) if at.is_none() => None,
                Err(e) => return Err(e),
            };
            let table = stemmatic_core::table::Table::read_chunks(&chunks)?;
            let p = stemmatic_core::plan(&store, commit, table.ids, table.lineage)?;
            let against = commit.map_or_else(
                || "nothing committed".to_owned(),
                |id| format!("{} ({rev})", id.short()),
            );
            println!(
                "plan against {against}: {} new, {} stale, {} deleted, {} unchanged",
                p.new.len(),
                p.stale.len(),
                p.deleted.len(),
                p.unchanged
            );
            match &p.all_stale {
                Some(stemmatic_core::StaleAll::MissingHash(kind)) => println!(
                    "all kept chunks are stale: the input has no {}, but {rev} records one",
                    kind.name()
                ),
                Some(stemmatic_core::StaleAll::Unrecorded(kind)) => println!(
                    "all kept chunks are stale: {rev} records no {}",
                    kind.name()
                ),
                None => {}
            }
            if let Some(dir) = output {
                fs::create_dir_all(&dir).map_err(|source| Error::Io {
                    path: dir.clone(),
                    source,
                })?;
                for (name, ids) in [
                    ("new", &p.new),
                    ("stale", &p.stale),
                    ("deleted", &p.deleted),
                ] {
                    let path = dir.join(format!("{name}.txt"));
                    let text: String = ids.iter().map(|id| format!("{id}\n")).collect();
                    fs::write(&path, text).map_err(|source| Error::Io { path, source })?;
                }
                println!(
                    "wrote new.txt, stale.txt and deleted.txt to {}",
                    dir.display()
                );
            }
        }
        Command::Show {
            target,
            at,
            history,
            chunk,
        } => {
            let store = open()?;
            let explicit = chunk || history || at.is_some();
            if !explicit {
                match resolve(&store, &target) {
                    Ok(id) => {
                        show_commit(&id, &Commit::read(&store, id)?);
                        return Ok(());
                    }
                    Err(Error::UnknownRevision(_)) => {}
                    Err(e) => return Err(e),
                }
            }
            let rev = at.unwrap_or_else(|| "HEAD".into());
            let id = resolve(&store, &rev)?;
            let record = Commit::read(&store, id)?.lookup(&store, &target)?;
            let changes = if history {
                stemmatic_core::chunk_history(&store, &target, id)?
            } else {
                Vec::new()
            };
            match &record {
                Some(r) => show_record(&store, r, &id, &rev)?,
                // Never committed: no history to show (often a typo, or a commit id).
                None if history && changes.is_empty() => {
                    println!(
                        "chunk {target}: not in {} ({rev}), and in no commit before it",
                        id.short()
                    );
                    return Ok(());
                }
                None if history => println!("chunk {target}: not in {} ({rev})", id.short()),
                None if explicit => {
                    return Err(Error::UnknownChunk {
                        chunk_id: target,
                        rev,
                    });
                }
                None => {
                    return Err(Error::InvalidInput(format!(
                        "{target:?} is neither a revision nor a chunk id in HEAD"
                    )));
                }
            }
            if history {
                println!();
                println!("History (newest first):");
                for change in changes {
                    let c = Commit::read(&store, change.commit)?;
                    println!(
                        "  {} {}  {:<24} {}",
                        change.commit.short(),
                        c.created_at,
                        describe_change(change.kind),
                        subject(&c.message)
                    );
                }
            }
        }
        Command::Export {
            revision,
            output,
            ids,
        } => {
            let store = open()?;
            let id = resolve(&store, &revision)?;
            let ids = ids.unwrap_or_else(|| sibling_ids(&output));
            let rows = export(&store, id, &output, &ids)?;
            println!(
                "exported {rows} rows of {} to {} (+ {})",
                id.short(),
                output.display(),
                ids.display()
            );
        }
    }
    Ok(())
}

fn show_commit(id: &stemmatic_core::ObjectId, c: &Commit) {
    let parents: Vec<String> = c.parents.iter().map(|p| p.short()).collect();
    let parents = if parents.is_empty() {
        "(none: root commit)".to_owned()
    } else {
        parents.join(" ")
    };
    println!("commit {id}");
    println!("Parents:     {parents}");
    println!("Date:        {}", c.created_at);
    println!("Space:       {}", describe_space(&c.space.space));
    println!("Fingerprint: {}", c.space.fingerprint);
    if let Some(ch) = &c.chunker {
        println!("Chunker:     {}", ch.fingerprint);
    }
    println!("Rows:        {}", c.stats.count);
    println!(
        "Storage:     {} segment(s), {} shard(s)",
        c.manifest.len(),
        c.shards.len()
    );
    println!();
    for line in c.message.lines() {
        println!("    {line}");
    }
}

/// `model@rev`, or `(unspecified)`.
fn model_label(s: &stemmatic_core::Space) -> String {
    s.model
        .as_ref()
        .map_or_else(|| "(unspecified)".to_owned(), ToString::to_string)
}

/// `model@rev, dims x dtype[, normalized]`.
fn describe_space(s: &stemmatic_core::Space) -> String {
    let normalized = if s.normalized { ", normalized" } else { "" };
    format!("{}, {} x {}{normalized}", model_label(s), s.dims, s.dtype)
}

/// `up to date`, `N ahead`, `N behind` or `A ahead, B behind (diverged)`.
fn sync_state(up: &stemmatic_core::Upstream) -> String {
    match (up.ahead, up.behind) {
        (0, 0) => "up to date".to_owned(),
        (a, 0) => format!("{a} ahead"),
        (0, b) => format!("{b} behind"),
        (a, b) => format!("{a} ahead, {b} behind (diverged)"),
    }
}

/// One line of `stem branch`.
struct Row {
    current: bool,
    name: String,
    /// `None` for a branch with no commits yet.
    tip: Option<(stemmatic_core::ObjectId, Commit)>,
    notes: Vec<String>,
}

/// The local branches (and a detached HEAD) with their notes: the relation to the current
/// branch, and upstreams that are out of sync (all of them with `verbose`).
fn branch_rows(store: &Store, verbose: bool) -> stemmatic_core::Result<Vec<Row>> {
    let mut rows = Vec::new();
    if let Head::Detached(id) = store.head()? {
        rows.push(Row {
            current: true,
            name: format!("(HEAD detached at {})", id.short()),
            tip: Some((id, Commit::read(store, id)?)),
            notes: Vec::new(),
        });
    }
    let current = stemmatic_core::current_branch(store)?.unwrap_or_default();
    for b in stemmatic_core::branch_list(store)? {
        let mut notes = Vec::new();
        match b.relation {
            Some(stemmatic_core::Relation::Promoted) => {
                notes.push(format!("promoted to {current}"))
            }
            Some(stemmatic_core::Relation::Contained) => notes.push(format!("in {current}")),
            None => {}
        }
        for up in &b.upstreams {
            if verbose || up.ahead + up.behind > 0 {
                notes.push(format!("{}: {}", up.remote, sync_state(up)));
            }
        }
        rows.push(Row {
            current: b.current,
            name: b.name,
            tip: b.tip,
            notes,
        });
    }
    Ok(rows)
}

/// `rows` under one heading per embedding space: the current row's space first (with the
/// current row first in it), then in order of appearance; branches with no commits under
/// `(no commits yet)`.
fn print_branches(rows: &[Row], verbose: bool) {
    type Space<'a> = Option<&'a stemmatic_core::commit::CommitSpace>;
    let mut groups: Vec<(Space, Vec<&Row>)> = Vec::new();
    // Grouped in order of first appearance, so the current row goes first.
    let current = rows.iter().filter(|r| r.current);
    for row in current.chain(rows.iter().filter(|r| !r.current)) {
        let space = row.tip.as_ref().map(|(_, c)| &c.space);
        let fp = space.map(|s| &s.fingerprint);
        match groups
            .iter_mut()
            .find(|(s, _)| s.map(|s| &s.fingerprint) == fp)
        {
            Some((_, group)) => group.push(row),
            None => groups.push((space, vec![row])),
        }
    }

    let plain: Vec<String> = groups.iter().map(|(s, _)| heading(*s, verbose)).collect();
    let mut labels = plain.clone();
    // Spaces that would read the same (the plain heading leaves out dtype and normalized):
    // name only the fields that tell them apart.
    for (i, (space, _)) in groups.iter().enumerate() {
        let Some(s) = space.map(|s| &s.space) else {
            continue;
        };
        let twins: Vec<&stemmatic_core::Space> = groups
            .iter()
            .zip(&plain)
            .filter(|(_, label)| **label == plain[i])
            .filter_map(|((t, _), _)| t.map(|t| &t.space))
            .collect();
        if twins.iter().any(|t| t.dtype != s.dtype) {
            labels[i] += &format!(", {}", s.dtype);
        }
        if twins.iter().any(|t| t.normalized != s.normalized) {
            labels[i] += if s.normalized {
                ", normalized"
            } else {
                ", not normalized"
            };
        }
    }

    let width = rows
        .iter()
        .map(|r| r.name.chars().count())
        .max()
        .unwrap_or(0);
    for (i, ((_, group), label)) in groups.iter().zip(labels).enumerate() {
        if i > 0 {
            println!();
        }
        println!("{label}");
        for r in group {
            let mark = if r.current { '*' } else { ' ' };
            let mut line = format!("  {mark} {:<width$}", r.name);
            if verbose && let Some((id, c)) = &r.tip {
                let notes = if r.notes.is_empty() {
                    String::new()
                } else {
                    format!("[{}] ", r.notes.join("; "))
                };
                line += &format!("  {}  {notes}{}", id.short(), subject(&c.message));
            } else if !r.notes.is_empty() {
                line += &format!("  {}", r.notes.join("; "));
            }
            println!("{}", line.trim_end());
        }
    }
}

/// `model[@rev]  N-d`; with `verbose`, the full space and a short fingerprint.
fn heading(space: Option<&stemmatic_core::commit::CommitSpace>, verbose: bool) -> String {
    let Some(s) = space else {
        return "(no commits yet)".to_owned();
    };
    if verbose {
        let fp = s.fingerprint.get(..12).unwrap_or(&s.fingerprint);
        format!("{}  fp {fp}", describe_space(&s.space))
    } else {
        format!("{}  {}-d", model_label(&s.space), s.space.dims)
    }
}

fn print_diff(
    store: &Store,
    a: &str,
    b: &str,
    r: &stemmatic_core::DiffReport,
) -> stemmatic_core::Result<()> {
    let (ca, cb) = (Commit::read(store, r.a)?, Commit::read(store, r.b)?);
    println!("diff {a} ({}) .. {b} ({})", r.a.short(), r.b.short());
    if r.same_space {
        println!("space:  {}", describe_space(&ca.space.space));
    } else {
        println!(
            "space:  {} -> {}; vectors not comparable",
            describe_space(&ca.space.space),
            describe_space(&cb.space.space)
        );
    }
    println!(
        "chunks: {} added, {} removed, {} changed, {} unchanged",
        r.added, r.removed, r.changed, r.unchanged
    );
    match &r.drift {
        Some(d) if d.count > 0 => {
            println!(
                "drift (1 - cos) of the {} changed: mean {}  p50 {}  p95 {}  max {}",
                d.count,
                sig3(d.mean),
                sig3(d.p50.into()),
                sig3(d.p95.into()),
                sig3(d.max.into())
            );
            println!("most moved:");
            for m in &d.most_moved {
                println!("  {:>8}  {}", sig3(m.distance.into()), m.chunk_id);
            }
        }
        Some(_) => println!("drift:  none (no vector changed)"),
        None => {} // across spaces: the space line says why
    }
    Ok(())
}

/// 3 significant digits, so float noise doesn't read as zero: `0.400`, `0.0123`, `6.60e-7`
/// (scientific below 1e-3); exact zero is `0`.
fn sig3(x: f64) -> String {
    if x == 0.0 {
        return "0".into();
    }
    let sci = format!("{x:.2e}");
    let exp: i32 = sci
        .split_once('e')
        .map_or(0, |(_, e)| e.parse().unwrap_or(0));
    if exp < -3 {
        sci
    } else {
        format!("{x:.*}", (2 - exp).max(0) as usize)
    }
}

fn show_record(
    store: &Store,
    r: &stemmatic_core::Record,
    commit: &stemmatic_core::ObjectId,
    rev: &str,
) -> stemmatic_core::Result<()> {
    let v = stemmatic_core::record_vector(store, r)?;
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    let head: Vec<String> = v.iter().take(4).map(|&x| sig3(x.into())).collect();
    let more = if v.len() > 4 { ", …" } else { "" };
    let hex = |h: &[u8; 32]| stemmatic_core::ObjectId::from_bytes(*h).to_hex();
    println!("chunk {} in {} ({rev})", r.chunk_id, commit.short());
    println!(
        "Shard:       {} row {}",
        r.location.shard.short(),
        r.location.row
    );
    println!(
        "Vector:      [{}{more}] ({} dims, norm {norm:.4})",
        head.join(", "),
        v.len()
    );
    // Only the hash kinds this chunk has: any modality, so a source hash alone is normal.
    if let Some(h) = &r.text_hash {
        println!("Text hash:   {}", hex(h));
    }
    if let Some(h) = &r.source_hash {
        println!("Source hash: {}", hex(h));
    }
    if let Some(text) = &r.text {
        println!("Text:        {text}");
    }
    Ok(())
}

fn describe_change(kind: stemmatic_core::ChangeKind) -> String {
    match kind {
        stemmatic_core::ChangeKind::Added => "added".into(),
        stemmatic_core::ChangeKind::Deleted => "deleted".into(),
        stemmatic_core::ChangeKind::Modified {
            vector,
            text,
            source,
        } => [
            (vector, "vector changed"),
            (text, "text changed"),
            (source, "source changed"),
        ]
        .iter()
        .filter(|(on, _)| *on)
        .map(|(_, what)| *what)
        .collect::<Vec<_>>()
        .join(", "),
    }
}

fn subject(message: &str) -> &str {
    message.lines().next().unwrap_or_default()
}

fn print_commit(id: &stemmatic_core::ObjectId, c: &Commit, oneline: bool) {
    if oneline {
        println!(
            "{} {} ({} rows)",
            id.short(),
            subject(&c.message),
            c.stats.count
        );
        return;
    }
    println!("commit {id}");
    println!("Date:   {}", c.created_at);
    println!("Space:  {}", describe_space(&c.space.space));
    println!("Rows:   {}", c.stats.count);
    println!();
    for line in c.message.lines() {
        println!("    {line}");
    }
    println!();
}
