//! The `qvr` command line. [`run`] never exits the process, so the Python package can call
//! it as its console entry point.

use std::ffi::OsString;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use clap::{Parser, Subcommand};
use qvr_core::{
    AddOptions, Chunker, Commit, CommitOptions, Error, Head, Model, Store, add_file, commit,
    export, log, resolve, rm, sibling_ids,
};

#[derive(Parser)]
#[command(name = "qvr", version, about = "Version control for embeddings")]
struct Cli {
    /// More logging on stderr (-v info, -vv debug).
    #[arg(short, long, global = true, action = clap::ArgAction::Count)]
    verbose: u8,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Create an empty repository (.qvr/) in DIR (default: current directory).
    Init { dir: Option<PathBuf> },
    /// Stage vectors: .npy / .safetensors (float32 rows x dims, ids from a sidecar), or
    /// .parquet / .arrow tables (id + vector columns, optional text/text_hash/source_hash).
    Add {
        file: PathBuf,
        /// Ids for .npy/.safetensors, one per line (default: <file stem>.ids.txt next to FILE).
        #[arg(long)]
        ids: Option<PathBuf>,
        /// The added rows are the whole set; on commit, all other rows are deleted.
        #[arg(long)]
        snapshot: bool,
        /// Model that produced the vectors, as NAME or NAME@REVISION.
        #[arg(long)]
        model: Option<String>,
        /// The vectors are L2-normalised.
        #[arg(long)]
        normalized: bool,
        /// Keep a table's `text` column in the manifest (by default only its hash is kept).
        #[arg(long)]
        store_text: bool,
        /// Writer threads (default: min(8, CPUs)).
        #[arg(long)]
        threads: Option<usize>,
    },
    /// Stage deletion of chunk ids.
    Rm {
        ids: Vec<String>,
        /// Also read ids from a file, one per line.
        #[arg(long)]
        from: Option<PathBuf>,
    },
    /// Record the staged changes as a new commit on the current branch.
    Commit {
        #[arg(short, long)]
        message: String,
        /// Fingerprint of the chunker config that produced the chunks.
        #[arg(long)]
        chunker_fp: Option<String>,
    },
    /// Show the current branch, staged changes and how it compares with each remote.
    Status,
    /// Compare a chunk table (id + text or text_hash, optional source_hash; no vectors) with a
    /// commit, and list which chunks are new, stale (need re-embedding) or deleted.
    Plan {
        chunks: PathBuf,
        /// Revision to compare with (default: HEAD; nothing committed means all new).
        #[arg(long)]
        at: Option<String>,
        /// Model the chunks will be embedded with, as NAME or NAME@REVISION.
        #[arg(long)]
        model: Option<String>,
        /// Fingerprint of the chunker that produced the table.
        #[arg(long)]
        chunker_fp: Option<String>,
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
    /// Compare revision A with B: added / removed / re-embedded chunks, cosine drift (same
    /// model), and with --eval how each side's top-k search results differ (across models too).
    Diff {
        a: String,
        #[arg(default_value = "HEAD")]
        b: String,
        /// Eval set (a name from `qvr eval list`, or a JSON file) to compare search results with.
        #[arg(long)]
        eval: Option<String>,
        /// Results compared per query (default: the eval set's k).
        #[arg(short, long, requires = "eval")]
        k: Option<usize>,
        /// List at most N most-moved chunks and most-changed queries.
        #[arg(long, default_value_t = 10)]
        top: usize,
        /// Print the report as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Write a revision's vectors to a .npy file plus an ids file (same order).
    Export {
        #[arg(default_value = "HEAD")]
        revision: String,
        #[arg(short, long)]
        output: PathBuf,
        /// Ids output (default: <output stem>.ids.txt).
        #[arg(long)]
        ids: Option<PathBuf>,
    },
    /// List branches (current marked `*`), create NAME at START, or delete with -d / -D.
    Branch {
        name: Option<String>,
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
        /// Start a new branch with no commits (e.g. for another embedding model).
        #[arg(long)]
        orphan: bool,
        /// Discard staged changes instead of refusing.
        #[arg(short, long)]
        force: bool,
    },
    /// Fast-forward the current branch to REVISION.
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
        /// Commit message (default: `promote REVISION (<old model> -> <new model>)`).
        #[arg(short, long)]
        message: Option<String>,
    },
    /// Delete objects no branch, remote-tracking ref, HEAD or staged change can reach.
    Gc {
        /// List what would be deleted, and delete nothing.
        #[arg(short = 'n', long)]
        dry_run: bool,
    },
    /// Manage eval sets: named queries in .qvr/evals/ that `diff --eval` searches with.
    Eval {
        #[command(subcommand)]
        action: EvalAction,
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
    },
    /// Fetch, then fast-forward the current branch to `<remote>/<branch>`.
    Pull {
        #[arg(default_value = "origin")]
        remote: String,
        /// Remote branch to pull (default: the current branch's name).
        branch: Option<String>,
    },
}

#[derive(Subcommand)]
enum RemoteAction {
    /// Add a remote: hf://buckets/<user>/<bucket>[/<prefix>] or a local directory.
    Add { name: String, url: String },
    /// Remove a remote and its tracking refs.
    Remove { name: String },
}

#[derive(Subcommand)]
enum EvalAction {
    /// List eval sets, each space they cover, and the branches whose tip is in that space.
    List,
    /// Validate FILE and store it as NAME. FILE is JSON: {"k": 10, "queries": [{"id", "text"?}],
    /// "vectors": {"<space fingerprint>": [[f32, ...], ...]}}, one vector per query and space
    /// (`qvr show` prints a commit's fingerprint).
    Add {
        name: String,
        file: PathBuf,
        /// Replace an existing eval set of that name.
        #[arg(short, long)]
        force: bool,
    },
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
    init_logging(cli.verbose);
    match execute(cli.command) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("error: {e}");
            let mut source = std::error::Error::source(&e);
            while let Some(cause) = source {
                eprintln!("  caused by: {cause}");
                source = cause.source();
            }
            1
        }
    }
}

fn init_logging(verbose: u8) {
    if verbose == 0 {
        return;
    }
    let level = if verbose == 1 {
        tracing_subscriber::filter::LevelFilter::INFO
    } else {
        tracing_subscriber::filter::LevelFilter::DEBUG
    };
    let _ = tracing_subscriber::fmt()
        .with_max_level(level)
        .with_writer(std::io::stderr)
        .try_init();
}

fn open() -> qvr_core::Result<Store> {
    Store::discover(&std::env::current_dir().map_err(|source| Error::Io {
        path: ".".into(),
        source,
    })?)
}

fn parse_model(spec: &str) -> Model {
    match spec.rsplit_once('@') {
        Some((name, revision)) if !name.is_empty() && !revision.is_empty() => Model {
            name: name.into(),
            revision: Some(revision.into()),
        },
        _ => Model {
            name: spec.into(),
            revision: None,
        },
    }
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

impl qvr_core::Progress for Bar {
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

fn connect(store: &Store, name: &str) -> qvr_core::Result<Box<dyn qvr_core::Remote>> {
    qvr_hf::connect(&store.remote_url(name)?)
}

fn current_branch(store: &Store) -> qvr_core::Result<String> {
    match store.head()? {
        Head::Branch(branch) => Ok(branch),
        Head::Detached(_) => Err(Error::DetachedHead),
    }
}

/// A commit's model name, or its width when no model was recorded.
fn model_name(c: &Commit) -> String {
    match &c.space.space.model {
        Some(m) => m.name.clone(),
        None => format!("{}-d vectors", c.space.space.dims),
    }
}

/// `old..new`, or `new branch at new`.
fn moved(old: Option<qvr_core::ObjectId>, new: qvr_core::ObjectId) -> String {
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

fn execute(command: Command) -> qvr_core::Result<()> {
    match command {
        Command::Push {
            remote,
            branch,
            force,
            delete,
        } => {
            let store = open()?;
            let branch = branch.map_or_else(|| current_branch(&store), Ok)?;
            let target = connect(&store, &remote)?;
            if delete {
                let old = qvr_core::push_delete(&store, &remote, &*target, &branch)?;
                println!("{remote}/{branch}: deleted (was {})", old.short());
                return Ok(());
            }
            let r = qvr_core::push(&store, &remote, &*target, &branch, force, &Bar::new())?;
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
        Command::Fetch { remote } => {
            let store = open()?;
            let source = connect(&store, &remote)?;
            let r = qvr_core::fetch(&store, &remote, &*source, &Bar::new())?;
            for (branch, old, new) in &r.updated {
                println!("{remote}/{branch}: {}", moved(*old, *new));
            }
            if r.updated.is_empty() {
                println!("{remote}: up to date");
            } else {
                println!("fetched {} objects ({})", r.objects, size(r.bytes));
            }
        }
        Command::Pull { remote, branch } => {
            let store = open()?;
            let source = connect(&store, &remote)?;
            let r = qvr_core::pull(&store, &remote, &*source, branch.as_deref(), &Bar::new())?;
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
                if let Some(old) = r.old {
                    let (a, b) = (Commit::read(&store, old)?, Commit::read(&store, r.new)?);
                    if a.space.fingerprint != b.space.fingerprint {
                        println!(
                            "{}: model changed {} -> {} (embed queries with the new model)",
                            r.branch,
                            model_name(&a),
                            model_name(&b)
                        );
                    }
                }
            }
        }
        Command::Promote { revision, message } => {
            let store = open()?;
            let opts = qvr_core::PromoteOptions {
                message,
                ..Default::default()
            };
            let p = qvr_core::promote(&store, &revision, &opts)?;
            if p.up_to_date() {
                println!("{}: already has {revision}'s vectors", p.branch);
            } else if p.fast_forward {
                println!("{}: {} (fast-forward)", p.branch, moved(p.old, p.new));
            } else {
                let model = model_name(&Commit::read(&store, p.new)?);
                println!(
                    "{}: {} (promoted {revision}; now {model})",
                    p.branch,
                    moved(p.old, p.new)
                );
            }
        }
        Command::Branch {
            name,
            start,
            delete,
            force_delete,
        } => {
            let store = open()?;
            match name {
                Some(name) if delete || force_delete => {
                    let id = qvr_core::delete_branch(&store, &name, force_delete)?;
                    println!("Deleted branch {name} (was {})", id.short());
                }
                Some(name) => {
                    let id = qvr_core::create_branch(&store, &name, &start)?;
                    println!("Created branch {name} at {}", id.short());
                }
                None => {
                    let current = qvr_core::current_branch(&store)?;
                    if let Head::Detached(id) = store.head()? {
                        println!("* (HEAD detached at {})", id.short());
                    }
                    let list = qvr_core::branches(&store)?;
                    if let Some(b) = &current
                        && !list.iter().any(|(n, _)| n == b)
                    {
                        println!("* {b} (no commits yet)");
                    }
                    for (b, id) in list {
                        let mark = if current.as_deref() == Some(&b) {
                            '*'
                        } else {
                            ' '
                        };
                        println!("{mark} {b}\t{}", id.short());
                    }
                }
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
                qvr_core::checkout_orphan(&store, &target, force)?
            } else {
                qvr_core::checkout(&store, &target, create, force)?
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
            let m = qvr_core::merge_ff_only(&open()?, &revision)?;
            if m.up_to_date() {
                println!("{}: already up to date", m.branch);
            } else {
                println!("{}: {} (fast-forward)", m.branch, moved(m.old, m.new));
            }
        }
        Command::Gc { dry_run } => {
            let r = qvr_core::gc(&open()?, dry_run)?;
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
        Command::Diff {
            a,
            b,
            eval,
            k,
            top,
            json,
        } => {
            let store = open()?;
            let (ia, ib) = (resolve(&store, &a)?, resolve(&store, &b)?);
            let set = match eval {
                Some(name) => {
                    let mut set = qvr_core::eval::load(&store, &name)?;
                    if let Some(k) = k {
                        set.k = k;
                    }
                    Some(set)
                }
                None => None,
            };
            let r = qvr_core::diff(&store, ia, ib, set.as_ref(), top)?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&r).expect("report serializes")
                );
            } else {
                print_diff(&store, &a, &b, &r)?;
            }
        }
        Command::Eval { action } => {
            let store = open()?;
            let spaces = branch_spaces(&store)?;
            match action {
                EvalAction::Add { name, file, force } => {
                    let mut set = qvr_core::eval::read(&file)?;
                    set.name = name;
                    qvr_core::eval::save(&store, &set, force)?;
                    println!("saved eval set {}", set.name);
                    print_eval(&set, &spaces);
                }
                EvalAction::List => {
                    for name in qvr_core::eval::list(&store)? {
                        match qvr_core::eval::load(&store, &name) {
                            Ok(set) => print_eval(&set, &spaces),
                            Err(e) => eprintln!("{name}: {e}"),
                        }
                    }
                }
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
            println!("Initialized empty qvr repository in {}", root.display());
        }
        Command::Add {
            file,
            ids,
            snapshot,
            model,
            normalized,
            store_text,
            threads,
        } => {
            let store = open()?;
            let mut opts = AddOptions {
                model: model.as_deref().map(parse_model),
                normalized,
                snapshot,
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
                let text = fs::read_to_string(&path).map_err(|source| Error::Io {
                    path: path.clone(),
                    source,
                })?;
                ids.extend(
                    text.lines()
                        .map(|l| l.trim_end_matches('\r'))
                        .filter(|l| !l.is_empty())
                        .map(String::from),
                );
            }
            if ids.is_empty() {
                return Err(Error::InvalidInput("no ids given".into()));
            }
            let n = rm(&open()?, &ids)?;
            println!("staged {n} deletion(s)");
        }
        Command::Commit {
            message,
            chunker_fp,
        } => {
            let store = open()?;
            let opts = CommitOptions {
                message: message.clone(),
                chunker: chunker_fp.map(|fingerprint| Chunker {
                    fingerprint,
                    config: Default::default(),
                }),
                created_at: None,
            };
            let id = commit(&store, &opts)?;
            let c = Commit::read(&store, id)?;
            let branch = match store.head()? {
                Head::Branch(b) => b,
                Head::Detached(_) => "HEAD".into(),
            };
            let first = message.lines().next().unwrap_or_default();
            println!("[{branch} {}] {first}", id.short());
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
                print_commit(&id.to_hex(), &id.short(), &c, oneline);
            }
        }
        Command::Status => {
            let store = open()?;
            let s = qvr_core::status(&store)?;
            match (&s.head, s.commit) {
                (Head::Branch(b), Some(id)) => println!("On branch {b} at {}", id.short()),
                (Head::Branch(b), None) => println!("On branch {b} (no commits yet)"),
                (Head::Detached(id), _) => println!("HEAD detached at {}", id.short()),
            }
            if let Head::Branch(b) = &s.head {
                for up in &s.upstreams {
                    let state = match (up.ahead, up.behind) {
                        (0, 0) => "up to date".to_owned(),
                        (a, 0) => format!("{a} ahead"),
                        (0, b) => format!("{b} behind"),
                        (a, b) => format!("{a} ahead, {b} behind (diverged)"),
                    };
                    println!("{}/{b}: {state}", up.remote);
                }
            }
            let st = &s.staged;
            if st.is_empty() && !s.snapshot {
                println!("Nothing staged");
            } else {
                let snapshot = if s.snapshot { " (snapshot)" } else { "" };
                println!(
                    "Staged{snapshot}: {} new, {} updated, {} deleted",
                    st.new, st.updated, st.deleted
                );
                if let Some(space) = &s.space {
                    println!("  space: {}", describe_space(space));
                }
            }
        }
        Command::Plan {
            chunks,
            at,
            model,
            chunker_fp,
            output,
        } => {
            let store = open()?;
            let commit = match &at {
                Some(rev) => Some(resolve(&store, rev)?),
                None => match resolve(&store, "HEAD") {
                    Ok(id) => Some(id),
                    Err(Error::UnbornBranch(_)) => None,
                    Err(e) => return Err(e),
                },
            };
            let table = qvr_core::table::Table::read_chunks(&chunks)?;
            let opts = qvr_core::PlanOptions {
                model: model.as_deref().map(parse_model),
                chunker_fp,
            };
            let p = qvr_core::plan(&store, commit, table.ids, table.lineage, &opts)?;
            let against = commit.map_or_else(
                || "nothing committed".to_owned(),
                |id| format!("{} ({})", id.short(), at.as_deref().unwrap_or("HEAD")),
            );
            println!(
                "plan against {against}: {} new, {} stale, {} deleted, {} unchanged",
                p.new.len(),
                p.stale.len(),
                p.deleted.len(),
                p.unchanged
            );
            match &p.all_stale {
                Some(qvr_core::StaleAll::Model { was, now }) => println!(
                    "every chunk is stale: model {} -> {}",
                    describe_model(was),
                    describe_model(now)
                ),
                Some(qvr_core::StaleAll::Chunker { was, now }) => {
                    println!("every chunk is stale: chunker {was} -> {now}");
                }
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
            match &record {
                Some(r) => show_record(&store, r, &id, &rev)?,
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
                for change in qvr_core::chunk_history(&store, &target, id)? {
                    let c = Commit::read(&store, change.commit)?;
                    let first = c.message.lines().next().unwrap_or_default();
                    println!(
                        "  {} {}  {:<24} {first}",
                        change.commit.short(),
                        c.created_at,
                        describe_change(change.kind)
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

fn show_commit(id: &qvr_core::ObjectId, c: &Commit) {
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

/// `name` or `name@revision`.
fn describe_model(m: &Model) -> String {
    m.revision
        .as_ref()
        .map_or_else(|| m.name.clone(), |r| format!("{}@{r}", m.name))
}

/// `model@rev, dims x dtype[, normalized]`.
fn describe_space(s: &qvr_core::Space) -> String {
    let model = s
        .model
        .as_ref()
        .map_or_else(|| "(unspecified)".to_owned(), describe_model);
    let normalized = if s.normalized { ", normalized" } else { "" };
    format!("{model}, {} x {}{normalized}", s.dims, s.dtype)
}

fn print_diff(store: &Store, a: &str, b: &str, r: &qvr_core::DiffReport) -> qvr_core::Result<()> {
    let (ca, cb) = (Commit::read(store, r.a)?, Commit::read(store, r.b)?);
    println!("diff {a} ({}) .. {b} ({})", r.a.short(), r.b.short());
    if r.same_space {
        println!("space:  {}", describe_space(&ca.space.space));
    } else {
        println!(
            "spaces: {} -> {}",
            describe_space(&ca.space.space),
            describe_space(&cb.space.space)
        );
    }
    println!(
        "chunks: {} added, {} removed, {} re-embedded, {} unchanged",
        r.added, r.removed, r.reembedded, r.unchanged
    );
    match &r.drift {
        Some(d) if d.count > 0 => {
            println!(
                "drift (1 - cos) of the {} re-embedded: mean {:.4}  p50 {:.4}  p95 {:.4}  max {:.4}",
                d.count, d.mean, d.p50, d.p95, d.max
            );
            println!("most moved:");
            for m in &d.most_moved {
                println!("  {:.4}  {}", m.distance, m.chunk_id);
            }
        }
        Some(_) => println!("drift:  none (no chunk was re-embedded)"),
        None if r.eval.is_none() => {
            println!("drift:  not comparable across spaces; compare search results with --eval")
        }
        None => println!("drift:  not comparable across spaces"),
    }
    if let Some(e) = &r.eval {
        println!(
            "eval {} ({} queries, k={}): jaccard@k {:.3}  recall@k {:.3}",
            e.name, e.queries, e.k, e.jaccard, e.recall
        );
        if e.most_changed.is_empty() {
            println!("every query finds the same top-{}", e.k);
        } else {
            println!("most changed queries:");
        }
        for q in &e.most_changed {
            let text = q.text.as_deref().map_or_else(String::new, |t| {
                let short: String = t.chars().take(60).collect();
                let more = if short.len() < t.len() { "..." } else { "" };
                format!("  {:?}", short + more)
            });
            println!(
                "  {}  jaccard {:.3}  recall {:.3}{text}",
                q.id, q.jaccard, q.recall
            );
            if !q.entered.is_empty() {
                println!("    + {}", q.entered.join(" "));
            }
            if !q.left.is_empty() {
                println!("    - {}", q.left.join(" "));
            }
        }
    }
    Ok(())
}

/// Space fingerprint → (that space, the branches whose tip commit is in it).
type BranchSpaces = std::collections::HashMap<String, (qvr_core::Space, Vec<String>)>;

fn branch_spaces(store: &Store) -> qvr_core::Result<BranchSpaces> {
    let mut map = BranchSpaces::new();
    for (branch, id) in qvr_core::branches(store)? {
        let c = Commit::read(store, id)?.space;
        map.entry(c.fingerprint)
            .or_insert_with(|| (c.space, Vec::new()))
            .1
            .push(branch);
    }
    Ok(map)
}

fn print_eval(set: &qvr_core::EvalSet, spaces: &BranchSpaces) {
    println!("{}  k={}  {} queries", set.name, set.k, set.queries.len());
    for (fp, rows) in &set.vectors {
        match spaces.get(fp) {
            Some((space, branches)) => println!(
                "  {fp:.12}  {}  ({})",
                describe_space(space),
                branches.join(", ")
            ),
            None => println!("  {fp:.12}  {} dims  (no branch)", rows[0].len()),
        }
    }
}

fn show_record(
    store: &Store,
    r: &qvr_core::Record,
    commit: &qvr_core::ObjectId,
    rev: &str,
) -> qvr_core::Result<()> {
    let v = qvr_core::record_vector(store, r)?;
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    let head: Vec<String> = v.iter().take(4).map(|x| format!("{x:.4}")).collect();
    let more = if v.len() > 4 { ", …" } else { "" };
    let hex = |h: &Option<[u8; 32]>| {
        h.map_or_else(
            || "-".to_owned(),
            |h| qvr_core::ObjectId::from_bytes(h).to_hex(),
        )
    };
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
    println!("Text hash:   {}", hex(&r.text_hash));
    println!("Source hash: {}", hex(&r.source_hash));
    if let Some(text) = &r.text {
        println!("Text:        {text}");
    }
    Ok(())
}

fn describe_change(kind: qvr_core::ChangeKind) -> String {
    match kind {
        qvr_core::ChangeKind::Added => "added".into(),
        qvr_core::ChangeKind::Deleted => "deleted".into(),
        qvr_core::ChangeKind::Modified {
            vector,
            text,
            source,
        } => [
            (vector, "re-embedded"),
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

fn print_commit(hex: &str, short: &str, c: &Commit, oneline: bool) {
    let first = c.message.lines().next().unwrap_or_default();
    if oneline {
        println!("{short} {first} ({} rows)", c.stats.count);
        return;
    }
    println!("commit {hex}");
    println!("Date:   {}", c.created_at);
    println!("Space:  {}", describe_space(&c.space.space));
    println!("Rows:   {}", c.stats.count);
    println!();
    for line in c.message.lines() {
        println!("    {line}");
    }
    println!();
}
