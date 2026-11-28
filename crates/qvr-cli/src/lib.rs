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
    /// Manage remotes (with no subcommand: list them as `name<TAB>url`).
    Remote {
        #[command(subcommand)]
        action: Option<RemoteAction>,
    },
}

#[derive(Subcommand)]
enum RemoteAction {
    /// Add a remote: hf://buckets/<user>/<bucket>[/<prefix>] or a local directory.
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

fn execute(command: Command) -> qvr_core::Result<()> {
    match command {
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

fn print_commit(hex: &str, short: &str, c: &Commit, oneline: bool) {
    let first = c.message.lines().next().unwrap_or_default();
    if oneline {
        println!("{short} {first} ({} rows)", c.stats.count);
        return;
    }
    let s = &c.space.space;
    let model = s.model.as_ref().map_or_else(
        || "(unspecified)".to_owned(),
        |m| {
            m.revision
                .as_ref()
                .map_or_else(|| m.name.clone(), |r| format!("{}@{r}", m.name))
        },
    );
    println!("commit {hex}");
    println!("Date:   {}", c.created_at);
    println!(
        "Space:  {model}, {} x {}{}",
        s.dims,
        s.dtype,
        if s.normalized { ", normalized" } else { "" }
    );
    println!("Rows:   {}", c.stats.count);
    println!();
    for line in c.message.lines() {
        println!("    {line}");
    }
    println!();
}
