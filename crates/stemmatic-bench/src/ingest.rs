//! `add` from an input bigger than RAM (M8 experiment). Every case reads the same `.npy`,
//! evicted from the page cache first, in 128 MiB row ranges on `threads` workers, and writes
//! the same bytes to the same drive. `raw-read` writes plain files (the bound); `shards-mmap`
//! writes stemmatic shards from a memory mapping (the pre-M8 add); `add` is `add_matrix`
//! (positioned reads); `cli:<name>` times `<stem> add` in a fresh repo, for each `--stem`.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Result, ensure};
use arrow_buffer::{Buffer, ScalarBuffer};
use memmap2::Mmap;
use serde::Serialize;
use stemmatic_core::ingest::{Ids, MatrixFile};
use stemmatic_core::{AddOptions, Store, add_matrix, shard};

use crate::add::{ensure_space, fresh_dir, write_ids, write_npy};
use crate::data;
use crate::raw::for_each_parallel;

const CASES: [&str; 3] = ["raw-read", "shards-mmap", "add"];

#[derive(Serialize)]
pub struct CaseResult {
    pub case: String,
    pub pass: usize,
    pub seconds: f64,
    pub gbps: f64,
}

#[derive(Serialize)]
pub struct IngestResult {
    pub rows: usize,
    pub dims: usize,
    pub threads: usize,
    pub payload_bytes: u64,
    /// A 2 GB file read right after writing it, then again after eviction (GB/s).
    pub evict_check: (f64, f64),
    pub cases: Vec<CaseResult>,
}

/// Input and output paths shared by the cases.
struct Input {
    npy: PathBuf,
    /// Byte offset of the matrix in the `.npy`.
    data_offset: u64,
    dims: usize,
    /// `(first row, rows)` per shard.
    ranges: Vec<(usize, usize)>,
    ids: Ids,
    threads: usize,
}

pub fn run(args: &crate::IngestArgs) -> Result<IngestResult> {
    let crate::IngestArgs {
        dims,
        rows,
        threads,
        passes,
        ref dir,
        seed,
        ref stem,
        ..
    } = *args;
    let rest = Duration::from_secs(args.rest);
    let mut names: Vec<String> = CASES.iter().map(|c| (*c).to_owned()).collect();
    let mut model_on_add = Vec::new();
    for exe in stem {
        ensure!(exe.exists(), "{} not found", exe.display());
        names.push(format!(
            "cli:{}",
            exe.file_stem().unwrap_or_default().display()
        ));
        model_on_add.push(takes_model_on_add(exe)?);
    }
    let payload_bytes = (rows * dims * 4) as u64;
    ensure_space(dir, payload_bytes * 2 + payload_bytes / 10)?;
    let evict_check = check_eviction(dir)?;
    println!(
        "evict check (2 GB): {:.2} GB/s cached, {:.2} GB/s after eviction",
        evict_check.0, evict_check.1
    );

    let per_shard = shard::rows_per_shard(dims);
    let pool = data::vectors_le_bytes(seed, per_shard, dims);
    let npy = dir.join("ingest.npy");
    let ids_path = dir.join("ingest.ids.txt");
    write_npy(&npy, &pool, rows, dims)?;
    drop(pool);
    write_ids(&ids_path, 0..rows)?;
    let input = Input {
        data_offset: fs::metadata(&npy)?.len() - payload_bytes,
        dims,
        ranges: (0..rows)
            .step_by(per_shard)
            .map(|s| (s, per_shard.min(rows - s)))
            .collect(),
        ids: Ids::read(&ids_path, rows)?,
        npy,
        threads,
    };

    let mut cases = Vec::new();
    for pass in 1..=passes {
        let mut order: Vec<usize> = (0..names.len()).collect();
        if pass % 2 == 0 {
            order.reverse();
        }
        for i in order {
            let case = names[i].as_str();
            std::thread::sleep(rest);
            let out = dir.join(format!("ingest-{i}"));
            fresh_dir(&out)?;
            let cli = case.starts_with("cli:").then(|| i - CASES.len());
            // Set up the repository before the timer: only the add is timed.
            let mut model_flag: &[&str] = &[];
            let store = match (cli, case) {
                (Some(c), _) => {
                    stem_cmd(&stem[c], &out, &["init"])?;
                    if model_on_add[c] {
                        model_flag = &["--model", "m"];
                    } else {
                        stem_cmd(&stem[c], &out, &["config", "model", "m@bench", "--local"])?;
                    }
                    None
                }
                (None, "shards-mmap") => Some(Store::init(&out)?),
                (None, "add") => Some(crate::diff::init_store(&out, "bench/model")?),
                (None, _) => None,
            };
            evict(&input.npy)?;
            let start = Instant::now();
            match cli {
                Some(c) => {
                    let npy = std::path::absolute(&input.npy)?;
                    let npy = npy.to_string_lossy();
                    let mut argv = vec!["add", &*npy];
                    argv.extend(model_flag);
                    stem_cmd(&stem[c], &out, &argv)?;
                }
                None => run_case(case, &input, &out, store.as_ref())?,
            }
            let seconds = start.elapsed().as_secs_f64();
            fs::remove_dir_all(&out)?;
            let gbps = payload_bytes as f64 / 1e9 / seconds;
            println!("pass {pass} {case:<16} {seconds:>7.2} s {gbps:>6.2} GB/s");
            cases.push(CaseResult {
                case: case.into(),
                pass,
                seconds,
                gbps,
            });
        }
    }
    fs::remove_file(&input.npy)?;
    fs::remove_file(&ids_path)?;
    Ok(IngestResult {
        rows,
        dims,
        threads,
        payload_bytes,
        evict_check,
        cases,
    })
}

/// `store`: the repository the `shards-mmap` and `add` cases write to, made untimed.
fn run_case(case: &str, input: &Input, out: &Path, store: Option<&Store>) -> Result<()> {
    let store = || store.ok_or_else(|| anyhow::anyhow!("{case} needs a store"));
    let dims = input.dims;
    let bytes_at = |start: usize| input.data_offset + (start * dims * 4) as u64;
    let parallel = |f: &(dyn Fn(usize, usize, usize) -> Result<()> + Sync)| {
        let items: Vec<(usize, &(usize, usize))> = input.ranges.iter().enumerate().collect();
        for_each_parallel(&items, input.threads, |&(i, &(start, len))| {
            f(i, start, len)
        })
    };
    match case {
        "raw-read" => parallel(&|i, start, len| {
            // One handle per read, as `MatrixFile::read_rows` does.
            let mut buf = vec![0u8; len * dims * 4];
            read_exact_at(&File::open(&input.npy)?, &mut buf, bytes_at(start))?;
            write_file(&out.join(format!("{i:05}.bin")), &buf)
        }),
        "shards-mmap" => {
            // The pre-M8 add: Arrow buffers straight over the mapping, no copy.
            let store = store()?;
            // SAFETY: read-only mapping of a file nothing else writes during the case.
            let map = unsafe { Mmap::map(&File::open(&input.npy)?)? };
            let (ptr, len) = (std::ptr::NonNull::from(&map[0]), map.len());
            // SAFETY: the buffer keeps the mapping alive for as long as it is used.
            let buffer = unsafe { Buffer::from_custom_allocation(ptr, len, Arc::new(map)) };
            let values = ScalarBuffer::<f32>::new(
                buffer.slice(input.data_offset as usize),
                0,
                input.ids.len() * dims,
            );
            parallel(&|_, start, len| {
                let v = values.slice(start * dims, len * dims);
                shard::write_values(store, &input.ids.slice(start, len), v, dims)?;
                Ok(())
            })
        }
        "add" => {
            let matrix = MatrixFile::open(&input.npy)?;
            let opts = AddOptions {
                threads: input.threads,
                ..AddOptions::default()
            };
            add_matrix(store()?, &matrix, &input.ids, &opts)?;
            Ok(())
        }
        other => anyhow::bail!("unknown case {other}"),
    }
}

/// Whether `exe` predates `stem config model` (0.11.0) and so takes the model on `add`, from
/// `<exe> --version` (`stem 0.11.1`; `qvr 0.9.0` before the rename).
fn takes_model_on_add(exe: &Path) -> Result<bool> {
    let out = Command::new(exe)
        .arg("--version")
        .stdin(Stdio::null())
        .output()?;
    let text = String::from_utf8_lossy(&out.stdout);
    predates_config_model(&text)
        .ok_or_else(|| anyhow::anyhow!("{} --version: no version in {text:?}", exe.display()))
}

fn predates_config_model(version_output: &str) -> Option<bool> {
    let version = version_output.split_whitespace().last()?;
    let parts: Vec<u64> = version.split('.').map_while(|p| p.parse().ok()).collect();
    match parts[..] {
        [major, minor, ..] => Some(major == 0 && minor < 11),
        _ => None,
    }
}

/// Run `exe args` in `dir`; fail on a non-zero exit.
fn stem_cmd(exe: &Path, dir: &Path, args: &[&str]) -> Result<()> {
    let out = Command::new(exe)
        .args(args)
        .current_dir(dir)
        .stdin(Stdio::null())
        .output()?;
    ensure!(
        out.status.success(),
        "{} {args:?}: {}",
        exe.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    Ok(())
}

fn write_file(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut f = File::create(path)?;
    f.write_all(bytes)?;
    f.sync_all()?;
    Ok(())
}

fn read_exact_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> std::io::Result<()> {
    while !buf.is_empty() {
        #[cfg(windows)]
        let n = std::os::windows::fs::FileExt::seek_read(file, buf, offset)?;
        #[cfg(unix)]
        let n = std::os::unix::fs::FileExt::read_at(file, buf, offset)?;
        if n == 0 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        buf = &mut buf[n..];
        offset += n as u64;
    }
    Ok(())
}

/// Drop `path` from the page cache: on Windows, opening a file unbuffered purges its cached
/// pages. Elsewhere a no-op (the check in [`check_eviction`] shows whether it worked).
fn evict(path: &Path) -> Result<()> {
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
        drop(
            fs::OpenOptions::new()
                .read(true)
                .custom_flags(FILE_FLAG_NO_BUFFERING)
                .open(path)?,
        );
    }
    #[cfg(not(windows))]
    let _ = path;
    Ok(())
}

/// [`evict`] `path`, or every file under it; returns how many files.
pub fn evict_all(path: &Path) -> Result<usize> {
    if !path.is_dir() {
        evict(path)?;
        return Ok(1);
    }
    let mut n = 0;
    for entry in fs::read_dir(path)? {
        n += evict_all(&entry?.path())?;
    }
    Ok(n)
}

/// Read a fresh 2 GB file twice: right after writing it (cached), then after [`evict`].
fn check_eviction(dir: &Path) -> Result<(f64, f64)> {
    let path = dir.join("evict-check.bin");
    let bytes = vec![7u8; 2_000_000_000];
    write_file(&path, &bytes)?;
    let read = || -> Result<f64> {
        let (mut file, mut buf, mut n) = (File::open(&path)?, vec![0u8; 8 << 20], 0);
        let start = Instant::now();
        loop {
            match std::io::Read::read(&mut file, &mut buf)? {
                0 => break,
                k => n += k,
            }
        }
        Ok(n as f64 / 1e9 / start.elapsed().as_secs_f64())
    };
    let cached = read()?;
    evict(&path)?;
    let evicted = read()?;
    fs::remove_file(&path)?;
    Ok((cached, evicted))
}

#[cfg(test)]
mod tests {
    use super::predates_config_model;

    #[test]
    fn only_binaries_before_0_11_take_the_model_on_add() {
        assert_eq!(predates_config_model("qvr 0.9.0\n"), Some(true));
        assert_eq!(predates_config_model("stem 0.10.2\n"), Some(true));
        assert_eq!(predates_config_model("stem 0.11.0\n"), Some(false));
        assert_eq!(predates_config_model("stem 0.12.0-rc.1\n"), Some(false));
        assert_eq!(predates_config_model("stem 1.0.0\n"), Some(false));
        assert_eq!(predates_config_model(""), None);
        assert_eq!(predates_config_model("error: unexpected argument"), None);
    }
}
