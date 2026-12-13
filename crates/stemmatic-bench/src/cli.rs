//! The `stem` binary end to end: wall time and peak memory of each command in a realistic
//! session, and what 5 versions (1% re-embedded each) cost on disk vs a copy per version.
//!
//! Every command is a fresh process, as a user runs it, so the numbers include startup and
//! opening the store. Memory is read after exit (Windows only) from a job object holding the
//! process and every process it starts, so a launcher (pip's `stem.exe`, a venv's `python.exe`)
//! counts the Python process doing the work: peak private bytes (heap and other memory no file
//! backs, the whole job at once) and peak working set (RAM touched, mapped file pages
//! included). Windows keeps no job-wide working-set peak, so that column stays empty when the
//! command ran in more than one process.

use std::fs::{self, File};
#[cfg(windows)]
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use arrow_array::{
    ArrayRef, FixedSizeBinaryArray, FixedSizeListArray, Float32Array, RecordBatch, StringArray,
};
use arrow_schema::{DataType, Field, Schema};
use serde::Serialize;

use crate::add::{dir_bytes, ensure_space, fresh_dir, id, write_ids, write_npy};
use crate::data;

const BATCH_ROWS: usize = 65_536;

#[derive(Serialize)]
pub struct Step {
    pub name: String,
    pub args: Vec<String>,
    pub seconds: f64,
    pub peak_working_set: Option<u64>,
    pub peak_private: Option<u64>,
    /// The command's last line of output.
    pub output: String,
}

#[derive(Serialize)]
pub struct Version {
    pub version: usize,
    /// `.stem/` after this version's commit.
    pub store_bytes: u64,
    /// The same versions kept as one `.npy` + ids file each.
    pub copies_bytes: u64,
}

#[derive(Serialize)]
pub struct CliResult {
    pub rows: usize,
    pub dims: usize,
    pub other_dims: usize,
    /// Relative to the current directory, or the file name alone: no home path in the record.
    pub stem: PathBuf,
    pub steps: Vec<Step>,
    pub versions: Vec<Version>,
}

struct Session {
    stem: PathBuf,
    repo: PathBuf,
    /// The absolute work dir, recorded as `<work>` in args and output.
    work: String,
    steps: Vec<Step>,
}

impl Session {
    fn redact(&self, text: &str) -> String {
        text.replace(&self.work, "<work>")
    }

    /// Run `stem args...` in the repo; fail on a non-zero exit.
    fn run(&mut self, name: &str, args: &[&str]) -> Result<&Step> {
        let out_path = self.repo.with_extension("out.txt");
        let out = File::create(&out_path)?;
        let start = Instant::now();
        let mut child = Command::new(&self.stem)
            .args(args)
            .current_dir(&self.repo)
            .env_remove("STEM_LOG")
            .stdout(out.try_clone()?)
            .stderr(out)
            .stdin(Stdio::null())
            .spawn()
            .with_context(|| format!("run {}", self.stem.display()))?;
        let job = Job::assign(&child)?;
        let status = child.wait()?;
        let seconds = start.elapsed().as_secs_f64();
        let (peak_working_set, peak_private) = job.peak_memory(&child);
        let text = fs::read_to_string(&out_path)?;
        ensure!(
            status.success(),
            "stem {}: {status}\n{text}",
            args.join(" ")
        );
        let output = self.redact(text.lines().last().unwrap_or_default().trim());
        let mb = |b: Option<u64>| b.map_or("-".into(), |b| format!("{:.0}", b as f64 / 1e6));
        println!(
            "{name:<34} {seconds:>8.2} {:>9} {:>9}  {output}",
            mb(peak_working_set),
            mb(peak_private)
        );
        self.steps.push(Step {
            name: name.into(),
            args: args.iter().map(|a| self.redact(a)).collect(),
            seconds,
            peak_working_set,
            peak_private,
            output,
        });
        Ok(self.steps.last().unwrap())
    }
}

/// Run `cmd args...` here; print its wall time and peak working set / private memory.
pub fn measure(cmd: &[String]) -> Result<()> {
    let (exe, args) = cmd.split_first().context("no command given")?;
    let start = Instant::now();
    let mut child = Command::new(exe).args(args).spawn()?;
    let job = Job::assign(&child)?;
    let status = child.wait()?;
    let seconds = start.elapsed().as_secs_f64();
    let (ws, private) = job.peak_memory(&child);
    let mb = |b: Option<u64>| b.map_or("-".into(), |b| format!("{:.0} MB", b as f64 / 1e6));
    println!(
        "{status}: {seconds:.2} s, peak working set {}, peak private {}",
        mb(ws),
        mb(private)
    );
    ensure!(status.success(), "{exe} failed");
    Ok(())
}

/// A job object holding a spawned command and every process it starts.
#[cfg(windows)]
struct Job(windows_sys::Win32::Foundation::HANDLE);

#[cfg(windows)]
impl Job {
    /// Call right after spawn: a launcher starts its worker only after its own startup, and
    /// processes inherit the job.
    fn assign(child: &Child) -> Result<Self> {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::System::JobObjects::{AssignProcessToJobObject, CreateJobObjectW};
        // SAFETY: no attributes and no name; `Job` closes the handle on drop.
        let handle = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
        ensure!(
            !handle.is_null(),
            "job object: {}",
            io::Error::last_os_error()
        );
        let job = Self(handle);
        // SAFETY: both handles are open; `child` still owns its handle.
        let ok = unsafe { AssignProcessToJobObject(job.0, child.as_raw_handle()) };
        ensure!(ok != 0, "job object: {}", io::Error::last_os_error());
        Ok(job)
    }

    /// `T` must be the plain C struct Windows returns for `class`.
    fn query<T>(
        &self,
        class: windows_sys::Win32::System::JobObjects::JOBOBJECTINFOCLASS,
    ) -> Option<T> {
        use windows_sys::Win32::System::JobObjects::QueryInformationJobObject;
        // SAFETY: the job info structs are plain integers, valid all-zero, and `size` bounds the
        // write.
        let mut info: T = unsafe { std::mem::zeroed() };
        let size = size_of::<T>() as u32;
        let ok = unsafe {
            QueryInformationJobObject(
                self.0,
                class,
                (&raw mut info).cast(),
                size,
                std::ptr::null_mut(),
            )
        };
        (ok != 0).then_some(info)
    }

    /// Peak working set (the spawned process's own, kept only when it was the job's only
    /// process) and peak private bytes (the job's peak commit charge).
    fn peak_memory(&self, child: &Child) -> (Option<u64>, Option<u64>) {
        use windows_sys::Win32::System::JobObjects::{
            JOBOBJECT_BASIC_ACCOUNTING_INFORMATION, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
            JobObjectBasicAccountingInformation, JobObjectExtendedLimitInformation,
        };
        let limits: Option<JOBOBJECT_EXTENDED_LIMIT_INFORMATION> =
            self.query(JobObjectExtendedLimitInformation);
        let counts: Option<JOBOBJECT_BASIC_ACCOUNTING_INFORMATION> =
            self.query(JobObjectBasicAccountingInformation);
        let ws = counts
            .filter(|c| c.TotalProcesses == 1)
            .and_then(|_| peak_working_set(child));
        (ws, limits.map(|l| l.PeakJobMemoryUsed as u64))
    }
}

#[cfg(windows)]
impl Drop for Job {
    fn drop(&mut self) {
        // SAFETY: the handle is open and owned by `self`.
        unsafe { windows_sys::Win32::Foundation::CloseHandle(self.0) };
    }
}

#[cfg(windows)]
fn peak_working_set(child: &Child) -> Option<u64> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::System::ProcessStatus::{
        GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    let cb = size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
    // SAFETY: an all-zero PROCESS_MEMORY_COUNTERS is valid; `child` still owns its handle, which
    // stays queryable after the process exits.
    let mut c: PROCESS_MEMORY_COUNTERS = unsafe { std::mem::zeroed() };
    let ok = unsafe { GetProcessMemoryInfo(child.as_raw_handle(), &mut c, cb) };
    (ok != 0).then_some(c.PeakWorkingSetSize as u64)
}

#[cfg(not(windows))]
struct Job;

#[cfg(not(windows))]
impl Job {
    fn assign(_: &Child) -> Result<Self> {
        Ok(Self)
    }

    fn peak_memory(&self, _: &Child) -> (Option<u64>, Option<u64>) {
        (None, None)
    }
}

fn text_hash(i: usize, edited: bool) -> [u8; 32] {
    let v = if edited { " (edited)" } else { "" };
    *blake3::hash(format!("text of {i}{v}").as_bytes()).as_bytes()
}

/// Arrow IPC table: `id`, optional `vector` (fixed-size list of f32), `text_hash`.
fn write_table(
    path: &Path,
    rows: &[usize],
    vectors: Option<(u64, usize)>,
    hash: impl Fn(usize) -> [u8; 32],
) -> Result<()> {
    let item = Arc::new(Field::new("item", DataType::Float32, false));
    let mut fields = vec![Field::new("id", DataType::Utf8, false)];
    if let Some((_, dims)) = vectors {
        fields.push(Field::new(
            "vector",
            DataType::FixedSizeList(item.clone(), i32::try_from(dims)?),
            false,
        ));
    }
    fields.push(Field::new(
        "text_hash",
        DataType::FixedSizeBinary(32),
        false,
    ));
    let schema = Arc::new(Schema::new(fields));
    let mut w = arrow_ipc::writer::FileWriter::try_new(File::create(path)?, &schema)?;
    for (b, chunk) in rows.chunks(BATCH_ROWS).enumerate() {
        let mut cols: Vec<ArrayRef> = vec![Arc::new(StringArray::from_iter_values(
            chunk.iter().map(|&i| id(i)),
        ))];
        if let Some((seed, dims)) = vectors {
            let values = Float32Array::from(data::vectors(seed + b as u64, chunk.len(), dims));
            cols.push(Arc::new(FixedSizeListArray::try_new(
                item.clone(),
                i32::try_from(dims)?,
                Arc::new(values),
                None,
            )?));
        }
        cols.push(Arc::new(FixedSizeBinaryArray::try_from_iter(
            chunk.iter().map(|&i| hash(i)),
        )?));
        w.write(&RecordBatch::try_new(schema.clone(), cols)?)?;
    }
    w.finish()?;
    w.into_inner()?.sync_all()?;
    Ok(())
}

pub fn run(
    dir: &Path,
    stem: &Path,
    seed: u64,
    dims: usize,
    other_dims: usize,
    rows: usize,
) -> Result<CliResult> {
    // Absolute: commands run inside the repo.
    let work = std::path::absolute(dir.join(format!("cli-{rows}x{dims}")))?;
    fresh_dir(&work)?;
    // Inputs (base + 5% of re-embeds + model-b table), the store (main's versions + model-b)
    // and the export, plus ids and hashes per row.
    let (payload, other) = ((rows * dims * 4) as u64, (rows * other_dims * 4) as u64);
    ensure_space(dir, payload * 33 / 10 + other * 21 / 10 + rows as u64 * 150)?;
    let (inputs, repo) = (work.join("inputs"), work.join("repo"));
    fs::create_dir_all(&inputs)?;
    let inp = |name: &str| inputs.join(name).to_string_lossy().into_owned();

    // Inputs (untimed). Re-embeds take every 100th id, a different offset per version, so
    // each touches 1% of rows spread over the whole key range.
    println!("inputs: {rows} x {dims} base, 5 x 1% re-embeds, {rows} x {other_dims} table");
    let pool = data::vectors_le_bytes(seed, stemmatic_core::shard::rows_per_shard(dims), dims);
    write_npy(&inputs.join("base.npy"), &pool, rows, dims)?;
    write_ids(&inputs.join("base.ids.txt"), 0..rows)?;
    drop(pool);
    for k in 1..=5 {
        let picked: Vec<usize> = (k - 1..rows).step_by(100).collect();
        let bytes = data::vectors_le_bytes(seed + 100 + k as u64, picked.len(), dims);
        write_npy(
            &inputs.join(format!("v{k}.npy")),
            &bytes,
            picked.len(),
            dims,
        )?;
        write_ids(&inputs.join(format!("v{k}.ids.txt")), picked.into_iter())?;
    }
    let all: Vec<usize> = (0..rows).collect();
    write_table(
        &inputs.join("model-b.arrow"),
        &all,
        Some((seed + 1000, other_dims)),
        |i| text_hash(i, false),
    )?;
    // Chunks for `plan` vs model-b: 1% edited, the last 0.5% gone, 0.5% new ids.
    let churn = rows / 200;
    let chunk_rows: Vec<usize> = (0..rows - churn).chain(rows..rows + churn).collect();
    write_table(&inputs.join("chunks.arrow"), &chunk_rows, None, |i| {
        text_hash(i, i % 100 == 50)
    })?;
    let edited = (0..rows - churn).filter(|i| i % 100 == 50).count();
    drop((all, chunk_rows));

    fs::create_dir_all(&repo)?;
    let mut s = Session {
        stem: stem.to_path_buf(),
        repo: repo.clone(),
        work: work.to_string_lossy().into_owned(),
        steps: Vec::new(),
    };
    println!(
        "{:<34} {:>8} {:>9} {:>9}",
        "command", "seconds", "WS MB", "priv MB"
    );
    let copy_bytes = fs::metadata(inputs.join("base.npy"))?.len()
        + fs::metadata(inputs.join("base.ids.txt"))?.len();
    let mut versions = Vec::new();
    let mut version = |n: usize| -> Result<()> {
        versions.push(Version {
            version: n,
            store_bytes: dir_bytes(&repo.join(".stem"))?,
            copies_bytes: copy_bytes * n as u64,
        });
        Ok(())
    };

    s.run("init", &["init"])?;
    s.run(
        "config model (local)",
        &["config", "model", "model-a@bench", "--local"],
    )?;
    let base = inp("base.npy");
    s.run("add base .npy", &["add", &base])?;
    s.run("status (all rows staged)", &["status"])?;
    s.run("commit v1", &["commit", "-m", "v1"])?;
    version(1)?;
    s.run("status (clean)", &["status"])?;
    for k in 1..=4 {
        s.run(
            &format!("add 1% .npy (v{})", k + 1),
            &["add", &inp(&format!("v{k}.npy")), "--patch"],
        )?;
        if k == 1 {
            s.run("status (1% staged)", &["status"])?;
        }
        s.run(
            &format!("commit v{}", k + 1),
            &["commit", "-m", &format!("v{}", k + 1)],
        )?;
        version(k + 1)?;
    }
    s.run("log", &["log", "--oneline"])?;
    s.run("diff main~1 main (1%)", &["diff", "main~1", "main"])?;
    s.run("diff main~4 main (4%)", &["diff", "main~4", "main"])?;
    let export = work.join("export.npy").to_string_lossy().into_owned();
    s.run("export main", &["export", "main", "-o", &export])?;
    fs::remove_file(&export)?;
    fs::remove_file(work.join("export.ids.txt"))?;

    s.run(
        "checkout --orphan model-b",
        &["checkout", "--orphan", "model-b"],
    )?;
    s.run(
        "config model (local)",
        &["config", "model", "model-b@bench", "--local"],
    )?;
    s.run(
        "add model-b .arrow (+text_hash)",
        &["add", &inp("model-b.arrow")],
    )?;
    s.run("commit model-b", &["commit", "-m", "model-b"])?;
    let p = s.run(
        "plan (1% edit, 0.5% new/gone)",
        &["plan", &inp("chunks.arrow")],
    )?;
    let want = format!("{churn} new, {edited} stale, {churn} deleted");
    ensure!(
        p.output.contains(&want),
        "plan: want {want}, got {}",
        p.output
    );
    s.run("checkout main", &["checkout", "main"])?;
    s.run("branch", &["branch"])?;
    s.run("promote model-b", &["promote", "model-b"])?;

    // An abandoned 1% re-embed for gc to reclaim, on top of v5 (main~1 after promote).
    s.run("branch scratch main~1", &["branch", "scratch", "main~1"])?;
    s.run("checkout scratch", &["checkout", "scratch"])?;
    s.run("add 1% .npy (scratch)", &["add", &inp("v5.npy"), "--patch"])?;
    s.run("commit scratch", &["commit", "-m", "scratch"])?;
    s.run("checkout main", &["checkout", "main"])?;
    s.run("branch -D scratch", &["branch", "-D", "scratch"])?;
    s.run("gc -n", &["gc", "-n"])?;
    s.run("gc", &["gc"])?;

    fs::remove_dir_all(&work)?;
    let here = std::env::current_dir()?;
    let stem = match s.stem.strip_prefix(&here) {
        Ok(rel) => rel.to_path_buf(),
        Err(_) => s.stem.file_name().unwrap_or_default().into(),
    };
    Ok(CliResult {
        rows,
        dims,
        other_dims,
        stem,
        steps: s.steps,
        versions,
    })
}
