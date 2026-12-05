//! R1 spike: probe the hf-hub 1.0 bucket API for stemmatic's remote (M2 plan).
//! Usage: cargo run --release -- <owner>/<bucket>
//! Everything goes under stemmatic-spike/<unix-ts>/ and is deleted at the end.

use std::sync::Mutex;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use futures::StreamExt;
use hf_hub::buckets::{BucketAddFile, BucketDownload, BucketTreeEntry, BucketUpload};
use hf_hub::progress::{Progress, ProgressEvent, ProgressHandler, UploadEvent};
use hf_hub::repository::AddSource;
use hf_hub::{HFBucket, HFClient};

#[derive(Default)]
struct Log(Mutex<(u64, u64, usize)>); // (bytes_completed, transfer_bytes_completed, events)

impl ProgressHandler for Log {
    fn on_progress(&self, e: &ProgressEvent) {
        let mut s = self.0.lock().unwrap();
        s.2 += 1;
        match e {
            ProgressEvent::Upload(UploadEvent::Progress { bytes_completed, transfer_bytes_completed, .. }) => {
                s.0 = *bytes_completed;
                s.1 = *transfer_bytes_completed;
            }
            ProgressEvent::Upload(UploadEvent::Progress { .. }) => {}
            other => println!("    event: {other:?}"),
        }
    }
}

fn step(name: &str) -> Instant {
    println!("\n== {name}");
    Instant::now()
}

async fn read_small(b: &HFBucket, path: &str) -> Result<Vec<u8>, hf_hub::HFError> {
    let (_, mut stream) = b.download_file_stream().remote_path(path).send().await?;
    let mut out = Vec::new();
    while let Some(chunk) = stream.next().await {
        out.extend_from_slice(&chunk?);
    }
    Ok(out)
}

async fn run(b: &HFBucket, prefix: &str, dir: &std::path::Path) -> Result<(), Box<dyn std::error::Error>> {
    // Local "objects": two tiny JSON-like files and one 8 MiB pseudo-random shard.
    let mut x: u64 = 0x9E3779B97F4A7C15;
    let shard: Vec<u8> = (0..8 << 20).map(|_| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x as u8 }).collect();
    let files = [("objects/aa/shard.arrow", shard.clone()), ("objects/bb/seg.arrow", b"segment".to_vec()), ("objects/cc/commit.json", b"{\"c\":1}".to_vec())];
    let mut uploads = Vec::new();
    for (i, (remote, bytes)) in files.iter().enumerate() {
        let local = dir.join(format!("up{i}"));
        std::fs::write(&local, bytes)?;
        uploads.push(BucketUpload::new(local, format!("{prefix}/{remote}")));
    }

    let t = step("upload_files: 3 objects (8 MiB + 2 tiny), one call");
    let log = std::sync::Arc::new(Log::default());
    b.upload_files().files(uploads.clone()).progress(Progress::new(ArcLog(log.clone()))).send().await?;
    let s = *log.0.lock().unwrap();
    println!("    {:.2}s  bytes_completed={} transfer_bytes={} events={}", t.elapsed().as_secs_f64(), s.0, s.1, s.2);

    let t = step("re-upload identical objects (dedup)");
    let log2 = std::sync::Arc::new(Log::default());
    b.upload_files().files(uploads).progress(Progress::new(ArcLog(log2.clone()))).send().await?;
    let s = *log2.0.lock().unwrap();
    println!("    {:.2}s  transfer_bytes={}", t.elapsed().as_secs_f64(), s.1);

    let t = step("upload_source_files: ref as bytes");
    let ref_path = format!("{prefix}/refs/heads/main");
    b.upload_source_files().files(vec![(ref_path.clone(), AddSource::bytes(b"abc123\n".to_vec()))]).send().await?;
    println!("    {:.2}s", t.elapsed().as_secs_f64());

    let t = step("read ref back via download_file_stream (x3, after overwrite)");
    for i in 0..3 {
        let v = format!("v{i}\n");
        let w = Instant::now();
        b.upload_source_files().files(vec![(ref_path.clone(), AddSource::bytes(v.clone().into_bytes()))]).send().await?;
        let ws = w.elapsed().as_secs_f64();
        let r = Instant::now();
        let got = read_small(b, &ref_path).await?;
        println!("    write {ws:.2}s read {:.2}s consistent={}", r.elapsed().as_secs_f64(), got == v.as_bytes());
    }
    let _ = t;

    let t = step("read missing file");
    match read_small(b, &format!("{prefix}/refs/heads/nope")).await {
        Ok(v) => println!("    UNEXPECTED Ok({} bytes)", v.len()),
        Err(e) => println!("    Err: {e:?}"),
    }
    println!("    {:.2}s", t.elapsed().as_secs_f64());

    let t = step("list_tree prefix/objects recursive");
    let stream = b.list_tree().prefix(format!("{prefix}/objects")).recursive(true).send()?;
    futures::pin_mut!(stream);
    while let Some(e) = stream.next().await {
        match e? {
            BucketTreeEntry::File { path, size, xet_hash, .. } => println!("    file {path} {size} {}", &xet_hash[..12]),
            BucketTreeEntry::Directory { path, .. } => println!("    dir  {path}"),
        }
    }
    println!("    {:.2}s", t.elapsed().as_secs_f64());

    let t = step("download_files to explicit nested paths");
    let dl = dir.join("dl/objects/aa/shard.arrow");
    b.download_files().files(vec![BucketDownload::new(format!("{prefix}/objects/aa/shard.arrow"), dl.clone())]).send().await?;
    println!("    {:.2}s verified={}", t.elapsed().as_secs_f64(), std::fs::read(&dl)? == shard);

    let t = step("download_files with one missing path");
    let r = b.download_files().files(vec![BucketDownload::new(format!("{prefix}/nope"), dir.join("nope"))]).send().await;
    println!("    {:.2}s {:?}", t.elapsed().as_secs_f64(), r.err());

    let t = step("batch_operations with a bogus xet hash (partial-failure handling)");
    let r = b.batch_operations().add_files(vec![BucketAddFile { path: format!("{prefix}/bogus"), xet_hash: "0".repeat(64), size: 10, mtime: None, content_type: None }]).send().await;
    println!("    {:.2}s result={r:?}", t.elapsed().as_secs_f64());
    let info = b.get_paths_info().paths(vec![format!("{prefix}/bogus")]).send().await?;
    println!("    bogus path registered? {}", !info.is_empty());
    Ok(())
}

struct ArcLog(std::sync::Arc<Log>);
impl ProgressHandler for ArcLog {
    fn on_progress(&self, e: &ProgressEvent) { self.0.on_progress(e) }
}

fn main() {
    let id = std::env::args().nth(1).expect("usage: hf_bucket_spike <owner>/<bucket>");
    let (owner, name) = id.split_once('/').expect("<owner>/<bucket>");
    let rt = tokio::runtime::Runtime::new().unwrap();
    let ts = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs();
    let prefix = format!("stemmatic-spike/{ts}");
    let dir = std::env::temp_dir().join(format!("stemmatic-spike-{ts}"));
    std::fs::create_dir_all(&dir).unwrap();
    rt.block_on(async {
        let t = Instant::now();
        let client = HFClient::new().expect("client");
        let b = client.bucket(owner, name);
        println!("client {:.2}s, prefix {prefix}", t.elapsed().as_secs_f64());
        if let Err(e) = run(&b, &prefix, &dir).await {
            println!("\nSPIKE ERROR: {e:?}");
        }
        // Cleanup: everything under the prefix.
        let stream = b.list_tree().prefix(prefix.clone()).recursive(true).send().unwrap();
        futures::pin_mut!(stream);
        let mut paths = Vec::new();
        while let Some(Ok(e)) = stream.next().await {
            if let BucketTreeEntry::File { path, .. } = e { paths.push(path) }
        }
        let n = paths.len();
        if n > 0 { b.delete_files().paths(paths).send().await.expect("cleanup"); }
        println!("\ncleanup: deleted {n} files under {prefix}");
    });
    let _ = std::fs::remove_dir_all(&dir);
}
