//! Hugging Face Storage Bucket remote for stemmatic, plus [`connect`], which turns a remote URL into
//! a [`Remote`], and [`HubModels`], which pins model names to Hub commits.
//!
//! `hf://buckets/<owner>/<bucket>[/<prefix>]` maps to the bucket API of `hf-hub` (Xet-backed,
//! chunk-deduplicated); anything else is a local directory. The token comes from `HF_TOKEN`
//! or `~/.cache/huggingface/token` (`hf auth login`), also where `HOME` isn't set (Windows).

use std::collections::HashSet;
use std::fmt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, mpsc};

use futures::StreamExt;
use hf_hub::buckets::{BucketDownload, BucketTreeEntry, BucketUpload};
use hf_hub::progress::{DownloadEvent, ProgressEvent, ProgressHandler, UploadEvent};
use hf_hub::repository::AddSource;
use hf_hub::{HFBucket, HFClient, HFError};
use stemmatic_core::remote::{object_key, parse_object_key};
use stemmatic_core::{
    Error, LocalRemote, ModelResolver, ObjectId, ObjectRef, Progress, Remote, Result, Store,
};

/// Open the remote at `url`: an `hf://buckets/...` URL or a local directory.
pub fn connect(url: &str) -> Result<Box<dyn Remote>> {
    if url.starts_with("hf://") {
        return Ok(Box::new(HfRemote::open(HfUrl::parse(url)?)?));
    }
    let path = url.strip_prefix("file://").unwrap_or(url);
    Ok(Box::new(LocalRemote::new(path)))
}

/// A parsed `hf://buckets/<owner>/<bucket>[/<prefix>]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HfUrl {
    pub owner: String,
    pub bucket: String,
    /// Path inside the bucket under which the store lives (no leading/trailing `/`).
    pub prefix: String,
}

impl HfUrl {
    pub fn parse(url: &str) -> Result<Self> {
        let bad = || {
            Error::InvalidInput(format!(
                "bad remote url {url:?}: expected hf://buckets/<owner>/<bucket>[/<prefix>]"
            ))
        };
        let rest = url.strip_prefix("hf://buckets/").ok_or_else(bad)?;
        let mut parts = rest.trim_matches('/').splitn(3, '/');
        let owner = parts.next().filter(|s| !s.is_empty()).ok_or_else(bad)?;
        let bucket = parts.next().filter(|s| !s.is_empty()).ok_or_else(bad)?;
        let prefix = parts.next().unwrap_or("").trim_matches('/');
        if prefix.split('/').any(|c| c == "." || c == "..") {
            return Err(bad());
        }
        Ok(Self {
            owner: owner.into(),
            bucket: bucket.into(),
            prefix: prefix.into(),
        })
    }
}

impl fmt::Display for HfUrl {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "hf://buckets/{}/{}", self.owner, self.bucket)?;
        if !self.prefix.is_empty() {
            write!(f, "/{}", self.prefix)?;
        }
        Ok(())
    }
}

/// A store laid out (Design §2.2) under a prefix of an HF bucket.
pub struct HfRemote {
    url: HfUrl,
    bucket: HFBucket,
    rt: tokio::runtime::Runtime,
}

impl HfRemote {
    pub fn open(url: HfUrl) -> Result<Self> {
        let (rt, client) = hub_client().map_err(|message| Error::Remote {
            remote: url.to_string(),
            message,
        })?;
        let bucket = client.bucket(url.owner.clone(), url.bucket.clone());
        Ok(Self { url, bucket, rt })
    }

    /// Bucket path of a store-relative path.
    fn key(&self, rel: &str) -> String {
        if self.url.prefix.is_empty() {
            rel.to_owned()
        } else {
            format!("{}/{rel}", self.url.prefix)
        }
    }

    fn ref_key(&self, branch: &str) -> String {
        self.key(&format!("refs/heads/{branch}"))
    }

    fn err(&self, e: HFError) -> Error {
        remote_err(&self.url, e)
    }

    fn fail(&self, message: String) -> Error {
        Error::Remote {
            remote: self.url.to_string(),
            message,
        }
    }

    fn parse_ref(&self, branch: &str, bytes: &[u8]) -> Result<ObjectId> {
        std::str::from_utf8(bytes)
            .ok()
            .and_then(|text| text.trim_end().parse().ok())
            .ok_or_else(|| self.fail(format!("ref {branch} doesn't hold a commit id")))
    }

    /// Every file under `rel` (recursive), as bucket paths.
    fn list_files(&self, rel: &str) -> Result<Vec<String>> {
        self.rt.block_on(async {
            let stream = self
                .bucket
                .list_tree()
                .prefix(self.key(rel))
                .recursive(true)
                .send()
                .map_err(|e| self.err(e))?;
            futures::pin_mut!(stream);
            let mut out = Vec::new();
            while let Some(entry) = stream.next().await {
                match entry {
                    Ok(BucketTreeEntry::File { path, .. }) => out.push(path),
                    Ok(BucketTreeEntry::Directory { .. }) => {}
                    Err(HFError::EntryNotFound { .. }) => break,
                    Err(e) => return Err(self.err(e)),
                }
            }
            Ok(out)
        })
    }

    /// Contents of one small file, or `None` if it doesn't exist.
    fn read_small(&self, key: String) -> Result<Option<Vec<u8>>> {
        self.rt.block_on(async {
            let sent = self.bucket.download_file_stream().remote_path(key).send();
            let (_, mut stream) = match sent.await {
                Ok(ok) => ok,
                Err(HFError::EntryNotFound { .. }) => return Ok(None),
                Err(e) => return Err(self.err(e)),
            };
            let mut out = Vec::new();
            while let Some(chunk) = stream.next().await {
                out.extend_from_slice(&chunk.map_err(|e| self.err(e))?);
            }
            Ok(Some(out))
        })
    }

    fn upload_bytes(&self, key: String, bytes: Vec<u8>) -> Result<()> {
        let files = vec![(key, AddSource::bytes(bytes))];
        self.rt
            .block_on(self.bucket.upload_source_files().files(files).send())
            .map_err(|e| self.err(e))
    }

    /// Delete everything under the remote's prefix. For tests and benchmarks on throwaway
    /// prefixes; refuses to run on a bucket root.
    pub fn delete_all(&self) -> Result<usize> {
        if self.url.prefix.is_empty() {
            return Err(Error::InvalidInput(
                "refusing to delete a whole bucket".into(),
            ));
        }
        let paths = self.list_files("")?;
        let n = paths.len();
        if n > 0 {
            self.rt
                .block_on(self.bucket.delete_files().paths(paths).send())
                .map_err(|e| self.err(e))?;
        }
        Ok(n)
    }
}

/// An async runtime and a Hub client carrying the token (see the crate docs).
fn hub_client() -> std::result::Result<(tokio::runtime::Runtime, HFClient), String> {
    let rt =
        tokio::runtime::Runtime::new().map_err(|e| format!("starting the async runtime: {e}"))?;
    let client = {
        let _guard = rt.enter();
        let mut builder = HFClient::builder();
        if let Some(token) = fallback_token(|k| std::env::var(k).ok(), std::env::home_dir()) {
            builder = builder.token(token);
        }
        builder.build().map_err(|e| e.to_string())?
    };
    Ok((rt, client))
}

/// Resolves model names on the Hugging Face Hub, with the same token as the bucket remote.
pub struct HubModels;

impl ModelResolver for HubModels {
    fn resolve(&self, name: &str, revision: Option<&str>) -> Result<String> {
        let fail = |message: String| Error::Model {
            model: name.to_owned(),
            message,
        };
        let hub_err = |e| fail(model_message(e));
        let (rt, client) = hub_client().map_err(fail)?;
        let (owner, repo) = name.split_once('/').unwrap_or(("", name));
        let repo = client.model(owner, repo);
        rt.block_on(async {
            // A 404 for a revision can't tell a missing model from a missing revision: ask for
            // the model first.
            let mut info = repo.info().send().await.map_err(hub_err)?;
            if let Some(rev) = revision {
                info = repo.info().revision(rev).send().await.map_err(hub_err)?;
            }
            info.sha
                .ok_or_else(|| fail("the Hub sent no commit sha".into()))
        })
    }
}

fn model_message(e: HFError) -> String {
    match e {
        HFError::RepoNotFound { .. } => "not found on the Hub".to_owned(),
        HFError::RevisionNotFound { revision, .. } => format!("revision {revision:?} not found"),
        // Without a token the Hub answers 401 for a model that doesn't exist, too.
        HFError::AuthRequired { .. } => "not found on the Hub, or no access".to_owned(),
        HFError::Forbidden { .. } => "no access".to_owned(),
        e => e.to_string(),
    }
}

/// The `hf auth login` token, when hf-hub would miss it. hf-hub 1.0 finds `~/.cache/huggingface`
/// through `$HOME` only, which Windows shells and Python processes don't set (it then looks
/// under `/tmp`). With no other token source set, read the token from the real home directory.
fn fallback_token(var: impl Fn(&str) -> Option<String>, home: Option<PathBuf>) -> Option<String> {
    let sources = [
        "HF_HUB_DISABLE_IMPLICIT_TOKEN",
        "HF_TOKEN",
        "HF_TOKEN_PATH",
        "HF_HOME",
        "XDG_CACHE_HOME",
        "HOME",
    ];
    if sources
        .iter()
        .any(|k| var(k).is_some_and(|v| !v.is_empty()))
    {
        return None;
    }
    let path = home?.join(".cache").join("huggingface").join("token");
    let token = std::fs::read_to_string(path).ok()?;
    let token = token.trim();
    (!token.is_empty()).then(|| token.to_owned())
}

fn remote_err(url: &HfUrl, e: HFError) -> Error {
    let message = match e {
        HFError::AuthRequired { .. } => {
            format!("{e} (run `hf auth login` or set HF_TOKEN)")
        }
        e => e.to_string(),
    };
    Error::Remote {
        remote: url.to_string(),
        message,
    }
}

impl Remote for HfRemote {
    fn list_objects(&self) -> Result<HashSet<ObjectRef>> {
        let base = self.key("objects/");
        Ok(self
            .list_files("objects")?
            .iter()
            .filter_map(|p| parse_object_key(p.strip_prefix(&base)?))
            .collect())
    }

    fn list_refs(&self) -> Result<Vec<(String, ObjectId)>> {
        let base = self.key("refs/heads/");
        let paths = self.list_files("refs/heads")?;
        if paths.is_empty() {
            return Ok(Vec::new());
        }
        // One batched download of every ref, instead of a round trip per branch.
        let dir = tempfile_dir()?;
        let files: Vec<BucketDownload> = paths
            .iter()
            .enumerate()
            .map(|(i, p)| BucketDownload::new(p.clone(), dir.join(i.to_string())))
            .collect();
        let read = || -> Result<Vec<(String, ObjectId)>> {
            self.rt
                .block_on(self.bucket.download_files().files(files).send())
                .map_err(|e| self.err(e))?;
            let mut refs = paths
                .iter()
                .enumerate()
                .map(|(i, path)| {
                    let bytes = std::fs::read(dir.join(i.to_string()))
                        .map_err(|e| self.fail(format!("reading downloaded ref {path}: {e}")))?;
                    let branch = path.strip_prefix(&base).unwrap_or(path);
                    Ok((branch.to_owned(), self.parse_ref(branch, &bytes)?))
                })
                .collect::<Result<Vec<_>>>()?;
            refs.sort();
            Ok(refs)
        };
        let refs = read();
        let _ = std::fs::remove_dir_all(&dir);
        refs
    }

    fn read_ref(&self, branch: &str) -> Result<Option<ObjectId>> {
        self.read_small(self.ref_key(branch))?
            .map(|bytes| self.parse_ref(branch, &bytes))
            .transpose()
    }

    fn put_objects(
        &self,
        store: &Store,
        objects: &[ObjectRef],
        progress: &dyn Progress,
    ) -> Result<()> {
        if objects.is_empty() {
            return Ok(());
        }
        // hf-hub uploads every file's bytes first, then registers the paths in the given order
        // (`/batch` requests of 1000, one after another), so commits appear parents first.
        let keys: Vec<String> = objects.iter().map(|&o| self.key(&object_key(o))).collect();
        let files: Vec<BucketUpload> = objects
            .iter()
            .zip(&keys)
            .map(|(&(id, kind), key)| BucketUpload::new(store.object_path(id, kind), key))
            .collect();
        with_progress(progress, |handler| {
            self.rt.block_on(
                self.bucket
                    .upload_files()
                    .files(files)
                    .progress(handler)
                    .send(),
            )
        })
        .map_err(|e| self.err(e))?;

        // hf-hub doesn't surface per-file failures in a 200 /batch response, so check that
        // every object landed before the caller moves a ref onto them.
        let found: HashSet<String> = self
            .rt
            .block_on(self.bucket.get_paths_info().paths(keys.clone()).send())
            .map_err(|e| self.err(e))?
            .into_iter()
            .filter_map(|e| match e {
                BucketTreeEntry::File { path, .. } => Some(path),
                BucketTreeEntry::Directory { .. } => None,
            })
            .collect();
        if let Some(missing) = keys.iter().find(|k| !found.contains(*k)) {
            return Err(self.fail(format!(
                "upload of {missing} was not registered; push again"
            )));
        }
        Ok(())
    }

    // A bucket has no conditional write: put_ref/delete_ref re-read the ref right before
    // writing, which narrows the window between two pushes to about one request.

    fn put_ref(
        &self,
        branch: &str,
        old: Option<ObjectId>,
        new: ObjectId,
        set_head: bool,
    ) -> Result<bool> {
        let current = self.read_ref(branch)?;
        if current != old && current != Some(new) {
            return Ok(false);
        }
        // HEAD first and on its own, so the ref update is a single-file (all-or-nothing) batch.
        if set_head && self.read_small(self.key("HEAD"))?.is_none() {
            let head = format!("ref: refs/heads/{branch}\n");
            self.upload_bytes(self.key("HEAD"), head.into_bytes())?;
        }
        self.upload_bytes(self.ref_key(branch), format!("{new}\n").into_bytes())?;
        Ok(true)
    }

    fn delete_ref(&self, branch: &str, old: ObjectId) -> Result<bool> {
        if matches!(self.read_ref(branch)?, Some(id) if id != old) {
            return Ok(false);
        }
        let paths = vec![self.ref_key(branch)];
        match self
            .rt
            .block_on(self.bucket.delete_files().paths(paths).send())
        {
            Ok(_) | Err(HFError::EntryNotFound { .. }) => Ok(true),
            Err(e) => Err(self.err(e)),
        }
    }

    fn get_objects(
        &self,
        store: &Store,
        objects: &[ObjectRef],
        progress: &dyn Progress,
    ) -> Result<()> {
        if objects.is_empty() {
            return Ok(());
        }
        let tmps: Vec<PathBuf> = objects.iter().map(|_| store.tmp_path()).collect();
        let files: Vec<BucketDownload> = objects
            .iter()
            .zip(&tmps)
            .map(|(&o, tmp)| BucketDownload::new(self.key(&object_key(o)), tmp.clone()))
            .collect();
        let downloaded = with_progress(progress, |handler| {
            self.rt.block_on(
                self.bucket
                    .download_files()
                    .files(files)
                    .progress(handler)
                    .send(),
            )
        })
        .map_err(|e| self.err(e));
        let imported = downloaded.and_then(|()| {
            objects
                .iter()
                .zip(&tmps)
                .try_for_each(|(&(id, kind), tmp)| store.import_object(tmp, id, kind))
        });
        if imported.is_err() {
            for tmp in &tmps {
                let _ = std::fs::remove_file(tmp);
            }
        }
        imported
    }
}

/// A fresh temp directory for batched small downloads.
fn tempfile_dir() -> Result<PathBuf> {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("stemmatic-refs-{}-{n}", std::process::id()));
    std::fs::create_dir_all(&dir).map_err(|e| Error::Remote {
        remote: "local".into(),
        message: format!("creating {}: {e}", dir.display()),
    })?;
    Ok(dir)
}

enum Tick {
    Start(usize, u64),
    Advance(u64),
}

/// Bridges hf-hub's `'static` progress handler to a borrowed [`Progress`]: the handler sends
/// byte deltas over a channel that a scoped thread forwards.
struct Forward {
    tx: mpsc::Sender<Tick>,
    done: Mutex<u64>,
}

impl Forward {
    fn completed(&self, bytes: u64) {
        let mut done = self.done.lock().unwrap();
        if bytes > *done {
            let _ = self.tx.send(Tick::Advance(bytes - *done));
            *done = bytes;
        }
    }
}

impl ProgressHandler for Forward {
    fn on_progress(&self, event: &ProgressEvent) {
        match event {
            ProgressEvent::Upload(UploadEvent::Start {
                total_files,
                total_bytes,
            })
            | ProgressEvent::Download(DownloadEvent::Start {
                total_files,
                total_bytes,
            }) => {
                let _ = self.tx.send(Tick::Start(*total_files, *total_bytes));
            }
            ProgressEvent::Upload(UploadEvent::Progress {
                bytes_completed, ..
            })
            | ProgressEvent::Download(DownloadEvent::AggregateProgress {
                bytes_completed, ..
            }) => self.completed(*bytes_completed),
            _ => {}
        }
    }
}

fn with_progress<T>(
    progress: &dyn Progress,
    run: impl FnOnce(hf_hub::progress::Progress) -> T,
) -> T {
    let (tx, rx) = mpsc::channel();
    let handler = Forward {
        tx,
        done: Mutex::new(0),
    };
    std::thread::scope(|s| {
        s.spawn(|| {
            for tick in rx {
                match tick {
                    Tick::Start(files, bytes) => progress.start(files, bytes),
                    Tick::Advance(bytes) => progress.advance(bytes),
                }
            }
            progress.finish();
        });
        // The handler (and with it the sender) is dropped when `run` returns, which ends
        // the forwarding thread.
        run(hf_hub::progress::Progress::new(handler))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_bucket_urls() {
        let u = HfUrl::parse("hf://buckets/me/b").unwrap();
        assert_eq!(
            (u.owner.as_str(), u.bucket.as_str(), u.prefix.as_str()),
            ("me", "b", "")
        );
        assert_eq!(u.to_string(), "hf://buckets/me/b");

        let u = HfUrl::parse("hf://buckets/me/b/team/embeds/").unwrap();
        assert_eq!(u.prefix, "team/embeds");
        assert_eq!(u.to_string(), "hf://buckets/me/b/team/embeds");

        for bad in [
            "hf://me/b",
            "hf://buckets/me",
            "hf://buckets//b",
            "hf://buckets/me/b/../x",
            "s3://buckets/me/b",
        ] {
            assert!(
                matches!(HfUrl::parse(bad), Err(Error::InvalidInput(_))),
                "{bad}"
            );
        }
    }

    #[test]
    fn token_falls_back_to_the_real_home_only_when_hf_hub_would_miss_it() {
        let home = tempfile::tempdir().unwrap();
        let dir = home.path().join(".cache").join("huggingface");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("token"), "hf_abc\r\n").unwrap();
        let home = Some(home.path().to_path_buf());
        let unset = |_: &str| None;

        assert_eq!(
            fallback_token(unset, home.clone()).as_deref(),
            Some("hf_abc")
        );
        for set in [
            "HOME",
            "HF_HOME",
            "HF_TOKEN",
            "HF_HUB_DISABLE_IMPLICIT_TOKEN",
        ] {
            let var = |k: &str| (k == set).then(|| "x".to_owned());
            assert_eq!(fallback_token(var, home.clone()), None, "{set}");
        }
        let empty_home = |k: &str| (k == "HOME").then(String::new);
        assert!(fallback_token(empty_home, home.clone()).is_some());
        assert_eq!(fallback_token(unset, None), None);
        let no_file = tempfile::tempdir().unwrap();
        assert_eq!(fallback_token(unset, Some(no_file.path().into())), None);
    }

    #[test]
    fn non_hf_urls_are_local_directories() {
        let dir = std::env::temp_dir().join("stemmatic-hf-connect-test-missing");
        for url in [
            dir.display().to_string(),
            format!("file://{}", dir.display()),
        ] {
            let remote = connect(&url).unwrap();
            assert_eq!(remote.read_ref("main").unwrap(), None);
        }
    }
}
