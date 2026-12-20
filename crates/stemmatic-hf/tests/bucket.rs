//! End to end against a real HF bucket. Opt-in: ignored by default and needs network,
//! a token, and `STEM_TEST_BUCKET=<owner>/<bucket>`. Run with `make remote-e2e`.
//! Everything goes under a unique `stemmatic-e2e/<ts>` prefix, deleted afterwards.

use std::collections::HashSet;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use arrow_buffer::ScalarBuffer;
use stemmatic_core::{
    AddOptions, CommitOptions, Model, NoProgress, ObjectId, ObjectRef, Progress, Remote, Result,
    Store, add, commit, log, pull, push, set_model, vectors,
};
use stemmatic_hf::{HfRemote, HfUrl, HubModels};

/// Logs how long each remote call takes, to see where push/pull time goes.
struct Timed<'a>(&'a HfRemote);

fn timed<T>(what: &str, f: impl FnOnce() -> T) -> T {
    let t = Instant::now();
    let out = f();
    eprintln!("    {what}: {:.2?}", t.elapsed());
    out
}

impl Remote for Timed<'_> {
    fn list_objects(&self) -> Result<HashSet<ObjectRef>> {
        timed("list_objects", || self.0.list_objects())
    }
    fn list_refs(&self) -> Result<Vec<(String, ObjectId)>> {
        timed("list_refs", || self.0.list_refs())
    }
    fn read_ref(&self, b: &str) -> Result<Option<ObjectId>> {
        timed("read_ref", || self.0.read_ref(b))
    }
    fn put_objects(&self, s: &Store, o: &[ObjectRef], p: &dyn Progress) -> Result<()> {
        timed("put_objects", || self.0.put_objects(s, o, p))
    }
    fn put_ref(&self, b: &str, old: Option<ObjectId>, new: ObjectId, h: bool) -> Result<bool> {
        timed("put_ref", || self.0.put_ref(b, old, new, h))
    }
    fn delete_ref(&self, b: &str, old: ObjectId) -> Result<bool> {
        timed("delete_ref", || self.0.delete_ref(b, old))
    }
    fn get_objects(&self, s: &Store, o: &[ObjectRef], p: &dyn Progress) -> Result<()> {
        timed("get_objects", || self.0.get_objects(s, o, p))
    }
}

fn add_commit(store: &Store, range: std::ops::Range<usize>, salt: f32, t: u64) -> ObjectId {
    let ids: Vec<String> = range.clone().map(|i| format!("doc-{i:06}")).collect();
    let vecs: ScalarBuffer<f32> = (0..range.len() * 64)
        .map(|i| (i as f32 + salt).sin())
        .collect::<Vec<_>>()
        .into();
    let opts = AddOptions {
        patch: true, // on top of the branch
        rows_per_shard: Some(2048),
        ..AddOptions::default()
    };
    add(store, &ids, vecs, 64, &opts).unwrap();
    let opts = CommitOptions {
        message: format!("t{t}"),
        created_at: Some(t),
    };
    commit(store, &opts).unwrap()
}

#[test]
#[ignore = "network: set STEM_TEST_BUCKET and run `make remote-e2e`"]
fn push_pull_round_trip_on_a_real_bucket() {
    let bucket = std::env::var("STEM_TEST_BUCKET").expect("STEM_TEST_BUCKET=<owner>/<bucket>");
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let url = format!("hf://buckets/{bucket}/stemmatic-e2e/{ts}");
    let hf = HfRemote::open(HfUrl::parse(&url).unwrap()).unwrap();
    let remote = Timed(&hf);

    let (da, db) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let a = Store::init(da.path()).unwrap();
    let b = Store::init(db.path()).unwrap();
    // A local model: never looked up on the Hub.
    set_model(&a, Model::parse("e2e/model@r1"), true, &HubModels).unwrap();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        add_commit(&a, 0..10_000, 0.0, 1);
        let t = Instant::now();
        let r = push(&a, "origin", &remote, "main", false, &NoProgress).unwrap();
        eprintln!(
            "first push: {} objects, {} B, {:.2?}",
            r.objects,
            r.bytes,
            t.elapsed()
        );
        assert_eq!(remote.read_ref("main").unwrap(), Some(r.new));

        let t = Instant::now();
        let again = push(&a, "origin", &remote, "main", false, &NoProgress).unwrap();
        eprintln!("unchanged push: {:.2?}", t.elapsed());
        assert!(again.up_to_date() && again.objects == 0);

        let c2 = add_commit(&a, 0..100, 7.0, 2);
        let t = Instant::now();
        let inc = push(&a, "origin", &remote, "main", false, &NoProgress).unwrap();
        eprintln!(
            "1% push: {} objects, {} B, {:.2?}",
            inc.objects,
            inc.bytes,
            t.elapsed()
        );
        assert!(inc.objects < r.objects);

        let t = Instant::now();
        let p = pull(&b, "origin", &remote, None, &NoProgress).unwrap();
        eprintln!(
            "fresh pull: {} objects, {} B, {:.2?}",
            p.fetch.objects,
            p.fetch.bytes,
            t.elapsed()
        );
        assert_eq!(p.new, c2);
        let history = |s: &Store| log(s, c2).map(|c| c.unwrap().0).collect::<Vec<_>>();
        assert_eq!(history(&a), history(&b));
        let (va, vb) = (vectors(&a, c2).unwrap(), vectors(&b, c2).unwrap());
        assert_eq!((va.ids, va.values), (vb.ids, vb.values));
        assert_eq!(remote.list_refs().unwrap(), [("main".to_owned(), c2)]);

        // A ref that moved since it was read (r.new → c2) is neither replaced nor deleted.
        assert!(!remote.put_ref("main", Some(r.new), r.new, false).unwrap());
        assert!(!remote.delete_ref("main", r.new).unwrap());
        assert_eq!(remote.read_ref("main").unwrap(), Some(c2));
    }));
    let deleted = hf.delete_all().unwrap();
    eprintln!("cleanup: deleted {deleted} files under {url}");
    if let Err(panic) = result {
        std::panic::resume_unwind(panic);
    }
}
