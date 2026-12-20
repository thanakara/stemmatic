//! push / fetch / pull against a local-directory remote (M2 R4). No network.

use std::collections::HashSet;
use std::fs::File;
use std::sync::Mutex;
use std::time::{Duration, SystemTime};

use arrow_buffer::ScalarBuffer;
use stemmatic_core::remote::object_key;
use stemmatic_core::{
    AddOptions, Commit, CommitOptions, Error, LocalRemote, NoProgress, ObjectId, ObjectKind,
    ObjectRef, Progress, PromoteOptions, Remote, Store, TMP_GRACE, add, checkout, checkout_orphan,
    commit, create_branch, delete_branch, fetch, gc, log, model, promote, pull, push, push_delete,
    reset, vectors,
};

mod common;

/// Wraps a remote, recording each call; can fail the ref update to simulate a crash between
/// the two push phases, or move the branch right after it is read (`race`), as another
/// clone's push landing meanwhile would.
struct Counting {
    inner: LocalRemote,
    calls: Mutex<Vec<&'static str>>,
    fail_ref: bool,
    race: Mutex<Option<ObjectId>>,
}

impl Counting {
    fn new(inner: &LocalRemote) -> Self {
        Self {
            inner: inner.clone(),
            calls: Mutex::default(),
            fail_ref: false,
            race: Mutex::default(),
        }
    }
    fn racing(inner: &LocalRemote, to: ObjectId) -> Self {
        let r = Self::new(inner);
        *r.race.lock().unwrap() = Some(to);
        r
    }
    fn calls(&self) -> Vec<&'static str> {
        self.calls.lock().unwrap().clone()
    }
    fn note(&self, call: &'static str) {
        self.calls.lock().unwrap().push(call);
    }
}

impl Remote for Counting {
    fn list_objects(&self) -> stemmatic_core::Result<HashSet<ObjectRef>> {
        self.note("list_objects");
        self.inner.list_objects()
    }
    fn list_refs(&self) -> stemmatic_core::Result<Vec<(String, ObjectId)>> {
        self.note("list_refs");
        self.inner.list_refs()
    }
    fn read_ref(&self, branch: &str) -> stemmatic_core::Result<Option<ObjectId>> {
        self.note("read_ref");
        let current = self.inner.read_ref(branch)?;
        if let Some(to) = self.race.lock().unwrap().take() {
            assert!(self.inner.put_ref(branch, current, to, false)?);
        }
        Ok(current)
    }
    fn put_objects(
        &self,
        s: &Store,
        o: &[ObjectRef],
        p: &dyn Progress,
    ) -> stemmatic_core::Result<()> {
        self.note("put_objects");
        self.inner.put_objects(s, o, p)
    }
    fn put_ref(
        &self,
        branch: &str,
        old: Option<ObjectId>,
        new: ObjectId,
        set_head: bool,
    ) -> stemmatic_core::Result<bool> {
        self.note("put_ref");
        if self.fail_ref {
            return Err(Error::Remote {
                remote: "test".into(),
                message: "connection dropped".into(),
            });
        }
        self.inner.put_ref(branch, old, new, set_head)
    }
    fn delete_ref(&self, branch: &str, old: ObjectId) -> stemmatic_core::Result<bool> {
        self.note("delete_ref");
        self.inner.delete_ref(branch, old)
    }
    fn get_objects(
        &self,
        s: &Store,
        o: &[ObjectRef],
        p: &dyn Progress,
    ) -> stemmatic_core::Result<()> {
        self.note("get_objects");
        self.inner.get_objects(s, o, p)
    }
}

struct Setup {
    _dirs: Vec<tempfile::TempDir>,
    a: Store,
    b: Store,
    remote: LocalRemote,
}

fn setup() -> Setup {
    let dirs: Vec<_> = (0..3).map(|_| tempfile::tempdir().unwrap()).collect();
    let a = common::init(dirs[0].path());
    let b = common::init(dirs[1].path());
    let remote = LocalRemote::new(dirs[2].path().join("origin"));
    for s in [&a, &b] {
        s.add_remote("origin", &remote.root().display().to_string())
            .unwrap();
    }
    Setup {
        _dirs: dirs,
        a,
        b,
        remote,
    }
}

/// Upsert rows `range` (values salted by `salt`) in shards of 64 rows and commit at time `t`.
fn add_commit(store: &Store, range: std::ops::Range<usize>, salt: f32, t: u64) -> ObjectId {
    stage(store, range, salt, false);
    let opts = CommitOptions {
        message: format!("t{t}"),
        created_at: Some(t),
    };
    commit(store, &opts).unwrap()
}

/// Stage rows `range` (values salted by `salt`) in shards of 64 rows.
fn stage(store: &Store, range: std::ops::Range<usize>, salt: f32, patch: bool) {
    let ids: Vec<String> = range.clone().map(|i| format!("doc-{i:06}")).collect();
    let vecs: ScalarBuffer<f32> = (0..range.len() * 4)
        .map(|i| i as f32 + salt)
        .collect::<Vec<_>>()
        .into();
    let opts = AddOptions {
        patch,
        rows_per_shard: Some(64),
        ..AddOptions::default()
    };
    add(store, &ids, vecs, 4, &opts).unwrap();
}

fn objects_of(store: &Store, id: ObjectId) -> HashSet<ObjectRef> {
    let c = Commit::read(store, id).unwrap();
    let mut out: HashSet<_> = c.shards.iter().map(|&s| (s, ObjectKind::Arrow)).collect();
    out.extend(c.manifest.iter().map(|e| (e.id, ObjectKind::Arrow)));
    out.insert((id, ObjectKind::Json));
    out
}

fn history(store: &Store, tip: ObjectId) -> Vec<ObjectId> {
    log(store, tip).map(|c| c.unwrap().0).collect()
}

/// The promote workflow across two clones: `b` pulled main's old tip, `a` promotes another
/// model onto main and pushes without `-f`; `b` fast-forwards to the new model. Then the old
/// model branch is deleted locally and on the remote.
#[test]
fn promoted_main_pushes_and_pulls_as_a_fast_forward_and_push_delete_removes_the_branch() {
    let s = setup();
    let a1 = add_commit(&s.a, 0..100, 0.0, 1);
    push(&s.a, "origin", &s.remote, "main", false, &NoProgress).unwrap();
    pull(&s.b, "origin", &s.remote, None, &NoProgress).unwrap();

    checkout_orphan(&s.a, "model/b", false).unwrap();
    common::configure(&s.a, "b@r1");
    let ids: Vec<String> = (0..100).map(|i| format!("doc-{i:06}")).collect();
    let opts = AddOptions::default();
    let values: ScalarBuffer<f32> = (0..100 * 8).map(|i| i as f32).collect::<Vec<_>>().into();
    add(&s.a, &ids, values, 8, &opts).unwrap();
    let opts = CommitOptions {
        message: "model b".into(),
        created_at: Some(2),
    };
    let b1 = commit(&s.a, &opts).unwrap();
    push(&s.a, "origin", &s.remote, "model/b", false, &NoProgress).unwrap();

    checkout(&s.a, "main", false, false).unwrap();
    let opts = PromoteOptions {
        created_at: Some(3),
        ..PromoteOptions::default()
    };
    let p = promote(&s.a, "model/b", &opts).unwrap().new;
    // A plain push: the remote's main (a1) is an ancestor of p. Only p itself is new.
    let r = push(&s.a, "origin", &s.remote, "main", false, &NoProgress).unwrap();
    assert_eq!((r.old, r.new, r.objects), (Some(a1), p, 1));

    // b had a1: it is one commit behind and fast-forwards to model b's vectors.
    let r = pull(&s.b, "origin", &s.remote, None, &NoProgress).unwrap();
    assert_eq!((r.old, r.new), (Some(a1), p));
    let (vb, va) = (vectors(&s.b, p).unwrap(), vectors(&s.a, b1).unwrap());
    assert_eq!((vb.ids, vb.values), (va.ids, va.values));

    // The old model branch: deleted locally (reachable through p), then on the remote.
    delete_branch(&s.a, "model/b", false).unwrap();
    assert_eq!(
        push_delete(&s.a, "origin", &s.remote, "model/b").unwrap(),
        b1
    );
    assert_eq!(s.remote.read_ref("model/b").unwrap(), None);
    assert!(!s.remote.root().join("refs/heads/model").exists());
    assert_eq!(s.a.read_remote_ref("origin", "model/b").unwrap(), None);
    let err = push_delete(&s.a, "origin", &s.remote, "model/b").unwrap_err();
    assert!(matches!(err, Error::Remote { .. }), "{err:?}");
    // main still fetches whole: b1's objects stay on the remote.
    let dir = tempfile::tempdir().unwrap();
    let c = common::init(dir.path());
    c.add_remote("origin", &s.remote.root().display().to_string())
        .unwrap();
    pull(&c, "origin", &s.remote, None, &NoProgress).unwrap();
    assert_eq!(vectors(&c, p).unwrap().ids.len(), 100);
}

/// `push --delete` in one clone reaches another only through a pruning fetch. Local branches
/// are never pruned, and once nothing else holds them the branch's objects become gc garbage.
#[test]
fn fetch_prune_drops_tracking_refs_of_branches_deleted_on_the_remote() {
    let s = setup();
    let main = add_commit(&s.a, 0..100, 0.0, 1);
    push(&s.a, "origin", &s.remote, "main", false, &NoProgress).unwrap();
    checkout_orphan(&s.a, "model/exp", false).unwrap();
    common::configure(&s.a, "exp@r1");
    let exp = add_commit(&s.a, 1000..1100, 9.0, 2);
    push(&s.a, "origin", &s.remote, "model/exp", false, &NoProgress).unwrap();

    fetch(&s.b, "origin", &s.remote, false, &NoProgress).unwrap();
    create_branch(&s.b, "model/exp", "origin/model/exp").unwrap();
    push_delete(&s.a, "origin", &s.remote, "model/exp").unwrap();

    // Without prune the tracking ref stays, and the report says it's gone.
    let r = fetch(&s.b, "origin", &s.remote, false, &NoProgress).unwrap();
    assert_eq!(r.gone, [("model/exp".to_owned(), exp)]);
    assert!(r.updated.is_empty());
    assert_eq!(
        s.b.read_remote_ref("origin", "model/exp").unwrap(),
        Some(exp)
    );

    let r = fetch(&s.b, "origin", &s.remote, true, &NoProgress).unwrap();
    assert_eq!(r.gone, [("model/exp".to_owned(), exp)]);
    assert_eq!(s.b.read_remote_ref("origin", "model/exp").unwrap(), None);
    assert!(!s.b.root().join("refs/remotes/origin/model").exists());
    assert_eq!(s.b.read_remote_ref("origin", "main").unwrap(), Some(main));
    assert_eq!(s.b.read_ref("model/exp").unwrap(), Some(exp));
    let again = fetch(&s.b, "origin", &s.remote, true, &NoProgress).unwrap();
    assert!(again.gone.is_empty() && again.updated.is_empty());

    // The local branch still holds exp's objects; deleting it makes them garbage.
    assert!(gc(&s.b, true).unwrap().objects.is_empty());
    delete_branch(&s.b, "model/exp", true).unwrap();
    assert!(!gc(&s.b, true).unwrap().objects.is_empty());

    // A remote with no branches left prunes everything.
    push_delete(&s.a, "origin", &s.remote, "main").unwrap();
    let r = fetch(&s.b, "origin", &s.remote, true, &NoProgress).unwrap();
    assert_eq!(r.gone, [("main".to_owned(), main)]);
    assert!(s.b.remote_refs("origin").unwrap().is_empty());
}

#[test]
fn push_then_fresh_pull_gives_identical_log_and_vectors() {
    let s = setup();
    add_commit(&s.a, 0..500, 0.0, 1);
    let tip = add_commit(&s.a, 400..600, 0.5, 2);

    let r = push(&s.a, "origin", &s.remote, "main", false, &NoProgress).unwrap();
    assert_eq!((r.old, r.new), (None, tip));
    assert_eq!(r.objects, s.a.list_objects().unwrap().len());
    assert_eq!(s.a.read_remote_ref("origin", "main").unwrap(), Some(tip));

    let p = pull(&s.b, "origin", &s.remote, None, &NoProgress).unwrap();
    assert_eq!((p.old, p.new, p.branch.as_str()), (None, tip, "main"));
    assert_eq!(p.fetch.updated, [("main".to_owned(), None, tip)]);
    assert_eq!(s.b.list_objects().unwrap(), s.a.list_objects().unwrap());
    assert_eq!(history(&s.b, tip), history(&s.a, tip));
    let (va, vb) = (vectors(&s.a, tip).unwrap(), vectors(&s.b, tip).unwrap());
    assert_eq!((va.ids, va.values), (vb.ids, vb.values));
    assert_eq!(stemmatic_core::resolve(&s.b, "origin/main").unwrap(), tip);

    // Pulling again changes nothing and downloads nothing.
    let again = pull(&s.b, "origin", &s.remote, None, &NoProgress).unwrap();
    assert!(again.up_to_date() && again.fetch.objects == 0 && again.fetch.updated.is_empty());
}

#[test]
fn unchanged_push_sends_nothing_and_incremental_push_sends_only_the_delta() {
    let s = setup();
    let c1 = add_commit(&s.a, 0..1000, 0.0, 1);
    push(&s.a, "origin", &s.remote, "main", false, &NoProgress).unwrap();

    let counting = Counting::new(&s.remote);
    let r = push(&s.a, "origin", &counting, "main", false, &NoProgress).unwrap();
    assert!(r.up_to_date() && r.objects == 0 && r.bytes == 0);
    assert_eq!(
        counting.calls(),
        ["read_ref"],
        "an up-to-date push is one round trip"
    );

    // Re-embed 1% of the rows.
    let c2 = add_commit(&s.a, 0..10, 9.0, 2);
    let counting = Counting::new(&s.remote);
    let r = push(&s.a, "origin", &counting, "main", false, &NoProgress).unwrap();
    let delta: HashSet<_> = objects_of(&s.a, c2)
        .difference(&objects_of(&s.a, c1))
        .copied()
        .collect();
    assert_eq!((r.old, r.new, r.objects), (Some(c1), c2, delta.len()));
    assert!(delta.len() < objects_of(&s.a, c1).len() / 4, "{delta:?}");
    assert_eq!(
        counting.calls(),
        ["read_ref", "list_objects", "put_objects", "put_ref"]
    );
}

#[test]
fn non_fast_forward_is_rejected_unless_forced() {
    let s = setup();
    add_commit(&s.a, 0..100, 0.0, 1);
    push(&s.a, "origin", &s.remote, "main", false, &NoProgress).unwrap();
    pull(&s.b, "origin", &s.remote, None, &NoProgress).unwrap();

    let theirs = add_commit(&s.b, 100..120, 0.0, 2);
    push(&s.b, "origin", &s.remote, "main", false, &NoProgress).unwrap();
    let ours = add_commit(&s.a, 200..220, 0.0, 3);

    let err = push(&s.a, "origin", &s.remote, "main", false, &NoProgress).unwrap_err();
    assert!(matches!(err, Error::NonFastForward { .. }), "{err}");
    assert_eq!(s.remote.read_ref("main").unwrap(), Some(theirs));

    let r = push(&s.a, "origin", &s.remote, "main", true, &NoProgress).unwrap();
    assert_eq!((r.old, r.new), (Some(theirs), ours));
    assert_eq!(s.remote.read_ref("main").unwrap(), Some(ours));
}

/// Another clone's push lands between this push's read of the remote branch and its update.
/// This push is refused, forced or not, instead of silently replacing the other commit; so is
/// a delete. Nothing local moves.
#[test]
fn push_is_refused_when_the_remote_branch_moves_meanwhile() {
    let s = setup();
    let c1 = add_commit(&s.a, 0..100, 0.0, 1);
    push(&s.a, "origin", &s.remote, "main", false, &NoProgress).unwrap();
    pull(&s.b, "origin", &s.remote, None, &NoProgress).unwrap();
    // b's commit, uploaded under another branch: the race moves main onto it.
    let theirs = add_commit(&s.b, 100..120, 0.0, 2);
    create_branch(&s.b, "side", "main").unwrap();
    push(&s.b, "origin", &s.remote, "side", false, &NoProgress).unwrap();
    add_commit(&s.a, 200..220, 0.0, 3);

    for (force, to) in [(false, theirs), (true, c1)] {
        let racing = Counting::racing(&s.remote, to);
        let err = push(&s.a, "origin", &racing, "main", force, &NoProgress).unwrap_err();
        assert!(matches!(err, Error::RemoteMoved { .. }), "{err:?}");
        assert_eq!(
            s.remote.read_ref("main").unwrap(),
            Some(to),
            "force={force}"
        );
        assert_eq!(s.a.read_remote_ref("origin", "main").unwrap(), Some(c1));
    }
    let racing = Counting::racing(&s.remote, theirs);
    let err = push_delete(&s.a, "origin", &racing, "main").unwrap_err();
    assert!(matches!(err, Error::RemoteMoved { .. }), "{err:?}");
    assert_eq!(s.remote.read_ref("main").unwrap(), Some(theirs));
    assert_eq!(s.a.read_remote_ref("origin", "main").unwrap(), Some(c1));
}

#[test]
fn crash_between_phases_leaves_the_remote_valid_and_a_repush_completes() {
    let s = setup();
    let c1 = add_commit(&s.a, 0..100, 0.0, 1);
    push(&s.a, "origin", &s.remote, "main", false, &NoProgress).unwrap();
    let c2 = add_commit(&s.a, 100..200, 0.0, 2);

    let mut crashing = Counting::new(&s.remote);
    crashing.fail_ref = true;
    assert!(push(&s.a, "origin", &crashing, "main", false, &NoProgress).is_err());
    assert_eq!(
        s.remote.read_ref("main").unwrap(),
        Some(c1),
        "ref not moved"
    );
    assert_eq!(s.a.read_remote_ref("origin", "main").unwrap(), Some(c1));
    // A reader still sees the old, complete state.
    let p = pull(&s.b, "origin", &s.remote, None, &NoProgress).unwrap();
    assert_eq!(p.new, c1);

    let counting = Counting::new(&s.remote);
    let r = push(&s.a, "origin", &counting, "main", false, &NoProgress).unwrap();
    assert_eq!((r.new, r.objects), (c2, 0), "objects were already uploaded");
    assert_eq!(counting.calls(), ["read_ref", "list_objects", "put_ref"]);
}

/// A push that fails while copying commits (here: one commit can't be written) leaves only
/// commits whose history is complete on the remote, and the next push sends the rest.
#[test]
fn interrupted_push_leaves_no_commit_without_its_parents_and_a_repush_completes() {
    let s = setup();
    let commits: Vec<ObjectId> = (0..40)
        .map(|t| add_commit(&s.a, 0..10, t as f32, t))
        .collect();
    // Block an early commit whose fan-out folder no other object uses: that folder is a file.
    let fan = |obj: ObjectRef| object_key(obj)[..10].to_owned();
    let all = s.a.list_objects().unwrap();
    let k = (1..commits.len())
        .find(|&k| {
            let mine = fan((commits[k], ObjectKind::Json));
            all.iter().filter(|&&o| fan(o) == mine).count() == 1
        })
        .unwrap();
    assert!(k < 30, "a late pick would prove little ({k})");
    let blocked = s.remote.root().join(fan((commits[k], ObjectKind::Json)));
    std::fs::create_dir_all(blocked.parent().unwrap()).unwrap();
    std::fs::write(&blocked, b"").unwrap();
    assert!(push(&s.a, "origin", &s.remote, "main", false, &NoProgress).is_err());
    std::fs::remove_file(&blocked).unwrap();
    assert_eq!(s.remote.read_ref("main").unwrap(), None);
    let landed: HashSet<ObjectId> = s
        .remote
        .list_objects()
        .unwrap()
        .into_iter()
        .filter(|o| o.1 == ObjectKind::Json)
        .map(|o| o.0)
        .collect();
    let oldest: HashSet<ObjectId> = commits[..k].iter().copied().collect();
    assert_eq!(landed, oldest, "oldest first, stopping at the failure");

    let r = push(&s.a, "origin", &s.remote, "main", false, &NoProgress).unwrap();
    assert_eq!((r.old, r.new), (None, commits[39]));
    let p = pull(&s.b, "origin", &s.remote, None, &NoProgress).unwrap();
    assert_eq!(history(&s.b, p.new), history(&s.a, commits[39]));
}

/// A killed push leaves partial copies in the remote's `tmp/`. The next push that uploads
/// removes those older than gc's grace and leaves younger ones (another push's, in flight).
#[test]
fn push_sweeps_old_temp_files_on_the_remote() {
    let s = setup();
    add_commit(&s.a, 0..100, 0.0, 1);
    push(&s.a, "origin", &s.remote, "main", false, &NoProgress).unwrap();
    let tmp = s.remote.root().join("tmp");
    std::fs::write(tmp.join("1-0.tmp"), b"killed push").unwrap();
    std::fs::write(tmp.join("2-0.tmp"), b"in flight").unwrap();
    let past = SystemTime::now() - TMP_GRACE - Duration::from_secs(60);
    File::options()
        .write(true)
        .open(tmp.join("1-0.tmp"))
        .unwrap()
        .set_modified(past)
        .unwrap();

    add_commit(&s.a, 100..120, 0.0, 2);
    push(&s.a, "origin", &s.remote, "main", false, &NoProgress).unwrap();
    assert!(!tmp.join("1-0.tmp").exists());
    assert!(tmp.join("2-0.tmp").exists());
}

/// Staged changes belong to the tip they were staged on: committing a whole set after a pull
/// would revert it, and an unborn branch's staged vectors would be stranded under the pulled
/// model. Pull refuses them all and touches nothing, not even the tracking ref.
#[test]
fn pull_is_refused_while_changes_are_staged() {
    let s = setup();
    let c1 = add_commit(&s.a, 0..100, 0.0, 1);
    push(&s.a, "origin", &s.remote, "main", false, &NoProgress).unwrap();
    pull(&s.b, "origin", &s.remote, None, &NoProgress).unwrap();
    let c2 = add_commit(&s.a, 0..200, 0.0, 2);
    push(&s.a, "origin", &s.remote, "main", false, &NoProgress).unwrap();

    for patch in [false, true] {
        stage(&s.b, 0..10, 7.0, patch);
        let err = pull(&s.b, "origin", &s.remote, None, &NoProgress).unwrap_err();
        assert!(
            matches!(err, Error::IndexNotEmpty),
            "patch={patch}: {err:?}"
        );
        assert_eq!(s.b.read_ref("main").unwrap(), Some(c1));
        assert_eq!(s.b.read_remote_ref("origin", "main").unwrap(), Some(c1));
        assert!(reset(&s.b).unwrap(), "the staged rows are still there");
    }
    let r = pull(&s.b, "origin", &s.remote, None, &NoProgress).unwrap();
    assert_eq!((r.old, r.new), (Some(c1), c2));

    // An unborn branch of another model with staged vectors.
    let dir = tempfile::tempdir().unwrap();
    let c = common::init(dir.path());
    c.add_remote("origin", &s.remote.root().display().to_string())
        .unwrap();
    common::configure(&c, "other/model@r9");
    stage(&c, 0..10, 0.0, false);
    let err = pull(&c, "origin", &s.remote, None, &NoProgress).unwrap_err();
    assert!(matches!(err, Error::IndexNotEmpty), "{err:?}");
    assert_eq!(c.read_ref("main").unwrap(), None);
    assert!(c.remote_refs("origin").unwrap().is_empty());
    assert_eq!(model(&c).unwrap().unwrap().to_string(), "other/model@r9");
}

#[test]
fn diverged_pull_is_refused_and_ahead_pull_is_a_no_op() {
    let s = setup();
    add_commit(&s.a, 0..100, 0.0, 1);
    push(&s.a, "origin", &s.remote, "main", false, &NoProgress).unwrap();
    pull(&s.b, "origin", &s.remote, None, &NoProgress).unwrap();

    // b ahead of the remote: pull keeps b's tip.
    let ahead = add_commit(&s.b, 100..110, 0.0, 2);
    let p = pull(&s.b, "origin", &s.remote, None, &NoProgress).unwrap();
    assert!(p.up_to_date() && p.new == ahead);

    // a pushes something else: b has diverged.
    add_commit(&s.a, 200..210, 0.0, 3);
    push(&s.a, "origin", &s.remote, "main", false, &NoProgress).unwrap();
    let err = pull(&s.b, "origin", &s.remote, None, &NoProgress).unwrap_err();
    assert!(matches!(err, Error::Diverged { .. }), "{err}");
    assert_eq!(s.b.read_ref("main").unwrap(), Some(ahead));
}

#[test]
fn corrupt_remote_object_is_rejected_on_fetch() {
    let s = setup();
    let tip = add_commit(&s.a, 0..100, 0.0, 1);
    push(&s.a, "origin", &s.remote, "main", false, &NoProgress).unwrap();
    let shard = Commit::read(&s.a, tip).unwrap().shards[0];
    let hex = shard.to_hex();
    let path = s
        .remote
        .root()
        .join(format!("objects/{}/{}.arrow", &hex[..2], &hex[2..]));
    let mut bytes = std::fs::read(&path).unwrap();
    bytes[100] ^= 0xff;
    std::fs::write(&path, bytes).unwrap();

    let err = fetch(&s.b, "origin", &s.remote, false, &NoProgress).unwrap_err();
    assert!(matches!(err, Error::Corrupt { .. }), "{err}");
    assert!(!s.b.has(shard, ObjectKind::Arrow));
    assert_eq!(s.b.read_remote_ref("origin", "main").unwrap(), None);
}

/// A remote branch whose commit the remote lacks: fetch says so, naming the commit, instead
/// of an OS error about a local path.
#[test]
fn fetch_of_a_commit_missing_on_the_remote_says_so() {
    let s = setup();
    let tip = add_commit(&s.a, 0..10, 0.0, 1);
    push(&s.a, "origin", &s.remote, "main", false, &NoProgress).unwrap();
    std::fs::remove_file(s.remote.root().join(object_key((tip, ObjectKind::Json)))).unwrap();
    let err = fetch(&s.b, "origin", &s.remote, false, &NoProgress).unwrap_err();
    assert_eq!(
        err.to_string(),
        format!("remote origin: object {tip} (json) is missing on the remote")
    );
    assert_eq!(s.b.read_remote_ref("origin", "main").unwrap(), None);
}

/// A remote ref that is a directory with no refs in it (a delete that couldn't remove it, or a
/// damaged ref) is no branch: fetch reports it gone, and only `prune` deletes the tracking ref.
#[test]
fn a_remote_ref_that_is_a_directory_with_no_refs_is_gone() {
    let s = setup();
    let tip = add_commit(&s.a, 0..10, 0.0, 1);
    push(&s.a, "origin", &s.remote, "main", false, &NoProgress).unwrap();
    fetch(&s.b, "origin", &s.remote, false, &NoProgress).unwrap();
    let path = s.remote.root().join("refs/heads/main");
    std::fs::remove_file(&path).unwrap();
    std::fs::create_dir(&path).unwrap();

    let r = fetch(&s.b, "origin", &s.remote, false, &NoProgress).unwrap();
    assert_eq!(r.gone, vec![("main".to_owned(), tip)]);
    assert_eq!(s.b.read_remote_ref("origin", "main").unwrap(), Some(tip));
    let r = fetch(&s.b, "origin", &s.remote, true, &NoProgress).unwrap();
    assert_eq!(r.pruned, ["main"]);
    assert_eq!(s.b.read_remote_ref("origin", "main").unwrap(), None);
}

/// A branch named by 0.11 (`Feature`, which a new branch can't be) pushes and fetches like any.
#[test]
fn a_branch_named_by_an_older_store_pushes_and_fetches() {
    let s = setup();
    let tip = add_commit(&s.a, 0..10, 0.0, 1);
    s.a.write_ref("Feature", tip).unwrap();
    push(&s.a, "origin", &s.remote, "Feature", false, &NoProgress).unwrap();
    assert_eq!(s.remote.read_ref("Feature").unwrap(), Some(tip));
    fetch(&s.b, "origin", &s.remote, false, &NoProgress).unwrap();
    assert_eq!(s.b.read_remote_ref("origin", "Feature").unwrap(), Some(tip));
    assert!(gc(&s.b, false).unwrap().objects.is_empty());
}

/// Each object a push copies is new on the remote (`fs::copy` keeps the source's mtime on
/// Windows), so another push's sweep never takes a copy in flight for an abandoned one.
#[test]
fn pushed_copies_are_new_files() {
    let s = setup();
    add_commit(&s.a, 0..100, 0.0, 1);
    let past = SystemTime::now() - 2 * TMP_GRACE;
    for (id, kind) in s.a.list_objects().unwrap() {
        File::options()
            .write(true)
            .open(s.a.object_path(id, kind))
            .unwrap()
            .set_modified(past)
            .unwrap();
    }
    push(&s.a, "origin", &s.remote, "main", false, &NoProgress).unwrap();
    let objects = s.remote.list_objects().unwrap();
    assert!(!objects.is_empty());
    for obj in objects {
        let path = s.remote.root().join(object_key(obj));
        let age = std::fs::metadata(&path).unwrap().modified().unwrap();
        assert!(age > past + TMP_GRACE, "{}", path.display());
    }
}

/// A damaged local shard is refused before anything is sent: the remote never gets an object
/// fetch would refuse for good, and the push goes through once the shard is whole again.
#[test]
fn corrupt_local_object_is_refused_on_push() {
    let s = setup();
    let tip = add_commit(&s.a, 0..100, 0.0, 1);
    let shard = Commit::read(&s.a, tip).unwrap().shards[0];
    let path = s.a.object_path(shard, ObjectKind::Arrow);
    let good = std::fs::read(&path).unwrap();
    let mut bad = good.clone();
    bad[100] ^= 0xff;
    std::fs::write(&path, bad).unwrap();

    let err = push(&s.a, "origin", &s.remote, "main", false, &NoProgress).unwrap_err();
    assert!(
        matches!(&err, Error::Corrupt { path: p, .. } if *p == path),
        "{err}"
    );
    assert!(s.remote.list_objects().unwrap().is_empty());
    assert_eq!(s.remote.read_ref("main").unwrap(), None);
    assert_eq!(s.a.read_remote_ref("origin", "main").unwrap(), None);

    std::fs::write(&path, good).unwrap();
    push(&s.a, "origin", &s.remote, "main", false, &NoProgress).unwrap();
    fetch(&s.b, "origin", &s.remote, false, &NoProgress).unwrap();
    assert_eq!(s.b.read_remote_ref("origin", "main").unwrap(), Some(tip));
}

#[test]
fn errors_for_unborn_branches_missing_remote_branches_and_empty_remotes() {
    let s = setup();
    let err = push(&s.a, "origin", &s.remote, "main", false, &NoProgress).unwrap_err();
    assert!(matches!(err, Error::UnbornBranch(_)), "{err}");
    std::fs::create_dir(s.remote.root()).unwrap();
    assert_eq!(
        fetch(&s.b, "origin", &s.remote, false, &NoProgress).unwrap(),
        Default::default()
    );
    let err = pull(&s.b, "origin", &s.remote, None, &NoProgress).unwrap_err();
    assert!(matches!(err, Error::Remote { .. }), "{err}");
}

/// A remote directory that doesn't exist (a typo, or never pushed to) or is a file is not an
/// empty remote: fetch and pull say so, and write nothing.
#[test]
fn fetch_from_a_missing_or_file_remote_is_an_error() {
    let s = setup();
    let file = s.remote.root().with_extension("npy");
    std::fs::write(&file, b"not a remote").unwrap();
    for (remote, what) in [
        (s.remote.clone(), "no such directory"),
        (LocalRemote::new(&file), "not a directory"),
    ] {
        let err = fetch(&s.b, "origin", &remote, false, &NoProgress).unwrap_err();
        assert!(
            matches!(&err, Error::Remote { message, .. } if message == what),
            "{err:?}"
        );
        let err = pull(&s.b, "origin", &remote, None, &NoProgress).unwrap_err();
        assert!(
            matches!(&err, Error::Remote { message, .. } if message == what),
            "{err:?}"
        );
    }
    assert!(!s.remote.root().exists());
}

/// After `push --delete`, a clone that pulls the branch gets an error, not its stale tracking
/// ref (which a fetch without prune keeps).
#[test]
fn pull_of_a_branch_gone_from_the_remote_is_an_error() {
    let s = setup();
    let c1 = add_commit(&s.a, 0..100, 0.0, 1);
    push(&s.a, "origin", &s.remote, "main", false, &NoProgress).unwrap();
    create_branch(&s.a, "side", "main").unwrap();
    push(&s.a, "origin", &s.remote, "side", false, &NoProgress).unwrap();
    pull(&s.b, "origin", &s.remote, None, &NoProgress).unwrap();
    push_delete(&s.a, "origin", &s.remote, "main").unwrap();

    let err = pull(&s.b, "origin", &s.remote, None, &NoProgress).unwrap_err();
    assert!(
        matches!(&err, Error::Remote { message, .. } if message == "no branch \"main\" on the remote"),
        "{err:?}"
    );
    assert_eq!(s.b.read_ref("main").unwrap(), Some(c1));
    assert_eq!(s.b.read_remote_ref("origin", "main").unwrap(), Some(c1));
}

/// The remote's `x` is replaced by `x/y` (and later the reverse). A clone that tracked the old
/// name still fetches, pulls and pushes: the stale tracking ref in the way goes, the others
/// stay. Push clears the way before the remote moves, and refuses if the remote still has
/// the branch in the way.
#[test]
fn a_stale_tracking_ref_in_the_way_of_a_new_remote_branch_is_replaced() {
    let s = setup();
    let c1 = add_commit(&s.a, 0..100, 0.0, 1);
    push(&s.a, "origin", &s.remote, "main", false, &NoProgress).unwrap();
    for b in ["x", "old"] {
        create_branch(&s.a, b, "main").unwrap();
        push(&s.a, "origin", &s.remote, b, false, &NoProgress).unwrap();
    }
    pull(&s.b, "origin", &s.remote, None, &NoProgress).unwrap();
    for b in ["x", "old"] {
        push_delete(&s.a, "origin", &s.remote, b).unwrap();
        delete_branch(&s.a, b, false).unwrap();
    }
    create_branch(&s.a, "x/y", "main").unwrap();
    push(&s.a, "origin", &s.remote, "x/y", false, &NoProgress).unwrap();
    let c2 = add_commit(&s.a, 100..120, 0.0, 2);
    push(&s.a, "origin", &s.remote, "main", false, &NoProgress).unwrap();

    // b's push of its own x/z (before any fetch): origin/x is gone remotely, so it goes first.
    create_branch(&s.b, "x/z", "main").unwrap();
    push(&s.b, "origin", &s.remote, "x/z", false, &NoProgress).unwrap();
    assert_eq!(s.b.read_remote_ref("origin", "x").unwrap(), None);
    assert_eq!(s.b.read_remote_ref("origin", "x/z").unwrap(), Some(c1));

    // A fetch without prune deletes only the stale ref in the way (none left), keeps `old`.
    let r = pull(&s.b, "origin", &s.remote, None, &NoProgress).unwrap();
    assert_eq!((r.old, r.new), (Some(c1), c2));
    assert_eq!(r.fetch.gone, [("old".to_owned(), c1)]);
    assert!(r.fetch.pruned.is_empty());
    assert_eq!(s.b.read_remote_ref("origin", "x/y").unwrap(), Some(c1));

    // The reverse, on a clone that tracked x/y and x/z: the remote's x/y and x/z become x.
    let dir = tempfile::tempdir().unwrap();
    let c = common::init(dir.path());
    c.add_remote("origin", &s.remote.root().display().to_string())
        .unwrap();
    fetch(&c, "origin", &s.remote, false, &NoProgress).unwrap();
    // b can't push a branch x while the remote has x/y and x/z.
    delete_branch(&s.b, "x/z", true).unwrap();
    create_branch(&s.b, "x", "main").unwrap();
    let err = push(&s.b, "origin", &s.remote, "x", false, &NoProgress).unwrap_err();
    assert!(
        matches!(&err, Error::InvalidBranchName { reason, .. } if reason == "branch \"x/y\" exists on origin"),
        "{err:?}"
    );
    assert_eq!(s.remote.read_ref("x").unwrap(), None);
    for b in ["x/y", "x/z"] {
        push_delete(&s.a, "origin", &s.remote, b).unwrap();
    }
    push(&s.b, "origin", &s.remote, "x", false, &NoProgress).unwrap();
    let r = fetch(&c, "origin", &s.remote, false, &NoProgress).unwrap();
    assert_eq!(r.updated, [("x".to_owned(), None, c2)]);
    assert_eq!(r.gone, [("x/y".to_owned(), c1), ("x/z".to_owned(), c1)]);
    assert_eq!(r.pruned, ["x/y", "x/z"]);
    assert_eq!(c.read_remote_ref("origin", "x").unwrap(), Some(c2));
}
