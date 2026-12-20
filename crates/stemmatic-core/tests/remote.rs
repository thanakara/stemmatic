//! Remote trait building blocks (M2 R3): object listing, reachability, verified import,
//! and the local-directory remote.

use arrow_buffer::ScalarBuffer;
use stemmatic_core::{
    AddOptions, Commit, CommitOptions, Error, Head, LocalRemote, NoProgress, ObjectId, ObjectKind,
    PromoteOptions, Remote, Store, add, checkout, commit, create_branch, promote, reachable,
};

mod common;
use common::tmp_store;

/// Add `n` rows starting at `start` (small shards so there are several) and commit.
fn add_commit(store: &Store, start: usize, n: usize, t: u64) -> ObjectId {
    let ids: Vec<String> = (start..start + n).map(|i| format!("doc-{i:06}")).collect();
    let vecs: ScalarBuffer<f32> = (0..n * 4)
        .map(|i| (i + start) as f32)
        .collect::<Vec<_>>()
        .into();
    let opts = AddOptions {
        rows_per_shard: Some(8),
        ..AddOptions::default()
    };
    add(store, &ids, vecs, 4, &opts).unwrap();
    let opts = CommitOptions {
        message: format!("t{t}"),
        created_at: Some(t),
    };
    commit(store, &opts).unwrap()
}

fn objects_of(store: &Store, id: ObjectId) -> Vec<(ObjectId, ObjectKind)> {
    let c = Commit::read(store, id).unwrap();
    let mut out: Vec<_> = c.shards.iter().map(|&s| (s, ObjectKind::Arrow)).collect();
    out.extend(c.manifest.iter().map(|e| (e.id, ObjectKind::Arrow)));
    out.push((id, ObjectKind::Json));
    out
}

#[test]
fn reachable_walks_branches_in_upload_order_and_stops_at_known_commits() {
    let (_dir, store) = tmp_store();
    let c1 = add_commit(&store, 0, 20, 1);
    let c2 = add_commit(&store, 20, 20, 2);
    // A second branch off c1.
    store.write_ref("other", c1).unwrap();
    store.set_head(&Head::Branch("other".into())).unwrap();
    common::configure(&store, common::MODEL); // a ref written by hand has no section
    let c3 = add_commit(&store, 100, 20, 3);

    let all = reachable(&store, &[c2, c3], |_| false, |_| true).unwrap();
    let listed = store.list_objects().unwrap();
    assert_eq!(
        all.len(),
        listed.len(),
        "every stored object is reachable, once"
    );
    assert!(all.iter().all(|o| listed.contains(o)));
    // Data first, commits last with c1 (the shared ancestor) before its children.
    let first_commit = all.iter().position(|o| o.1 == ObjectKind::Json).unwrap();
    assert!(all[first_commit..].iter().all(|o| o.1 == ObjectKind::Json));
    assert_eq!(all[first_commit].0, c1);

    // A remote that has c1 only needs what c2 adds.
    let have: std::collections::HashSet<_> = objects_of(&store, c1).into_iter().collect();
    let delta = reachable(&store, &[c2], |id| id == c1, |o| !have.contains(&o)).unwrap();
    assert!(!delta.is_empty() && delta.iter().all(|o| !have.contains(o)));
    assert_eq!(delta.last().unwrap(), &(c2, ObjectKind::Json));
    assert!(!delta.contains(&(c1, ObjectKind::Json)));
}

/// A promote joins two histories; every commit is still listed after all of its parents (a
/// reversed breadth-first walk put feat's first commit before the commit it branched from).
#[test]
fn reachable_lists_every_commit_after_its_parents_across_a_promote() {
    let (_dir, store) = tmp_store();
    add_commit(&store, 0, 20, 1);
    add_commit(&store, 20, 20, 2);
    create_branch(&store, "feat", "main").unwrap();
    checkout(&store, "feat", false, false).unwrap();
    add_commit(&store, 40, 20, 3);
    add_commit(&store, 60, 20, 4);
    checkout(&store, "main", false, false).unwrap();
    add_commit(&store, 80, 20, 5); // diverged: the promote has two parents
    let opts = PromoteOptions {
        created_at: Some(6),
        ..PromoteOptions::default()
    };
    let tip = promote(&store, "feat", &opts).unwrap().new;
    assert_eq!(Commit::read(&store, tip).unwrap().parents.len(), 2);

    let commits: Vec<ObjectId> = reachable(&store, &[tip], |_| false, |_| true)
        .unwrap()
        .into_iter()
        .filter(|o| o.1 == ObjectKind::Json)
        .map(|o| o.0)
        .collect();
    assert_eq!(commits.len(), 6);
    for (i, &id) in commits.iter().enumerate() {
        for parent in Commit::read(&store, id).unwrap().parents {
            assert!(
                commits[..i].contains(&parent),
                "{id} is listed before its parent {parent}"
            );
        }
    }
}

#[test]
fn import_rejects_corrupt_bytes_and_accepts_good_ones() {
    let (_src_dir, src) = tmp_store();
    let (_dst_dir, dst) = tmp_store();
    let c1 = add_commit(&src, 0, 10, 1);
    let bytes = src.read(c1, ObjectKind::Json).unwrap();

    let bad = dst.root().join("tmp/bad");
    std::fs::write(&bad, b"not the commit").unwrap();
    let err = dst.import_object(&bad, c1, ObjectKind::Json).unwrap_err();
    assert!(matches!(err, Error::Corrupt { .. }), "{err}");
    assert!(!bad.exists() && !dst.has(c1, ObjectKind::Json));

    let good = dst.root().join("tmp/good");
    std::fs::write(&good, &bytes).unwrap();
    dst.import_object(&good, c1, ObjectKind::Json).unwrap();
    assert!(!good.exists());
    assert_eq!(dst.read(c1, ObjectKind::Json).unwrap(), bytes);
}

#[test]
fn local_remote_round_trips_objects_and_refs() {
    let (_a_dir, a) = tmp_store();
    let (_b_dir, b) = tmp_store();
    let remote_dir = tempfile::tempdir().unwrap();
    let remote = LocalRemote::new(remote_dir.path().join("origin"));
    assert!(remote.list_objects().unwrap().is_empty());
    let err = remote.list_refs().unwrap_err();
    assert!(err.to_string().ends_with("no such directory"), "{err}");
    assert_eq!(remote.read_ref("main").unwrap(), None);

    let c1 = add_commit(&a, 0, 30, 1);
    let objects = reachable(&a, &[c1], |_| false, |_| true).unwrap();
    remote.put_objects(&a, &objects, &NoProgress).unwrap();
    assert!(remote.put_ref("main", None, c1, true).unwrap());
    assert!(remote.put_ref("model/x", None, c1, true).unwrap());

    assert_eq!(remote.list_objects().unwrap(), a.list_objects().unwrap());
    assert_eq!(
        remote.list_refs().unwrap(),
        [("main".to_owned(), c1), ("model/x".to_owned(), c1)]
    );
    let head = std::fs::read_to_string(remote.root().join("HEAD")).unwrap();
    assert_eq!(
        head, "ref: refs/heads/main\n",
        "HEAD is only set by the first push"
    );
    assert!(
        std::fs::read_dir(remote.root().join("tmp"))
            .unwrap()
            .next()
            .is_none(),
        "no temp files leak"
    );

    remote.get_objects(&b, &objects, &NoProgress).unwrap();
    assert_eq!(b.list_objects().unwrap(), a.list_objects().unwrap());
    let ca = Commit::read(&a, c1).unwrap();
    let cb = Commit::read(&b, c1).unwrap();
    assert_eq!(ca.records(&a).unwrap(), cb.records(&b).unwrap());
}
