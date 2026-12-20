use std::collections::HashSet;
use std::fs::{self, File};
use std::time::{Duration, SystemTime};

use arrow_buffer::ScalarBuffer;
use stemmatic_core::{
    AddOptions, CommitOptions, Error, GcReport, LocalRemote, NoProgress, ObjectId, ObjectKind,
    ObjectRef, Store, TMP_GRACE, add, branches, checkout, checkout_orphan, commit, delete_branch,
    fetch, gc, push, reachable, rm, vectors,
};

mod common;
use common::tmp_store;

/// One shard holding `ids`, each vector `[salt, i]`.
fn add_ids(store: &Store, ids: &[String], salt: f32, opts: &AddOptions) {
    let values: Vec<f32> = (0..ids.len()).flat_map(|i| [salt, i as f32]).collect();
    add(store, ids, ScalarBuffer::from(values), 2, opts).unwrap();
}

fn patch() -> AddOptions {
    AddOptions {
        patch: true,
        ..AddOptions::default()
    }
}

fn ids(range: std::ops::Range<usize>) -> Vec<String> {
    range.map(|i| format!("doc-{i:03}")).collect()
}

fn commit_at(store: &Store, t: u64) -> ObjectId {
    let opts = CommitOptions {
        message: format!("c{t}"),
        created_at: Some(t),
    };
    commit(store, &opts).unwrap()
}

/// Everything reachable from every branch, every tracking ref and HEAD.
fn live(store: &Store) -> HashSet<ObjectRef> {
    let mut tips: Vec<ObjectId> = branches(store)
        .unwrap()
        .into_iter()
        .map(|(_, id)| id)
        .collect();
    tips.extend(stemmatic_core::resolve(store, "HEAD").ok());
    reachable(store, &tips, |_| false, |_| true)
        .unwrap()
        .into_iter()
        .collect()
}

fn deleted(r: &GcReport) -> Vec<ObjectRef> {
    r.objects.iter().map(|&(obj, _)| obj).collect()
}

#[test]
fn removes_orphans_keeps_history_and_staged_shards() {
    let (_dir, store) = tmp_store();
    add_ids(&store, &ids(0..10), 1.0, &AddOptions::default());
    let c1 = commit_at(&store, 1);
    add_ids(&store, &ids(0..10), 2.0, &AddOptions::default()); // re-embed all: c1's shard
    let c2 = commit_at(&store, 2); //                             stays in history only

    // An add that is never committed leaves an orphan shard behind.
    add_ids(&store, &ids(10..20), 3.0, &patch());
    let orphan = store.list_objects().unwrap();
    checkout_orphan(&store, "tmp", true).unwrap(); // discards the index
    checkout(&store, "main", false, false).unwrap();
    let orphan: Vec<ObjectRef> = orphan.difference(&live(&store)).copied().collect();
    assert_eq!(orphan.len(), 1);

    // Staged (uncommitted) shards are kept.
    add_ids(&store, &ids(20..25), 4.0, &patch());
    let before = store.list_objects().unwrap();

    let dry = gc(&store, true).unwrap();
    assert!(dry.dry_run);
    assert_eq!(deleted(&dry), orphan);
    assert_eq!(
        store.list_objects().unwrap(),
        before,
        "dry run deletes nothing"
    );

    let real = gc(&store, false).unwrap();
    assert_eq!(deleted(&real), deleted(&dry));
    assert_eq!(real.bytes(), dry.bytes());
    assert!(real.skipped.is_empty());
    assert!(
        gc(&store, false).unwrap().objects.is_empty(),
        "second gc is a no-op"
    );

    assert_eq!(vectors(&store, c1).unwrap().values[0], 1.0);
    assert_eq!(vectors(&store, c2).unwrap().values[0], 2.0);
    let c3 = commit_at(&store, 3); // the staged shard survived
    assert_eq!(vectors(&store, c3).unwrap().ids.len(), 15);
}

#[test]
fn tracking_refs_and_detached_head_are_roots() {
    let (dir, store) = tmp_store();
    add_ids(&store, &ids(0..4), 1.0, &AddOptions::default());
    commit_at(&store, 1);
    checkout_orphan(&store, "side", false).unwrap();
    common::configure(&store, "other@r1");
    add_ids(&store, &ids(0..4), 9.0, &AddOptions::default());
    let side = commit_at(&store, 2);

    // Push `side`, then drop the local branch: only origin/side still reaches it.
    let remote = LocalRemote::new(dir.path().join("origin"));
    push(&store, "origin", &remote, "side", false, &NoProgress).unwrap();
    checkout(&store, "main", false, false).unwrap();
    delete_branch(&store, "side", true).unwrap();
    assert!(gc(&store, false).unwrap().objects.is_empty());
    assert_eq!(vectors(&store, side).unwrap().values[0], 9.0);

    // A detached HEAD keeps it alive too.
    checkout(&store, &side.to_hex(), false, false).unwrap();
    fs::remove_dir_all(store.root().join("refs/remotes")).unwrap();
    assert!(gc(&store, false).unwrap().objects.is_empty());

    // Once nothing points at it, its commit, segment and shard go.
    checkout(&store, "main", false, false).unwrap();
    let r = gc(&store, false).unwrap();
    let kinds: Vec<ObjectKind> = r.objects.iter().map(|&((_, k), _)| k).collect();
    assert_eq!(kinds.len(), 3, "{kinds:?}");
    assert_eq!(kinds.iter().filter(|k| **k == ObjectKind::Json).count(), 1);
    assert!(vectors(&store, side).is_err());

    // A fresh fetch brings it all back.
    fetch(&store, "origin", &remote, false, &NoProgress).unwrap();
    assert_eq!(vectors(&store, side).unwrap().values[0], 9.0);
}

#[test]
fn sweeps_only_old_tmp_files() {
    let (_dir, store) = tmp_store();
    let tmp = store.root().join("tmp");
    fs::write(tmp.join("old.tmp"), b"abandoned").unwrap();
    fs::write(tmp.join("new.tmp"), b"in flight").unwrap();
    let past = SystemTime::now() - TMP_GRACE - Duration::from_secs(60);
    File::options()
        .write(true)
        .open(tmp.join("old.tmp"))
        .unwrap()
        .set_modified(past)
        .unwrap();

    let dry = gc(&store, true).unwrap();
    assert_eq!((dry.tmp_files, dry.tmp_bytes), (1, 9));
    assert!(tmp.join("old.tmp").exists());
    let real = gc(&store, false).unwrap();
    assert_eq!((real.tmp_files, real.tmp_bytes), (1, 9));
    assert!(!tmp.join("old.tmp").exists());
    assert!(tmp.join("new.tmp").exists());
}

/// A ref damaged into a directory hides its branch's commits: gc refuses instead of deleting
/// them (HEAD's branch, another branch, a nested one), and reading the ref says so too. A
/// remote's own directory left empty is no damage.
#[test]
fn refuses_when_a_ref_is_a_directory_with_no_refs() {
    let (dir, store) = tmp_store();
    add_ids(&store, &ids(0..4), 1.0, &AddOptions::default());
    let tip = commit_at(&store, 1);
    let remote = LocalRemote::new(dir.path().join("origin"));
    push(&store, "origin", &remote, "main", false, &NoProgress).unwrap();
    store.delete_remote_ref("origin", "main").unwrap();
    assert!(store.root().join("refs/remotes/origin").is_dir());
    assert!(gc(&store, false).unwrap().objects.is_empty());

    let objects = store.list_objects().unwrap();
    store.write_ref("feat", tip).unwrap();
    store.write_ref("model/a", tip).unwrap();
    let heads = store.root().join("refs/heads");
    for branch in ["main", "feat", "model/a"] {
        let path = heads.join(branch);
        fs::remove_file(&path).unwrap();
        fs::create_dir(&path).unwrap();
        for dry_run in [true, false] {
            let err = gc(&store, dry_run).unwrap_err();
            assert!(
                matches!(&err, Error::Corrupt { path: p, .. } if *p == path),
                "{branch}: {err}"
            );
        }
        assert!(matches!(store.read_ref(branch), Err(Error::Corrupt { .. })));
        assert!(matches!(branches(&store), Err(Error::Corrupt { .. })));
        assert_eq!(store.list_objects().unwrap(), objects);
        fs::remove_dir(&path).unwrap();
        store.write_ref(branch, tip).unwrap();
    }
    assert!(gc(&store, false).unwrap().objects.is_empty());
}

/// Only files are objects: a directory named like one is neither listed nor collected.
#[test]
fn a_directory_named_like_an_object_is_not_an_object() {
    let (_dir, store) = tmp_store();
    let id = ObjectId::of(b"not stored");
    fs::create_dir_all(store.object_path(id, ObjectKind::Arrow)).unwrap();
    assert!(store.list_objects().unwrap().is_empty());
    let r = gc(&store, false).unwrap();
    assert!(r.objects.is_empty() && r.skipped.is_empty(), "{r:?}");
}

#[test]
fn refuses_while_another_writer_holds_the_lock() {
    let (_dir, store) = tmp_store();
    let _held = store.lock().unwrap();
    assert!(matches!(gc(&store, true), Err(Error::Locked(_))));
}

/// Random add / rm / commit / branch / checkout sequences: gc never deletes anything
/// reachable, a dry run always predicts the real run, and every branch still reads back.
#[test]
fn random_histories_never_lose_reachable_objects() {
    let mut collected = 0;
    for seed in 1..=12u64 {
        let (_dir, store) = tmp_store();
        let mut rng = seed;
        let mut next = |n: u64| {
            rng = rng
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (rng >> 33) % n
        };
        let mut t = 0;
        let mut model = 0;
        for _ in 0..40 {
            match next(8) {
                0..=2 => {
                    let start = next(30) as usize;
                    let n = 1 + next(8) as usize;
                    let values = ScalarBuffer::from(vec![t as f32; 2 * n]);
                    let opts = AddOptions {
                        patch: next(2) == 0,
                        ..AddOptions::default()
                    };
                    let _ = add(&store, &ids(start..start + n), values, 2, &opts);
                }
                3 => {
                    let i = next(30) as usize;
                    let _ = rm(&store, &ids(i..i + 1));
                }
                4 => {
                    t += 1;
                    let _ = commit(
                        &store,
                        &CommitOptions {
                            message: "m".into(),
                            created_at: Some(t),
                        },
                    );
                }
                5 => {
                    let _ = checkout(&store, &format!("b{}", next(4)), next(2) == 0, true);
                }
                6 => {
                    model += 1;
                    if checkout_orphan(&store, &format!("o{}", next(4)), true).is_ok() {
                        common::configure(&store, &format!("m{model}@r1"));
                    }
                }
                _ => {
                    let _ = delete_branch(&store, &format!("b{}", next(4)), true);
                }
            }
            if next(4) == 0 {
                let alive = live(&store);
                let dry = gc(&store, true).unwrap();
                let real = gc(&store, false).unwrap();
                assert_eq!(deleted(&dry), deleted(&real), "seed {seed}");
                collected += real.objects.len();
                assert!(
                    deleted(&real).iter().all(|o| !alive.contains(o)),
                    "seed {seed}: gc deleted a reachable object"
                );
                let have = store.list_objects().unwrap();
                assert!(alive.is_subset(&have), "seed {seed}");
                for (b, tip) in branches(&store).unwrap() {
                    vectors(&store, tip).unwrap_or_else(|e| panic!("seed {seed} {b}: {e}"));
                }
            }
        }
    }
    assert!(
        collected > 20,
        "the sequences should produce garbage ({collected})"
    );
}

/// An unreachable shard that is still memory-mapped never makes gc fail. Where the OS allows the
/// delete (Linux, and Windows 10+ with std's POSIX delete semantics) it goes and the mapping
/// stays readable; where it doesn't, it is reported as skipped and a later run deletes it.
#[test]
fn mapped_unreachable_shard_never_breaks_gc() {
    let (_dir, store) = tmp_store();
    add_ids(&store, &ids(0..3), 1.0, &AddOptions::default());
    commit_at(&store, 1);
    add_ids(&store, &ids(10..13), 2.0, &AddOptions::default());
    add_ids(&store, &ids(20..23), 3.0, &AddOptions::default());
    let staged: Vec<ObjectId> = stemmatic_core::Index::load(&store)
        .unwrap()
        .entries()
        .iter()
        .filter_map(|e| e.location.map(|l| l.shard))
        .collect();
    checkout_orphan(&store, "drop", true).unwrap();
    checkout(&store, "main", false, false).unwrap();

    let mapped = stemmatic_core::Shard::open(&store, staged[0]).unwrap();
    let r = gc(&store, false).unwrap();
    assert_eq!(r.objects.len() + r.skipped.len(), 2, "{r:?}");
    assert!(
        r.skipped
            .iter()
            .all(|s| s.0 == (staged[0], ObjectKind::Arrow))
    );
    assert_eq!(
        mapped.vector(0),
        &[2.0, 0.0],
        "the mapping outlives the delete"
    );
    assert_eq!(mapped.ids().value(0), "doc-010");
    drop(mapped);
    let again = gc(&store, false).unwrap();
    assert_eq!(
        deleted(&again),
        r.skipped.iter().map(|s| s.0).collect::<Vec<_>>()
    );
    assert!(again.skipped.is_empty());
}
