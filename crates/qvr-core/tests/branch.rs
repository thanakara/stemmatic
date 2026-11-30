use arrow_buffer::ScalarBuffer;
use qvr_core::{
    AddOptions, Commit, CommitOptions, Error, Head, Model, ObjectId, PromoteOptions, Store, add,
    branches, checkout, checkout_orphan, commit, create_branch, current_branch, delete_branch, log,
    merge_ff_only, promote, resolve,
};

fn tmp_store() -> (tempfile::TempDir, Store) {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::init(dir.path()).unwrap();
    (dir, store)
}

fn add_one(store: &Store, id: &str, opts: &AddOptions) {
    let values: ScalarBuffer<f32> = vec![1.0, 0.0].into();
    add(store, &[id], values, 2, opts).unwrap();
}

fn commit_one(store: &Store, id: &str, n: u64) -> ObjectId {
    add_one(store, id, &AddOptions::default());
    let opts = CommitOptions {
        message: format!("c{n}"),
        created_at: Some(n),
        ..CommitOptions::default()
    };
    commit(store, &opts).unwrap()
}

#[test]
fn create_list_delete() {
    let (_dir, store) = tmp_store();
    let c1 = commit_one(&store, "a", 1);
    assert_eq!(create_branch(&store, "model/b", "HEAD").unwrap(), c1);
    assert!(matches!(
        create_branch(&store, "model/b", "HEAD"),
        Err(Error::BranchExists(_))
    ));
    assert_eq!(
        branches(&store).unwrap(),
        vec![("main".into(), c1), ("model/b".into(), c1)]
    );
    assert!(matches!(
        delete_branch(&store, "main", false),
        Err(Error::CurrentBranch(_))
    ));
    assert!(matches!(
        delete_branch(&store, "nope", false),
        Err(Error::UnknownBranch(_))
    ));
    delete_branch(&store, "model/b", false).unwrap();
    assert!(!store.root().join("refs/heads/model").exists());
    assert_eq!(branches(&store).unwrap(), vec![("main".into(), c1)]);
}

#[test]
fn delete_unmerged_needs_force() {
    let (_dir, store) = tmp_store();
    commit_one(&store, "a", 1);
    checkout(&store, "side", true, false).unwrap();
    commit_one(&store, "b", 2);
    checkout(&store, "main", false, false).unwrap();
    assert!(matches!(
        delete_branch(&store, "side", false),
        Err(Error::BranchNotMerged(_))
    ));
    delete_branch(&store, "side", true).unwrap();
}

#[test]
fn checkout_branch_detached_and_unborn() {
    let (_dir, store) = tmp_store();
    // -b on an unborn branch just moves HEAD.
    let co = checkout(&store, "first", true, false).unwrap();
    assert_eq!(co.head, Head::Branch("first".into()));
    assert_eq!(co.commit, None);
    let c1 = commit_one(&store, "a", 1);
    let c2 = commit_one(&store, "b", 2);
    assert_eq!(current_branch(&store).unwrap().as_deref(), Some("first"));

    let co = checkout(&store, &c1.to_hex()[..8], false, false).unwrap();
    assert_eq!(co.head, Head::Detached(c1));
    assert_eq!(current_branch(&store).unwrap(), None);
    add_one(&store, "c", &AddOptions::default());
    let err = commit(&store, &CommitOptions::default()).unwrap_err();
    assert!(matches!(err, Error::DetachedHead), "{err:?}");

    // The index is staged for the detached HEAD: switching away needs --force.
    assert!(matches!(
        checkout(&store, "first", false, false),
        Err(Error::IndexNotEmpty)
    ));
    let co = checkout(&store, "first", false, true).unwrap();
    assert!(co.discarded_index);
    assert_eq!(co.commit, Some(c2));
    assert_eq!(resolve(&store, "HEAD").unwrap(), c2);
}

#[test]
fn checkout_b_keeps_index() {
    let (_dir, store) = tmp_store();
    commit_one(&store, "a", 1);
    add_one(&store, "b", &AddOptions::default());
    let co = checkout(&store, "next", true, false).unwrap();
    assert!(!co.discarded_index);
    let id = commit(&store, &CommitOptions::default()).unwrap();
    assert_eq!(store.read_ref("next").unwrap(), Some(id));
}

#[test]
fn merge_fast_forward_only() {
    let (_dir, store) = tmp_store();
    let c1 = commit_one(&store, "a", 1);
    checkout(&store, "side", true, false).unwrap();
    let c2 = commit_one(&store, "b", 2);
    checkout(&store, "main", false, false).unwrap();

    let m = merge_ff_only(&store, "side").unwrap();
    assert_eq!((m.old, m.new), (Some(c1), c2));
    assert!(merge_ff_only(&store, "side").unwrap().up_to_date());
    assert!(merge_ff_only(&store, &c1.to_hex()).unwrap().up_to_date()); // behind: no-op

    commit_one(&store, "c", 3); // main moves on; side gets its own commit
    checkout(&store, "side", false, false).unwrap();
    commit_one(&store, "d", 4);
    let err = merge_ff_only(&store, "main").unwrap_err();
    assert!(matches!(err, Error::NotFastForward { .. }), "{err:?}");
}

/// Commit `ids` as 3-d vectors of model "b" on the current (orphan) branch at time `t`.
fn commit_model_b(store: &Store, ids: &[&str], t: u64) -> ObjectId {
    let opts = AddOptions {
        model: Some(Model {
            name: "b".into(),
            revision: None,
        }),
        ..AddOptions::default()
    };
    let values: ScalarBuffer<f32> = (0..ids.len() * 3)
        .map(|i| i as f32)
        .collect::<Vec<_>>()
        .into();
    add(store, ids, values, 3, &opts).unwrap();
    let opts = CommitOptions {
        message: format!("b{t}"),
        created_at: Some(t),
        ..CommitOptions::default()
    };
    commit(store, &opts).unwrap()
}

fn at(t: u64) -> PromoteOptions {
    PromoteOptions {
        created_at: Some(t),
        ..PromoteOptions::default()
    }
}

#[test]
fn promote_switches_main_to_another_models_vectors_and_keeps_history() {
    let (_dir, store) = tmp_store();
    let c1 = commit_one(&store, "a", 1);
    let c2 = commit_one(&store, "b", 2);
    checkout_orphan(&store, "model/b", false).unwrap();
    let b1 = commit_model_b(&store, &["x", "y"], 3);
    checkout(&store, "main", false, false).unwrap();

    let p = promote(&store, "model/b", &at(4)).unwrap();
    assert!(!p.fast_forward && !p.up_to_date());
    assert_eq!((p.branch.as_str(), p.old), ("main", Some(c2)));
    let (pc, bc) = (
        Commit::read(&store, p.new).unwrap(),
        Commit::read(&store, b1).unwrap(),
    );
    // Exactly model b's content, with main's tip and model/b as parents.
    assert_eq!(pc.parents, vec![c2, b1]);
    assert_eq!((&pc.manifest, &pc.shards), (&bc.manifest, &bc.shards));
    assert_eq!((&pc.space, pc.stats.count), (&bc.space, 2));
    assert_eq!(pc.message, "promote model/b (2-d vectors -> b)");
    // First-parent history still shows main's own commits.
    let ids: Vec<ObjectId> = log(&store, p.new).map(|c| c.unwrap().0).collect();
    assert_eq!(ids, vec![p.new, c2, c1]);
    assert_eq!(resolve(&store, "main~1").unwrap(), c2);

    // Promoting the same content again is a no-op.
    assert!(promote(&store, "model/b", &at(5)).unwrap().up_to_date());
    // model/b's commits stay reachable through the promote commit.
    delete_branch(&store, "model/b", false).unwrap();

    // Promoting an ancestor rolls back, with one parent (it's already in the history).
    let r = promote(&store, "main~1", &at(6)).unwrap();
    let rc = Commit::read(&store, r.new).unwrap();
    assert_eq!(rc.parents, vec![p.new]);
    assert_eq!(rc.manifest, Commit::read(&store, c2).unwrap().manifest);
}

#[test]
fn promote_fast_forwards_same_lineage_and_unborn_branches() {
    let (_dir, store) = tmp_store();
    let c1 = commit_one(&store, "a", 1);
    checkout(&store, "side", true, false).unwrap();
    let c2 = commit_one(&store, "b", 2);
    checkout(&store, "main", false, false).unwrap();
    let p = promote(&store, "side", &at(3)).unwrap();
    assert!(p.fast_forward);
    assert_eq!((p.old, p.new), (Some(c1), c2));

    checkout_orphan(&store, "fresh", false).unwrap();
    let p = promote(&store, "main", &at(4)).unwrap();
    assert!(p.fast_forward);
    assert_eq!((p.old, store.read_ref("fresh").unwrap()), (None, Some(c2)));
}

#[test]
fn promote_refuses_staged_changes_and_detached_head() {
    let (_dir, store) = tmp_store();
    let c1 = commit_one(&store, "a", 1);
    checkout_orphan(&store, "model/b", false).unwrap();
    commit_model_b(&store, &["x"], 2);
    checkout(&store, "main", false, false).unwrap();

    add_one(&store, "z", &AddOptions::default());
    let err = promote(&store, "model/b", &at(3)).unwrap_err();
    assert!(matches!(err, Error::IndexNotEmpty), "{err:?}");
    checkout(&store, &c1.to_hex(), false, true).unwrap();
    let err = promote(&store, "model/b", &at(3)).unwrap_err();
    assert!(matches!(err, Error::DetachedHead), "{err:?}");
    assert_eq!(store.read_ref("main").unwrap(), Some(c1));
}

#[test]
fn branch_per_model() {
    let (_dir, store) = tmp_store();
    commit_one(&store, "a", 1);
    checkout(&store, "model/other", true, false).unwrap();
    let other = AddOptions {
        model: Some(Model {
            name: "other".into(),
            revision: None,
        }),
        snapshot: true,
        ..AddOptions::default()
    };
    // `-b` inherits main's space from its tip, so a different model is refused...
    let values: ScalarBuffer<f32> = vec![1.0, 0.0].into();
    let err = add(&store, &["a"], values, 2, &other).unwrap_err();
    assert!(matches!(err, Error::SpaceMismatch { .. }), "{err:?}");

    // ...while an orphan branch starts unborn and takes any space.
    let co = checkout_orphan(&store, "model/fresh", false).unwrap();
    assert_eq!(co.commit, None);
    add_one(&store, "a", &other);
    let id = commit(&store, &CommitOptions::default()).unwrap();
    assert!(
        qvr_core::Commit::read(&store, id)
            .unwrap()
            .parents
            .is_empty()
    );
    assert_eq!(branches(&store).unwrap().len(), 3);
    assert!(matches!(
        checkout_orphan(&store, "main", false),
        Err(Error::BranchExists(_))
    ));
}
