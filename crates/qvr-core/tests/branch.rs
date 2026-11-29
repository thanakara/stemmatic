use arrow_buffer::ScalarBuffer;
use qvr_core::{
    AddOptions, CommitOptions, Error, Head, Model, ObjectId, Store, add, branches, checkout,
    checkout_orphan, commit, create_branch, current_branch, delete_branch, merge_ff_only, resolve,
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
