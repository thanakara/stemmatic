use std::fs;

use arrow_buffer::ScalarBuffer;
use stemmatic_core::{
    AddOptions, Chunker, Commit, CommitOptions, Error, HashKind, Head, Lineage, Model, ObjectId,
    ObjectKind, PromoteOptions, Relation, Store, add, add_with_lineage, branch_list, branches,
    checkout, checkout_orphan, commit, create_branch, current_branch, delete_branch, log,
    merge_ff_only, promote, reset, resolve, rollback, status,
};

mod common;
use common::tmp_store;

fn add_one(store: &Store, id: &str, opts: &AddOptions) {
    let values: ScalarBuffer<f32> = vec![1.0, 0.0].into();
    add(store, &[id], values, 2, opts).unwrap();
}

fn msg(message: &str) -> CommitOptions {
    CommitOptions {
        message: message.into(),
        ..CommitOptions::default()
    }
}

fn patch() -> AddOptions {
    AddOptions {
        patch: true,
        ..AddOptions::default()
    }
}

/// Commit `id` on top of the branch's rows.
fn commit_one(store: &Store, id: &str, n: u64) -> ObjectId {
    add_one(store, id, &patch());
    let opts = CommitOptions {
        message: format!("c{n}"),
        created_at: Some(n),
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
fn case_and_trailing_dot_aliases_are_refused() {
    let (_dir, store) = tmp_store();
    commit_one(&store, "a", 1);
    checkout(&store, "side", true, false).unwrap();
    for alias in ["Main", "MAIN", "main."] {
        // `main.` is no ref there (invalid on Windows, a missing file elsewhere).
        assert!(matches!(
            delete_branch(&store, alias, true),
            Err(Error::InvalidBranchName { .. } | Error::UnknownBranch(_))
        ));
        assert!(matches!(
            checkout(&store, alias, false, false),
            Err(Error::UnknownRevision(_))
        ));
    }
    assert_eq!(current_branch(&store).unwrap().as_deref(), Some("side"));
    assert_eq!(branches(&store).unwrap().len(), 2);
    for name in ["Side", "HEAD", "nul", "model/con"] {
        assert!(matches!(
            checkout(&store, name, true, false),
            Err(Error::InvalidBranchName { .. })
        ));
        assert!(matches!(
            checkout_orphan(&store, name, false),
            Err(Error::InvalidBranchName { .. })
        ));
    }
}

/// A store from 0.11 may have branches whose names a new one can't take (`Feature`): they stay
/// branches, so gc keeps their commits and HEAD can sit on one. Their name is taken in any
/// case: a typed `feature` neither reaches `Feature` (on a case-insensitive file system it
/// would open it) nor creates a second ref beside it.
#[test]
fn names_from_older_stores_stay_branches() {
    let (_dir, store) = tmp_store();
    let c1 = commit_one(&store, "a", 1);
    checkout(&store, "side", true, false).unwrap();
    let c2 = commit_one(&store, "b", 2);
    checkout(&store, "main", false, false).unwrap();
    let heads = store.root().join("refs/heads");
    fs::rename(heads.join("side"), heads.join("Feature")).unwrap();
    fs::create_dir(heads.join("Exp")).unwrap();
    fs::write(heads.join("Exp/a"), format!("{c1}\n")).unwrap();

    let names = |store: &Store| -> Vec<String> {
        branches(store)
            .unwrap()
            .into_iter()
            .map(|(b, _)| b)
            .collect()
    };
    assert_eq!(names(&store), ["Exp/a", "Feature", "main"]);
    assert!(
        stemmatic_core::gc(&store, false)
            .unwrap()
            .objects
            .is_empty()
    );
    assert_eq!(resolve(&store, "Feature").unwrap(), c2);

    for name in ["feature", "exp/a", "exp"] {
        let err = create_branch(&store, name, "main").unwrap_err();
        assert!(
            matches!(err, Error::InvalidBranchName { .. }),
            "{name}: {err}"
        );
        assert!(delete_branch(&store, name, true).is_err(), "{name}");
        assert!(matches!(
            checkout(&store, name, false, false),
            Err(Error::UnknownRevision(_))
        ));
    }
    assert_eq!(
        create_branch(&store, "feature", "main")
            .unwrap_err()
            .to_string(),
        r#"invalid branch name "feature": "Feature" exists"#
    );

    let co = checkout(&store, "Feature", false, false).unwrap();
    assert_eq!(co.head, Head::Branch("Feature".into()));
    common::configure(&store, common::MODEL); // its section, as 0.11 wrote it
    let c3 = commit_one(&store, "c", 3);
    assert_eq!(store.read_ref("Feature").unwrap(), Some(c3));
    checkout(&store, "main", false, false).unwrap();
    delete_branch(&store, "Feature", true).unwrap();
    delete_branch(&store, "Exp/a", true).unwrap();
    assert_eq!(names(&store), ["main"]);
}

/// A directory of refs that a delete couldn't remove (a stray file in it, such as `.DS_Store`)
/// holds no branch: listing, gc and adding a remote go on.
#[test]
fn a_ref_directory_left_with_a_stray_file_is_no_branch() {
    let (_dir, store) = tmp_store();
    let c1 = commit_one(&store, "a", 1);
    create_branch(&store, "model/a", "HEAD").unwrap();
    let model = store.root().join("refs/heads/model");
    fs::write(model.join(".DS_Store"), b"finder").unwrap();
    delete_branch(&store, "model/a", false).unwrap();
    assert!(model.is_dir());
    fs::create_dir(store.root().join("refs/heads/empty")).unwrap();

    assert_eq!(branches(&store).unwrap(), vec![("main".into(), c1)]);
    assert_eq!(branch_list(&store).unwrap().len(), 1);
    assert!(
        stemmatic_core::gc(&store, false)
            .unwrap()
            .objects
            .is_empty()
    );
    store.add_remote("origin", "D:/r").unwrap();
}

#[test]
fn new_branch_cannot_nest_with_another() {
    let (_dir, store) = tmp_store();
    commit_one(&store, "a", 1);
    create_branch(&store, "model", "HEAD").unwrap();
    create_branch(&store, "deep/a/b", "HEAD").unwrap();
    let err = checkout_orphan(&store, "model/big", false).unwrap_err();
    assert_eq!(
        err.to_string(),
        r#"invalid branch name "model/big": branch "model" exists"#
    );
    for name in ["model/x", "deep", "deep/a"] {
        assert!(matches!(
            create_branch(&store, name, "HEAD"),
            Err(Error::InvalidBranchName { .. })
        ));
    }
    create_branch(&store, "deep/b", "HEAD").unwrap();
    assert!(
        store
            .root()
            .join("tmp")
            .read_dir()
            .unwrap()
            .next()
            .is_none()
    );

    // An unborn current branch has no ref file yet, but holds its name.
    checkout_orphan(&store, "solo", false).unwrap();
    assert!(matches!(
        create_branch(&store, "solo/x", "main"),
        Err(Error::InvalidBranchName { .. })
    ));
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
    // No branch to stage for: add and rm are refused, and nothing is staged.
    let values = vec![1.0, 0.0].into();
    let err = add(&store, &["c"], values, 2, &AddOptions::default()).unwrap_err();
    assert!(matches!(err, Error::DetachedHead), "{err:?}");
    let err = stemmatic_core::rm(&store, &["a"]).unwrap_err();
    assert!(matches!(err, Error::DetachedHead), "{err:?}");
    assert!(status(&store).unwrap().staged.is_empty());

    let co = checkout(&store, "first", false, false).unwrap();
    assert!(!co.discarded_index);
    assert_eq!(co.commit, Some(c2));
    assert_eq!(resolve(&store, "HEAD").unwrap(), c2);
}

#[test]
fn checkout_b_keeps_index() {
    let (_dir, store) = tmp_store();
    commit_one(&store, "a", 1);
    add_one(&store, "b", &patch());
    let co = checkout(&store, "next", true, false).unwrap();
    assert!(!co.discarded_index);
    let id = commit(&store, &msg("m")).unwrap();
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

/// Like pull: staged changes belong to the old tip (a whole set committed after the move would
/// revert it; an unborn branch would take the merged model), so merge refuses them all.
#[test]
fn merge_is_refused_while_changes_are_staged() {
    let (_dir, store) = tmp_store();
    let c1 = commit_one(&store, "a", 1);
    checkout(&store, "side", true, false).unwrap();
    commit_one(&store, "b", 2);
    checkout(&store, "main", false, false).unwrap();

    for opts in [AddOptions::default(), patch()] {
        add_one(&store, "z", &opts);
        let err = merge_ff_only(&store, "side").unwrap_err();
        assert!(matches!(err, Error::IndexNotEmpty), "{err:?}");
        assert_eq!(store.read_ref("main").unwrap(), Some(c1));
        assert!(reset(&store).unwrap(), "the staged row is still there");
    }

    checkout_orphan(&store, "fresh", false).unwrap();
    common::configure(&store, "other/model@r9");
    add_one(&store, "z", &AddOptions::default());
    let err = merge_ff_only(&store, "side").unwrap_err();
    assert!(matches!(err, Error::IndexNotEmpty), "{err:?}");
    assert_eq!(store.read_ref("fresh").unwrap(), None);
    let model = stemmatic_core::model(&store).unwrap().unwrap();
    assert_eq!(model.to_string(), "other/model@r9");
}

/// Commit `ids` as 3-d vectors of model "b@r1" on the current (orphan) branch at time `t`, on
/// top of its rows.
fn commit_model_b(store: &Store, ids: &[&str], t: u64) -> ObjectId {
    if stemmatic_core::model(store).unwrap().is_none() {
        common::configure(store, "b@r1");
    }
    let opts = patch();
    let values: ScalarBuffer<f32> = (0..ids.len() * 3)
        .map(|i| i as f32)
        .collect::<Vec<_>>()
        .into();
    add(store, ids, values, 3, &opts).unwrap();
    let opts = CommitOptions {
        message: format!("b{t}"),
        created_at: Some(t),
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
    // main had a, b; it now holds exactly x, y.
    assert_eq!((p.added, p.removed), (2, 2));
    let (pc, bc) = (
        Commit::read(&store, p.new).unwrap(),
        Commit::read(&store, b1).unwrap(),
    );
    // Exactly model b's content, with main's tip and model/b as parents.
    assert_eq!(pc.parents, vec![c2, b1]);
    assert_eq!((&pc.manifest, &pc.shards), (&bc.manifest, &bc.shards));
    assert_eq!((&pc.space, pc.stats.count), (&bc.space, 2));
    assert_eq!(pc.message, format!("promote {}", b1.short()));
    // First-parent history still shows main's own commits.
    let ids: Vec<ObjectId> = log(&store, p.new).map(|c| c.unwrap().0).collect();
    assert_eq!(ids, vec![p.new, c2, c1]);
    assert_eq!(resolve(&store, "main~1").unwrap(), c2);

    // Promoting the same content again is a no-op.
    let again = promote(&store, "model/b", &at(5)).unwrap();
    assert!(again.up_to_date());
    assert_eq!((again.added, again.removed), (0, 0));
    // model/b's commits stay reachable through the promote commit.
    delete_branch(&store, "model/b", false).unwrap();

    // Rollback: promoting `main~1` restores c2's exact content and space, as a new commit with
    // one parent (c2 is already in the history), so main still only moves forward.
    let r = promote(&store, "main~1", &at(6)).unwrap();
    assert!(!r.fast_forward);
    assert_eq!((r.old, r.added, r.removed), (Some(p.new), 2, 2));
    let (rc, c2c) = (
        Commit::read(&store, r.new).unwrap(),
        Commit::read(&store, c2).unwrap(),
    );
    assert_eq!(rc.parents, vec![p.new]);
    assert_eq!(rc.message, format!("promote {}", c2.short()));
    assert_eq!((&rc.manifest, &rc.shards), (&c2c.manifest, &c2c.shards));
    assert_eq!(rc.space, c2c.space);
    let d = stemmatic_core::diff(&store, c2, r.new, 0).unwrap();
    assert_eq!((d.added, d.removed, d.changed), (0, 0, 0));
    let ids: Vec<ObjectId> = log(&store, r.new).map(|c| c.unwrap().0).collect();
    assert_eq!(ids, vec![r.new, p.new, c2, c1], "history kept");
}

/// `add` takes the branch's configured model; detected normalization must match its commits.
#[test]
fn add_takes_the_branchs_space() {
    let (_dir, store) = tmp_store();
    checkout_orphan(&store, "model/b", false).unwrap();
    common::configure(&store, "b@r1");
    add_one(&store, "a", &AddOptions::default()); // one unit-length row: normalized
    commit(&store, &msg("m")).unwrap();

    let opts = AddOptions::default();
    let err = add(&store, &["d"], vec![0.0, 2.0].into(), 2, &opts).unwrap_err();
    assert_eq!(
        err.to_string(),
        "embedding space mismatch: branch model/b is normalized"
    );
    add(&store, &["c"], vec![0.0, 1.0].into(), 2, &opts).unwrap();
    let id = commit(&store, &msg("m")).unwrap();
    let space = Commit::read(&store, id).unwrap().space.space;
    assert_eq!(
        (space.model, space.normalized),
        (Some(Model::parse("b@r1")), true)
    );
}

/// `commit` words a space mismatch like `add`: the branch's side, differing fields only.
#[test]
fn commit_names_the_branchs_space_on_mismatch() {
    let (_dir, store) = tmp_store();
    let c1 = commit_one(&store, "a", 1);
    checkout_orphan(&store, "fresh", false).unwrap();
    common::configure(&store, common::MODEL);
    let not_normalized = vec![0.0, 2.0].into();
    add(&store, &["b"], not_normalized, 2, &AddOptions::default()).unwrap();
    store.write_ref("fresh", c1).unwrap(); // the branch moved after the add
    let err = commit(&store, &msg("m")).unwrap_err();
    assert_eq!(
        err.to_string(),
        "embedding space mismatch: branch fresh is normalized"
    );
}

/// `rollback` is promote along the branch's own first-parent history only.
#[test]
fn rollback_goes_back_along_the_first_parent_history_only() {
    let (_dir, store) = tmp_store();
    let c1 = commit_one(&store, "a", 1);
    let c2 = commit_one(&store, "b", 2);
    checkout_orphan(&store, "model/b", false).unwrap();
    let b1 = commit_model_b(&store, &["x"], 3);
    checkout(&store, "main", false, false).unwrap();
    let p = promote(&store, "model/b", &at(4)).unwrap().new;

    // A candidate (reachable only as the promote's second parent) is refused.
    for rev in ["model/b", &b1.to_hex()] {
        let err = rollback(&store, rev, &at(5)).unwrap_err();
        assert!(matches!(err, Error::NotInHistory { .. }), "{err:?}");
        assert_eq!(
            err.to_string(),
            format!(
                "{rev} is not in main's first-parent history (promote switches to any revision)"
            )
        );
    }

    let r = rollback(&store, "HEAD~1", &at(5)).unwrap();
    assert!(!r.fast_forward);
    assert_eq!((r.old, r.added, r.removed), (Some(p), 2, 1));
    let rc = Commit::read(&store, r.new).unwrap();
    assert_eq!(rc.parents, vec![p]);
    assert_eq!(rc.message, format!("rollback {}", c2.short()));
    assert_eq!(rc.manifest, Commit::read(&store, c2).unwrap().manifest);

    // Already holding c2's vectors: a no-op. Further back is fine.
    assert!(rollback(&store, &c2.to_hex(), &at(6)).unwrap().up_to_date());
    let r = rollback(&store, &c1.to_hex(), &at(6)).unwrap();
    assert_eq!((r.added, r.removed), (0, 1));

    // Unborn: no history to go back along.
    checkout_orphan(&store, "fresh", false).unwrap();
    let err = rollback(&store, "main", &at(7)).unwrap_err();
    assert!(matches!(err, Error::NotInHistory { .. }), "{err:?}");
}

/// Commits from before 0.11 may record a chunker fingerprint: they still read, `commit` never
/// writes one, and promote/rollback carry the target's value over unchanged.
#[test]
fn a_legacy_chunker_reads_and_carries_over() {
    let (_dir, store) = tmp_store();
    let mut legacy = Commit::read(&store, commit_one(&store, "a", 1)).unwrap();
    let chunker = Chunker {
        fingerprint: "fp-1".into(),
        config: serde_json::json!({"size": 512}),
    };
    legacy.chunker = Some(chunker.clone());
    let c1 = store
        .put(ObjectKind::Json, legacy.to_canonical_json().as_bytes())
        .unwrap();
    store.write_ref("main", c1).unwrap();
    assert_eq!(
        Commit::read(&store, c1).unwrap().chunker,
        Some(chunker.clone())
    );

    let c2 = commit_one(&store, "b", 2);
    let c2c = Commit::read(&store, c2).unwrap();
    assert_eq!((c2c.parents, c2c.chunker), (vec![c1], None));

    let r = rollback(&store, "HEAD~1", &at(3)).unwrap();
    assert_eq!(Commit::read(&store, r.new).unwrap().chunker, Some(chunker));
    let p = promote(&store, &c2.to_hex(), &at(4)).unwrap();
    assert_eq!(Commit::read(&store, p.new).unwrap().chunker, None);
}

/// A message given to promote or rollback is cleaned up like commit's; an empty one is refused
/// before the branch moves.
#[test]
fn promote_and_rollback_messages() {
    let (_dir, store) = tmp_store();
    commit_one(&store, "a", 1);
    let c2 = commit_one(&store, "b", 2);
    checkout_orphan(&store, "model/b", false).unwrap();
    commit_model_b(&store, &["x"], 3);
    checkout(&store, "main", false, false).unwrap();

    let with = |message: &str| PromoteOptions {
        message: Some(message.into()),
        created_at: Some(4),
    };
    for err in [
        promote(&store, "model/b", &with(" \r\n")).unwrap_err(),
        rollback(&store, "HEAD~1", &with("")).unwrap_err(),
    ] {
        assert!(matches!(err, Error::EmptyMessage), "{err:?}");
    }
    assert_eq!(store.read_ref("main").unwrap(), Some(c2));

    let p = promote(&store, "model/b", &with("\nuse b \r\n")).unwrap();
    assert_eq!(Commit::read(&store, p.new).unwrap().message, "use b");
}

/// Promoting a candidate added without lineage names the hash kinds main loses.
#[test]
fn promote_reports_lost_hash_kinds() {
    let (_dir, store) = tmp_store();
    let lineage = vec![Lineage {
        text: Some("A".into()),
        source_hash: Some([7; 32]),
        ..Lineage::default()
    }];
    add_with_lineage(
        &store,
        &["a"],
        vec![1.0, 0.0].into(),
        2,
        lineage,
        &AddOptions::default(),
    )
    .unwrap();
    commit(&store, &msg("m")).unwrap();
    checkout_orphan(&store, "model/b", false).unwrap();
    commit_model_b(&store, &["a"], 2);
    checkout(&store, "main", false, false).unwrap();

    let p = promote(&store, "model/b", &at(3)).unwrap();
    assert_eq!(p.lost_hashes, [HashKind::Text, HashKind::Source]);
    // Back to main~1: model/b recorded nothing, so nothing is lost.
    let r = promote(&store, "main~1", &at(4)).unwrap();
    assert!(r.lost_hashes.is_empty());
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
    assert_eq!((p.added, p.removed), (1, 0));

    checkout_orphan(&store, "fresh", false).unwrap();
    let p = promote(&store, "main", &at(4)).unwrap();
    assert!(p.fast_forward);
    assert_eq!((p.added, p.removed), (2, 0), "unborn: every id is new");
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
fn branch_list_relates_branches_to_the_current_one() {
    let (_dir, store) = tmp_store();
    let c1 = commit_one(&store, "a", 1);
    create_branch(&store, "keep", "HEAD").unwrap();
    checkout_orphan(&store, "model/b", false).unwrap();
    let b1 = commit_model_b(&store, &["x"], 2);
    checkout_orphan(&store, "other", false).unwrap();
    commit_model_b(&store, &["y"], 3);
    checkout(&store, "main", false, false).unwrap();
    let c2 = commit_one(&store, "b", 4);
    let p = promote(&store, "model/b", &at(5)).unwrap().new;
    store.add_remote("origin", "unused").unwrap();
    store.write_remote_ref("origin", "main", c2).unwrap();
    store.write_remote_ref("origin", "keep", c2).unwrap();

    let list = branch_list(&store).unwrap();
    let row = |name: &str| list.iter().find(|b| b.name == name).unwrap();
    let names: Vec<&str> = list.iter().map(|b| b.name.as_str()).collect();
    assert_eq!(names, ["keep", "main", "model/b", "other"]);

    let main = row("main");
    assert!(main.current && main.relation.is_none());
    assert_eq!(main.tip.as_ref().unwrap().0, p);
    // origin/main is at c2: main has the promote commit and model/b's commit on top.
    let up = &main.upstreams[0];
    assert_eq!((up.remote.as_str(), up.ahead, up.behind), ("origin", 2, 0));

    assert_eq!(row("model/b").relation, Some(Relation::Promoted));
    assert_eq!(row("model/b").tip.as_ref().unwrap().0, b1);
    assert_eq!(row("keep").relation, Some(Relation::Contained));
    assert_eq!(row("keep").tip.as_ref().unwrap().0, c1);
    let up = &row("keep").upstreams[0];
    assert_eq!((up.ahead, up.behind), (0, 1));
    assert_eq!(row("other").relation, None);
    assert!(row("other").upstreams.is_empty());

    // Rolled back, main serves model a again: model/b is only in its history. Promoted again
    // (a single-parent commit, since its tip is already an ancestor), it's marked again.
    rollback(&store, "HEAD~1", &at(6)).unwrap();
    let rel = |name: &str| {
        let list = branch_list(&store).unwrap();
        list.into_iter().find(|b| b.name == name).unwrap().relation
    };
    assert_eq!(rel("model/b"), Some(Relation::Contained));
    promote(&store, "model/b", &at(7)).unwrap();
    assert_eq!(rel("model/b"), Some(Relation::Promoted));

    // An unborn current branch comes first, and nothing relates to it.
    checkout_orphan(&store, "next", false).unwrap();
    let list = branch_list(&store).unwrap();
    assert_eq!((list[0].name.as_str(), list[0].current), ("next", true));
    assert!(list[0].tip.is_none());
    assert!(list.iter().all(|b| b.relation.is_none()));
}

#[test]
fn promoted_mark_follows_the_latest_switch_in_one_space() {
    let (_dir, store) = tmp_store();
    commit_one(&store, "a", 1);
    for (n, cand) in [(10, "cand"), (11, "cand2")] {
        checkout(&store, cand, true, false).unwrap();
        commit_one(&store, cand, n);
        checkout(&store, "main", false, false).unwrap();
    }
    commit_one(&store, "b", 2);
    let rel = |name: &str| {
        let list = branch_list(&store).unwrap();
        list.into_iter().find(|b| b.name == name).unwrap().relation
    };

    promote(&store, "cand", &at(3)).unwrap();
    assert_eq!(rel("cand"), Some(Relation::Promoted));
    // A commit on top doesn't switch: the promote is still the latest switch.
    commit_one(&store, "c", 4);
    assert_eq!(rel("cand"), Some(Relation::Promoted));
    // Rolled back to main's own vectors (same space): cand is only in main's history.
    rollback(&store, "HEAD~2", &at(5)).unwrap();
    assert_eq!(rel("cand"), Some(Relation::Contained));
    // Promoted again, then another candidate of the same space: the mark moves.
    promote(&store, "cand", &at(6)).unwrap();
    assert_eq!(rel("cand"), Some(Relation::Promoted));
    promote(&store, "cand2", &at(7)).unwrap();
    assert_eq!(rel("cand"), Some(Relation::Contained));
    assert_eq!(rel("cand2"), Some(Relation::Promoted));
}

#[test]
fn branch_per_model() {
    let (_dir, store) = tmp_store();
    commit_one(&store, "a", 1);
    checkout(&store, "model/other", true, false).unwrap();
    // `-b` inherits main's model from its tip, so a different one is refused...
    let err = common::try_configure(&store, "other@r1").unwrap_err();
    assert!(matches!(err, Error::SpaceMismatch(_)), "{err:?}");

    // ...while an orphan branch starts unborn and takes any model.
    let co = checkout_orphan(&store, "model/fresh", false).unwrap();
    assert_eq!(co.commit, None);
    common::configure(&store, "other@r1");
    add_one(&store, "a", &AddOptions::default());
    let id = commit(&store, &msg("m")).unwrap();
    assert!(
        stemmatic_core::Commit::read(&store, id)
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
