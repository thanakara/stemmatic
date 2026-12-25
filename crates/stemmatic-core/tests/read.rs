use arrow_buffer::ScalarBuffer;
use stemmatic_core::ingest::{Ids, MatrixFile};
use stemmatic_core::{
    AddOptions, CommitOptions, Error, ObjectKind, Store, add, commit, export, resolve, rm, vectors,
};

mod common;
use common::tmp_store;

/// Vector for `id` in the tests: [n, n + 0.5, n + 0.25] for "doc-n" (+ salt).
fn vec_for(n: usize, salt: f32) -> [f32; 3] {
    let x = n as f32 + salt;
    [x, x + 0.5, x + 0.25]
}

/// Stage docs `ns` as a patch.
fn add_docs(store: &Store, ns: &[usize], salt: f32) {
    let ids: Vec<String> = ns.iter().map(|n| format!("doc-{n:03}")).collect();
    let values: ScalarBuffer<f32> = ns
        .iter()
        .flat_map(|&n| vec_for(n, salt))
        .collect::<Vec<_>>()
        .into();
    let opts = AddOptions {
        patch: true,
        rows_per_shard: Some(2),
        ..AddOptions::default()
    };
    add(store, &ids, values, 3, &opts).unwrap();
}

fn commit_now(store: &Store, t: u64) {
    let opts = CommitOptions {
        message: "m".into(),
        created_at: Some(t),
    };
    commit(store, &opts).unwrap();
}

#[test]
fn vectors_come_back_in_id_order_across_shards() {
    let (_dir, store) = tmp_store();
    add_docs(&store, &[5, 1, 9, 3, 7], 0.0); // 3 shards of <= 2 rows, unsorted input
    commit_now(&store, 1);
    let v = vectors(&store, resolve(&store, "HEAD").unwrap()).unwrap();
    assert_eq!(
        v.ids,
        ["doc-001", "doc-003", "doc-005", "doc-007", "doc-009"]
    );
    assert_eq!(v.dims, 3);
    let want: Vec<f32> = [1, 3, 5, 7, 9]
        .iter()
        .flat_map(|&n| vec_for(n, 0.0))
        .collect();
    assert_eq!(v.values, want);
}

#[test]
fn time_travel_reads_older_commits() {
    let (_dir, store) = tmp_store();
    add_docs(&store, &[1, 2, 3], 0.0);
    commit_now(&store, 1);
    add_docs(&store, &[2], 100.0); // re-embed doc-002
    rm(&store, &["doc-003"]).unwrap();
    add_docs(&store, &[4], 0.0);
    commit_now(&store, 2);

    let now = vectors(&store, resolve(&store, "HEAD").unwrap()).unwrap();
    assert_eq!(now.ids, ["doc-001", "doc-002", "doc-004"]);
    assert_eq!(&now.values[3..6], &vec_for(2, 100.0));

    let before = vectors(&store, resolve(&store, "HEAD~1").unwrap()).unwrap();
    assert_eq!(before.ids, ["doc-001", "doc-002", "doc-003"]);
    assert_eq!(&before.values[3..6], &vec_for(2, 0.0));
}

#[test]
fn export_round_trips_through_ingest() {
    let (dir, store) = tmp_store();
    let ns: Vec<usize> = (0..40).rev().collect();
    add_docs(&store, &ns, 0.5);
    commit_now(&store, 1);

    let (npy, ids) = (dir.path().join("out.npy"), dir.path().join("out-ids.txt"));
    let rows = export(&store, resolve(&store, "HEAD").unwrap(), &npy, &ids).unwrap();
    assert_eq!(rows, 40);

    let bytes = std::fs::read(&npy).unwrap();
    assert_eq!(bytes[..6], *b"\x93NUMPY");
    let data_start = 10 + u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
    assert_eq!(data_start % 64, 0, "data is 64-byte aligned");

    let read = MatrixFile::open(&npy).unwrap();
    let read_ids = Ids::read(&ids, read.rows()).unwrap();
    let v = vectors(&store, resolve(&store, "HEAD").unwrap()).unwrap();
    assert_eq!((read.rows(), read.dims()), (40, 3));
    assert_eq!(
        &read.read_rows(0, read.rows()).unwrap()[..],
        v.values.as_slice()
    );
    assert_eq!(read_ids.slice(0, 40), v.ids);
}

/// An export that fails part way leaves the earlier files as they were, and no temp files.
#[test]
fn a_failed_export_leaves_the_old_files() {
    let (_dir, store) = tmp_store();
    add_docs(&store, &[1, 2, 3], 0.0);
    commit_now(&store, 1);
    let head = resolve(&store, "HEAD").unwrap();
    let out = tempfile::tempdir().unwrap();
    let (npy, ids) = (out.path().join("o.npy"), out.path().join("o.ids.txt"));
    export(&store, head, &npy, &ids).unwrap();
    let before = (std::fs::read(&npy).unwrap(), std::fs::read(&ids).unwrap());

    add_docs(&store, &[4], 0.0);
    commit_now(&store, 2);
    let head = resolve(&store, "HEAD").unwrap();
    // A shard swapped for another valid one: export opens it, then fails on its rows.
    let c = stemmatic_core::Commit::read(&store, head).unwrap();
    let other = tempfile::tempdir().unwrap();
    let other_store = common::init(other.path());
    let decoy = stemmatic_core::shard::write(&other_store, &["x", "y"], &[0.0; 6], 3).unwrap();
    std::fs::copy(
        other_store.object_path(decoy, ObjectKind::Arrow),
        store.object_path(c.shards[0], ObjectKind::Arrow),
    )
    .unwrap();
    let err = export(&store, head, &npy, &ids).unwrap_err();
    assert!(matches!(err, Error::Corrupt { .. }), "{err:?}");
    assert_eq!(
        (std::fs::read(&npy).unwrap(), std::fs::read(&ids).unwrap()),
        before
    );
    let names: Vec<_> = std::fs::read_dir(out.path())
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    assert_eq!(names.len(), 2, "{names:?}");
}

/// A `.npy` that can't be replaced (held open on Windows; here a directory in its place) fails
/// the export before the ids are touched, so they never pair with the old vectors.
#[test]
fn an_npy_that_cannot_be_replaced_leaves_the_ids() {
    let (_dir, store) = tmp_store();
    add_docs(&store, &[1, 2, 3], 0.0);
    commit_now(&store, 1);
    let head = resolve(&store, "HEAD").unwrap();
    let out = tempfile::tempdir().unwrap();
    let (npy, ids) = (out.path().join("o.npy"), out.path().join("o.ids.txt"));
    std::fs::create_dir(&npy).unwrap();
    std::fs::write(npy.join("held"), b"").unwrap();
    std::fs::write(&ids, b"old\n").unwrap();

    assert!(export(&store, head, &npy, &ids).is_err());
    assert_eq!(std::fs::read(&ids).unwrap(), b"old\n");
    let names: Vec<_> = std::fs::read_dir(out.path())
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    assert_eq!(names.len(), 2, "{names:?}");
}

/// Export never writes into a store's `.stem/`, nor ids over its own `.npy`.
#[test]
fn export_refuses_paths_in_the_store_and_one_file_for_both() {
    let (dir, store) = tmp_store();
    add_docs(&store, &[1, 2], 0.0);
    commit_now(&store, 1);
    let head = resolve(&store, "HEAD").unwrap();
    let head_file = store.root().join("HEAD");
    let head_bytes = std::fs::read(&head_file).unwrap();
    let ok = dir.path().join("ok.npy");
    let ok_ids = dir.path().join("ok.ids.txt");
    // Another spelling; in another case where the file system ignores case.
    let stem = if cfg!(any(windows, target_os = "macos")) {
        ".STEM"
    } else {
        ".stem"
    };
    let sneaky = dir.path().join(format!("sub/../{stem}/HEAD"));
    std::fs::create_dir(dir.path().join("sub")).unwrap();
    for (npy, ids) in [
        (&head_file, &ok_ids),
        (&ok, &head_file),
        (&sneaky, &ok_ids),
        (&ok, &store.root().join("objects/x.ids.txt")),
    ] {
        let err = export(&store, head, npy, ids).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput(ref m) if m.ends_with("is in a store (.stem/)")),
            "{npy:?} {ids:?}: {err:?}"
        );
    }
    assert_eq!(std::fs::read(&head_file).unwrap(), head_bytes);

    let same = dir.path().join("sub/../ok.npy");
    let err = export(&store, head, &ok, &same).unwrap_err();
    assert!(
        matches!(err, Error::InvalidInput(ref m) if m.contains("same file")),
        "{err:?}"
    );
    assert!(!ok.exists());
}

#[test]
fn ids_with_line_breaks_are_rejected_at_add() {
    let (_dir, store) = tmp_store();
    for bad in ["a\nb", "a\r", ""] {
        let r = add(
            &store,
            &[bad],
            vec![0.0f32].into(),
            1,
            &AddOptions::default(),
        );
        assert!(matches!(r, Err(Error::InvalidInput(_))), "{bad:?}");
    }
}

/// A deleted shard, segment or commit is "object <path> is missing", not a raw OS error, on
/// every read path (vectors, export, commit, log).
#[test]
fn missing_objects_are_named() {
    let (dir, store) = tmp_store();
    add_docs(&store, &[1, 2, 3], 0.0);
    commit_now(&store, 1);
    let head = resolve(&store, "HEAD").unwrap();
    let c1 = stemmatic_core::Commit::read(&store, head).unwrap();
    let missing = |r: stemmatic_core::Result<_>, id, kind| match r {
        Err(Error::MissingObject {
            id: i,
            kind: k,
            path,
        }) => {
            assert_eq!((i, k), (id, kind));
            assert_eq!(path, store.object_path(id, kind));
        }
        Err(e) => panic!("{e}"),
        Ok(_) => panic!("no error"),
    };

    let shard = c1.shards[0];
    let shard_path = store.object_path(shard, ObjectKind::Arrow);
    let bytes = std::fs::read(&shard_path).unwrap();
    std::fs::remove_file(&shard_path).unwrap();
    missing(vectors(&store, head).map(|_| ()), shard, ObjectKind::Arrow);
    let (npy, ids) = (dir.path().join("o.npy"), dir.path().join("o.txt"));
    missing(
        export(&store, head, &npy, &ids).map(|_| ()),
        shard,
        ObjectKind::Arrow,
    );
    add_docs(&store, &[2], 9.0); // re-embeds a row of a kept shard: commit reads the others
    let opts = CommitOptions {
        message: "m".into(),
        created_at: Some(2),
    };
    missing(commit(&store, &opts).map(|_| ()), shard, ObjectKind::Arrow);
    std::fs::write(&shard_path, bytes).unwrap();

    let segment = c1.manifest[0].id;
    std::fs::remove_file(store.object_path(segment, ObjectKind::Arrow)).unwrap();
    missing(
        vectors(&store, head).map(|_| ()),
        segment,
        ObjectKind::Arrow,
    );

    std::fs::remove_file(store.object_path(head, ObjectKind::Json)).unwrap();
    missing(
        stemmatic_core::Commit::read(&store, head).map(|_| ()),
        head,
        ObjectKind::Json,
    );
    let err = vectors(&store, head).unwrap_err().to_string();
    assert!(
        err.starts_with("object ") && err.ends_with(" is missing"),
        "{err}"
    );
}

#[test]
fn mismatched_shard_is_reported_not_served() {
    let (_dir, store) = tmp_store();
    add_docs(&store, &[1, 2], 0.0);
    commit_now(&store, 1);
    let head = resolve(&store, "HEAD").unwrap();
    let commit = stemmatic_core::Commit::read(&store, head).unwrap();
    // Overwrite the shard file in place with a different (valid) shard.
    let other = tempfile::tempdir().unwrap();
    let other_store = common::init(other.path());
    let decoy = stemmatic_core::shard::write(&other_store, &["x", "y"], &[0.0; 6], 3).unwrap();
    std::fs::copy(
        other_store.object_path(decoy, ObjectKind::Arrow),
        store.object_path(commit.shards[0], ObjectKind::Arrow),
    )
    .unwrap();
    assert!(matches!(vectors(&store, head), Err(Error::Corrupt { .. })));
}
