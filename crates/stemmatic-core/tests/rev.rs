use arrow_buffer::ScalarBuffer;
use stemmatic_core::{
    AddOptions, CommitOptions, Error, Head, ObjectId, ObjectKind, Store, add, commit, log, resolve,
};

fn tmp_store() -> (tempfile::TempDir, Store) {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::init(dir.path()).unwrap();
    (dir, store)
}

/// Three commits on main: c1 <- c2 <- c3.
fn chain(store: &Store) -> [ObjectId; 3] {
    [1, 2, 3].map(|n| {
        let values: ScalarBuffer<f32> = vec![n as f32, 0.0].into();
        add(
            store,
            &[format!("doc-{n}")],
            values,
            2,
            &AddOptions::default(),
        )
        .unwrap();
        let opts = CommitOptions {
            message: format!("c{n}"),
            created_at: Some(n),
            ..CommitOptions::default()
        };
        commit(store, &opts).unwrap()
    })
}

#[test]
fn head_branch_and_ancestry() {
    let (_dir, store) = tmp_store();
    let [c1, c2, c3] = chain(&store);
    for (rev, want) in [
        ("HEAD", c3),
        ("HEAD~0", c3),
        ("HEAD~", c2),
        ("HEAD~1", c2),
        ("HEAD~2", c1),
        ("main", c3),
        ("main~2", c1),
    ] {
        assert_eq!(resolve(&store, rev).unwrap(), want, "{rev}");
    }
    let err = resolve(&store, "HEAD~3").unwrap_err();
    assert!(
        matches!(
            err,
            Error::RevisionOutOfRange {
                wanted: 3,
                available: 2,
                ..
            }
        ),
        "{err:?}"
    );
}

#[test]
fn hashes_and_prefixes() {
    let (_dir, store) = tmp_store();
    let [c1, _, c3] = chain(&store);
    let hex = c1.to_hex();
    assert_eq!(resolve(&store, &hex).unwrap(), c1);
    assert_eq!(resolve(&store, &c1.short()).unwrap(), c1);
    assert_eq!(resolve(&store, &hex[..4].to_uppercase()).unwrap(), c1);
    assert_eq!(
        resolve(&store, &format!("{}~0", &c3.to_hex()[..8])).unwrap(),
        c3
    );
    for bad in [&hex[..3], "zzzz", "nope", "../x", "HEAD~x"] {
        assert!(
            matches!(resolve(&store, bad), Err(Error::UnknownRevision(_))),
            "{bad}"
        );
    }
}

#[test]
fn ambiguous_prefix_is_reported() {
    let (_dir, store) = tmp_store();
    // Store JSON objects until two share a 4-character prefix (birthday bound: ~300).
    let mut seen = std::collections::HashMap::new();
    let prefix = (0u32..)
        .find_map(|n| {
            let id = store
                .put(ObjectKind::Json, format!("{{\"n\":{n}}}").as_bytes())
                .unwrap();
            let p = id.to_hex()[..4].to_owned();
            seen.insert(p.clone(), id).map(|_| p)
        })
        .unwrap();
    let err = resolve(&store, &prefix).unwrap_err();
    assert!(
        matches!(err, Error::AmbiguousRevision { count: 2.., .. }),
        "{err:?}"
    );
}

#[test]
fn branch_names_shadow_prefixes() {
    let (_dir, store) = tmp_store();
    let [c1, _, c3] = chain(&store);
    let prefix = &c3.to_hex()[..6];
    store.write_ref(prefix, c1).unwrap();
    assert_eq!(resolve(&store, prefix).unwrap(), c1);
}

#[test]
fn unborn_and_detached_head() {
    let (_dir, store) = tmp_store();
    assert!(matches!(resolve(&store, "HEAD"), Err(Error::UnbornBranch(b)) if b == "main"));
    let [c1, _, _] = chain(&store);
    store.set_head(&Head::Detached(c1)).unwrap();
    assert_eq!(resolve(&store, "HEAD").unwrap(), c1);
}

#[test]
fn log_walks_first_parents_newest_first() {
    let (_dir, store) = tmp_store();
    let [c1, c2, c3] = chain(&store);
    let history: Vec<(ObjectId, String)> = log(&store, resolve(&store, "HEAD").unwrap())
        .map(|r| r.map(|(id, c)| (id, c.message)).unwrap())
        .collect();
    assert_eq!(
        history,
        [(c3, "c3".into()), (c2, "c2".into()), (c1, "c1".into())]
    );
    assert_eq!(log(&store, c2).count(), 2);
}
