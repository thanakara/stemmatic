//! Remotes in config.toml, tracking refs, and `<remote>/<branch>` revisions (M2 R2).

use stemmatic_core::{Error, ObjectId, Store, checkout, checkout_orphan, create_branch, rev};

fn id(byte: char) -> ObjectId {
    byte.to_string().repeat(64).parse().unwrap()
}

#[test]
fn remotes_round_trip_and_leave_config_bytes_unchanged() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::init(dir.path()).unwrap();
    let config = store.root().join("config.toml");
    let pristine = std::fs::read(&config).unwrap();

    store.add_remote("origin", "hf://buckets/me/b").unwrap();
    store.add_remote("backup", "D:/stemmatic-backup").unwrap();
    let remotes = Store::open(dir.path()).unwrap().remotes().unwrap();
    assert_eq!(remotes.keys().collect::<Vec<_>>(), ["backup", "origin"]);
    assert_eq!(store.remote_url("origin").unwrap(), "hf://buckets/me/b");

    assert!(matches!(
        store.add_remote("origin", "x"),
        Err(Error::RemoteExists(_))
    ));
    assert!(matches!(
        store.add_remote("a/b", "x"),
        Err(Error::InvalidInput(_))
    ));
    assert!(matches!(
        store.add_remote("x", " "),
        Err(Error::InvalidInput(_))
    ));
    assert!(matches!(
        store.remote_url("nope"),
        Err(Error::UnknownRemote(_))
    ));

    store.remove_remote("backup").unwrap();
    store.remove_remote("origin").unwrap();
    assert!(matches!(
        store.remove_remote("origin"),
        Err(Error::UnknownRemote(_))
    ));
    assert_eq!(std::fs::read(&config).unwrap(), pristine);
}

#[test]
fn branch_names_never_shadow_tracking_refs() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::init(dir.path()).unwrap();
    store.add_remote("origin", "D:/r").unwrap();
    store.write_ref("main", id('a')).unwrap();
    for name in ["origin/main", "origin"] {
        let err = create_branch(&store, name, "main").unwrap_err();
        assert_eq!(
            err.to_string(),
            format!(r#"invalid branch name "{name}": "origin" is a remote"#)
        );
        assert!(matches!(
            checkout(&store, name, true, false),
            Err(Error::InvalidBranchName { .. })
        ));
    }

    // And the other way: no remote named like a branch's first component, unborn HEAD included.
    store.write_ref("backup/x", id('a')).unwrap();
    let err = store.add_remote("backup", "D:/b").unwrap_err();
    assert_eq!(
        err.to_string(),
        r#"invalid input: invalid remote name "backup": branch "backup/x" exists"#
    );
    checkout_orphan(&store, "fresh", false).unwrap();
    assert!(matches!(
        store.add_remote("fresh", "D:/f"),
        Err(Error::InvalidInput(_))
    ));
    assert_eq!(store.remotes().unwrap().len(), 1);
}

#[test]
fn remote_branch_revisions_and_removal() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::init(dir.path()).unwrap();
    store.add_remote("origin", "D:/r").unwrap();
    assert_eq!(store.read_remote_ref("origin", "model/bge").unwrap(), None);

    store
        .write_remote_ref("origin", "model/bge", id('a'))
        .unwrap();
    assert_eq!(
        store.read_remote_ref("origin", "model/bge").unwrap(),
        Some(id('a'))
    );
    assert_eq!(rev::resolve(&store, "origin/model/bge").unwrap(), id('a'));

    // Removing the remote drops its tracking refs; unknown remotes don't resolve.
    store.remove_remote("origin").unwrap();
    assert_eq!(store.read_remote_ref("origin", "model/bge").unwrap(), None);
    assert!(matches!(
        rev::resolve(&store, "nope/main"),
        Err(Error::UnknownRevision(_))
    ));
}
