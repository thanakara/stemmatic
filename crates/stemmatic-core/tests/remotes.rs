//! Remotes in config.toml, tracking refs, and `<remote>/<branch>` revisions (M2 R2).

use std::path::PathBuf;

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
fn relative_local_urls_are_from_the_store_folder() {
    let dir = tempfile::tempdir().unwrap();
    let work = dir.path().join("a");
    std::fs::create_dir_all(work.join("sub")).unwrap();
    let store = Store::init(&work).unwrap();
    let abs = dir.path().join("abs");
    store.add_remote("origin", "../r").unwrap();
    store.add_remote("file", "file://../r2").unwrap();
    store.add_remote("abs", abs.to_str().unwrap()).unwrap();
    store.add_remote("hub", "hf://buckets/me/b").unwrap();

    // The same from a subfolder: the process's current directory plays no part.
    for store in [store, Store::discover(&work.join("sub")).unwrap()] {
        let url = |name| PathBuf::from(store.remote_url(name).unwrap());
        // Absolute (on Windows also with `..` resolved), so messages show a plain path.
        let abs_of = |p: PathBuf| std::path::absolute(p).unwrap();
        assert_eq!(url("origin"), abs_of(work.join("../r")));
        assert_eq!(url("file"), abs_of(work.join("../r2")));
        assert_eq!(url("abs"), abs);
        assert_eq!(store.remote_url("hub").unwrap(), "hf://buckets/me/b");
        // Listed as written.
        assert_eq!(store.remotes().unwrap()["origin"], "../r");
    }

    // An empty url (only by hand) is a config error, not the current directory.
    let config = work.join(".stem/config.toml");
    let text = std::fs::read_to_string(&config).unwrap();
    std::fs::write(&config, format!("{text}\n[remotes.blank]\nurl = \"\"\n")).unwrap();
    let store = Store::open(&work).unwrap();
    let err = store.remote_url("blank").unwrap_err();
    assert!(matches!(err, Error::Config { .. }), "{err:?}");
    assert!(
        err.to_string()
            .ends_with(r#": remote "blank": url is empty"#),
        "{err}"
    );
}

#[test]
fn a_store_is_not_a_remote() {
    let dir = tempfile::tempdir().unwrap();
    let (a, b) = (dir.path().join("a"), dir.path().join("b"));
    let store = Store::init(&a).unwrap();
    Store::init(&b).unwrap();
    let mut urls = vec![
        ".stem",
        ".",
        "../a",
        "../b",
        "../b/.stem",
        "file://../b/.stem/objects",
    ];
    if cfg!(any(windows, target_os = "macos")) {
        urls.push("../B/.STEM"); // the same folder where the file system ignores case
    }
    for url in urls {
        let err = store.add_remote("x", url).unwrap_err();
        assert!(matches!(err, Error::InvalidInput(_)), "{url}: {err:?}");
    }
    assert!(store.remotes().unwrap().is_empty());
    store.add_remote("ok", "../c").unwrap();

    // Written by hand: refused when connecting, before anything is pushed or fetched.
    let config = a.join(".stem/config.toml");
    let text = std::fs::read_to_string(&config).unwrap();
    std::fs::write(
        &config,
        format!("{text}\n[remotes.self]\nurl = \".stem\"\n"),
    )
    .unwrap();
    let err = store.remote_url("self").unwrap_err();
    assert!(matches!(err, Error::Config { .. }), "{err:?}");
    assert!(
        err.to_string()
            .ends_with(r#": remote "self": url ".stem" is in a store (.stem/)"#),
        "{err}"
    );
    let err = store.add_remote("x", "../b").unwrap_err();
    assert_eq!(
        err.to_string(),
        r#"invalid input: remote url "../b" holds a store (.stem/)"#
    );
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
