use std::fs;
use std::io::Write;
use std::path::PathBuf;

use stemmatic_core::{Error, Head, ObjectId, ObjectKind, ObjectWriter, Store};

fn tmp_store() -> (tempfile::TempDir, Store) {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::init(dir.path()).unwrap();
    (dir, store)
}

fn tmp_is_empty(store: &Store) -> bool {
    fs::read_dir(store.root().join("tmp"))
        .unwrap()
        .next()
        .is_none()
}

#[test]
fn init_creates_layout_and_unborn_main() {
    let (dir, store) = tmp_store();
    for sub in ["objects", "refs/heads", "tmp", "config.toml", "HEAD"] {
        assert!(store.root().join(sub).exists(), "{sub}");
    }
    assert_eq!(store.head().unwrap(), Head::Branch("main".into()));
    assert_eq!(store.read_ref("main").unwrap(), None);
    // Keeps the store out of a surrounding git repository.
    assert_eq!(fs::read(store.root().join(".gitignore")).unwrap(), b"*\n");
    assert!(Store::open(dir.path()).is_ok());
}

#[test]
fn init_twice_fails() {
    let (dir, _store) = tmp_store();
    assert!(matches!(
        Store::init(dir.path()),
        Err(Error::AlreadyInitialized(_))
    ));
}

#[test]
fn open_and_discover() {
    let (dir, _store) = tmp_store();
    let nested = dir.path().join("a/b");
    fs::create_dir_all(&nested).unwrap();
    assert!(matches!(Store::open(&nested), Err(Error::NotARepo(_))));
    let found = Store::discover(&nested).unwrap();
    assert_eq!(found.root(), dir.path().join(".stem"));

    let elsewhere = tempfile::tempdir().unwrap();
    assert!(matches!(
        Store::discover(elsewhere.path()),
        Err(Error::NotARepo(_))
    ));
}

/// A copy tool that drops empty directories loses `tmp/`: opening the store brings it back, so
/// writes (objects, refs) work again.
#[test]
fn open_recreates_a_missing_tmp_dir() {
    let (dir, store) = tmp_store();
    fs::remove_dir(store.root().join("tmp")).unwrap();
    assert!(store.put(ObjectKind::Json, b"{}").is_err());
    let store = Store::open(dir.path()).unwrap();
    let id = store.put(ObjectKind::Json, b"{}").unwrap();
    store.write_ref("main", id).unwrap();
}

/// A ref that doesn't parse (a BOM, garbage) is a CorruptError naming the ref file.
#[test]
fn damaged_ref_names_its_file() {
    let (_dir, store) = tmp_store();
    let id = store.put(ObjectKind::Json, b"{}").unwrap();
    store.write_ref("main", id).unwrap();
    let path = store.root().join("refs/heads/main");
    for bad in [format!("\u{feff}{id}\n"), "garbage\n".to_owned()] {
        fs::write(&path, bad).unwrap();
        let err = store.read_ref("main").unwrap_err();
        assert!(
            matches!(&err, Error::Corrupt { path: p, .. } if *p == path),
            "{err}"
        );
    }

    // A nested ref's path is printed with one separator throughout.
    store.write_ref("model/a", id).unwrap();
    let rel: PathBuf = ["refs", "heads", "model", "a"].iter().collect();
    fs::write(store.root().join(&rel), "garbage\n").unwrap();
    let err = store.read_ref("model/a").unwrap_err().to_string();
    let want = format!(
        "{}: doesn't hold a commit id",
        store.root().join(&rel).display()
    );
    assert!(err.ends_with(&want), "{err}");
}

#[test]
fn rejects_unknown_format_version() {
    let (dir, store) = tmp_store();
    fs::write(store.root().join("config.toml"), "format_version = 99\n").unwrap();
    assert!(matches!(
        Store::open(dir.path()),
        Err(Error::UnsupportedFormat {
            found: 99,
            supported: 1
        })
    ));
}

#[test]
fn put_is_content_addressed_and_idempotent() {
    let (_dir, store) = tmp_store();
    let a = store.put(ObjectKind::Json, b"{\"a\":1}").unwrap();
    let again = store.put(ObjectKind::Json, b"{\"a\":1}").unwrap();
    let b = store.put(ObjectKind::Json, b"{\"a\":2}").unwrap();
    assert_eq!(a, again);
    assert_ne!(a, b);
    assert_eq!(a, ObjectId::of(b"{\"a\":1}"));

    let path = store.object_path(a, ObjectKind::Json);
    let hex = a.to_hex();
    assert!(path.ends_with(format!("objects/{}/{}.json", &hex[..2], &hex[2..])));
    assert_eq!(store.read(a, ObjectKind::Json).unwrap(), b"{\"a\":1}");
    assert!(tmp_is_empty(&store));
}

#[test]
fn streaming_writer_hashes_what_it_writes() {
    let (_dir, store) = tmp_store();
    let data: Vec<u8> = (0..3_000_000u32).map(|i| (i % 251) as u8).collect();
    let mut w = ObjectWriter::new(&store, ObjectKind::Arrow).unwrap();
    for chunk in data.chunks(77_777) {
        w.write_all(chunk).unwrap();
    }
    let id = w.finish().unwrap();
    assert_eq!(id, ObjectId::of(&data));
    assert_eq!(store.read(id, ObjectKind::Arrow).unwrap(), data);
    assert!(tmp_is_empty(&store));
}

#[test]
fn dropped_writer_leaves_no_temp_file() {
    let (_dir, store) = tmp_store();
    let mut w = ObjectWriter::new(&store, ObjectKind::Arrow).unwrap();
    w.write_all(b"partial").unwrap();
    drop(w);
    assert!(tmp_is_empty(&store));
    assert!(
        fs::read_dir(store.root().join("objects"))
            .unwrap()
            .next()
            .is_none()
    );
}

#[test]
fn refs_and_head_round_trip() {
    let (_dir, store) = tmp_store();
    let c1 = ObjectId::of(b"commit 1");
    let c2 = ObjectId::of(b"commit 2");
    store.write_ref("main", c1).unwrap();
    store.write_ref("main", c2).unwrap(); // atomic replace
    store.write_ref("model/bge-m3", c1).unwrap();
    assert_eq!(store.read_ref("main").unwrap(), Some(c2));
    assert_eq!(store.read_ref("model/bge-m3").unwrap(), Some(c1));

    store.set_head(&Head::Detached(c1)).unwrap();
    assert_eq!(store.head().unwrap(), Head::Detached(c1));
    store
        .set_head(&Head::Branch("model/bge-m3".into()))
        .unwrap();
    assert_eq!(store.head().unwrap(), Head::Branch("model/bge-m3".into()));

    assert!(matches!(
        store.write_ref("../escape", c1),
        Err(Error::InvalidBranchName { .. })
    ));
    assert!(tmp_is_empty(&store));
}

#[test]
fn failed_ref_write_leaves_no_temp_file() {
    let (_dir, store) = tmp_store();
    let c1 = ObjectId::of(b"commit 1");
    store.write_ref("model", c1).unwrap();
    // `model` is a file, so `model/` can't be a directory.
    assert!(store.write_ref("model/x", c1).is_err());
    assert!(tmp_is_empty(&store));
    assert_eq!(store.read_ref("model/x").unwrap(), None);
    assert_eq!(store.read_ref("model").unwrap(), Some(c1));
}

#[test]
fn garbage_head_is_an_error() {
    let (_dir, store) = tmp_store();
    fs::write(store.root().join("HEAD"), "nonsense\n").unwrap();
    assert!(matches!(store.head(), Err(Error::InvalidHead(_))));
}

#[test]
fn writer_lock_is_exclusive_and_released_on_drop() {
    let (dir, store) = tmp_store();
    let other = Store::open(dir.path()).unwrap();
    let held = store.lock().unwrap();
    assert!(matches!(other.lock(), Err(Error::Locked(_))));
    drop(held);
    assert!(other.lock().is_ok());
}

#[test]
fn large_writes_hash_correctly_on_the_parallel_path() {
    let (_dir, store) = tmp_store();
    let data: Vec<u8> = (0..20_000_000u32).map(|i| (i % 253) as u8).collect();
    let mut w = ObjectWriter::new(&store, ObjectKind::Arrow).unwrap();
    w.write_all(&data[..9_000_000]).unwrap(); // >= 8 MiB: hashed on a helper thread
    w.write_all(&data[9_000_000..9_000_100]).unwrap(); // small: inline
    w.write_all(&data[9_000_100..]).unwrap();
    let id = w.finish().unwrap();
    assert_eq!(id, ObjectId::of(&data));
    assert_eq!(store.read(id, ObjectKind::Arrow).unwrap(), data);
}
