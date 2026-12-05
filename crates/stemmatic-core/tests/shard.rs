use stemmatic_core::shard::{self, rows_per_shard};
use stemmatic_core::{Error, ObjectKind, Shard, Store};

fn tmp_store() -> (tempfile::TempDir, Store) {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::init(dir.path()).unwrap();
    (dir, store)
}

fn sample(rows: usize, dims: usize, salt: f32) -> (Vec<String>, Vec<f32>) {
    let ids = (0..rows).map(|i| format!("doc-{i}#chunk")).collect();
    let vectors = (0..rows * dims).map(|i| i as f32 * 0.5 + salt).collect();
    (ids, vectors)
}

#[test]
fn round_trip() {
    let (_dir, store) = tmp_store();
    let (ids, vectors) = sample(5, 8, 0.0);
    let id = shard::write(&store, &ids, &vectors, 8).unwrap();

    let shard = Shard::open(&store, id).unwrap();
    assert_eq!((shard.rows(), shard.dims()), (5, 8));
    assert_eq!(shard.vectors(), vectors.as_slice());
    assert_eq!(shard.vector(3), &vectors[24..32]);
    let read_ids: Vec<&str> = shard.ids().iter().map(Option::unwrap).collect();
    assert_eq!(read_ids, ids);
}

#[test]
fn identical_content_gives_identical_bytes() {
    // Guards against non-deterministic serialisation (e.g. HashMap-ordered metadata).
    let (_dir, store) = tmp_store();
    let (ids, vectors) = sample(64, 16, 0.25);
    let first = shard::write(&store, &ids, &vectors, 16).unwrap();
    for _ in 0..8 {
        assert_eq!(shard::write(&store, &ids, &vectors, 16).unwrap(), first);
    }
    let (_, other) = sample(64, 16, 0.5);
    assert_ne!(shard::write(&store, &ids, &other, 16).unwrap(), first);
}

#[test]
fn file_is_arrow_ipc() {
    let (_dir, store) = tmp_store();
    let (ids, vectors) = sample(2, 4, 0.0);
    let id = shard::write(&store, &ids, &vectors, 4).unwrap();
    let bytes = store.read(id, ObjectKind::Arrow).unwrap();
    assert!(bytes.starts_with(b"ARROW1") && bytes.ends_with(b"ARROW1"));
}

#[test]
fn rejects_bad_input() {
    let (_dir, store) = tmp_store();
    let (ids, vectors) = sample(3, 4, 0.0);
    let bad = |r: stemmatic_core::Result<_>| matches!(r, Err(Error::InvalidInput(_)));
    assert!(bad(shard::write(&store, &ids, &vectors[..11], 4)));
    assert!(bad(shard::write(&store, &ids, &vectors, 0)));
    assert!(bad(shard::write::<String>(&store, &[], &[], 4)));
}

#[test]
fn corrupt_objects_are_errors_not_panics() {
    let (_dir, store) = tmp_store();
    let junk = store
        .put(ObjectKind::Arrow, b"definitely not arrow")
        .unwrap();
    assert!(matches!(
        Shard::open(&store, junk),
        Err(Error::Corrupt { .. })
    ));

    let (ids, vectors) = sample(10, 8, 0.0);
    let good = shard::write(&store, &ids, &vectors, 8).unwrap();
    let bytes = store.read(good, ObjectKind::Arrow).unwrap();
    for cut in [bytes.len() / 2, bytes.len() - 11, 7] {
        let truncated = store.put(ObjectKind::Arrow, &bytes[..cut]).unwrap();
        assert!(
            matches!(Shard::open(&store, truncated), Err(Error::Corrupt { .. })),
            "cut at {cut}"
        );
    }
}

#[test]
fn shard_sizing() {
    assert_eq!(rows_per_shard(1024), 32_768);
    assert_eq!(rows_per_shard(4096), 8_192);
    assert_eq!(rows_per_shard(1 << 26), 1);
}
