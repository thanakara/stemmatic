use std::path::Path;

use arrow_buffer::ScalarBuffer;
use stemmatic_core::ingest::{Ids, MatrixFile};
use stemmatic_core::{AddOptions, Error, Index, Model, Shard, Store, add, add_matrix, rm, shard};

fn tmp_store() -> (tempfile::TempDir, Store) {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::init(dir.path()).unwrap();
    (dir, store)
}

fn ids(range: std::ops::Range<usize>) -> Vec<String> {
    range.map(|i| format!("doc-{i:03}")).collect()
}

fn vecs(rows: usize, dims: usize, salt: f32) -> ScalarBuffer<f32> {
    (0..rows * dims)
        .map(|i| i as f32 + salt)
        .collect::<Vec<_>>()
        .into()
}

fn small_shards(n: usize) -> AddOptions {
    AddOptions {
        rows_per_shard: Some(n),
        ..AddOptions::default()
    }
}

/// Read back the vector currently staged for `id`.
fn staged_vector(store: &Store, id: &str) -> Option<Vec<f32>> {
    let index = Index::load(store).unwrap();
    let e = index.entries().iter().find(|e| e.chunk_id == id)?;
    let loc = e.location?;
    let shard = Shard::open(store, loc.shard).unwrap();
    assert_eq!(shard.ids().value(loc.row as usize), id);
    Some(shard.vector(loc.row as usize).to_vec())
}

#[test]
fn add_splits_into_shards_and_stages_sorted_rows() {
    let (_dir, store) = tmp_store();
    let ids: Vec<String> = ids(0..10).into_iter().rev().collect(); // unsorted input
    let report = add(&store, &ids, vecs(10, 4, 0.0), 4, &small_shards(3)).unwrap();
    assert_eq!((report.rows, report.shards.len()), (10, 4));

    let index = Index::load(&store).unwrap();
    let staged: Vec<&str> = index
        .entries()
        .iter()
        .map(|e| e.chunk_id.as_str())
        .collect();
    let mut sorted = staged.clone();
    sorted.sort_unstable();
    assert_eq!(staged, sorted);
    assert_eq!(index.space.as_ref().unwrap().dims, 4);

    // ids[k] was given vector row k: [4k, 4k+1, 4k+2, 4k+3].
    for (k, id) in ids.iter().enumerate() {
        let want: Vec<f32> = (0..4).map(|j| (4 * k + j) as f32).collect();
        assert_eq!(staged_vector(&store, id).unwrap(), want, "{id}");
    }
}

#[test]
fn zero_copy_and_copying_writers_agree() {
    let (_dir, store) = tmp_store();
    let ids = ids(0..6);
    let values = vecs(6, 8, 0.5);
    let a = shard::write(&store, &ids, &values, 8).unwrap();
    let b = shard::write_values(&store, &ids, values.clone(), 8).unwrap();
    let wide = vecs(12, 8, 0.5); // a slice at an offset into a larger buffer
    let c = shard::write_values(&store, &ids, wide.slice(0, 48), 8).unwrap();
    assert_eq!(a, b);
    assert_eq!(a, c);
}

#[test]
fn re_adding_same_data_reuses_shards() {
    let (_dir, store) = tmp_store();
    let ids = ids(0..5);
    let first = add(&store, &ids, vecs(5, 4, 0.0), 4, &small_shards(2)).unwrap();
    let again = add(&store, &ids, vecs(5, 4, 0.0), 4, &small_shards(2)).unwrap();
    assert_eq!(first.shards, again.shards);
    assert_eq!(Index::load(&store).unwrap().entries().len(), 5);
}

#[test]
fn later_adds_win_and_rm_stages_tombstones() {
    let (_dir, store) = tmp_store();
    add(
        &store,
        &ids(0..3),
        vecs(3, 2, 0.0),
        2,
        &AddOptions::default(),
    )
    .unwrap();
    add(
        &store,
        &ids(2..4),
        vecs(2, 2, 100.0),
        2,
        &AddOptions::default(),
    )
    .unwrap();
    assert_eq!(staged_vector(&store, "doc-002").unwrap(), [100.0, 101.0]);
    assert_eq!(staged_vector(&store, "doc-000").unwrap(), [0.0, 1.0]);

    rm(&store, &["doc-000", "doc-009"]).unwrap();
    let index = Index::load(&store).unwrap();
    let get = |id: &str| index.entries().iter().find(|e| e.chunk_id == id).cloned();
    assert_eq!(get("doc-000").unwrap().location, None);
    assert_eq!(get("doc-009").unwrap().location, None);
    assert_eq!(index.entries().len(), 5);

    add(
        &store,
        &["doc-000"],
        vecs(1, 2, 7.0),
        2,
        &AddOptions::default(),
    )
    .unwrap();
    assert_eq!(staged_vector(&store, "doc-000").unwrap(), [7.0, 8.0]);
}

#[test]
fn space_is_fixed_once_staged() {
    let (_dir, store) = tmp_store();
    let bge = AddOptions {
        model: Some(Model {
            name: "BAAI/bge-m3".into(),
            revision: None,
        }),
        ..AddOptions::default()
    };
    add(&store, &ids(0..2), vecs(2, 4, 0.0), 4, &bge).unwrap();
    // Unborn branch: the existing space is the staged one.
    let wider = add(&store, &ids(2..3), vecs(1, 8, 0.0), 8, &bge).unwrap_err();
    assert_eq!(
        wider.to_string(),
        "embedding space mismatch: staged vectors are 4-d"
    );
    let other_model = add(
        &store,
        &ids(2..3),
        vecs(1, 4, 0.0),
        4,
        &AddOptions::default(),
    )
    .unwrap_err();
    assert_eq!(
        other_model.to_string(),
        "embedding space mismatch: staged vectors are model BAAI/bge-m3"
    );
}

#[test]
fn rejects_duplicates_and_bad_shapes_before_writing() {
    let (_dir, store) = tmp_store();
    let dup = add(
        &store,
        &["a", "b", "a"],
        vecs(3, 2, 0.0),
        2,
        &AddOptions::default(),
    );
    assert!(matches!(dup, Err(Error::DuplicateId(id)) if id == "a"));
    let short = add(
        &store,
        &["a", "b"],
        vecs(1, 2, 0.0),
        2,
        &AddOptions::default(),
    );
    assert!(matches!(short, Err(Error::InvalidInput(_))));
    let objects = store.root().join("objects");
    assert!(std::fs::read_dir(objects).unwrap().next().is_none());
}

#[test]
fn add_waits_for_nobody_when_locked() {
    let (dir, store) = tmp_store();
    let other = Store::open(dir.path()).unwrap();
    let _held = other.lock().unwrap();
    let r = add(&store, &["a"], vecs(1, 2, 0.0), 2, &AddOptions::default());
    assert!(matches!(r, Err(Error::Locked(_))));
}

#[test]
fn snapshot_flag_and_index_persist() {
    let (dir, store) = tmp_store();
    let opts = AddOptions {
        snapshot: true,
        ..AddOptions::default()
    };
    add(&store, &ids(0..2), vecs(2, 2, 0.0), 2, &opts).unwrap();
    let reopened = Store::open(dir.path()).unwrap();
    let index = Index::load(&reopened).unwrap();
    assert!(index.snapshot);
    assert_eq!(index.entries().len(), 2);
}

#[test]
fn add_npy_end_to_end() {
    let (dir, store) = tmp_store();
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/f32_3x4_v1.npy");
    let ids_path = dir.path().join("ids.txt");
    std::fs::write(&ids_path, "c\na\nb\n").unwrap();
    let npy = MatrixFile::open(&data).unwrap();
    let ids = Ids::read(&ids_path, npy.rows()).unwrap();
    add_matrix(&store, &npy, &ids, &AddOptions::default()).unwrap();
    assert_eq!(staged_vector(&store, "a").unwrap(), [2.0, 2.5, 3.0, 3.5]);
}
