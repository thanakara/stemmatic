use arrow_buffer::ScalarBuffer;
use qvr_core::manifest::{self, SEG_MAX, SEG_MIN};
use qvr_core::{
    AddOptions, Commit, CommitOptions, Error, Head, Index, Location, ObjectId, ObjectKind, Record,
    Store, add, commit, rm,
};

fn tmp_store() -> (tempfile::TempDir, Store) {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::init(dir.path()).unwrap();
    (dir, store)
}

fn ids(range: std::ops::Range<usize>) -> Vec<String> {
    range.map(|i| format!("doc-{i:06}")).collect()
}

fn vecs(rows: usize, dims: usize, salt: f32) -> ScalarBuffer<f32> {
    (0..rows * dims)
        .map(|i| i as f32 + salt)
        .collect::<Vec<_>>()
        .into()
}

fn at(t: u64, message: &str) -> CommitOptions {
    CommitOptions {
        message: message.into(),
        created_at: Some(t),
        ..CommitOptions::default()
    }
}

fn head_commit(store: &Store) -> (ObjectId, Commit) {
    let id = store.read_ref("main").unwrap().unwrap();
    (id, Commit::read(store, id).unwrap())
}

fn chunk_ids(store: &Store, c: &Commit) -> Vec<String> {
    c.records(store)
        .unwrap()
        .into_iter()
        .map(|r| r.chunk_id)
        .collect()
}

#[test]
fn first_commit() {
    let (_dir, store) = tmp_store();
    add(
        &store,
        &ids(0..10),
        vecs(10, 4, 0.0),
        4,
        &AddOptions::default(),
    )
    .unwrap();
    let id = commit(&store, &at(1_700_000_000, "initial")).unwrap();

    let (head, c) = head_commit(&store);
    assert_eq!(head, id);
    assert!(c.parents.is_empty());
    assert_eq!(
        (c.message.as_str(), c.created_at.as_str()),
        ("initial", "2023-11-14T22:13:20Z")
    );
    assert_eq!(c.stats.count, 10);
    assert_eq!(c.space.space.dims, 4);
    assert_eq!(c.space.fingerprint.len(), 64);
    assert_eq!(c.manifest.len(), 1);
    assert_eq!(c.manifest[0].first, "doc-000000");
    assert_eq!(c.shards.len(), 1);
    assert_eq!(chunk_ids(&store, &c), ids(0..10));
    assert!(Index::load(&store).unwrap().is_empty(), "index cleared");
}

#[test]
fn commit_id_is_blake3_of_canonical_json() {
    let (_dir, store) = tmp_store();
    add(
        &store,
        &ids(0..3),
        vecs(3, 2, 0.0),
        2,
        &AddOptions::default(),
    )
    .unwrap();
    let id = commit(&store, &at(0, "x")).unwrap();
    let bytes = store.read(id, ObjectKind::Json).unwrap();
    assert_eq!(ObjectId::of(&bytes), id);
    let text = String::from_utf8(bytes).unwrap();
    assert!(!text.contains(' ') && !text.contains('\n'), "{text}");
    assert!(text.starts_with(r#"{"created_at":"1970-01-01T00:00:00Z","format_version":1,"#));
    assert_eq!(Commit::read(&store, id).unwrap().to_canonical_json(), text);
}

#[test]
fn second_commit_applies_upserts_deletes_and_adds() {
    let (_dir, store) = tmp_store();
    add(
        &store,
        &ids(0..5),
        vecs(5, 2, 0.0),
        2,
        &AddOptions::default(),
    )
    .unwrap();
    let first = commit(&store, &at(1, "one")).unwrap();

    add(
        &store,
        &ids(3..7),
        vecs(4, 2, 100.0),
        2,
        &AddOptions::default(),
    )
    .unwrap();
    rm(&store, &["doc-000001"]).unwrap();
    commit(&store, &at(2, "two")).unwrap();

    let (_, c) = head_commit(&store);
    assert_eq!(c.parents, [first]);
    let want: Vec<String> = [
        "doc-000000",
        "doc-000002",
        "doc-000003",
        "doc-000004",
        "doc-000005",
        "doc-000006",
    ]
    .map(String::from)
    .into();
    assert_eq!(chunk_ids(&store, &c), want);
    assert_eq!(c.stats.count, 6);
    assert_eq!(c.shards.len(), 2, "doc-000000/2 stay in the first shard");
}

#[test]
fn snapshot_replaces_everything() {
    let (_dir, store) = tmp_store();
    add(
        &store,
        &ids(0..5),
        vecs(5, 2, 0.0),
        2,
        &AddOptions::default(),
    )
    .unwrap();
    commit(&store, &at(1, "one")).unwrap();
    let snap = AddOptions {
        snapshot: true,
        ..AddOptions::default()
    };
    add(&store, &ids(10..12), vecs(2, 2, 0.0), 2, &snap).unwrap();
    commit(&store, &at(2, "snap")).unwrap();
    let (_, c) = head_commit(&store);
    assert_eq!(chunk_ids(&store, &c), ids(10..12));
}

#[test]
fn refuses_empty_and_detached() {
    let (_dir, store) = tmp_store();
    assert!(matches!(
        commit(&store, &at(0, "")),
        Err(Error::NothingToCommit)
    ));
    add(
        &store,
        &ids(0..1),
        vecs(1, 2, 0.0),
        2,
        &AddOptions::default(),
    )
    .unwrap();
    let id = commit(&store, &at(0, "")).unwrap();
    assert!(matches!(
        commit(&store, &at(0, "")),
        Err(Error::NothingToCommit)
    ));

    store.set_head(&Head::Detached(id)).unwrap();
    add(
        &store,
        &ids(1..2),
        vecs(1, 2, 0.0),
        2,
        &AddOptions::default(),
    )
    .unwrap();
    assert!(matches!(
        commit(&store, &at(0, "")),
        Err(Error::DetachedHead)
    ));
}

#[test]
fn branch_space_is_fixed_by_its_commits() {
    let (_dir, store) = tmp_store();
    add(
        &store,
        &ids(0..2),
        vecs(2, 4, 0.0),
        4,
        &AddOptions::default(),
    )
    .unwrap();
    commit(&store, &at(0, "")).unwrap();
    let wider = add(
        &store,
        &ids(2..3),
        vecs(1, 8, 0.0),
        8,
        &AddOptions::default(),
    );
    assert!(
        matches!(wider, Err(Error::SpaceMismatch { .. })),
        "{wider:?}"
    );
    // rm-only commits inherit the branch space.
    rm(&store, &["doc-000000"]).unwrap();
    commit(&store, &at(1, "rm")).unwrap();
    assert_eq!(head_commit(&store).1.space.space.dims, 4);
}

#[test]
fn same_history_same_commit_ids() {
    let run = || {
        let (_dir, store) = tmp_store();
        add(
            &store,
            &ids(0..50),
            vecs(50, 3, 0.5),
            3,
            &AddOptions::default(),
        )
        .unwrap();
        commit(&store, &at(42, "same")).unwrap()
    };
    assert_eq!(run(), run());
}

fn synthetic(n: usize) -> Vec<Record> {
    let shard = ObjectId::of(b"shard");
    let mut ids: Vec<String> = (0..n)
        .map(|i| format!("k{:x}", i * 2_654_435_761 % 1_000_003))
        .collect();
    ids.sort_unstable();
    ids.dedup();
    ids.into_iter()
        .enumerate()
        .map(|(row, id)| {
            Record::new(
                id,
                Location {
                    shard,
                    row: row as u32,
                },
            )
        })
        .collect()
}

#[test]
fn segments_respect_bounds_and_are_stable_under_small_edits() {
    let records = synthetic(400_000);
    let ranges = manifest::segment(&records);
    assert_eq!(ranges.iter().map(|r| r.len()).sum::<usize>(), records.len());
    for r in &ranges[..ranges.len() - 1] {
        assert!((SEG_MIN..=SEG_MAX).contains(&r.len()), "{}", r.len());
    }
    let firsts = |recs: &[Record]| -> Vec<String> {
        manifest::segment(recs)
            .into_iter()
            .map(|r| recs[r.start].chunk_id.clone())
            .collect()
    };
    let before = firsts(&records);

    let mut edited = records.clone();
    edited.insert(
        200_000,
        Record::new(format!("{}~", edited[199_999].chunk_id), edited[0].location),
    );
    let after = firsts(&edited);
    let changed = after.iter().filter(|f| !before.contains(f)).count();
    assert!(changed <= 1, "{changed} segment starts changed");
}

#[test]
fn segment_round_trip_with_lineage() {
    let (_dir, store) = tmp_store();
    let mut records = synthetic(10);
    records[3].text_hash = Some([7; 32]);
    records[4].source_hash = Some([9; 32]);
    records[5].text = Some("hello".into());
    let entry = manifest::write_segment(&store, &records).unwrap();
    assert_eq!(
        (entry.count, entry.first.as_str()),
        (10, records[0].chunk_id.as_str())
    );
    assert_eq!(manifest::read_segment(&store, entry.id).unwrap(), records);
}

#[test]
fn one_row_change_rewrites_few_segments() {
    let (_dir, store) = tmp_store();
    let n = 150_000;
    add(
        &store,
        &ids(0..n),
        vecs(n, 1, 0.0),
        1,
        &AddOptions::default(),
    )
    .unwrap();
    commit(&store, &at(1, "big")).unwrap();
    let (_, c1) = head_commit(&store);
    assert!(c1.manifest.len() >= 2, "{} segments", c1.manifest.len());

    add(
        &store,
        &["doc-075000"],
        vecs(1, 1, 9.0),
        1,
        &AddOptions::default(),
    )
    .unwrap();
    commit(&store, &at(2, "one row")).unwrap();
    let (_, c2) = head_commit(&store);
    let new = c2
        .manifest
        .iter()
        .filter(|m| !c1.manifest.contains(m))
        .count();
    assert_eq!(c2.manifest.len(), c1.manifest.len());
    assert_eq!(new, 1, "only the segment holding doc-075000 changes");
}
