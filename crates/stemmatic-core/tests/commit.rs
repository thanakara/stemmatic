use arrow_buffer::ScalarBuffer;
use stemmatic_core::manifest::{self, SEG_MAX, SEG_MIN};
use stemmatic_core::{
    AddOptions, Commit, CommitOptions, Error, Head, Index, Lineage, Location, ObjectId, ObjectKind,
    Record, Store, add, add_with_lineage, commit, gc, rm,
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
        commit(&store, &at(0, "m")),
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
    // An empty message is refused before anything changes: the add stays staged.
    for message in ["", "  ", "\r\n\n \t\r\n"] {
        let err = commit(&store, &at(0, message)).unwrap_err();
        assert!(matches!(err, Error::EmptyMessage), "{err:?}");
        assert_eq!(err.to_string(), "empty commit message");
    }
    assert!(!Index::load(&store).unwrap().is_empty());
    let id = commit(&store, &at(0, "m")).unwrap();
    assert!(matches!(
        commit(&store, &at(0, "m")),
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
        commit(&store, &at(0, "m")),
        Err(Error::DetachedHead)
    ));
}

/// git's default cleanup: trailing whitespace (CRLF's `\r` too) and outer blank lines go;
/// inner blank lines and leading indentation stay.
#[test]
fn cleans_up_the_message() {
    let (_dir, store) = tmp_store();
    add(
        &store,
        &ids(0..1),
        vecs(1, 2, 0.0),
        2,
        &AddOptions::default(),
    )
    .unwrap();
    let raw = "\r\n  \nsubject  \r\n\r\n  body\t\r\nmore \n\n";
    commit(&store, &at(0, raw)).unwrap();
    let (_, c) = head_commit(&store);
    assert_eq!(c.message, "subject\n\n  body\nmore");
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
    commit(&store, &at(0, "m")).unwrap();
    let wider = add(
        &store,
        &ids(2..3),
        vecs(1, 8, 0.0),
        8,
        &AddOptions::default(),
    );
    assert!(matches!(wider, Err(Error::SpaceMismatch(_))), "{wider:?}");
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

/// Oracle: the manifest (segment ids included) a from-scratch segmentation of the commit's
/// records would produce.
fn assert_matches_full_segmentation(store: &Store, c: &Commit) {
    let records = c.records(store).unwrap();
    let expected: Vec<manifest::ManifestEntry> = manifest::segment(&records)
        .into_iter()
        .map(|r| manifest::write_segment(store, &records[r]).unwrap())
        .collect();
    assert_eq!(c.manifest, expected);
    assert_eq!(c.stats.count, records.len() as u64);
}

#[test]
fn spread_out_changes_equal_full_resegmentation() {
    let (_dir, store) = tmp_store();
    let n = 300_000;
    let opts = AddOptions::default();
    add(&store, &ids(0..n), vecs(n, 1, 0.0), 1, &opts).unwrap();
    commit(&store, &at(1, "big")).unwrap();
    let (_, c1) = head_commit(&store);
    assert!(c1.manifest.len() >= 6, "{} segments", c1.manifest.len());

    // Every segment touched: re-embeds every 100th id, deletes every 777th, and inserts a
    // new id after every 1000th (boundaries shift all along the key range).
    let re: Vec<String> = (0..n).step_by(100).map(|i| format!("doc-{i:06}")).collect();
    add(&store, &re, vecs(re.len(), 1, 0.5), 1, &opts).unwrap();
    let gone: Vec<String> = (1..n).step_by(777).map(|i| format!("doc-{i:06}")).collect();
    rm(&store, &gone).unwrap();
    let new: Vec<String> = (0..n)
        .step_by(1000)
        .map(|i| format!("doc-{i:06}+"))
        .collect();
    add(&store, &new, vecs(new.len(), 1, 7.0), 1, &opts).unwrap();
    commit(&store, &at(2, "spread out")).unwrap();

    let (_, c2) = head_commit(&store);
    assert_matches_full_segmentation(&store, &c2);
    assert_eq!(c2.stats.count as usize, n - gone.len() + new.len());
    assert!(
        !c2.manifest.iter().any(|m| c1.manifest.contains(m)),
        "every segment was touched"
    );
}

#[test]
fn incremental_commit_equals_full_resegmentation() {
    let (_dir, store) = tmp_store();
    let n = 200_000;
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
    assert!(c1.manifest.len() >= 4, "{} segments", c1.manifest.len());

    // Re-embeds clustered in the first segments, a large deletion (forces boundary shifts),
    // inserts at both ends; the segments around 130k-190k stay untouched.
    let re: Vec<String> = (0..20_000)
        .step_by(997)
        .map(|i| format!("doc-{i:06}"))
        .collect();
    add(
        &store,
        &re,
        vecs(re.len(), 1, 0.5),
        1,
        &AddOptions::default(),
    )
    .unwrap();
    let gone: Vec<String> = (50_000..90_000).map(|i| format!("doc-{i:06}")).collect();
    rm(&store, &gone).unwrap();
    let new = ["aaa-first", "doc-120000x", "zzz-last"];
    add(&store, &new, vecs(3, 1, 7.0), 1, &AddOptions::default()).unwrap();
    commit(&store, &at(2, "mixed")).unwrap();

    let (_, c2) = head_commit(&store);
    assert_matches_full_segmentation(&store, &c2);
    let got = chunk_ids(&store, &c2);
    assert_eq!(got.len(), n - gone.len() + new.len());
    assert_eq!(got.first().unwrap(), "aaa-first");
    assert_eq!(got.last().unwrap(), "zzz-last");
    let gone_set: std::collections::HashSet<&String> = gone.iter().collect();
    assert!(!got.iter().any(|id| gone_set.contains(id)));
    let reused = c2
        .manifest
        .iter()
        .filter(|m| c1.manifest.contains(m))
        .count();
    assert!(reused >= 1, "untouched segments must be reused");
}

/// Text on every 3rd row, a source hash on every 5th (so some rows have both, some neither).
fn lineage(range: std::ops::Range<usize>, tag: &str) -> Vec<Lineage> {
    range
        .map(|i| Lineage {
            text_hash: None,
            source_hash: (i % 5 == 0)
                .then(|| *blake3::hash(format!("src{i}").as_bytes()).as_bytes()),
            text: (i % 3 == 0).then(|| format!("{tag} text {i}")),
        })
        .collect()
}

#[test]
fn incremental_commit_with_lineage_equals_full_resegmentation() {
    let (_dir, store) = tmp_store();
    let n = 120_000;
    let opts = AddOptions {
        store_text: true,
        ..AddOptions::default()
    };
    add_with_lineage(
        &store,
        &ids(0..n),
        vecs(n, 1, 0.0),
        1,
        lineage(0..n, "old"),
        &opts,
    )
    .unwrap();
    commit(&store, &at(1, "big")).unwrap();

    // Re-embed every 50th row with new lineage, some without any; delete every 301st.
    let re: Vec<usize> = (0..n).step_by(50).collect();
    let re_ids: Vec<String> = re.iter().map(|i| format!("doc-{i:06}")).collect();
    let re_lineage = lineage(0..re.len(), "new")
        .into_iter()
        .enumerate()
        .map(|(k, l)| if k % 7 == 0 { Lineage::default() } else { l })
        .collect();
    add_with_lineage(
        &store,
        &re_ids,
        vecs(re.len(), 1, 0.5),
        1,
        re_lineage,
        &opts,
    )
    .unwrap();
    let gone: Vec<String> = (1..n).step_by(301).map(|i| format!("doc-{i:06}")).collect();
    rm(&store, &gone).unwrap();
    commit(&store, &at(2, "lineage")).unwrap();

    let (_, c2) = head_commit(&store);
    assert_matches_full_segmentation(&store, &c2);
    let recs = c2.records(&store).unwrap();
    let r = recs.iter().find(|r| r.chunk_id == "doc-000150").unwrap();
    assert_eq!(r.text.as_deref(), Some("new text 3"));
    let r = recs.iter().find(|r| r.chunk_id == "doc-000003").unwrap();
    assert_eq!(r.text.as_deref(), Some("old text 3"));
    assert!(r.text_hash.is_some());
}

#[test]
fn shard_list_stays_exact_when_shards_are_superseded() {
    let (_dir, store) = tmp_store();
    let opts = AddOptions::default();
    add(&store, &ids(0..10), vecs(10, 2, 0.0), 2, &opts).unwrap(); // shard A
    add(&store, &ids(10..20), vecs(10, 2, 0.0), 2, &opts).unwrap(); // shard B
    commit(&store, &at(1, "two shards")).unwrap();
    let (_, c1) = head_commit(&store);
    assert_eq!(c1.shards.len(), 2);

    // Re-embed every row of B, and one row of A: B is gone, A stays, C is new.
    let mut again = ids(10..20);
    again.push("doc-000003".into());
    add(&store, &again, vecs(11, 2, 1.0), 2, &opts).unwrap();
    commit(&store, &at(2, "supersede B")).unwrap();
    let (_, c2) = head_commit(&store);
    let referenced: std::collections::BTreeSet<ObjectId> = c2
        .records(&store)
        .unwrap()
        .iter()
        .map(|r| r.location.shard)
        .collect();
    assert_eq!(c2.shards, referenced.into_iter().collect::<Vec<_>>());
    assert_eq!(c2.shards.len(), 2, "A + C, not B");
    assert_matches_full_segmentation(&store, &c2);
}

/// Re-adding identical vector bytes keeps the old location, so nothing is stored twice; a
/// changed vector and new lineage still land. Snapshot adds behave the same.
#[test]
fn identical_readd_keeps_the_old_location() {
    let (_dir, store) = tmp_store();
    let opts = AddOptions::default();
    add(&store, &ids(0..10), vecs(10, 4, 0.0), 4, &opts).unwrap();
    commit(&store, &at(1, "initial")).unwrap();
    let (_, c1) = head_commit(&store);
    let before = c1.records(&store).unwrap();

    // The same ten rows, except doc-000003's vector; doc-000005 gains lineage.
    let mut values = vecs(10, 4, 0.0).to_vec();
    values[3 * 4] += 1.0;
    let mut lineage = vec![Lineage::default(); 10];
    lineage[5].text = Some("five".into());
    let readd = add_with_lineage(
        &store,
        &ids(0..10),
        values.clone().into(),
        4,
        lineage,
        &opts,
    )
    .unwrap();
    commit(&store, &at(2, "re-add")).unwrap();
    let (_, c2) = head_commit(&store);
    let after = c2.records(&store).unwrap();
    for (i, (a, b)) in before.iter().zip(&after).enumerate() {
        let want = match i {
            3 => Location {
                shard: readd.shards[0],
                row: 3,
            },
            _ => a.location,
        };
        assert_eq!(b.location, want, "{}", b.chunk_id);
    }
    assert!(after[5].text_hash.is_some(), "lineage comes from the add");
    assert_eq!(
        c2.shards.len(),
        2,
        "the old shard, and the new one for doc-000003"
    );

    // A snapshot of the first eight, unchanged: every location stays, and its shard is garbage.
    let snap = AddOptions {
        snapshot: true,
        ..AddOptions::default()
    };
    let r = add(&store, &ids(0..8), values[..32].to_vec().into(), 4, &snap).unwrap();
    commit(&store, &at(3, "snapshot")).unwrap();
    let (_, c3) = head_commit(&store);
    let kept: Vec<Location> = c3
        .records(&store)
        .unwrap()
        .iter()
        .map(|r| r.location)
        .collect();
    let want: Vec<Location> = after[..8].iter().map(|r| r.location).collect();
    assert_eq!(kept, want);
    assert_eq!(c3.shards, c2.shards);
    let garbage = gc(&store, true).unwrap();
    assert!(
        garbage
            .objects
            .iter()
            .any(|((id, _), _)| *id == r.shards[0])
    );
}
