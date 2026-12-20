use arrow_buffer::ScalarBuffer;
use stemmatic_core::manifest::{self, SEG_MAX, SEG_MIN};
use stemmatic_core::{
    AddOptions, Commit, CommitOptions, Error, Head, Index, Lineage, Location, ObjectId, ObjectKind,
    Record, Shard, Store, add, add_with_lineage, commit, gc, rm, vectors,
};

mod common;
use common::tmp_store;

fn ids(range: std::ops::Range<usize>) -> Vec<String> {
    range.map(|i| format!("doc-{i:06}")).collect()
}

fn vecs(rows: usize, dims: usize, salt: f32) -> ScalarBuffer<f32> {
    (0..rows * dims)
        .map(|i| i as f32 + salt)
        .collect::<Vec<_>>()
        .into()
}

fn patch() -> AddOptions {
    AddOptions {
        patch: true,
        ..AddOptions::default()
    }
}

fn at(t: u64, message: &str) -> CommitOptions {
    CommitOptions {
        message: message.into(),
        created_at: Some(t),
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

/// A commit whose bytes were changed after it was written (still valid JSON) is an error
/// wherever it is read: not 0 rows, a wrong count carried into new commits, or a log and a
/// rollback that never end on a commit that names itself as its parent.
#[test]
fn a_damaged_commit_is_corrupt_wherever_it_is_read() {
    type Damage = fn(&mut serde_json::Value, ObjectId);
    let damages: [(&str, Damage); 3] = [
        ("manifest emptied", |c, _| {
            c["manifest"] = serde_json::json!([])
        }),
        ("count changed", |c, _| c["stats"]["count"] = 9.into()),
        ("own parent", |c, tip| {
            c["parents"] = serde_json::json!([tip.to_hex()])
        }),
    ];
    for (what, damage) in damages {
        let (_dir, store) = tmp_store();
        add(
            &store,
            &ids(0..3),
            vecs(3, 4, 0.0),
            4,
            &AddOptions::default(),
        )
        .unwrap();
        let first = commit(&store, &at(1, "one")).unwrap();
        add(&store, &ids(3..4), vecs(1, 4, 7.0), 4, &patch()).unwrap();
        let tip = commit(&store, &at(2, "two")).unwrap();
        let path = store.object_path(tip, ObjectKind::Json);
        let mut json: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        damage(&mut json, tip);
        std::fs::write(&path, serde_json::to_vec(&json).unwrap()).unwrap();

        let corrupt = |r: Result<(), Error>| {
            let err = r.unwrap_err();
            assert!(
                matches!(&err, Error::Corrupt { path: p, message }
                    if *p == path && message == "bytes don't match the commit id"),
                "{what}: {err:?}"
            );
        };
        corrupt(Commit::read(&store, tip).map(drop));
        corrupt(vectors(&store, tip).map(drop));
        corrupt(stemmatic_core::log(&store, tip).next().unwrap().map(drop));
        corrupt(stemmatic_core::rollback(&store, &first.to_hex(), &Default::default()).map(drop));
        corrupt(add(&store, &ids(4..5), vecs(1, 4, 9.0), 4, &patch()).map(drop));
        assert_eq!(store.read_ref("main").unwrap(), Some(tip), "{what}");
    }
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

    add(&store, &ids(3..7), vecs(4, 2, 100.0), 2, &patch()).unwrap();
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
fn whole_set_replaces_everything() {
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
    add(
        &store,
        &ids(10..12),
        vecs(2, 2, 0.0),
        2,
        &AddOptions::default(),
    )
    .unwrap();
    commit(&store, &at(2, "whole set")).unwrap();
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

    // Staged on the branch, then HEAD detached under it (rm itself refuses a detached HEAD).
    rm(&store, &ids(0..1)).unwrap();
    store.set_head(&Head::Detached(id)).unwrap();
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

    add(&store, &["doc-075000"], vecs(1, 1, 9.0), 1, &patch()).unwrap();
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
    add(&store, &re, vecs(re.len(), 1, 0.5), 1, &patch()).unwrap();
    let gone: Vec<String> = (1..n).step_by(777).map(|i| format!("doc-{i:06}")).collect();
    rm(&store, &gone).unwrap();
    let new: Vec<String> = (0..n)
        .step_by(1000)
        .map(|i| format!("doc-{i:06}+"))
        .collect();
    add(&store, &new, vecs(new.len(), 1, 7.0), 1, &patch()).unwrap();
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
    add(&store, &re, vecs(re.len(), 1, 0.5), 1, &patch()).unwrap();
    let gone: Vec<String> = (50_000..90_000).map(|i| format!("doc-{i:06}")).collect();
    rm(&store, &gone).unwrap();
    let new = ["aaa-first", "doc-120000x", "zzz-last"];
    add(&store, &new, vecs(3, 1, 7.0), 1, &patch()).unwrap();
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
        &AddOptions {
            patch: true,
            ..opts
        },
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
    add(&store, &again, vecs(11, 2, 1.0), 2, &patch()).unwrap();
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
/// changed vector and new lineage still land, in a patch and in a whole set. The re-add's
/// shard keeps only the changed row.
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
        &patch(),
    )
    .unwrap();
    commit(&store, &at(2, "re-add")).unwrap();
    let (_, c2) = head_commit(&store);
    let after = c2.records(&store).unwrap();
    for (i, (a, b)) in before.iter().zip(&after).enumerate() {
        if i != 3 {
            assert_eq!(b.location, a.location, "{}", b.chunk_id);
        }
    }
    // The re-add's shard has nine dead rows: commit rewrote it with doc-000003 alone.
    let fresh = after[3].location;
    assert_ne!(fresh.shard, readd.shards[0]);
    let shard = Shard::open(&store, fresh.shard).unwrap();
    assert_eq!((shard.rows(), fresh.row), (1, 0));
    assert_eq!(shard.ids().value(0), "doc-000003");
    assert_eq!(shard.vector(0), &values[12..16]);
    assert!(after[5].text_hash.is_some(), "lineage comes from the add");
    assert_eq!(
        c2.shards.len(),
        2,
        "the old shard, and the new one for doc-000003"
    );

    // A whole set of the first eight, unchanged: every location stays, and its shard is garbage.
    let whole = AddOptions::default();
    let r = add(&store, &ids(0..8), values[..32].to_vec().into(), 4, &whole).unwrap();
    commit(&store, &at(3, "whole set")).unwrap();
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
    for staged in [readd.shards[0], r.shards[0]] {
        assert!(garbage.objects.iter().any(|((id, _), _)| *id == staged));
    }
}

/// A staged shard whose rows died before the commit (re-added identical, replaced by a later
/// add, removed) is rewritten with its live rows; a shard with no dead row is kept as added.
#[test]
fn commit_drops_dead_rows_from_staged_shards() {
    let (_dir, store) = tmp_store();
    let opts = AddOptions::default();
    // Unborn branch: doc-2/3 replaced by a later add, doc-5 removed.
    let first = add(&store, &ids(0..6), vecs(6, 2, 0.0), 2, &opts).unwrap();
    let second = add(&store, &ids(2..4), vecs(2, 2, 100.0), 2, &opts).unwrap();
    rm(&store, &["doc-000005"]).unwrap();
    let c1 = commit(&store, &at(1, "one")).unwrap();
    let (_, c) = head_commit(&store);
    assert!(c.shards.contains(&second.shards[0]), "no dead row: kept");
    assert!(!c.shards.contains(&first.shards[0]));
    let rewritten: Vec<_> = c
        .shards
        .iter()
        .filter(|s| **s != second.shards[0])
        .collect();
    let shard = Shard::open(&store, *rewritten[0]).unwrap();
    let ids_of = |s: &Shard| {
        (0..s.rows())
            .map(|i| s.ids().value(i).to_owned())
            .collect::<Vec<_>>()
    };
    assert_eq!(ids_of(&shard), ["doc-000000", "doc-000001", "doc-000004"]);
    let v = vectors(&store, c1).unwrap();
    assert_eq!(v.ids, ids(0..5));
    let mut want = vecs(6, 2, 0.0)[..10].to_vec();
    want[4..8].copy_from_slice(&vecs(2, 2, 100.0));
    assert_eq!(v.values, want);

    // The whole set again with only doc-000001 changed: the new shard holds that row alone.
    let mut again = want.clone();
    again[2] = -7.0;
    let third = add(&store, &ids(0..5), again.clone().into(), 2, &opts).unwrap();
    let c2 = commit(&store, &at(2, "two")).unwrap();
    let (_, c) = head_commit(&store);
    assert!(!c.shards.contains(&third.shards[0]));
    let fresh: Vec<_> = c
        .shards
        .iter()
        .filter(|s| !rewritten.contains(s) && **s != second.shards[0])
        .collect();
    let shard = Shard::open(&store, *fresh[0]).unwrap();
    assert_eq!(ids_of(&shard), ["doc-000001"]);
    assert_eq!(vectors(&store, c2).unwrap().values, again);
    let garbage = gc(&store, true).unwrap();
    for staged in [first.shards[0], third.shards[0]] {
        assert!(garbage.objects.iter().any(|((id, _), _)| *id == staged));
    }
}
