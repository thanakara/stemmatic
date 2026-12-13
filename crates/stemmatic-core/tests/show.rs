use arrow_buffer::ScalarBuffer;
use stemmatic_core::{
    AddOptions, ChangeKind, Commit, CommitOptions, Lineage, ObjectId, Store, add, add_with_lineage,
    chunk_history, commit, record_vector, rm,
};

fn tmp_store() -> (tempfile::TempDir, Store) {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::init(dir.path()).unwrap();
    (dir, store)
}

fn commit_at(store: &Store, t: u64) -> ObjectId {
    let opts = CommitOptions {
        message: format!("c{t}"),
        created_at: Some(t),
        ..CommitOptions::default()
    };
    commit(store, &opts).unwrap()
}

/// Stage `(id, vector x, text)` rows; vectors are `[x, 0]`.
fn stage(store: &Store, rows: &[(&str, f32, &str)]) {
    let ids: Vec<&str> = rows.iter().map(|r| r.0).collect();
    let values: Vec<f32> = rows.iter().flat_map(|r| [r.1, 0.0]).collect();
    let lineage = rows
        .iter()
        .map(|r| Lineage {
            text: Some(r.2.into()),
            ..Lineage::default()
        })
        .collect();
    let opts = AddOptions::default();
    add_with_lineage(store, &ids, values.into(), 2, lineage, &opts).unwrap();
}

#[test]
fn lookup_decodes_the_right_segment() {
    let (_dir, store) = tmp_store();
    let ids: Vec<String> = (0..150_000).map(|i| format!("doc-{i:06}")).collect();
    let values: Vec<f32> = (0..150_000).flat_map(|i| [i as f32, 1.0]).collect();
    add(
        &store,
        &ids,
        ScalarBuffer::from(values),
        2,
        &AddOptions::default(),
    )
    .unwrap();
    let c1 = commit_at(&store, 1);
    let c = Commit::read(&store, c1).unwrap();
    assert!(c.manifest.len() > 1, "test needs several segments");

    let firsts: Vec<&str> = c.manifest.iter().map(|e| e.first.as_str()).collect();
    for id in ["doc-000000", "doc-149999", "doc-077777"]
        .into_iter()
        .chain(firsts.iter().copied())
    {
        let r = c.lookup(&store, id).unwrap().expect(id);
        assert_eq!(r.chunk_id, id);
        let n: f32 = id[4..].parse().unwrap();
        assert_eq!(record_vector(&store, &r).unwrap(), vec![n, 1.0]);
    }
    for missing in ["a", "doc-0", "doc-077777x", "zzz"] {
        assert!(c.lookup(&store, missing).unwrap().is_none(), "{missing}");
    }

    // Re-embed one chunk: only its segment is rewritten, and history sees exactly that.
    add(
        &store,
        &["doc-077777"],
        ScalarBuffer::from(vec![-1.0, 1.0]),
        2,
        &AddOptions::default(),
    )
    .unwrap();
    let c2 = commit_at(&store, 2);
    let kinds = |id: &str| -> Vec<(ObjectId, ChangeKind)> {
        let h = chunk_history(&store, id, c2).unwrap();
        h.into_iter().map(|ch| (ch.commit, ch.kind)).collect()
    };
    let vector_changed = ChangeKind::Modified {
        vector: true,
        text: false,
        source: false,
    };
    assert_eq!(
        kinds("doc-077777"),
        vec![(c2, vector_changed), (c1, ChangeKind::Added)]
    );
    assert_eq!(kinds("doc-000000"), vec![(c1, ChangeKind::Added)]);
    assert_eq!(kinds("doc-149999"), vec![(c1, ChangeKind::Added)]);
}

#[test]
fn history_reports_real_changes_only() {
    let (_dir, store) = tmp_store();
    stage(
        &store,
        &[("a", 1.0, "alpha"), ("b", 2.0, "beta"), ("c", 3.0, "gamma")],
    );
    let c1 = commit_at(&store, 1);
    stage(&store, &[("b", 2.5, "beta")]); // vector changed
    let c2 = commit_at(&store, 2);
    // `a` staged again unchanged (new shard, same bytes); `c` gets new text, same vector.
    stage(&store, &[("a", 1.0, "alpha"), ("c", 3.0, "gamma v2")]);
    let c3 = commit_at(&store, 3);
    rm(&store, &["a"]).unwrap();
    let c4 = commit_at(&store, 4);
    stage(&store, &[("a", 9.0, "alpha")]);
    let c5 = commit_at(&store, 5);

    let summary = |id: &str| -> Vec<(ObjectId, ChangeKind)> {
        chunk_history(&store, id, c5)
            .unwrap()
            .into_iter()
            .map(|ch| (ch.commit, ch.kind))
            .collect()
    };
    let modified = |vector, text| ChangeKind::Modified {
        vector,
        text,
        source: false,
    };
    assert_eq!(
        summary("a"),
        vec![
            (c5, ChangeKind::Added),
            (c4, ChangeKind::Deleted),
            (c1, ChangeKind::Added)
        ]
    );
    assert_eq!(
        summary("b"),
        vec![(c2, modified(true, false)), (c1, ChangeKind::Added)]
    );
    assert_eq!(
        summary("c"),
        vec![(c3, modified(false, true)), (c1, ChangeKind::Added)]
    );
    assert!(summary("nope").is_empty());

    // The record is the state after each change, and history can start at any commit.
    let b = chunk_history(&store, "b", c2).unwrap();
    let rec = b[0].record.as_ref().unwrap();
    assert_eq!(record_vector(&store, rec).unwrap(), vec![2.5, 0.0]);
    assert_eq!(rec.text_hash, Some(*blake3::hash(b"beta").as_bytes()));
    assert!(rec.text.is_none(), "text isn't stored by default");
    assert_eq!(chunk_history(&store, "a", c4).unwrap()[0].record, None);
}

/// Storing the text (`store_text`) on one side only isn't a text change: history compares
/// `text_hash`, the same rule `plan` uses.
#[test]
fn stored_text_alone_is_not_a_text_change() {
    let (_dir, store) = tmp_store();
    stage(&store, &[("a", 1.0, "alpha"), ("b", 2.0, "beta")]);
    commit_at(&store, 1);
    let keep_text = AddOptions {
        store_text: true,
        ..AddOptions::default()
    };
    let lineage = ["alpha", "BETA"]
        .map(|t| Lineage {
            text: Some(t.into()),
            ..Lineage::default()
        })
        .to_vec();
    add_with_lineage(
        &store,
        &["a", "b"],
        vec![1.0, 0.0, 2.0, 0.0].into(),
        2,
        lineage,
        &keep_text,
    )
    .unwrap();
    let c2 = commit_at(&store, 2);

    let a = chunk_history(&store, "a", c2).unwrap();
    assert_eq!(a.len(), 1, "only the add: {a:?}");
    assert_eq!(a[0].kind, ChangeKind::Added);
    let b = chunk_history(&store, "b", c2).unwrap();
    assert_eq!(
        b[0].kind,
        ChangeKind::Modified {
            vector: false,
            text: true,
            source: false
        }
    );
}
