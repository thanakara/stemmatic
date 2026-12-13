use std::sync::Arc;

use arrow_array::{ArrayRef, RecordBatch, StringArray};
use stemmatic_core::table::Table;
use stemmatic_core::{
    AddOptions, Chunker, CommitOptions, Error, HashKind, Head, Lineage, LocalRemote, Model,
    NoProgress, ObjectId, PlanOptions, StagedCounts, StaleAll, Store, add_with_lineage, commit,
    plan, push, rm, status,
};

fn tmp_store() -> (tempfile::TempDir, Store) {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::init(dir.path()).unwrap();
    (dir, store)
}

fn model(name: &str, revision: Option<&str>) -> Model {
    Model {
        name: name.into(),
        revision: revision.map(Into::into),
    }
}

/// `n` chunks `doc-00..`, text `text-<i>`, all from one source document.
fn chunks(range: std::ops::Range<usize>) -> (Vec<String>, Vec<Lineage>) {
    range
        .map(|i| {
            (
                format!("doc-{i:02}"),
                Lineage {
                    text: Some(format!("text-{i}")),
                    source_hash: Some([7; 32]),
                    ..Lineage::default()
                },
            )
        })
        .unzip()
}

fn stage(store: &Store, ids: &[String], lineage: Vec<Lineage>) {
    let values: Vec<f32> = (0..ids.len()).flat_map(|i| [i as f32, 1.0]).collect();
    let opts = AddOptions {
        model: Some(model("m1", Some("r1"))),
        ..AddOptions::default()
    };
    add_with_lineage(store, ids, values.into(), 2, lineage, &opts).unwrap();
}

fn commit_with(store: &Store, t: u64, chunker: Option<&str>) -> ObjectId {
    let opts = CommitOptions {
        message: format!("c{t}"),
        created_at: Some(t),
        chunker: chunker.map(|fp| Chunker {
            fingerprint: fp.into(),
            config: Default::default(),
        }),
    };
    commit(store, &opts).unwrap()
}

fn names(ids: &[&str]) -> Vec<String> {
    ids.iter().map(|s| (*s).to_owned()).collect()
}

/// Exit criterion: after a source edit, `plan` lists exactly the changed chunks.
#[test]
fn plan_lists_exactly_the_changed_chunks() {
    let (_dir, store) = tmp_store();
    let (ids, lineage) = chunks(0..10);
    stage(&store, &ids, lineage);
    let c1 = commit_with(&store, 1, Some("fp-1"));

    // The source was edited: 3 chunks' text changed, 2 chunks are new, 1 disappeared.
    let (mut ids, mut lineage) = chunks(0..12);
    for i in [2, 5, 9] {
        lineage[i].text = Some(format!("edited-{i}"));
    }
    ids.remove(4);
    lineage.remove(4);
    let opts = PlanOptions {
        model: Some(model("m1", None)), // same name; no revision given: still the same model
        chunker_fp: Some("fp-1".into()),
    };
    let p = plan(&store, Some(c1), ids.clone(), lineage.clone(), &opts).unwrap();
    assert_eq!(p.commit, Some(c1));
    assert_eq!(p.stale, names(&["doc-02", "doc-05", "doc-09"]));
    assert_eq!(p.new, names(&["doc-10", "doc-11"]));
    assert_eq!(p.deleted, names(&["doc-04"]));
    assert_eq!((p.unchanged, p.all_stale), (6, None));

    // Re-embed exactly what the plan says; the next plan is clean.
    let redo: Vec<usize> = ids
        .iter()
        .enumerate()
        .filter(|(_, id)| p.stale.contains(id) || p.new.contains(id))
        .map(|(i, _)| i)
        .collect();
    stage(
        &store,
        &redo.iter().map(|&i| ids[i].clone()).collect::<Vec<_>>(),
        redo.iter().map(|&i| lineage[i].clone()).collect(),
    );
    rm(&store, &p.deleted).unwrap();
    let c2 = commit_with(&store, 2, Some("fp-1"));
    let again = plan(&store, Some(c2), ids, lineage, &opts).unwrap();
    assert!(again.new.is_empty() && again.stale.is_empty() && again.deleted.is_empty());
    assert_eq!(again.unchanged, 11);
}

#[test]
fn model_or_chunker_changes_make_everything_stale() {
    let (_dir, store) = tmp_store();
    let (ids, lineage) = chunks(0..4);
    stage(&store, &ids, lineage.clone());
    let c1 = commit_with(&store, 1, Some("fp-1"));
    let run = |opts: PlanOptions| plan(&store, Some(c1), ids.clone(), lineage.clone(), &opts);

    let p = run(PlanOptions {
        model: Some(model("m2", None)),
        ..PlanOptions::default()
    })
    .unwrap();
    assert_eq!((p.stale.len(), p.unchanged), (4, 0));
    assert!(matches!(p.all_stale, Some(StaleAll::Model { .. })));

    let p = run(PlanOptions {
        model: Some(model("m1", Some("r2"))),
        ..PlanOptions::default()
    })
    .unwrap();
    assert_eq!(p.stale.len(), 4, "a different revision of the same model");

    let p = run(PlanOptions {
        chunker_fp: Some("fp-2".into()),
        ..PlanOptions::default()
    })
    .unwrap();
    assert_eq!(
        p.all_stale,
        Some(StaleAll::Chunker {
            was: "fp-1".into(),
            now: "fp-2".into()
        })
    );
    assert_eq!(run(PlanOptions::default()).unwrap().unchanged, 4);
}

#[test]
fn hashes_known_on_one_side_only_are_stale() {
    let (_dir, store) = tmp_store();
    let (ids, mut lineage) = chunks(0..3);
    lineage[2] = Lineage::default(); // committed with no lineage at all
    stage(&store, &ids, lineage.clone());
    let c1 = commit_with(&store, 1, None);

    let mut now = lineage.clone();
    now[0].source_hash = Some([8; 32]); // the source document changed
    now[1].source_hash = None; //          source no longer known
    now[2].text = Some("text-2".into()); // text now known
    let p = plan(&store, Some(c1), ids.clone(), now, &PlanOptions::default()).unwrap();
    assert_eq!(p.stale, ids);

    // A pre-computed text hash equals hashing the text.
    let mut hashed = lineage.clone();
    hashed[0].text_hash = Some(*blake3::hash(b"text-0").as_bytes());
    hashed[0].text = None;
    let p = plan(
        &store,
        Some(c1),
        ids.clone(),
        hashed,
        &PlanOptions::default(),
    )
    .unwrap();
    assert_eq!(p.unchanged, 3);

    // A chunker fingerprint the commit never recorded can't prove anything changed.
    let opts = PlanOptions {
        chunker_fp: Some("fp-new".into()),
        ..PlanOptions::default()
    };
    assert_eq!(
        plan(&store, Some(c1), ids, lineage, &opts)
            .unwrap()
            .unchanged,
        3
    );
}

/// An input that lacks a hash kind the commit records makes every kept chunk stale (the safe
/// rule), and `all_stale` names the missing kind.
#[test]
fn a_missing_hash_kind_is_named() {
    let (_dir, store) = tmp_store();
    let (ids, lineage) = chunks(0..4); // text and source_hash
    stage(&store, &ids, lineage.clone());
    let c1 = commit_with(&store, 1, None);
    let run = |l: Vec<Lineage>| plan(&store, Some(c1), ids.clone(), l, &PlanOptions::default());

    let no_source: Vec<Lineage> = lineage
        .iter()
        .map(|l| Lineage {
            source_hash: None,
            ..l.clone()
        })
        .collect();
    let p = run(no_source.clone()).unwrap();
    assert_eq!((p.stale.len(), p.unchanged), (4, 0));
    assert_eq!(p.all_stale, Some(StaleAll::MissingHash(HashKind::Source)));
    assert_eq!(HashKind::Source.name(), "source_hash");

    let no_text: Vec<Lineage> = lineage
        .iter()
        .map(|l| Lineage {
            text: None,
            ..l.clone()
        })
        .collect();
    let p = run(no_text).unwrap();
    assert_eq!(p.all_stale, Some(StaleAll::MissingHash(HashKind::Text)));

    // One row keeping its source hash: the kind isn't missing, so no blanket reason.
    let mut partly = no_source;
    partly[0].source_hash = lineage[0].source_hash;
    let p = run(partly).unwrap();
    assert_eq!((p.stale.len(), p.unchanged, p.all_stale), (3, 1, None));
}

/// The other direction: the commit was added without lineage, the input has text, so every
/// kept chunk is stale and `all_stale` says the commit records no `text_hash`.
#[test]
fn a_hash_kind_the_commit_lacks_is_named() {
    let (_dir, store) = tmp_store();
    let (ids, lineage) = chunks(0..4);
    stage(&store, &ids, Vec::new());
    let c1 = commit_with(&store, 1, None);
    let text_only: Vec<Lineage> = lineage
        .into_iter()
        .map(|l| Lineage {
            source_hash: None,
            ..l
        })
        .collect();
    let p = plan(&store, Some(c1), ids, text_only, &PlanOptions::default()).unwrap();
    assert_eq!((p.stale.len(), p.unchanged), (4, 0));
    assert_eq!(p.all_stale, Some(StaleAll::Unrecorded(HashKind::Text)));
}

#[test]
fn plan_edge_cases() {
    let (_dir, store) = tmp_store();
    let (ids, lineage) = chunks(0..3);
    let p = plan(
        &store,
        None,
        ids.clone(),
        Vec::new(),
        &PlanOptions::default(),
    )
    .unwrap();
    assert_eq!((p.new, p.commit), (ids.clone(), None));

    let dup = vec!["a".to_owned(), "a".to_owned()];
    let err = plan(&store, None, dup, Vec::new(), &PlanOptions::default()).unwrap_err();
    assert!(matches!(err, Error::DuplicateId(_)), "{err:?}");
    let err = plan(
        &store,
        None,
        ids,
        lineage[..1].to_vec(),
        &PlanOptions::default(),
    )
    .unwrap_err();
    assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
}

#[test]
fn chunk_tables_need_no_vector_column() {
    let dir = tempfile::tempdir().unwrap();
    let schema = Arc::new(arrow_schema::Schema::new(vec![
        arrow_schema::Field::new("id", arrow_schema::DataType::Utf8, false),
        arrow_schema::Field::new("text", arrow_schema::DataType::Utf8, true),
    ]));
    let cols: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from(vec!["a", "b"])),
        Arc::new(StringArray::from(vec![Some("alpha"), None])),
    ];
    let batch = RecordBatch::try_new(schema.clone(), cols).unwrap();
    let path = dir.path().join("chunks.arrow");
    let mut w =
        arrow_ipc::writer::FileWriter::try_new(std::fs::File::create(&path).unwrap(), &schema)
            .unwrap();
    w.write(&batch).unwrap();
    w.finish().unwrap();

    let t = Table::read_chunks(&path).unwrap();
    assert_eq!((t.ids, t.dims), (vec!["a".into(), "b".into()], 0));
    assert_eq!(t.lineage[0].text.as_deref(), Some("alpha"));
    let err = Table::read(&path).unwrap_err().to_string();
    assert!(err.contains("missing a `vector`"), "{err}");
}

#[test]
fn status_counts_staged_changes_and_upstreams() {
    let (dir, store) = tmp_store();
    let s = status(&store).unwrap();
    assert_eq!((s.head, s.commit), (Head::Branch("main".into()), None));
    let (ids, lineage) = chunks(0..6);
    stage(&store, &ids, lineage);
    let s = status(&store).unwrap();
    assert_eq!(
        s.staged,
        StagedCounts {
            new: 6,
            ..StagedCounts::default()
        }
    );
    assert_eq!(s.space.unwrap().dims, 2);
    let c1 = commit_with(&store, 1, None);
    assert!(status(&store).unwrap().staged.is_empty());

    // Two existing, one new, two deleted (one of them unknown to HEAD: no change).
    let (ids, lineage) = chunks(4..7);
    stage(&store, &ids, lineage);
    rm(&store, &["doc-00", "nope"]).unwrap();
    let want = StagedCounts {
        new: 1,
        existing: 2,
        deleted: 1,
    };
    assert_eq!(status(&store).unwrap().staged, want);

    // As a snapshot, every HEAD row not staged again goes.
    let (ids, lineage) = chunks(0..2);
    stage(&store, &ids, lineage.clone());
    let opts = AddOptions {
        model: Some(model("m1", Some("r1"))),
        snapshot: true,
        ..AddOptions::default()
    };
    add_with_lineage(&store, &ids, vec![0.0; 4].into(), 2, lineage, &opts).unwrap();
    let s = status(&store).unwrap();
    assert!(s.snapshot);
    // Staged: doc-00, doc-01 (existing), doc-04..06 (2 kept + 1 new); 6 - 4 kept = 2 deleted.
    assert_eq!(
        s.staged,
        StagedCounts {
            new: 1,
            existing: 4,
            deleted: 2,
        }
    );

    // Upstream: ahead after a local commit, then even after a push.
    store
        .add_remote("origin", dir.path().join("origin").to_str().unwrap())
        .unwrap();
    let remote = LocalRemote::new(dir.path().join("origin"));
    push(&store, "origin", &remote, "main", false, &NoProgress).unwrap();
    commit_with(&store, 2, None);
    let up = &status(&store).unwrap().upstreams;
    assert_eq!(
        (up.len(), up[0].commit, up[0].ahead, up[0].behind),
        (1, c1, 1, 0)
    );
    push(&store, "origin", &remote, "main", false, &NoProgress).unwrap();
    let up = &status(&store).unwrap().upstreams[0];
    assert_eq!((up.ahead, up.behind), (0, 0));
}

/// `status` decodes only the segments staged ids fall in; check it across many segments.
#[test]
fn status_across_segments() {
    let (_dir, store) = tmp_store();
    let ids: Vec<String> = (0..150_000).map(|i| format!("doc-{:06}", i * 2)).collect();
    let values: Vec<f32> = vec![1.0; ids.len() * 2];
    stemmatic_core::add(&store, &ids, values.into(), 2, &AddOptions::default()).unwrap();
    let c = stemmatic_core::Commit::read(&store, commit_with(&store, 1, None)).unwrap();
    assert!(c.manifest.len() > 1);

    // Existing ids at both ends and at segment starts, plus odd (missing) ids between them.
    let mut existing: Vec<String> = c.manifest.iter().map(|e| e.first.clone()).collect();
    existing.extend([
        "doc-000000".into(),
        "doc-299998".into(),
        "doc-150000".into(),
    ]);
    existing.sort();
    existing.dedup();
    let missing = ["a", "doc-000001", "doc-150001", "doc-299999", "zzz"].map(String::from);
    let staged: Vec<String> = existing.iter().chain(&missing).cloned().collect();
    let values: Vec<f32> = vec![2.0; staged.len() * 2];
    stemmatic_core::add(&store, &staged, values.into(), 2, &AddOptions::default()).unwrap();
    let s = status(&store).unwrap().staged;
    assert_eq!(
        (s.existing, s.new, s.deleted),
        (existing.len(), missing.len(), 0)
    );
}
