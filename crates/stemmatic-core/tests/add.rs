use std::path::Path;

use arrow_buffer::ScalarBuffer;
use stemmatic_core::ingest::{Ids, MatrixFile};
use stemmatic_core::{
    AddOptions, Commit, CommitOptions, Error, Index, Model, Shard, Space, Store, add, add_matrix,
    commit, reset, rm, shard,
};

mod common;
use common::tmp_store;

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
    let opts = AddOptions::default();
    add(&store, &ids(0..2), vecs(2, 4, 0.0), 4, &opts).unwrap();
    // Unborn branch: the existing space is the staged one.
    let wider = add(&store, &ids(2..3), vecs(1, 8, 0.0), 8, &opts).unwrap_err();
    assert_eq!(
        wider.to_string(),
        "embedding space mismatch: staged vectors are 4-d"
    );
    // The model can't change under staged vectors either.
    let err = common::try_configure(&store, "other/model@r2").unwrap_err();
    assert_eq!(
        err.to_string(),
        "embedding space mismatch: staged vectors are model test/model@r1"
    );
}

/// `rows` unit-length vectors of `dims` (a 1 moving along the axes).
fn unit_rows(rows: usize, dims: usize) -> ScalarBuffer<f32> {
    (0..rows * dims)
        .map(|i| f32::from(u8::from(i % dims == (i / dims) % dims)))
        .collect::<Vec<_>>()
        .into()
}

fn staged_space(store: &Store) -> Option<Space> {
    Index::load(store).unwrap().space
}

#[test]
fn the_model_comes_from_the_branch_config() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::init(dir.path()).unwrap();
    let opts = AddOptions::default();
    // kben's orphan add with no model: refused before anything is written.
    let err = add(&store, &ids(0..2), vecs(2, 4, 0.0), 4, &opts).unwrap_err();
    assert!(
        matches!(err, Error::NoModel(ref b) if b == "main"),
        "{err:?}"
    );
    assert_eq!(err.to_string(), r#"branch "main" has no model configured"#);
    let objects = store.root().join("objects");
    assert!(std::fs::read_dir(&objects).unwrap().next().is_none());

    common::configure(&store, common::MODEL);
    add(&store, &ids(0..2), vecs(2, 4, 0.0), 4, &opts).unwrap();
    let space = staged_space(&store).unwrap();
    assert_eq!(space.model, Some(Model::parse(common::MODEL)));
    let c1 = CommitOptions {
        message: "c1".into(),
        created_at: None,
    };
    commit(&store, &c1).unwrap();

    // A config that disagrees with the branch's commits (edited by hand) is refused.
    let config = store.root().join("config.toml");
    let text = std::fs::read_to_string(&config).unwrap();
    std::fs::write(&config, text.replace(common::MODEL, "other/model@r2")).unwrap();
    let err = add(&store, &ids(2..3), vecs(1, 4, 0.0), 4, &opts).unwrap_err();
    assert_eq!(
        err.to_string(),
        "embedding space mismatch: branch main is model test/model@r1, \
         config.toml says model other/model@r2"
    );

    // Detached HEAD: no branch, so no model.
    std::fs::write(&config, text).unwrap();
    let c1 = stemmatic_core::resolve(&store, "HEAD").unwrap();
    stemmatic_core::checkout(&store, &c1.to_hex(), false, false).unwrap();
    let err = add(&store, &ids(2..3), vecs(1, 4, 0.0), 4, &opts).unwrap_err();
    assert!(matches!(err, Error::DetachedHead), "{err:?}");
}

#[test]
fn normalization_is_detected_from_the_rows() {
    let opts = AddOptions::default();
    // Every row unit length: normalized.
    let (_dir, store) = tmp_store();
    add(&store, &ids(0..5), unit_rows(5, 4), 4, &opts).unwrap();
    assert!(staged_space(&store).unwrap().normalized);

    // A few rows near length 1 by chance don't make a set normalized.
    let (_dir, store) = tmp_store();
    let mut values = vecs(4, 2, 3.0).to_vec();
    values[..2].copy_from_slice(&[0.6, 0.8]);
    add(&store, &ids(0..4), values.into(), 2, &opts).unwrap();
    assert!(!staged_space(&store).unwrap().normalized);

    // Most but not all: refused, and nothing is staged.
    let (_dir, store) = tmp_store();
    let mut values = unit_rows(4, 2).to_vec();
    values[6..].copy_from_slice(&[3.0, 4.0]);
    let err = add(&store, &ids(0..4), values.into(), 2, &opts).unwrap_err();
    assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
    assert_eq!(
        err.to_string(),
        "invalid input: 3 of 4 vectors have unit length"
    );
    assert!(!store.root().join("index").exists());
}

/// A normalized branch takes unit rows only; one that isn't takes any rows. On an unborn
/// branch the staging is normalized while every staged row is unit length.
#[test]
fn normalization_follows_the_branch() {
    let opts = AddOptions::default();
    let patch = AddOptions {
        patch: true,
        ..AddOptions::default()
    };
    let c = CommitOptions {
        message: "c".into(),
        created_at: None,
    };
    let committed = |store: &Store| {
        let tip = stemmatic_core::resolve(store, "HEAD").unwrap();
        Commit::read(store, tip).unwrap().space.space.normalized
    };

    // A branch that isn't normalized: rows unit length by chance go in, patch or whole set.
    let (_dir, store) = tmp_store();
    add(&store, &ids(0..2), vecs(2, 4, 0.0), 4, &opts).unwrap();
    commit(&store, &c).unwrap();
    add(&store, &ids(1..3), unit_rows(2, 4), 4, &patch).unwrap();
    assert!(!staged_space(&store).unwrap().normalized);
    commit(&store, &c).unwrap();
    assert!(!committed(&store));
    add(&store, &ids(0..3), unit_rows(3, 4), 4, &opts).unwrap();
    commit(&store, &c).unwrap();
    assert!(!committed(&store));
    // Still refused there: most but not all rows unit length.
    let mut values = unit_rows(4, 4).to_vec();
    values[12] = 3.0;
    let err = add(&store, &ids(0..4), values.into(), 4, &patch).unwrap_err();
    assert_eq!(
        err.to_string(),
        "invalid input: 3 of 4 vectors have unit length"
    );

    // Unborn: a non-unit add turns a normalized staging "not normalized"; a unit add then
    // leaves it so while the non-unit rows stay staged.
    let (_dir, store) = tmp_store();
    add(&store, &ids(0..2), unit_rows(2, 4), 4, &opts).unwrap();
    assert!(staged_space(&store).unwrap().normalized);
    add(&store, &ids(2..3), vecs(1, 4, 0.0), 4, &opts).unwrap();
    assert!(!staged_space(&store).unwrap().normalized);
    add(&store, &ids(3..4), unit_rows(1, 4), 4, &patch).unwrap();
    assert!(!staged_space(&store).unwrap().normalized);
    // Replacing the non-unit row leaves only unit rows staged: normalized again.
    add(&store, &ids(2..3), unit_rows(1, 4), 4, &opts).unwrap();
    assert!(staged_space(&store).unwrap().normalized);
    commit(&store, &c).unwrap();
    assert!(committed(&store));

    // Unborn, a non-unit file re-added normalized under the same ids: normalized.
    let (_dir, store) = tmp_store();
    add(&store, &ids(0..3), vecs(3, 4, 1.0), 4, &opts).unwrap();
    add(&store, &ids(0..3), unit_rows(3, 4), 4, &opts).unwrap();
    assert!(staged_space(&store).unwrap().normalized);
}

/// add, rm and plan refuse the same ids: empty, with a line break, or starting with a BOM
/// (an ids file would lose it on the way back in), and duplicates.
#[test]
fn add_rm_and_plan_check_ids_alike() {
    let (_dir, store) = tmp_store();
    let opts = AddOptions::default();
    add(&store, &ids(0..2), vecs(2, 2, 0.0), 2, &opts).unwrap();
    commit(
        &store,
        &CommitOptions {
            message: "c".into(),
            created_at: None,
        },
    )
    .unwrap();
    let head = Some(stemmatic_core::resolve(&store, "HEAD").unwrap());
    for (bad, message) in [
        ("", "invalid input: empty chunk id"),
        (
            "a\nb",
            r#"invalid input: chunk id "a\nb" contains a line break"#,
        ),
        (
            "a\rb",
            r#"invalid input: chunk id "a\rb" contains a line break"#,
        ),
        (
            "\u{feff}a",
            r#"invalid input: chunk id "\u{feff}a" starts with U+FEFF"#,
        ),
    ] {
        let two = || vec!["ok".to_owned(), bad.to_owned()];
        let errs = [
            add(&store, &two(), vecs(2, 2, 0.0), 2, &opts).unwrap_err(),
            rm(&store, &two()).unwrap_err(),
            stemmatic_core::plan(&store, head, two(), Vec::new()).unwrap_err(),
        ];
        for err in errs {
            assert_eq!(err.to_string(), message);
        }
    }
    let twice = || vec!["x".to_owned(), "x".to_owned()];
    assert!(matches!(rm(&store, &twice()), Err(Error::DuplicateId(_))));
    let err = stemmatic_core::plan(&store, head, twice(), Vec::new()).unwrap_err();
    assert!(matches!(err, Error::DuplicateId(_)), "{err:?}");
    assert!(!store.root().join("index").exists());
}

/// A thread count far above the shard count costs nothing (B2: it used to spawn them all).
#[test]
fn huge_thread_counts_start_a_writer_per_shard() {
    let (_dir, store) = tmp_store();
    let opts = AddOptions {
        threads: 1_000_000,
        ..small_shards(2)
    };
    let report = add(&store, &ids(0..5), vecs(5, 2, 0.0), 2, &opts).unwrap();
    assert_eq!(report.shards.len(), 3);
}

#[test]
fn nan_and_infinity_are_refused() {
    let (_dir, store) = tmp_store();
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut values = vecs(3, 2, 0.0).to_vec();
        values[3] = bad;
        let err = add(&store, &ids(0..3), values.into(), 2, &AddOptions::default()).unwrap_err();
        assert_eq!(
            err.to_string(),
            r#"invalid input: vector "doc-001" has a NaN or infinite value"#
        );
    }
    assert!(!store.root().join("index").exists());
    // Large finite values are fine: the norm is summed in f64.
    let big = vec![f32::MAX, f32::MAX];
    add(&store, &["big"], big.into(), 2, &AddOptions::default()).unwrap();
    assert_eq!(Index::load(&store).unwrap().entries().len(), 1);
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
fn patch_flag_and_index_persist() {
    let (dir, store) = tmp_store();
    let opts = AddOptions {
        patch: true,
        ..AddOptions::default()
    };
    add(&store, &ids(0..2), vecs(2, 2, 0.0), 2, &opts).unwrap();
    let reopened = Store::open(dir.path()).unwrap();
    let index = Index::load(&reopened).unwrap();
    assert!(index.patch);
    assert_eq!(index.entries().len(), 2);
}

#[test]
fn whole_set_and_patch_dont_mix_once_the_branch_has_commits() {
    let (_dir, store) = tmp_store();
    let patch = AddOptions {
        patch: true,
        ..AddOptions::default()
    };
    let whole = AddOptions::default();
    add(&store, &ids(0..4), vecs(4, 2, 0.0), 2, &whole).unwrap();
    let one = CommitOptions {
        message: "one".into(),
        created_at: Some(1),
    };
    commit(&store, &one).unwrap();
    let mixed = |r: Result<_, Error>, want: &str| match r {
        Err(Error::MixedStaging(m)) => assert_eq!(m, want),
        other => panic!("{other:?}"),
    };

    // A whole set staged: a patch add and rm are refused, the index untouched.
    add(&store, &ids(0..3), vecs(3, 2, 0.0), 2, &whole).unwrap();
    mixed(
        add(&store, &ids(3..4), vecs(1, 2, 0.5), 2, &patch).map(|_| ()),
        "staged changes are a whole set; this add is a patch",
    );
    mixed(
        rm(&store, &ids(1..2)).map(|_| ()),
        "staged changes are a whole set; rm is a patch",
    );
    let index = Index::load(&store).unwrap();
    assert!(!index.patch);
    assert_eq!(index.entries().len(), 3);
    assert!(index.entries().iter().all(|e| e.location.is_some()));
    // Another whole-set add joins it.
    add(&store, &ids(5..6), vecs(1, 2, 0.5), 2, &whole).unwrap();

    // A stray rm before a whole-set add: refused.
    Index::default().save(&store).unwrap();
    rm(&store, &ids(1..2)).unwrap();
    mixed(
        add(&store, &ids(0..4), vecs(4, 2, 0.0), 2, &whole).map(|_| ()),
        "staged changes are a patch; this add is a whole set",
    );
    add(&store, &ids(3..4), vecs(1, 2, 0.5), 2, &patch).unwrap();
    assert!(Index::load(&store).unwrap().patch);
}

#[test]
fn reset_discards_staged_changes_and_keeps_head() {
    let (_dir, store) = tmp_store();
    add(
        &store,
        &ids(0..4),
        vecs(4, 2, 0.0),
        2,
        &AddOptions::default(),
    )
    .unwrap();
    let one = CommitOptions {
        message: "one".into(),
        created_at: Some(1),
    };
    let c1 = commit(&store, &one).unwrap();
    assert!(!reset(&store).unwrap());

    // A forgotten --patch: the whole set refuses the patch add until it is reset.
    add(
        &store,
        &ids(0..1),
        vecs(1, 2, 0.5),
        2,
        &AddOptions::default(),
    )
    .unwrap();
    let patch = AddOptions {
        patch: true,
        ..AddOptions::default()
    };
    assert!(add(&store, &ids(1..2), vecs(1, 2, 0.5), 2, &patch).is_err());
    assert!(reset(&store).unwrap());
    assert!(Index::load(&store).unwrap().is_empty());
    assert_eq!(store.read_ref("main").unwrap(), Some(c1));
    add(&store, &ids(1..2), vecs(1, 2, 0.5), 2, &patch).unwrap();

    // An unreadable index goes too.
    std::fs::write(store.root().join("index"), b"not arrow").unwrap();
    assert!(Index::load(&store).is_err());
    assert!(reset(&store).unwrap());
    assert!(Index::load(&store).unwrap().is_empty());
}

/// An index that is a valid Arrow file with stemmatic's metadata but the wrong columns, or
/// rows a commit can't use, is a CorruptError naming `.stem/index`: no panic, no bad commit.
#[test]
fn damaged_index_is_corrupt_not_a_panic() {
    use std::sync::Arc;

    use arrow_array::{
        ArrayRef, BinaryArray, FixedSizeBinaryArray, Int32Array, RecordBatch, StringArray,
        UInt32Array,
    };
    use arrow_ipc::reader::FileReader;
    use arrow_ipc::writer::FileWriter;
    use arrow_schema::{Field, Schema};

    let (_dir, store) = tmp_store();
    add(
        &store,
        &ids(0..2),
        vecs(2, 2, 0.5),
        2,
        &AddOptions::default(),
    )
    .unwrap();
    let path = store.root().join("index");
    let real = std::fs::read(&path).unwrap();
    let meta = FileReader::try_new(std::io::Cursor::new(&real), None)
        .unwrap()
        .schema()
        .metadata()
        .clone();
    let write = |cols: Vec<(&str, ArrayRef)>| {
        let fields: Vec<Field> = cols
            .iter()
            .map(|(name, a)| Field::new(*name, a.data_type().clone(), true))
            .collect();
        let schema = Arc::new(Schema::new(fields).with_metadata(meta.clone()));
        let batch =
            RecordBatch::try_new(schema.clone(), cols.into_iter().map(|(_, a)| a).collect())
                .unwrap();
        let mut bytes = Vec::new();
        let mut w = FileWriter::try_new(&mut bytes, &schema).unwrap();
        w.write(&batch).unwrap();
        w.finish().unwrap();
        drop(w);
        std::fs::write(&path, bytes).unwrap();
    };
    let shard = |width: usize| -> ArrayRef {
        let v = vec![0u8; width];
        Arc::new(FixedSizeBinaryArray::try_from_iter([&v, &v].into_iter()).unwrap())
    };
    let strs = |v: [Option<&str>; 2]| -> ArrayRef { Arc::new(StringArray::from(v.to_vec())) };
    let rows = |v: [Option<u32>; 2]| -> ArrayRef { Arc::new(UInt32Array::from(v.to_vec())) };
    let hashes =
        |len: usize| -> ArrayRef { Arc::new(BinaryArray::from_iter([Some(vec![1u8; len]), None])) };
    let index = |id: ArrayRef, sh: ArrayRef, row: ArrayRef, text_hash: ArrayRef| {
        vec![
            ("chunk_id", id),
            ("shard", sh),
            ("row", row),
            ("text_hash", text_hash),
            ("source_hash", hashes(32)),
            ("text", strs([None, None])),
        ]
    };
    let ab = || strs([Some("a"), Some("b")]);
    let rows01 = || rows([Some(0), Some(1)]);

    // The control: a well-formed index of the same shape loads.
    write(index(ab(), shard(32), rows01(), hashes(32)));
    assert_eq!(Index::load(&store).unwrap().entries().len(), 2);

    let damaged: Vec<(&str, Vec<(&str, ArrayRef)>)> = vec![
        (
            "chunk_id is int32",
            index(
                Arc::new(Int32Array::from(vec![1, 2])),
                shard(32),
                rows01(),
                hashes(32),
            ),
        ),
        (
            "shard is 16 bytes",
            index(ab(), shard(16), rows01(), hashes(32)),
        ),
        (
            "only two columns",
            vec![("chunk_id", ab()), ("shard", shard(32))],
        ),
        (
            "ids not sorted",
            index(
                strs([Some("b"), Some("a")]),
                shard(32),
                rows01(),
                hashes(32),
            ),
        ),
        (
            "duplicate ids",
            index(
                strs([Some("a"), Some("a")]),
                shard(32),
                rows01(),
                hashes(32),
            ),
        ),
        (
            "null chunk_id",
            index(strs([Some("a"), None]), shard(32), rows01(), hashes(32)),
        ),
        (
            "shard without a row",
            index(ab(), shard(32), rows([Some(0), None]), hashes(32)),
        ),
        (
            "16-byte text_hash",
            index(ab(), shard(32), rows01(), hashes(16)),
        ),
    ];
    for (name, cols) in damaged {
        write(cols);
        let err = Index::load(&store).unwrap_err();
        assert!(
            matches!(&err, Error::Corrupt { path: p, .. } if *p == path),
            "{name}: {err}"
        );
        let opts = CommitOptions {
            message: "m".into(),
            created_at: Some(1),
        };
        assert!(
            matches!(commit(&store, &opts), Err(Error::Corrupt { .. })),
            "{name}"
        );
    }
    assert!(reset(&store).unwrap());
}

#[test]
fn whole_set_and_patch_mix_on_an_unborn_branch() {
    let (_dir, store) = tmp_store();
    let patch = AddOptions {
        patch: true,
        ..AddOptions::default()
    };
    add(
        &store,
        &ids(0..3),
        vecs(3, 2, 0.0),
        2,
        &AddOptions::default(),
    )
    .unwrap();
    rm(&store, &ids(2..3)).unwrap();
    add(&store, &ids(3..4), vecs(1, 2, 0.5), 2, &patch).unwrap();
    // The first change decides how status names it.
    assert!(!Index::load(&store).unwrap().patch);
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
