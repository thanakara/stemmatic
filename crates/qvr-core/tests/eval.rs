use qvr_core::commit::CommitSpace;
use qvr_core::{Error, EvalQuery, EvalSet, Model, Space, Store, eval};

fn space(model: &str, dims: usize) -> CommitSpace {
    let model = Model {
        name: model.into(),
        revision: None,
    };
    CommitSpace::from(Space::f32(dims, Some(model), true))
}

/// Two queries in two spaces (3 and 2 dims); values that need every bit of an f32.
fn sample() -> (EvalSet, CommitSpace, CommitSpace) {
    let (a, b) = (space("model-a", 3), space("model-b", 2));
    let set = EvalSet {
        name: "faq".into(),
        k: 5,
        queries: vec![
            EvalQuery {
                id: "q1".into(),
                text: Some("how do I reset my password?".into()),
            },
            EvalQuery {
                id: "q2".into(),
                text: None,
            },
        ],
        vectors: [
            (
                a.fingerprint.clone(),
                vec![
                    vec![0.1, 1.0 / 3.0, -2.5e-7],
                    vec![f32::MAX, f32::MIN_POSITIVE, 0.0],
                ],
            ),
            (b.fingerprint.clone(), vec![vec![1.0, 0.0], vec![0.0, 1.0]]),
        ]
        .into(),
    };
    (set, a, b)
}

fn invalid(set: &EvalSet) -> String {
    match set.validate() {
        Err(Error::InvalidInput(m)) => m,
        other => panic!("expected InvalidInput, got {other:?}"),
    }
}

#[test]
fn save_load_round_trip() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::init(dir.path()).unwrap();
    assert!(eval::list(&store).unwrap().is_empty(), "no evals/ yet");

    let (set, a, b) = sample();
    let path = eval::save(&store, &set, false).unwrap();
    assert_eq!(path, store.root().join("evals/faq.json"));
    let json = std::fs::read_to_string(&path).unwrap();
    assert!(!json.contains("\"text\":null"), "absent text is left out");

    // By name, and by path; floats come back bit for bit.
    assert_eq!(eval::load(&store, "faq").unwrap(), set);
    assert_eq!(eval::load(&store, path.to_str().unwrap()).unwrap(), set);
    assert_eq!(eval::list(&store).unwrap(), ["faq"]);

    let qa = set.vectors_for(&a).unwrap();
    assert_eq!(qa.len(), 6);
    assert_eq!(qa[..3], set.vectors[&a.fingerprint][0][..]);
    assert_eq!(set.vectors_for(&b).unwrap(), [1.0, 0.0, 0.0, 1.0]);

    // Replacing needs force.
    let mut other = set.clone();
    other.k = 1;
    assert!(matches!(
        eval::save(&store, &other, false),
        Err(Error::EvalExists(n)) if n == "faq"
    ));
    eval::save(&store, &other, true).unwrap();
    assert_eq!(eval::load(&store, "faq").unwrap().k, 1);

    let mut second = set.clone();
    second.name = "a-2.v1_x".into();
    eval::save(&store, &second, false).unwrap();
    std::fs::write(store.root().join("evals/notes.txt"), "ignored").unwrap();
    assert_eq!(eval::list(&store).unwrap(), ["a-2.v1_x", "faq"]);

    assert!(matches!(
        eval::load(&store, "nope"),
        Err(Error::UnknownEval(n)) if n == "nope"
    ));
}

#[test]
fn hand_written_file_defaults() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::init(dir.path()).unwrap();
    let a = space("m", 2);
    // No name (taken from the stem), no k (10), no texts.
    let path = dir.path().join("support.json");
    let json = format!(
        r#"{{"queries":[{{"id":"x"}},{{"id":"y"}}],"vectors":{{"{}":[[1,0],[0.5,0.5]]}}}}"#,
        a.fingerprint
    );
    std::fs::write(&path, json).unwrap();
    let set = eval::read(&path).unwrap();
    assert_eq!((set.name.as_str(), set.k), ("support", 10));
    assert_eq!(set.queries[1].text, None);
    assert_eq!(set.vectors_for(&a).unwrap(), [1.0, 0.0, 0.5, 0.5]);

    std::fs::write(&path, "{not json").unwrap();
    assert!(matches!(eval::read(&path), Err(Error::BadFile { .. })));
    // A loaded file must be valid.
    std::fs::write(&path, r#"{"queries":[],"vectors":{}}"#).unwrap();
    assert!(matches!(
        eval::load(&store, path.to_str().unwrap()),
        Err(Error::InvalidInput(_))
    ));
}

#[test]
fn missing_space_and_dims_mismatch() {
    let (set, a, _) = sample();
    let c = space("model-c", 3);
    match set.vectors_for(&c) {
        Err(e @ Error::EvalSpaceMissing { .. }) => {
            let m = e.to_string();
            assert!(m.contains(&c.fingerprint[..12]), "{m}");
            assert!(m.contains("model-c, 3 dims"), "{m}");
        }
        other => panic!("expected EvalSpaceMissing, got {other:?}"),
    }
    // Same fingerprint, wrong width: only possible with a hand-edited file.
    let mut bad = set.clone();
    bad.vectors
        .insert(a.fingerprint.clone(), vec![vec![1.0]; 2]);
    assert!(matches!(bad.vectors_for(&a), Err(Error::InvalidInput(_))));
}

#[test]
fn validation() {
    let (set, a, _) = sample();
    set.validate().unwrap();
    let with = |f: &dyn Fn(&mut EvalSet)| {
        let mut s = set.clone();
        f(&mut s);
        s
    };
    let fp = a.fingerprint.clone();

    assert!(invalid(&with(&|s| s.k = 0)).contains("k must be"));
    assert!(invalid(&with(&|s| s.queries[1].id = "q1".into())).contains("duplicate query id"));
    assert!(invalid(&with(&|s| s.queries[0].id.clear())).contains("empty query id"));
    assert!(invalid(&with(&|s| s.vectors.clear())).contains("no query vectors"));
    assert!(
        invalid(&with(&|s| {
            s.queries.clear();
            s.vectors.clear();
        }))
        .contains("no queries")
    );
    assert!(
        invalid(&with(&|s| {
            s.vectors.get_mut(&fp).unwrap().pop();
        }))
        .contains("1 vectors for 2 queries")
    );
    assert!(
        invalid(&with(&|s| s.vectors.get_mut(&fp).unwrap()[1].push(1.0)))
            .contains("query \"q2\" has 4 dims")
    );
    assert!(
        invalid(&with(&|s| s.vectors.get_mut(&fp).unwrap()[0][1] = f32::NAN))
            .contains("non-finite")
    );
    assert!(
        invalid(&with(&|s| {
            let rows = s.vectors.remove(&fp).unwrap();
            s.vectors.insert("BAAI/bge-m3".into(), rows);
        }))
        .contains("not a space fingerprint")
    );
    assert!(
        invalid(&with(&|s| {
            let rows = s.vectors.remove(&fp).unwrap();
            s.vectors.insert(fp.to_uppercase(), rows);
        }))
        .contains("not a space fingerprint")
    );
    for name in ["", ".hidden", "-x", "a/b", "a b", "../x", &"n".repeat(101)] {
        assert!(
            invalid(&with(&|s| s.name = name.into())).contains("invalid eval set name"),
            "{name:?}"
        );
    }
}
