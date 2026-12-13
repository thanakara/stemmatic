//! Golden fixtures for on-disk format v1 (`tests/fixtures/v1/store/` = a `.stem/` directory).
//!
//! A fixed scenario is replayed and every resulting file must match the committed fixture
//! byte for byte, and the committed fixture must still read back. If a change alters
//! on-disk bytes on purpose, bump `FORMAT_VERSION`, add a new `fixtures/vN/`, and
//! regenerate with `STEM_BLESS_FIXTURES=1 cargo test -p stemmatic-core --test fixtures`.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use stemmatic_core::{
    AddOptions, Commit, CommitOptions, FORMAT_VERSION, Store, add, commit, resolve, rm, vectors,
};

mod common;

const DIMS: usize = 8;

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/v{FORMAT_VERSION}/store"))
}

/// Vector for "chunk-NN" in generation `g`: deterministic, exactly representable floats.
fn vector(n: usize, g: usize) -> Vec<f32> {
    (0..DIMS)
        .map(|j| (n * DIMS + j) as f32 * 0.125 + g as f32 * 100.0)
        .collect()
}

fn name(n: usize) -> String {
    format!("chunk-{n:02}")
}

fn add_rows(store: &Store, ns: &[usize], g: usize, patch: bool) {
    let ids: Vec<String> = ns.iter().map(|&n| name(n)).collect();
    let values: Vec<f32> = ns.iter().flat_map(|&n| vector(n, g)).collect();
    let opts = AddOptions {
        patch,
        rows_per_shard: Some(6),
        threads: 1,
        ..AddOptions::default()
    };
    add(store, &ids, values.into(), DIMS, &opts).unwrap();
}

fn commit_at(store: &Store, t: u64, message: &str) {
    let opts = CommitOptions {
        message: message.into(),
        created_at: Some(t),
    };
    commit(store, &opts).unwrap();
}

/// The scenario: 16 rows in 3 shards, then delete 2, re-embed 1, add 2.
fn build(workdir: &Path) -> Store {
    let store = Store::init(workdir).unwrap();
    common::configure(&store, "fixture/model@rev1");
    add_rows(&store, &(0..16).collect::<Vec<_>>(), 0, false);
    commit_at(&store, 1_800_000_000, "v1 fixture: initial");
    rm(&store, &[name(3), name(7)]).unwrap();
    add_rows(&store, &[5, 16, 17], 1, true);
    commit_at(&store, 1_800_000_100, "v1 fixture: update");
    store
}

/// Every persistent file under `root`, by `/`-separated relative path. Excluded: lock, tmp/,
/// index, and `.gitignore` (not part of the format; a `*` in the fixture would hide it from git).
/// `config.toml` is compared without its `[branch]` tables: local settings, like the index.
fn snapshot(root: &Path) -> BTreeMap<String, Vec<u8>> {
    fn walk(dir: &Path, root: &Path, out: &mut BTreeMap<String, Vec<u8>>) {
        for entry in fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            let rel = path.strip_prefix(root).unwrap();
            let rel = rel
                .components()
                .map(|c| c.as_os_str().to_string_lossy())
                .collect::<Vec<_>>()
                .join("/");
            if matches!(rel.as_str(), "lock" | "index" | "tmp" | ".gitignore") {
                continue;
            }
            if path.is_dir() {
                walk(&path, root, out);
            } else if rel == "config.toml" {
                out.insert(rel, without_branches(&fs::read_to_string(&path).unwrap()));
            } else {
                out.insert(rel, fs::read(&path).unwrap());
            }
        }
    }
    let mut out = BTreeMap::new();
    walk(root, root, &mut out);
    out
}

/// `config` as stemmatic writes it with no `[branch]` tables (unchanged when it has none).
fn without_branches(config: &str) -> Vec<u8> {
    let mut table: toml::Table = toml::from_str(config).unwrap();
    match table.remove("branch") {
        Some(_) => toml::to_string(&table).unwrap().into_bytes(),
        None => config.as_bytes().to_vec(),
    }
}

#[test]
fn scenario_reproduces_the_fixture_byte_for_byte() {
    let dir = tempfile::tempdir().unwrap();
    let store = build(dir.path());
    let generated = snapshot(store.root());

    if std::env::var_os("STEM_BLESS_FIXTURES").is_some() {
        let target = fixture_dir();
        let _ = fs::remove_dir_all(&target);
        for (rel, bytes) in &generated {
            let path = target.join(rel);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, bytes).unwrap();
        }
        eprintln!(
            "blessed {} files into {}",
            generated.len(),
            target.display()
        );
        return;
    }

    let expected = snapshot(&fixture_dir());
    assert!(
        !expected.is_empty(),
        "no fixture at {}",
        fixture_dir().display()
    );
    let names = |m: &BTreeMap<String, Vec<u8>>| m.keys().cloned().collect::<Vec<_>>();
    assert_eq!(
        names(&generated),
        names(&expected),
        "fixture file set changed"
    );
    for (rel, bytes) in &expected {
        assert!(
            generated[rel] == *bytes,
            "{rel} differs from the v{FORMAT_VERSION} fixture: on-disk bytes changed \
             (bump FORMAT_VERSION and add a new fixture if intended)"
        );
    }
}

#[test]
fn committed_fixture_still_reads_back() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join(".stem");
    for (rel, bytes) in snapshot(&fixture_dir()) {
        let path = root.join(rel);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, bytes).unwrap();
    }
    fs::create_dir_all(root.join("tmp")).unwrap();
    let store = Store::open(dir.path()).unwrap();

    let head = resolve(&store, "HEAD").unwrap();
    let c = Commit::read(&store, head).unwrap();
    assert_eq!(c.message, "v1 fixture: update");
    assert_eq!(c.created_at, "2027-01-15T08:01:40Z");
    assert_eq!(c.space.space.dims, DIMS);
    assert_eq!(c.space.space.model.as_ref().unwrap().name, "fixture/model");

    let now = vectors(&store, head).unwrap();
    let want: Vec<usize> = (0..18).filter(|n| ![3, 7].contains(n)).collect();
    assert_eq!(now.ids, want.iter().map(|&n| name(n)).collect::<Vec<_>>());
    for (i, &n) in want.iter().enumerate() {
        let g = usize::from([5, 16, 17].contains(&n));
        assert_eq!(
            &now.values[i * DIMS..(i + 1) * DIMS],
            vector(n, g).as_slice(),
            "{}",
            name(n)
        );
    }

    let before = vectors(&store, resolve(&store, "HEAD~1").unwrap()).unwrap();
    assert_eq!(before.ids, (0..16).map(name).collect::<Vec<_>>());
    assert_eq!(&before.values[5 * DIMS..6 * DIMS], vector(5, 0).as_slice());
}
