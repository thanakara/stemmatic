//! `stem config model`: a branch's model, pinned once and kept in step as branches move.

use arrow_buffer::ScalarBuffer;
use stemmatic_core::{
    AddOptions, CommitOptions, Error, LocalRemote, Model, ModelResolver, NoProgress, ObjectId,
    PromoteOptions, Result, Store, add, checkout, checkout_orphan, commit, create_branch,
    delete_branch, merge_ff_only, model, promote, pull, push, rollback, set_model,
};

const MAIN: &str = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a";
const V1: &str = "1111111111111111111111111111111111111111";

/// A Hub with one model, `org/m`: its default branch `main`, a tag `v1`, and short shas.
struct Hub;

impl ModelResolver for Hub {
    fn resolve(&self, name: &str, revision: Option<&str>) -> Result<String> {
        let fail = |message: String| {
            Err(Error::Model {
                model: name.into(),
                message,
            })
        };
        if name != "org/m" {
            return fail("not found on the Hub".into());
        }
        match revision {
            None | Some("main") => Ok(MAIN.into()),
            Some("v1") => Ok(V1.into()),
            Some(r) if r.len() >= 7 && MAIN.starts_with(r) => Ok(MAIN.into()),
            Some(r) => fail(format!("revision {r:?} not found")),
        }
    }
}

/// A resolver a call must never reach (local models aren't looked up).
struct Offline;

impl ModelResolver for Offline {
    fn resolve(&self, name: &str, _: Option<&str>) -> Result<String> {
        panic!("resolved {name}");
    }
}

fn tmp_store() -> (tempfile::TempDir, Store) {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::init(dir.path()).unwrap();
    (dir, store)
}

fn m(spec: &str) -> Model {
    Model::parse(spec)
}

fn set(store: &Store, spec: &str) -> Result<Model> {
    set_model(store, m(spec), false, &Hub)
}

fn config(store: &Store) -> String {
    std::fs::read_to_string(store.root().join("config.toml")).unwrap()
}

/// Stage one row `id` with `model` (configured first when the branch has none) and commit it
/// at time `t`.
fn commit_row(store: &Store, id: &str, model: &str, t: u64) -> ObjectId {
    if stemmatic_core::model(store).unwrap().is_none() {
        set_model(store, m(model), true, &Offline).unwrap();
    }
    let values: ScalarBuffer<f32> = vec![t as f32, 1.0].into();
    add(store, &[id], values, 2, &AddOptions::default()).unwrap();
    let opts = CommitOptions {
        message: format!("c{t}"),
        created_at: Some(t),
    };
    commit(store, &opts).unwrap()
}

fn at(t: u64) -> PromoteOptions {
    PromoteOptions {
        created_at: Some(t),
        ..PromoteOptions::default()
    }
}

#[test]
fn a_hub_model_is_pinned_to_its_full_sha() {
    let (_dir, store) = tmp_store();
    assert_eq!(model(&store).unwrap(), None);
    assert_eq!(
        config(&store),
        "format_version = 1\n",
        "nothing written yet"
    );

    let pinned = set(&store, "org/m").unwrap();
    assert_eq!(pinned, m(&format!("org/m@{MAIN}")));
    assert_eq!(model(&store).unwrap(), Some(pinned));
    assert_eq!(
        config(&store),
        format!("format_version = 1\n\n[branch.main]\nmodel = \"org/m@{MAIN}\"\n")
    );
    // A tag and a short sha resolve to full shas too.
    assert_eq!(set(&store, "org/m@v1").unwrap().revision.unwrap(), V1);
    assert_eq!(
        set(&store, "org/m@5c38ec7").unwrap().revision.unwrap(),
        MAIN
    );
}

/// kben's mistakes: a name not on the Hub, a revision that doesn't resolve (a truncated sha
/// with its ellipsis), a local model without a revision. Each is refused and nothing changes.
#[test]
fn what_cant_be_pinned_is_refused() {
    let (_dir, store) = tmp_store();
    set(&store, "org/m").unwrap();
    let before = config(&store);

    for (spec, message) in [
        (
            "org/missing",
            r#"model "org/missing": not found on the Hub"#,
        ),
        (
            "org/m@5c38ec7…",
            r#"model "org/m": revision "5c38ec7…" not found"#,
        ),
    ] {
        let err = set(&store, spec).unwrap_err();
        assert!(matches!(err, Error::Model { .. }), "{err:?}");
        assert_eq!(err.to_string(), message);
    }
    let err = set_model(&store, m("my/model"), true, &Offline).unwrap_err();
    assert_eq!(
        err.to_string(),
        r#"model "my/model": a local model needs a revision"#
    );
    assert!(matches!(
        set_model(&store, m(" "), false, &Offline),
        Err(Error::InvalidInput(_))
    ));
    assert_eq!(config(&store), before);

    // A local model is kept as given, and never looked up.
    let local = set_model(&store, m("my/model@v3"), true, &Offline).unwrap();
    assert_eq!(local, m("my/model@v3"));
    assert_eq!(model(&store).unwrap(), Some(local));
}

/// Switching a branch's model is promote's job: a model other than its commits' is refused.
#[test]
fn a_branch_with_commits_keeps_its_model() {
    let (_dir, store) = tmp_store();
    commit_row(&store, "a", &format!("org/m@{MAIN}"), 1);

    assert_eq!(set(&store, "org/m").unwrap().revision.unwrap(), MAIN);
    for err in [
        set(&store, "org/m@v1").unwrap_err(),
        set_model(&store, m("my/model@v3"), true, &Offline).unwrap_err(),
    ] {
        assert_eq!(
            err.to_string(),
            format!("embedding space mismatch: branch main is model org/m@{MAIN}")
        );
    }
    assert_eq!(model(&store).unwrap(), Some(m(&format!("org/m@{MAIN}"))));

    // Detached HEAD: no branch to configure.
    let c1 = stemmatic_core::resolve(&store, "HEAD").unwrap();
    checkout(&store, &c1.to_hex(), false, false).unwrap();
    assert!(matches!(model(&store), Err(Error::DetachedHead)));
    assert!(matches!(set(&store, "org/m"), Err(Error::DetachedHead)));
}

#[test]
fn branches_keep_their_model_in_step() {
    let (_dir, store) = tmp_store();
    let a = format!("org/m@{MAIN}");
    let b = "b/x@r1";
    commit_row(&store, "a", &a, 1);

    // New branches start with their start commit's model; an orphan with none.
    checkout(&store, "side", true, false).unwrap();
    assert_eq!(model(&store).unwrap(), Some(m(&a)));
    create_branch(&store, "old", "main").unwrap();
    checkout_orphan(&store, "model/b", false).unwrap();
    assert_eq!(model(&store).unwrap(), None);

    // `checkout -b` on an unborn branch copies its section. An orphan never inherits one, not
    // even from an earlier unborn branch of the same name.
    set_model(&store, m(b), true, &Offline).unwrap();
    checkout(&store, "model/b2", true, false).unwrap();
    assert_eq!(model(&store).unwrap(), Some(m(b)));
    checkout_orphan(&store, "model/b", false).unwrap();
    assert_eq!(model(&store).unwrap(), None);
    checkout_orphan(&store, "model/b2", false).unwrap();
    assert_eq!(model(&store).unwrap(), None);
    set_model(&store, m(b), true, &Offline).unwrap();
    commit_row(&store, "x", b, 2);
    assert!(config(&store).contains("[branch.\"model/b2\"]\nmodel = \"b/x@r1\"\n"));

    // Promote and rollback set the branch's model to the new tip's.
    checkout(&store, "main", false, false).unwrap();
    promote(&store, "model/b2", &at(3)).unwrap();
    assert_eq!(model(&store).unwrap(), Some(m(b)));

    // A fast-forward merge moves the model along with the tip.
    checkout(&store, "side", false, false).unwrap();
    merge_ff_only(&store, "main").unwrap();
    assert_eq!(model(&store).unwrap(), Some(m(b)));

    checkout(&store, "main", false, false).unwrap();
    rollback(&store, "HEAD~1", &at(4)).unwrap();
    assert_eq!(model(&store).unwrap(), Some(m(&a)));

    // Deleting a branch removes its section.
    delete_branch(&store, "old", false).unwrap();
    assert!(!config(&store).contains("[branch.old]"));
}

/// config.toml is also the user's: keys stemmatic doesn't use survive every config write.
#[test]
fn keys_stemmatic_doesnt_use_are_kept() {
    let (_dir, store) = tmp_store();
    let (a, b) = ("my/model@v1", "other/m@r2");
    commit_row(&store, "a", a, 1);
    let path = store.root().join("config.toml");
    std::fs::write(
        &path,
        format!(
            r#"format_version = 1
note = "mine"

[remotes.backup]
url = "D:/b"
owner = "me"

[branch.main]
model = "{a}"
chunker = "MDSplitter-510cap-o0-notrim"

[branch.cand]
chunker = "for the next model"

[myapp]
since = 2026-12-20
tags = ["x", "y"]
"#
        ),
    )
    .unwrap();

    store.add_remote("origin", "D:/o").unwrap();
    checkout(&store, "side", true, false).unwrap();
    checkout_orphan(&store, "cand", false).unwrap();
    // A section with only the user's keys configures no model.
    assert_eq!(model(&store).unwrap(), None);
    set_model(&store, m(b), true, &Offline).unwrap();
    commit_row(&store, "x", b, 2);
    checkout(&store, "main", false, false).unwrap();
    promote(&store, "cand", &at(3)).unwrap();
    delete_branch(&store, "side", true).unwrap();
    store.remove_remote("origin").unwrap();

    let config: toml::Table = config(&store).parse().unwrap();
    let get = |path: &str| {
        let mut value = config.get(path.split('.').next().unwrap());
        for key in path.split('.').skip(1) {
            value = value.and_then(|v| v.get(key));
        }
        value.map(ToString::to_string)
    };
    for (path, want) in [
        ("note", Some(r#""mine""#)),
        ("remotes.backup.owner", Some(r#""me""#)),
        ("remotes.origin", None),
        (
            "branch.main.chunker",
            Some(r#""MDSplitter-510cap-o0-notrim""#),
        ),
        ("branch.main.model", Some(r#""other/m@r2""#)),
        ("branch.cand.chunker", Some(r#""for the next model""#)),
        ("branch.cand.model", Some(r#""other/m@r2""#)),
        ("branch.side", None),
        ("myapp.since", Some("2026-12-20")),
        ("myapp.tags", Some(r#"["x", "y"]"#)),
    ] {
        assert_eq!(get(path).as_deref(), want, "{path}");
    }
}

/// An unborn branch HEAD leaves has no ref, so `branch -D` can't remove its section: leaving
/// it drops its model (the user's keys stay).
#[test]
fn leaving_an_unborn_branch_drops_its_model() {
    let (_dir, store) = tmp_store();
    let (a, b) = ("my/model@v1", "other/m@r2");
    let c1 = commit_row(&store, "a", a, 1);

    // By checkout to another branch, and to a commit.
    for target in ["main".to_owned(), c1.to_hex()] {
        checkout_orphan(&store, "cand", false).unwrap();
        set_model(&store, m(b), true, &Offline).unwrap();
        checkout(&store, &target, false, false).unwrap();
        assert!(!config(&store).contains("[branch.cand]"), "{target}");
        checkout(&store, "main", false, false).unwrap();
    }

    // By `checkout -b` (which takes the model along) and by another orphan; a reminder stays.
    checkout_orphan(&store, "cand", false).unwrap();
    set_model(&store, m(b), true, &Offline).unwrap();
    let path = store.root().join("config.toml");
    let text = config(&store).replace("[branch.cand]\n", "[branch.cand]\nchunker = \"c\"\n");
    std::fs::write(&path, text).unwrap();
    checkout(&store, "cand2", true, false).unwrap();
    assert_eq!(model(&store).unwrap(), Some(m(b)));
    checkout_orphan(&store, "cand3", false).unwrap();
    let text = config(&store);
    assert!(
        text.contains("[branch.cand]\nchunker = \"c\"\n\n"),
        "{text}"
    );
    assert!(!text.contains("cand2"), "{text}");
    assert!(
        text.contains(&format!("[branch.main]\nmodel = \"{a}\"\n")),
        "{text}"
    );
}

#[test]
fn remote_config_writes_take_the_lock() {
    let (_dir, store) = tmp_store();
    store.add_remote("origin", "D:/o").unwrap();
    let lock = store.lock().unwrap();
    assert!(matches!(
        store.add_remote("backup", "D:/b"),
        Err(Error::Locked(_))
    ));
    assert!(matches!(
        store.remove_remote("origin"),
        Err(Error::Locked(_))
    ));
    drop(lock);
    store.remove_remote("origin").unwrap();
}

#[test]
fn a_pulled_branch_takes_the_tips_model() {
    let (_dir, store) = tmp_store();
    let remote_dir = tempfile::tempdir().unwrap();
    let remote = LocalRemote::new(remote_dir.path());
    let a = format!("org/m@{MAIN}");
    commit_row(&store, "a", &a, 1);
    push(&store, "origin", &remote, "main", false, &NoProgress).unwrap();

    let (_dir2, clone) = tmp_store();
    pull(&clone, "origin", &remote, None, &NoProgress).unwrap();
    assert_eq!(model(&clone).unwrap(), Some(m(&a)));
}
