use std::fs;
use std::path::{Path, PathBuf};
use std::process::Output;
use std::sync::Arc;

use arrow_array::{ArrayRef, FixedSizeListArray, Float32Array, RecordBatch, StringArray};
use arrow_ipc::writer::FileWriter;
use arrow_schema::{DataType, Field};
use assert_cmd::Command;

/// numpy-written (3, 4) float32: values arange(12) * 0.5, row-major.
fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../stemmatic-core/tests/data/f32_3x4_v1.npy")
}

fn stem(dir: &Path, args: &[&str]) -> Output {
    Command::cargo_bin("stem")
        .unwrap()
        .current_dir(dir)
        .args(args)
        .output()
        .unwrap()
}

fn ok(dir: &Path, args: &[&str]) -> String {
    let out = stem(dir, args);
    assert!(
        out.status.success(),
        "stem {args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

fn fails(dir: &Path, args: &[&str], code: i32) -> String {
    let out = stem(dir, args);
    assert_eq!(out.status.code(), Some(code), "stem {args:?}");
    String::from_utf8(out.stderr).unwrap()
}

/// A repo with `vectors.npy` (+ `vectors.ids.txt` = c, a, b), main with no model yet.
fn bare_workspace() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    fs::copy(fixture(), dir.path().join("vectors.npy")).unwrap();
    fs::write(dir.path().join("vectors.ids.txt"), "c\na\nb\n").unwrap();
    assert!(ok(dir.path(), &["init"]).contains("Initialized empty stemmatic repository"));
    dir
}

/// [`bare_workspace`] with main's model configured as the local `m@r1`: ready to add.
fn workspace() -> tempfile::TempDir {
    let dir = bare_workspace();
    configure(dir.path(), "m@r1");
    dir
}

/// Configure the current branch's model as the local `spec`.
fn configure(dir: &Path, spec: &str) {
    ok(dir, &["config", "model", spec, "--local"]);
}

/// `unit.npy` (+ `unit.ids.txt` = c, a, b): `vectors.npy`'s shape, every row unit length.
fn unit_vectors(dir: &Path) {
    let mut bytes = fs::read(fixture()).unwrap();
    let start = 10 + u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
    for (i, b) in bytes[start..].as_chunks_mut::<4>().0.iter_mut().enumerate() {
        *b = f32::from(u8::from(i % 5 == 0)).to_le_bytes();
    }
    fs::write(dir.join("unit.npy"), bytes).unwrap();
    fs::write(dir.join("unit.ids.txt"), "c\na\nb\n").unwrap();
}

fn floats(npy: &Path) -> Vec<f32> {
    let bytes = fs::read(npy).unwrap();
    let start = 10 + u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
    bytes[start..]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

#[test]
fn add_commit_log_export_round_trip() {
    let dir = workspace();
    let d = dir.path();
    configure(d, "BAAI/bge-m3@abc123");
    unit_vectors(d);
    fs::copy(d.join("unit.npy"), d.join("vectors.npy")).unwrap();
    let out = ok(d, &["add", "vectors.npy"]);
    assert!(out.contains("staged 3 rows x 4 dims"), "{out}");
    let out = ok(d, &["commit", "-m", "first vectors\n\nmore detail"]);
    assert!(
        out.starts_with("[main ") && out.contains("] first vectors"),
        "{out}"
    );
    assert!(out.contains("3 rows"), "{out}");

    let full = ok(d, &["log"]);
    assert!(
        full.contains("Space:  BAAI/bge-m3@abc123, 4 x f32, normalized"),
        "{full}"
    );
    assert!(full.contains("    more detail"), "{full}");

    ok(d, &["export", "-o", "out.npy"]);
    // Sorted by id: a (row 1), b (row 2), c (row 0) of the input.
    assert_eq!(
        fs::read_to_string(d.join("out.ids.txt")).unwrap(),
        "a\nb\nc\n"
    );
    let input = floats(&d.join("unit.npy"));
    let want: Vec<f32> = [1, 2, 0]
        .iter()
        .flat_map(|&r| input[r * 4..r * 4 + 4].to_vec())
        .collect();
    assert_eq!(floats(&d.join("out.npy")), want);

    // Unchanged vectors still count as existing: status goes by id.
    ok(d, &["add", "vectors.npy"]);
    let s = ok(d, &["status"]);
    assert!(
        s.contains("Staged (whole set): 0 new, 3 existing, 0 deleted"),
        "{s}"
    );

    // A whole set and a patch don't mix in one staging, in either order.
    let err = fails(d, &["add", "vectors.npy", "--patch"], 1);
    assert!(
        err.contains("staged changes are a whole set; this add is a patch"),
        "{err}"
    );
    let err = fails(d, &["rm", "a"], 1);
    assert!(
        err.contains("staged changes are a whole set; rm is a patch"),
        "{err}"
    );
    // reset discards the staging; with nothing staged it says nothing.
    assert_eq!(ok(d, &["reset"]), "Discarded staged changes\n");
    assert!(ok(d, &["status"]).contains("Nothing staged"));
    assert_eq!(ok(d, &["reset"]), "");
    ok(d, &["add", "vectors.npy"]);
    ok(d, &["commit", "-m", "same"]);
    ok(d, &["rm", "a"]);
    let err = fails(d, &["add", "vectors.npy"], 1);
    assert!(
        err.contains("staged changes are a patch; this add is a whole set"),
        "{err}"
    );
    ok(d, &["add", "unit.npy", "--patch"]);
    let s = ok(d, &["status"]);
    assert!(
        s.contains("Staged (patch): 0 new, 3 existing, 0 deleted"),
        "{s}"
    );
}

#[test]
fn history_rm_and_revisions() {
    let dir = workspace();
    let d = dir.path();
    ok(d, &["add", "vectors.npy"]);
    ok(d, &["commit", "-m", "one"]);
    // Only ids the branch has count as deletions.
    assert!(ok(d, &["rm", "a", "b", "nope"]).contains("staged 2 deletion(s)"));
    ok(d, &["commit", "-m", "two"]);

    let oneline = ok(d, &["log", "--oneline"]);
    let lines: Vec<&str> = oneline.lines().collect();
    assert_eq!(lines.len(), 2, "{oneline}");
    assert!(lines[0].ends_with("two (1 rows)") && lines[1].ends_with("one (3 rows)"));
    assert_eq!(ok(d, &["log", "--oneline", "-n", "1"]).lines().count(), 1);

    ok(d, &["export", "HEAD~1", "-o", "old.npy"]);
    assert_eq!(
        fs::read_to_string(d.join("old.ids.txt")).unwrap(),
        "a\nb\nc\n"
    );
    let short = lines[1].split(' ').next().unwrap();
    ok(d, &["export", short, "-o", "by-hash.npy"]);
    assert_eq!(
        fs::read(d.join("by-hash.npy")).unwrap(),
        fs::read(d.join("old.npy")).unwrap()
    );
}

#[test]
fn errors_are_reported_with_exit_codes() {
    let outside = tempfile::tempdir().unwrap();
    assert!(fails(outside.path(), &["log"], 1).contains("not a stemmatic repository"));
    let bare = bare_workspace();
    assert_eq!(
        fails(bare.path(), &["add", "vectors.npy"], 1),
        "error: branch \"main\" has no model configured\n"
    );

    let dir = workspace();
    let d = dir.path();
    assert!(fails(d, &["commit", "-m", "x"], 1).contains("nothing to commit"));
    assert!(fails(d, &["commit", "-m", " \n"], 1).contains("empty commit message"));
    assert!(fails(d, &["log"], 1).contains("has no commits yet"));
    assert!(fails(d, &["add", "vectors.ids.txt"], 1).contains("expected .npy, .safetensors"));
    fs::write(d.join("vectors.ids.txt"), "c\na\n").unwrap();
    assert!(fails(d, &["add", "vectors.npy"], 1).contains("2 ids for 3 vectors"));
    assert!(fails(d, &["init"], 1).contains("already a stemmatic repository"));
    fails(d, &["frobnicate"], 2);
    fails(d, &["commit"], 2); // missing -m
}

#[test]
fn help_and_version_exit_zero() {
    let d = tempfile::tempdir().unwrap();
    assert!(ok(d.path(), &["--help"]).contains("Version control for embeddings"));
    assert!(ok(d.path(), &["--version"]).starts_with("stem "));
}

#[test]
fn logs_only_with_stem_log_and_v_is_not_global() {
    let dir = workspace();
    let d = dir.path();
    let add = |log: Option<&str>| {
        let mut cmd = Command::cargo_bin("stem").unwrap();
        cmd.current_dir(d)
            .args(["add", "vectors.npy"])
            .env_remove("STEM_LOG");
        if let Some(log) = log {
            cmd.env("STEM_LOG", log);
        }
        let out = cmd.output().unwrap();
        assert!(out.status.success());
        String::from_utf8(out.stderr).unwrap()
    };
    assert!(!add(None).contains("added"));
    let logged = add(Some("info"));
    assert!(
        logged.contains("INFO") && logged.contains("added"),
        "{logged}"
    );
    assert!(!add(Some("stemmatic_core=warn")).contains("added"));
    assert!(add(Some("stemmatic_core=nope")).contains("ignoring STEM_LOG"));
    fails(d, &["-v", "status"], 2);
}

#[test]
fn run_is_callable_without_exiting() {
    assert_eq!(stemmatic_cli::run(["stem", "--version"]), 0);
    assert_eq!(stemmatic_cli::run(["stem", "no-such-command"]), 2);
}

#[test]
fn remote_add_list_remove() {
    let dir = workspace();
    let d = dir.path();
    assert_eq!(ok(d, &["remote"]), "");
    ok(d, &["remote", "add", "origin", "hf://buckets/me/b"]);
    ok(d, &["remote", "add", "backup", "D:/stemmatic-backup"]);
    assert_eq!(
        ok(d, &["remote"]),
        "backup\tD:/stemmatic-backup\norigin\thf://buckets/me/b\n"
    );
    assert!(fails(d, &["remote", "add", "origin", "x"], 1).contains("already exists"));
    ok(d, &["remote", "remove", "backup"]);
    assert!(fails(d, &["remote", "remove", "backup"], 1).contains("unknown remote"));
    assert_eq!(ok(d, &["remote"]), "origin\thf://buckets/me/b\n");
}

/// Local models only: a Hub name would need the network.
#[test]
fn config_model() {
    let dir = bare_workspace();
    let d = dir.path();
    assert_eq!(ok(d, &["config", "model"]), "");
    assert_eq!(
        fails(d, &["config", "model", "my/model", "--local"], 1),
        "error: model \"my/model\": a local model needs a revision\n"
    );
    assert!(fails(d, &["config", "model", "--local"], 2).contains("required"));
    assert_eq!(
        ok(d, &["config", "model", "my/model@v3", "--local"]),
        "my/model@v3\n"
    );
    assert_eq!(ok(d, &["config", "model"]), "my/model@v3\n");
    let toml = fs::read_to_string(d.join(".stem/config.toml")).unwrap();
    assert!(
        toml.ends_with("[branch.main]\nmodel = \"my/model@v3\"\n"),
        "{toml}"
    );

    // `checkout -b` copies it; a branch whose commits use another model refuses a change.
    ok(d, &["checkout", "-b", "side"]);
    assert_eq!(ok(d, &["config", "model"]), "my/model@v3\n");
    ok(d, &["add", "vectors.npy"]);
    // Staged vectors keep the model they were added with.
    assert_eq!(
        fails(d, &["config", "model", "m@r1", "--local"], 1),
        "error: embedding space mismatch: staged vectors are model my/model@v3\n"
    );
    ok(d, &["commit", "-m", "first"]);
    assert_eq!(
        fails(d, &["config", "model", "m@r1", "--local"], 1),
        "error: embedding space mismatch: branch side is model my/model@v3\n"
    );
}

#[test]
fn push_pull_fetch_through_a_directory_remote() {
    let (a, b) = (workspace(), workspace());
    let remote = tempfile::tempdir().unwrap();
    let url = remote.path().join("origin").display().to_string();
    for w in [a.path(), b.path()] {
        ok(w, &["remote", "add", "origin", &url]);
    }
    ok(a.path(), &["add", "vectors.npy"]);
    ok(a.path(), &["commit", "-m", "first"]);
    let tip = ok(a.path(), &["log", "--oneline"]);
    let short = &tip[..12];

    let out = ok(a.path(), &["push"]);
    assert!(
        out.starts_with(&format!("origin/main: new branch at {short} (")),
        "{out}"
    );
    assert_eq!(ok(a.path(), &["push"]), "origin/main: up to date\n");

    let out = ok(b.path(), &["pull"]);
    assert!(
        out.starts_with(&format!(
            "main: new branch at {short} (fast-forward; fetched "
        )),
        "{out}"
    );
    assert_eq!(ok(b.path(), &["log", "--oneline"]), tip);
    assert_eq!(ok(b.path(), &["log", "--oneline", "origin/main"]), tip);
    ok(b.path(), &["export", "-o", "out.npy"]);
    ok(a.path(), &["export", "-o", "out.npy"]);
    assert_eq!(
        floats(&b.path().join("out.npy")),
        floats(&a.path().join("out.npy"))
    );
    assert_eq!(ok(b.path(), &["fetch"]), "origin: up to date\n");

    // b moves on; a's next push is not a fast-forward until forced.
    ok(b.path(), &["rm", "a"]);
    ok(b.path(), &["commit", "-m", "drop a"]);
    ok(b.path(), &["push"]);
    ok(a.path(), &["rm", "b"]);
    ok(a.path(), &["commit", "-m", "drop b"]);
    let err = fails(a.path(), &["push"], 1);
    assert_eq!(
        err,
        "error: rejected: origin/main is not an ancestor of the local branch\n"
    );
    assert!(ok(a.path(), &["push", "--force"]).contains("(forced)"));
    let err = fails(b.path(), &["pull"], 1);
    assert!(err.contains("have diverged"), "{err}");
    assert!(
        err.contains("To take theirs: stem promote origin/main, then redo your changes and push."),
        "{err}"
    );
    assert!(!err.contains("--force"), "no force hint on pull: {err}");
    // status compares with the tracking ref, and says so.
    let s = ok(b.path(), &["status"]);
    assert!(
        s.contains("origin/main (as of last fetch): 1 ahead, 1 behind (diverged)"),
        "{s}"
    );
    let err = fails(a.path(), &["push", "nope"], 1);
    assert!(err.contains("unknown remote"), "{err}");
    // A branch that doesn't exist isn't an unborn one.
    let err = fails(a.path(), &["push", "origin", "nope"], 1);
    assert_eq!(err, "error: no branch \"nope\"\n");
}

#[test]
fn fetch_prune_deletes_tracking_refs_of_branches_gone_from_the_remote() {
    let (a, b) = (workspace(), workspace());
    let remote = tempfile::tempdir().unwrap();
    let url = remote.path().join("origin").display().to_string();
    for w in [a.path(), b.path()] {
        ok(w, &["remote", "add", "origin", &url]);
    }
    ok(a.path(), &["add", "vectors.npy"]);
    ok(a.path(), &["commit", "-m", "first"]);
    let short = ok(a.path(), &["log", "--oneline"])[..12].to_owned();
    ok(a.path(), &["branch", "side"]);
    ok(a.path(), &["push"]);
    ok(a.path(), &["push", "origin", "side"]);
    ok(b.path(), &["fetch"]);
    ok(a.path(), &["push", "origin", "side", "--delete"]);

    assert_eq!(
        ok(b.path(), &["fetch"]),
        "origin/side: gone from the remote (stem fetch --prune deletes it)\n"
    );
    assert_eq!(
        ok(b.path(), &["fetch", "--prune"]),
        format!("origin/side: deleted (gone from the remote; was {short})\n")
    );
    assert_eq!(ok(b.path(), &["fetch", "-p"]), "origin: up to date\n");
    fails(b.path(), &["log", "origin/side"], 1);
    ok(b.path(), &["log", "origin/main"]);
}

#[test]
fn branch_checkout_merge() {
    let dir = workspace();
    let d = dir.path();
    ok(d, &["add", "vectors.npy"]);
    ok(d, &["commit", "-m", "first"]);
    assert!(ok(d, &["branch", "side"]).starts_with("Created branch side at "));
    assert_eq!(
        ok(d, &["branch"]),
        "m@r1  4-d\n  * main\n    side  in main\n"
    );

    assert!(ok(d, &["checkout", "side"]).starts_with("Switched to branch side"));
    ok(d, &["rm", "a"]);
    ok(d, &["commit", "-m", "drop a"]);
    ok(d, &["checkout", "main"]);
    assert!(fails(d, &["merge", "side"], 1).contains("--ff-only"));
    assert!(ok(d, &["merge", "--ff-only", "side"]).contains("(fast-forward)"));
    assert!(ok(d, &["merge", "--ff-only", "side"]).contains("already up to date"));

    assert!(ok(d, &["checkout", "HEAD~1"]).starts_with("HEAD is now detached at "));
    assert!(ok(d, &["branch"]).contains("* (HEAD detached at "));
    assert!(fails(d, &["rm", "a"], 1).contains("HEAD is detached"));
    assert!(ok(d, &["status"]).contains("Nothing staged"));
    assert!(ok(d, &["checkout", "--orphan", "model/b"]).contains("(no commits yet)"));
    assert!(ok(d, &["branch"]).starts_with("(no commits yet)\n  * model/b\n\nm@r1  4-d\n"));
    ok(d, &["checkout", "main"]);
    assert!(ok(d, &["branch", "-d", "side"]).starts_with("Deleted branch side"));
}

#[test]
fn branch_lists_each_space_once_and_notes_only_exceptions() {
    let dir = workspace();
    let d = dir.path();
    let remote = tempfile::tempdir().unwrap();
    ok(
        d,
        &[
            "remote",
            "add",
            "origin",
            &remote.path().display().to_string(),
        ],
    );
    configure(d, "m1@r1");
    ok(d, &["add", "vectors.npy"]);
    ok(d, &["commit", "-m", "one"]);
    ok(d, &["push"]);
    ok(d, &["branch", "keep"]); // stays at main's old tip
    ok(d, &["checkout", "--orphan", "cand"]);
    configure(d, "m2@r1");
    ok(d, &["add", "vectors.npy"]);
    ok(d, &["commit", "-m", "two"]);
    ok(d, &["checkout", "--orphan", "norm"]); // m1 again, but normalized: another space
    configure(d, "m1@r1");
    unit_vectors(d);
    ok(d, &["add", "unit.npy"]);
    ok(d, &["commit", "-m", "three"]);
    ok(d, &["checkout", "main"]);
    ok(d, &["promote", "cand"]);

    // main shares m2 with cand, and comes first in its group as the current branch; the two
    // m1 spaces name only the field that differs.
    assert_eq!(ok(d, &["branch", "--show-current"]), "main\n");
    assert_eq!(
        ok(d, &["branch"]),
        "m2@r1  4-d\n  * main  origin: 2 ahead\n    cand  promoted to main\n\n\
         m1@r1  4-d, not normalized\n    keep  in main\n\n\
         m1@r1  4-d, normalized\n    norm\n"
    );
    let v = ok(d, &["branch", "-v"]);
    assert!(v.starts_with("m2@r1, 4 x f32  fp "), "{v}");
    assert!(v.contains("\nm1@r1, 4 x f32, normalized  fp "), "{v}");
    let main = v.lines().find(|l| l.starts_with("  * main")).unwrap();
    let cand = v.lines().find(|l| l.starts_with("    cand")).unwrap();
    let cand = cand.split_whitespace().nth(1).unwrap();
    assert!(
        main.ends_with(&format!("  [origin: 2 ahead] promote {cand}")),
        "{v}"
    );
    let norm = v.lines().find(|l| l.starts_with("    norm")).unwrap();
    assert!(norm.ends_with("  three") && !norm.contains('['), "{v}");

    // In sync: silent by default, said with -v.
    ok(d, &["push"]);
    assert!(ok(d, &["branch"]).contains("\n  * main\n"));
    let v = ok(d, &["branch", "-v"]);
    assert!(
        v.contains(&format!("[origin: up to date] promote {cand}")),
        "{v}"
    );
    assert_eq!(ok(d, &["branch", "-r"]), "m2@r1  4-d\n    origin/main\n");
    fails(d, &["branch", "-r", "x"], 2);

    // An unborn current branch heads the list; with no current tip, nothing is "in" it.
    ok(d, &["checkout", "--orphan", "next"]);
    let list = ok(d, &["branch"]);
    assert!(
        list.starts_with("(no commits yet)\n  * next\n\nm2@r1  4-d\n    cand\n"),
        "{list}"
    );
    assert_eq!(ok(d, &["branch", "--show-current"]), "next\n");

    // Detached: no current branch to print; the detached HEAD leads its group.
    ok(d, &["checkout", cand]);
    assert_eq!(ok(d, &["branch", "--show-current"]), "");
    let list = ok(d, &["branch"]);
    assert!(
        list.starts_with(&format!(
            "m2@r1  4-d\n  * (HEAD detached at {cand})\n    cand\n"
        )),
        "{list}"
    );
    fails(d, &["branch", "--show-current", "-v"], 2);
}

#[test]
fn gc_dry_run_then_delete() {
    let dir = workspace();
    let d = dir.path();
    ok(d, &["add", "vectors.npy"]);
    ok(d, &["commit", "-m", "first"]);
    assert!(ok(d, &["gc"]).contains("removed 0 object(s)"));

    // Re-stage the same file under another branch, then throw the index away.
    ok(d, &["checkout", "--orphan", "scratch"]);
    configure(d, "other@r1");
    ok(d, &["add", "vectors.npy"]);
    fs::write(d.join("vectors.ids.txt"), "x\ny\nz\n").unwrap();
    ok(d, &["add", "vectors.npy"]);
    ok(d, &["checkout", "main", "--force"]);

    let dry = ok(d, &["gc", "--dry-run"]);
    assert!(dry.contains("would remove 1 object(s)"), "{dry}");
    let (hash, rest) = dry.lines().next().unwrap().split_once(' ').unwrap();
    assert!(hash.len() == 64 && rest.starts_with("arrow "), "{dry}");
    assert!(ok(d, &["gc"]).contains("removed 1 object(s)"));
    assert!(ok(d, &["gc", "-n"]).contains("would remove 0 object(s)"));
    ok(d, &["export", "-o", "out.npy"]);
}

/// Rewrite main's tip as versions before 0.11 wrote it: with a chunker fingerprint.
fn with_legacy_chunker(dir: &Path, fingerprint: &str) {
    use stemmatic_core::{Chunker, Commit, ObjectKind, Store};
    let store = Store::open(dir).unwrap();
    let mut c = Commit::read(&store, store.read_ref("main").unwrap().unwrap()).unwrap();
    c.chunker = Some(Chunker {
        fingerprint: fingerprint.into(),
        config: Default::default(),
    });
    let id = store.put(ObjectKind::Json, c.to_canonical_json().as_bytes());
    store.write_ref("main", id.unwrap()).unwrap();
}

#[test]
fn show_commit_and_chunk_lineage() {
    let dir = workspace();
    let d = dir.path();
    ok(d, &["add", "vectors.npy"]);
    ok(d, &["commit", "-m", "first"]);
    with_legacy_chunker(d, "fp-1");
    ok(d, &["rm", "a"]);
    ok(d, &["commit", "-m", "drop a"]);

    let c = ok(d, &["show"]);
    assert!(c.starts_with("commit ") && c.contains("    drop a"), "{c}");
    assert!(
        c.contains("Space:       m@r1, 4 x f32") && c.contains("Rows:        2"),
        "{c}"
    );
    assert!(
        !c.contains("Chunker"),
        "a new commit records no chunker: {c}"
    );
    let root = ok(d, &["show", "HEAD~1"]);
    assert!(root.contains("(none: root commit)") && root.contains("Chunker:     fp-1"));

    // ids c, a, b hold rows 0..3 of arange(12) * 0.5.
    let b = ok(d, &["show", "b"]);
    assert!(b.contains("chunk b in ") && b.contains("row 2"), "{b}");
    assert!(b.contains("[4.00, 4.50, 5.00, 5.50] (4 dims"), "{b}");
    // A .npy carries no lineage: no hash lines at all, rather than "-" placeholders.
    assert!(!b.contains("hash"), "{b}");

    let a = ok(d, &["show", "a", "--history"]);
    assert!(a.contains("chunk a: not in"), "{a}");
    let lines: Vec<&str> = a.lines().filter(|l| l.starts_with("  ")).collect();
    assert_eq!(lines.len(), 2, "{a}");
    assert!(
        lines[0].contains("deleted") && lines[0].ends_with("drop a"),
        "{a}"
    );
    assert!(
        lines[1].contains("added") && lines[1].ends_with("first"),
        "{a}"
    );
    assert!(ok(d, &["show", "a", "--at", "HEAD~1"]).contains("row 1"));

    // An id that was never committed says so, with no empty History heading.
    let never = ok(d, &["show", "zzz", "--history"]);
    assert!(
        never.contains("chunk zzz: not in ")
            && never.ends_with("(HEAD), and in no commit before it\n"),
        "{never}"
    );
    assert!(!never.contains("History"), "{never}");

    assert!(fails(d, &["show", "nope"], 1).contains("neither a revision nor a chunk id"));
    assert!(fails(d, &["show", "a", "--chunk"], 1).contains("no chunk \"a\" in HEAD"));
}

/// An Arrow IPC table of non-nullable `(id, text)` columns, plus `vector` if given.
fn write_table(path: &Path, rows: &[(&str, &str)], vectors: Option<ArrayRef>) {
    let ids = StringArray::from_iter_values(rows.iter().map(|r| r.0));
    let texts = StringArray::from_iter_values(rows.iter().map(|r| r.1));
    let mut columns: Vec<(&str, ArrayRef)> = vec![("id", Arc::new(ids)), ("text", Arc::new(texts))];
    columns.extend(vectors.map(|v| ("vector", v)));
    let batch = RecordBatch::try_from_iter(columns).unwrap();
    let mut w = FileWriter::try_new(fs::File::create(path).unwrap(), &batch.schema()).unwrap();
    w.write(&batch).unwrap();
    w.finish().unwrap();
}

/// `(id, text)` rows with no vectors: the input `plan` takes.
fn chunk_table(path: &Path, rows: &[(&str, &str)]) {
    write_table(path, rows, None);
}

/// `(id, text, vector)` rows with 2-d vectors: vectors with lineage.
fn vector_table(path: &Path, rows: &[(&str, &str)]) {
    let item = Arc::new(Field::new("item", DataType::Float32, false));
    let values = Float32Array::from_iter_values((0..rows.len() * 2).map(|i| i as f32));
    let vectors = FixedSizeListArray::new(item, 2, Arc::new(values), None);
    write_table(path, rows, Some(Arc::new(vectors)));
}

#[test]
fn promote_notes_lost_lineage_and_rollback_goes_back() {
    let dir = workspace();
    let d = dir.path();
    vector_table(&d.join("chunks.arrow"), &[("a", "A"), ("b", "B")]);
    configure(d, "m1@r1");
    ok(d, &["add", "chunks.arrow"]);
    ok(d, &["commit", "-m", "with lineage"]);
    ok(d, &["checkout", "--orphan", "cand"]);
    configure(d, "m2@r1");
    ok(d, &["add", "vectors.npy"]); // a .npy: no lineage
    ok(d, &["commit", "-m", "cand"]);
    ok(d, &["checkout", "main"]);
    let out = ok(d, &["promote", "cand"]);
    assert!(
        out.ends_with(")\nnote: cand records no text_hash\n"),
        "{out}"
    );

    // rollback takes the branch's own history only; going back restores the lineage.
    let err = fails(d, &["rollback", "cand"], 1);
    assert!(
        err.contains("cand is not in main's first-parent history"),
        "{err}"
    );
    let out = ok(d, &["rollback", "HEAD~1"]);
    assert!(
        out.ends_with("(rolled back to HEAD~1; now m1@r1; +0 / -1 ids vs main)\n"),
        "{out}"
    );
    assert!(
        ok(d, &["rollback", "HEAD~2"]).contains("main: already has HEAD~2's vectors"),
        "HEAD~2 is the commit just restored"
    );
    // The default message names the commit restored (HEAD~2 now), not the revision as typed.
    let log = ok(d, &["log", "--oneline", "-n", "3"]);
    let lines: Vec<&str> = log.lines().collect();
    let restored = lines[2].split_whitespace().next().unwrap();
    assert!(
        lines[0].contains(&format!(" rollback {restored} (")),
        "{log}"
    );
}

#[test]
fn status_and_plan() {
    let dir = workspace();
    let d = dir.path();
    assert!(ok(d, &["status"]).contains("On branch main (no commits yet)\nNothing staged"));
    chunk_table(
        &d.join("chunks.arrow"),
        &[("a", "A"), ("b", "B"), ("c", "C")],
    );
    let p = ok(d, &["plan", "chunks.arrow"]);
    assert!(
        p.contains("against nothing committed: 3 new, 0 stale, 0 deleted"),
        "{p}"
    );

    // Commit the vectors for a, b, c (from a .npy, so with no lineage).
    ok(d, &["add", "vectors.npy"]);
    let s = ok(d, &["status"]);
    assert!(
        s.contains("Staged (whole set): 3 new, 0 existing, 0 deleted")
            && s.contains("space: m@r1, 4 x f32\n"),
        "{s}"
    );
    ok(d, &["commit", "-m", "first"]);
    let s = ok(d, &["status"]);
    let tip = &ok(d, &["log", "--oneline"])[..12];
    assert!(
        s.starts_with(&format!("On branch main, commit {tip}\n")),
        "{s}"
    );
    assert!(s.contains("Nothing staged"), "{s}");

    // The .npy carries no text hashes, so every kept chunk can't be verified: stale.
    let p = ok(d, &["plan", "chunks.arrow"]);
    assert!(p.contains("0 new, 3 stale, 0 deleted, 0 unchanged"), "{p}");
    assert!(
        p.lines()
            .any(|l| l == "all kept chunks are stale: HEAD records no text_hash"),
        "{p}"
    );

    chunk_table(&d.join("edit.arrow"), &[("a", "A"), ("d", "D")]);
    let p = ok(d, &["plan", "edit.arrow", "-o", "plan"]);
    assert!(p.contains("1 new, 1 stale, 2 deleted"), "{p}");
    assert_eq!(fs::read_to_string(d.join("plan/new.txt")).unwrap(), "d\n");
    assert_eq!(fs::read_to_string(d.join("plan/stale.txt")).unwrap(), "a\n");
    assert_eq!(
        fs::read_to_string(d.join("plan/deleted.txt")).unwrap(),
        "b\nc\n"
    );

    // The lists feed straight back into rm.
    ok(d, &["rm", "--from", "plan/deleted.txt"]);
    assert!(ok(d, &["status"]).contains("Staged (patch): 0 new, 0 existing, 2 deleted"));
    let p = fails(d, &["plan", "vectors.npy"], 1);
    assert!(p.contains("expected .parquet, .arrow"), "{p}");
}

/// `rm --from` reads ids like add's sidecar: a BOM and CRLF are not part of the first id.
#[test]
fn rm_from_reads_ids_like_add() {
    let dir = workspace();
    let d = dir.path();
    ok(d, &["add", "vectors.npy"]);
    ok(d, &["commit", "-m", "first"]);
    fs::write(d.join("gone.txt"), b"\xef\xbb\xbfa\r\nb\r\n").unwrap();
    ok(d, &["rm", "--from", "gone.txt"]);
    ok(d, &["commit", "-m", "drop a, b"]);
    ok(d, &["export", "-o", "out.npy"]);
    assert_eq!(fs::read_to_string(d.join("out.ids.txt")).unwrap(), "c\n");

    fs::write(d.join("blank.txt"), b"c\n\n").unwrap();
    let err = fails(d, &["rm", "--from", "blank.txt"], 1);
    assert!(err.contains("blank.txt: line 2: empty id"), "{err}");
}

/// An error says each fact once: the OS text of a missing file isn't repeated as its cause.
#[test]
fn a_missing_file_is_reported_once() {
    let dir = workspace();
    let d = dir.path();
    for args in [
        &["rm", "--from", "missing.txt"][..],
        &["add", "missing.npy"],
    ] {
        let err = fails(d, args, 1);
        assert_eq!(err.lines().count(), 1, "{err}");
        assert!(err.starts_with("error: missing."), "{err}");
    }
}

/// A local remote's path is printed as a path: absolute, without escaped separators.
#[test]
fn a_missing_remote_directory_is_named_by_its_path() {
    let dir = workspace();
    let d = dir.path();
    ok(d, &["remote", "add", "typo", "sub/../nope"]);
    let path = std::path::absolute(d.join("sub/../nope")).unwrap();
    assert_eq!(
        fails(d, &["fetch", "typo"], 1),
        format!("error: remote {}: no such directory\n", path.display())
    );
}

/// Every fast-forward that changes the branch's model says so, with the revisions.
#[test]
fn fast_forwards_report_a_model_change() {
    let dir = workspace();
    let d = dir.path();
    ok(d, &["add", "vectors.npy"]);
    ok(d, &["commit", "-m", "one"]);
    ok(d, &["branch", "main2"]);
    ok(d, &["checkout", "--orphan", "big"]);
    configure(d, "m@r2");
    ok(d, &["add", "vectors.npy"]);
    ok(d, &["commit", "-m", "big"]);
    ok(d, &["branch", "cand", "main"]);
    ok(d, &["checkout", "cand"]);
    let out = ok(d, &["promote", "big"]);
    assert!(
        out.contains("(promoted big; now m@r2; +0 / -0 ids vs cand)"),
        "{out}"
    );

    ok(d, &["checkout", "main"]);
    let out = ok(d, &["merge", "--ff-only", "cand"]);
    assert!(
        out.ends_with(
            " (fast-forward)\nmain: model changed m@r1 -> m@r2 (embed queries with the new model)\n"
        ),
        "{out}"
    );
    ok(d, &["checkout", "main2"]);
    let out = ok(d, &["promote", "cand"]);
    assert!(
        out.ends_with("main2: model changed m@r1 -> m@r2 (embed queries with the new model)\n"),
        "{out}"
    );
    // The same model: no line.
    ok(d, &["branch", "same"]);
    ok(d, &["rm", "a"]);
    ok(d, &["commit", "-m", "drop a"]);
    ok(d, &["checkout", "same"]);
    assert!(!ok(d, &["merge", "--ff-only", "main2"]).contains("model changed"));
}
