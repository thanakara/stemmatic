"""The `qvr` console script shipped in the Python package."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from qvr._qvr import run_cli


def qvr(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    exe = shutil.which("qvr")
    assert exe, "qvr console script not on PATH (run inside the uv environment)"
    return subprocess.run([exe, *args], cwd=cwd, capture_output=True, text=True, check=False)


def test_console_script_round_trip(tmp_path: Path) -> None:
    x = np.arange(12, dtype=np.float32).reshape(3, 4)
    np.save(tmp_path / "emb.npy", x)
    (tmp_path / "emb.ids.txt").write_text("b\na\nc\n")

    assert qvr(tmp_path, "init").returncode == 0
    added = qvr(tmp_path, "add", "emb.npy")
    assert added.returncode == 0
    assert "staged 3 rows" in added.stdout
    assert qvr(tmp_path, "commit", "-m", "from the console script").returncode == 0
    assert "from the console script" in qvr(tmp_path, "log", "--oneline").stdout
    assert qvr(tmp_path, "export", "-o", "out.npy").returncode == 0
    np.testing.assert_array_equal(np.load(tmp_path / "out.npy"), x[[1, 0, 2]])


def test_eval_add_and_list(tmp_path: Path) -> None:
    np.save(tmp_path / "emb.npy", np.eye(3, dtype=np.float32))
    (tmp_path / "emb.ids.txt").write_text("a\nb\nc\n")
    assert qvr(tmp_path, "init").returncode == 0
    assert qvr(tmp_path, "add", "emb.npy", "--model", "m").returncode == 0
    assert qvr(tmp_path, "commit", "-m", "one").returncode == 0
    fp = next(
        line.split()[-1]
        for line in qvr(tmp_path, "show").stdout.splitlines()
        if line.startswith("Fingerprint:")
    )
    other = "f" * 64
    eval_set = {
        "queries": [{"id": "q1", "text": "first"}, {"id": "q2"}],
        "vectors": {fp: [[1, 0, 0], [0, 1, 0]], other: [[0.5], [1.5]]},
    }
    (tmp_path / "queries.json").write_text(json.dumps(eval_set))

    added = qvr(tmp_path, "eval", "add", "faq", "queries.json")
    assert added.returncode == 0, added.stderr
    assert "saved eval set faq" in added.stdout
    listed = qvr(tmp_path, "eval", "list").stdout
    assert "faq  k=10  2 queries" in listed
    assert f"{fp[:12]}  m, 3 x f32  (main)" in listed
    assert f"{other[:12]}  1 dims  (no branch)" in listed

    again = qvr(tmp_path, "eval", "add", "faq", "queries.json")
    assert again.returncode == 1
    assert "already exists" in again.stderr
    assert qvr(tmp_path, "eval", "add", "faq", "queries.json", "--force").returncode == 0

    eval_set["queries"].pop()
    (tmp_path / "bad.json").write_text(json.dumps(eval_set))
    bad = qvr(tmp_path, "eval", "add", "bad", "bad.json")
    assert bad.returncode == 1
    assert "2 vectors for 1 queries" in bad.stderr


def test_diff_report_and_json(tmp_path: Path) -> None:
    x = np.eye(4, dtype=np.float32)
    np.save(tmp_path / "emb.npy", x)
    (tmp_path / "emb.ids.txt").write_text("a\nb\nc\nd\n")
    assert qvr(tmp_path, "init").returncode == 0
    assert qvr(tmp_path, "add", "emb.npy", "--model", "m", "--normalized").returncode == 0
    assert qvr(tmp_path, "commit", "-m", "one").returncode == 0
    np.save(tmp_path / "redo.npy", np.array([[0.6, 0.8, 0, 0]], dtype=np.float32))
    (tmp_path / "redo.ids.txt").write_text("a\n")
    assert qvr(tmp_path, "add", "redo.npy", "--model", "m", "--normalized").returncode == 0
    assert qvr(tmp_path, "commit", "-m", "two").returncode == 0

    out = qvr(tmp_path, "diff", "HEAD~1")
    assert out.returncode == 0, out.stderr
    assert "chunks: 0 added, 0 removed, 1 re-embedded, 3 unchanged" in out.stdout
    assert "0.4000  a" in out.stdout  # 1 - cos = 1 - 0.6

    fp = json.loads(qvr(tmp_path, "diff", "HEAD~1", "--json").stdout)
    assert fp["reembedded"] == 1
    assert fp["drift"]["most_moved"] == [{"chunk_id": "a", "distance": pytest.approx(0.4)}]
    assert fp["eval"] is None

    commit = next(
        line.split()[-1]
        for line in qvr(tmp_path, "show").stdout.splitlines()
        if line.startswith("Fingerprint:")
    )
    # On A the query's nearest is b (0.8); after the re-embed, a matches it exactly.
    queries = {"queries": [{"id": "q", "text": "find a"}], "vectors": {commit: [[0.6, 0.8, 0, 0]]}}
    (tmp_path / "q.json").write_text(json.dumps(queries))
    assert qvr(tmp_path, "eval", "add", "faq", "q.json").returncode == 0
    out = qvr(tmp_path, "diff", "HEAD~1", "--eval", "faq", "-k", "1").stdout
    assert "eval faq (1 queries, k=1): jaccard@k 0.000  recall@k 0.000" in out
    assert '  q  jaccard 0.000  recall 0.000  "find a"' in out
    assert "    + a\n    - b" in out
    at_k2 = qvr(tmp_path, "diff", "HEAD~1", "--eval", "faq", "-k", "2").stdout
    assert "every query finds the same top-2" in at_k2

    bad = qvr(tmp_path, "diff", "HEAD~1", "-k", "3")
    assert bad.returncode == 2, "-k needs --eval"


def test_promote_push_pull_and_push_delete(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    for repo in (a, b):
        repo.mkdir()
        assert qvr(repo, "init").returncode == 0
        assert qvr(repo, "remote", "add", "origin", str(tmp_path / "origin")).returncode == 0
    np.save(a / "small.npy", np.eye(3, dtype=np.float32))
    np.save(a / "large.npy", np.ones((3, 5), dtype=np.float32))
    for stem in ("small", "large"):
        (a / f"{stem}.ids.txt").write_text("a\nb\nc\n")
    assert qvr(a, "add", "small.npy", "--model", "small").returncode == 0
    assert qvr(a, "commit", "-m", "small").returncode == 0
    assert qvr(a, "push").returncode == 0
    assert qvr(b, "pull").returncode == 0

    assert qvr(a, "checkout", "--orphan", "model/large").returncode == 0
    assert qvr(a, "add", "large.npy", "--model", "large").returncode == 0
    assert qvr(a, "commit", "-m", "large").returncode == 0
    assert qvr(a, "push", "origin", "model/large").returncode == 0
    assert qvr(a, "checkout", "main").returncode == 0

    out = qvr(a, "promote", "model/large")
    assert out.returncode == 0, out.stderr
    assert "(promoted model/large; now large)" in out.stdout
    assert "already has model/large's vectors" in qvr(a, "promote", "model/large").stdout
    assert qvr(a, "push").returncode == 0  # no -f
    out = qvr(b, "pull")
    assert "(fast-forward;" in out.stdout
    assert "main: model changed small -> large" in out.stdout

    assert qvr(a, "branch", "-d", "model/large").returncode == 0
    out = qvr(a, "push", "--delete", "origin", "model/large")
    assert out.returncode == 0, out.stderr
    assert "origin/model/large: deleted (was " in out.stdout
    assert qvr(a, "push", "--delete").returncode == 2, "--delete needs a branch"


def test_exit_codes() -> None:
    assert run_cli(["qvr", "--version"]) == 0
    assert run_cli(["qvr", "no-such-command"]) == 2
