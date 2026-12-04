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

    report = json.loads(qvr(tmp_path, "diff", "HEAD~1", "--json").stdout)
    assert report["reembedded"] == 1
    assert report["drift"]["most_moved"] == [{"chunk_id": "a", "distance": pytest.approx(0.4)}]
    assert "eval" not in report

    assert qvr(tmp_path, "diff", "HEAD~1", "--eval", "faq").returncode == 2, "eval is gone"
    assert qvr(tmp_path, "eval", "list").returncode == 2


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
    assert (a / ".qvr" / ".gitignore").read_text() == "*\n"
    assert qvr(a, "add", "small.npy", "--model", "small").returncode == 0
    assert qvr(a, "commit", "-m", "small").returncode == 0
    out = qvr(a, "add", "small.npy")  # no --model: the branch's
    assert out.stdout.splitlines()[-1] == "model: small"
    assert qvr(a, "commit", "-m", "small again").returncode == 0
    assert qvr(a, "push").returncode == 0
    assert qvr(b, "pull").returncode == 0

    assert qvr(a, "checkout", "--orphan", "model/large").returncode == 0
    assert qvr(a, "add", "large.npy", "--model", "large").returncode == 0
    assert qvr(a, "commit", "-m", "large").returncode == 0
    assert qvr(a, "push", "origin", "model/large").returncode == 0
    assert qvr(a, "checkout", "main").returncode == 0

    out = qvr(a, "diff", "main", "model/large").stdout
    assert "space:  small, 3 x f32 -> large, 5 x f32; vectors not comparable" in out
    assert "drift" not in out

    out = qvr(a, "promote", "model/large")
    assert out.returncode == 0, out.stderr
    assert "(promoted model/large; now large; +0 / -0 ids vs main)" in out.stdout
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
