"""The `stem` console script shipped in the Python package."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from stemmatic._stemmatic import run_cli


def stem(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    exe = shutil.which("stem")
    assert exe, "stemmatic console script not on PATH (run inside the uv environment)"
    return subprocess.run([exe, *args], cwd=cwd, capture_output=True, text=True, check=False)


def test_console_script_round_trip(tmp_path: Path) -> None:
    x = np.arange(12, dtype=np.float32).reshape(3, 4)
    np.save(tmp_path / "emb.npy", x)
    (tmp_path / "emb.ids.txt").write_text("b\na\nc\n")

    assert stem(tmp_path, "init").returncode == 0
    no_model = stem(tmp_path, "add", "emb.npy")
    assert no_model.returncode == 1
    assert no_model.stderr == 'error: branch "main" has no model configured\n'
    assert stem(tmp_path, "config", "model", "m@r1", "--local").returncode == 0
    added = stem(tmp_path, "add", "emb.npy")
    assert added.returncode == 0
    assert "staged 3 rows" in added.stdout
    assert stem(tmp_path, "commit", "-m", "from the console script").returncode == 0
    assert "from the console script" in stem(tmp_path, "log", "--oneline").stdout
    assert stem(tmp_path, "export", "-o", "out.npy").returncode == 0
    np.testing.assert_array_equal(np.load(tmp_path / "out.npy"), x[[1, 0, 2]])


def test_diff_report_and_json(tmp_path: Path) -> None:
    x = np.eye(4, dtype=np.float32)
    np.save(tmp_path / "emb.npy", x)
    (tmp_path / "emb.ids.txt").write_text("a\nb\nc\nd\n")
    assert stem(tmp_path, "init").returncode == 0
    assert stem(tmp_path, "config", "model", "m@r1", "--local").returncode == 0
    assert stem(tmp_path, "add", "emb.npy").returncode == 0
    assert stem(tmp_path, "commit", "-m", "one").returncode == 0
    np.save(tmp_path / "redo.npy", np.array([[0.6, 0.8, 0, 0]], dtype=np.float32))
    (tmp_path / "redo.ids.txt").write_text("a\n")
    assert stem(tmp_path, "add", "redo.npy", "--patch").returncode == 0
    assert stem(tmp_path, "commit", "-m", "two").returncode == 0

    out = stem(tmp_path, "diff", "HEAD~1")
    assert out.returncode == 0, out.stderr
    assert "chunks: 0 added, 0 removed, 1 changed, 3 unchanged" in out.stdout
    assert "   0.400  a" in out.stdout  # 1 - cos = 1 - 0.6, 3 significant digits

    report = json.loads(stem(tmp_path, "diff", "HEAD~1", "--json").stdout)
    assert report["changed"] == 1
    assert report["drift"]["most_moved"] == [{"chunk_id": "a", "distance": pytest.approx(0.4)}]
    assert "eval" not in report

    # Float noise (b turned by 1e-3 rad: 1 - cos ~ 5e-7) shows as such, not as 0.0000.
    np.save(tmp_path / "noise.npy", np.array([[0, 1e-3, 1 - 5e-7, 0]], dtype=np.float32))
    (tmp_path / "noise.ids.txt").write_text("c\n")
    assert stem(tmp_path, "add", "noise.npy", "--patch").returncode == 0
    assert stem(tmp_path, "commit", "-m", "three").returncode == 0
    out = stem(tmp_path, "diff", "HEAD~1").stdout
    assert re.search(r"max \d\.\d\de-7\n", out), out
    assert re.search(r"\n +\d\.\d\de-7  c\n", out), out

    assert stem(tmp_path, "diff", "HEAD~1", "--eval", "faq").returncode == 2, "eval is gone"
    assert stem(tmp_path, "eval", "list").returncode == 2


def test_promote_push_pull_and_push_delete(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    for repo in (a, b):
        repo.mkdir()
        assert stem(repo, "init").returncode == 0
        assert stem(repo, "remote", "add", "origin", str(tmp_path / "origin")).returncode == 0
    np.save(a / "small.npy", np.eye(3, dtype=np.float32))
    np.save(a / "large.npy", np.ones((3, 5), dtype=np.float32))
    for name in ("small", "large"):
        (a / f"{name}.ids.txt").write_text("a\nb\nc\n")
    assert (a / ".stem" / ".gitignore").read_text() == "*\n"
    assert stem(a, "config", "model", "small@r1", "--local").returncode == 0
    assert stem(a, "add", "small.npy").returncode == 0
    assert stem(a, "commit", "-m", "small").returncode == 0
    assert stem(a, "add", "small.npy").returncode == 0
    assert stem(a, "commit", "-m", "small again").returncode == 0
    assert stem(a, "push").returncode == 0
    assert stem(b, "pull").returncode == 0

    assert stem(a, "checkout", "--orphan", "model/large").returncode == 0
    assert stem(a, "config", "model", "large@r1", "--local").returncode == 0
    assert stem(a, "add", "large.npy").returncode == 0
    assert stem(a, "commit", "-m", "large").returncode == 0
    assert stem(a, "push", "origin", "model/large").returncode == 0
    assert stem(a, "checkout", "main").returncode == 0

    out = stem(a, "diff", "main", "model/large").stdout
    assert (
        "space:  small@r1, 3 x f32, normalized -> large@r1, 5 x f32; vectors not comparable" in out
    )
    assert "drift" not in out

    out = stem(a, "promote", "model/large")
    assert out.returncode == 0, out.stderr
    assert "(promoted model/large; now large@r1; +0 / -0 ids vs main)" in out.stdout
    assert "already has model/large's vectors" in stem(a, "promote", "model/large").stdout
    assert stem(a, "push").returncode == 0  # no -f
    out = stem(b, "pull")
    assert "(fast-forward;" in out.stdout
    assert "main: model changed small@r1 -> large@r1" in out.stdout

    assert stem(a, "branch", "-d", "model/large").returncode == 0
    out = stem(a, "push", "--delete", "origin", "model/large")
    assert out.returncode == 0, out.stderr
    assert "origin/model/large: deleted (was " in out.stdout
    assert stem(a, "push", "--delete").returncode == 2, "--delete needs a branch"


def test_exit_codes() -> None:
    assert run_cli(["stem", "--version"]) == 0
    assert run_cli(["stem", "no-such-command"]) == 2
