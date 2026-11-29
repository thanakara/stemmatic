"""The `qvr` console script shipped in the Python package."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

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


def test_exit_codes() -> None:
    assert run_cli(["qvr", "--version"]) == 0
    assert run_cli(["qvr", "no-such-command"]) == 2
