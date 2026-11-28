"""The `qvr` console script shipped in the Python package."""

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


def test_exit_codes() -> None:
    assert run_cli(["qvr", "--version"]) == 0
    assert run_cli(["qvr", "no-such-command"]) == 2
