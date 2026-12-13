"""S11: file inputs (safetensors, .npy) and lineage arguments from Python."""

import json
import os
import struct
from pathlib import Path

import numpy as np
import pytest

import stemmatic
from stemmatic._stemmatic import run_cli


def write_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    """Minimal safetensors writer (F32 only), so the tests need no extra packages."""
    header, data = {}, b""
    for name, array in tensors.items():
        raw = np.ascontiguousarray(array, dtype="<f4").tobytes()
        header[name] = {
            "dtype": "F32",
            "shape": list(array.shape),
            "data_offsets": [len(data), len(data) + len(raw)],
        }
        data += raw
    blob = json.dumps(header).encode()
    blob += b" " * (-len(blob) % 8)
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + data)


@pytest.fixture
def repo(tmp_path: Path) -> stemmatic.Repo:
    repo = stemmatic.Repo.init(tmp_path)
    repo.set_model("m@r1", local=True)
    return repo


def vectors(n: int, dims: int = 8) -> np.ndarray:
    return np.arange(n * dims, dtype=np.float32).reshape(n, dims) / 4


def test_add_file_safetensors_and_npy(repo: stemmatic.Repo, tmp_path: Path) -> None:
    x = vectors(5)
    write_safetensors(tmp_path / "emb.safetensors", {"embeddings": x})
    (tmp_path / "emb.ids.txt").write_text("e\nd\nc\nb\na\n")
    assert repo.add_file(tmp_path / "emb.safetensors") == 5
    repo.commit("from safetensors")
    ids, out = repo.vectors()
    assert ids == ["a", "b", "c", "d", "e"]
    np.testing.assert_array_equal(out, x[::-1])

    np.save(tmp_path / "more.npy", vectors(2) + 100)
    (tmp_path / "custom-ids.txt").write_text("f\ng\n")
    assert repo.add_file(tmp_path / "more.npy", ids_path=tmp_path / "custom-ids.txt") == 2


def test_add_file_errors(repo: stemmatic.Repo, tmp_path: Path) -> None:
    write_safetensors(tmp_path / "two.safetensors", {"a": vectors(2), "b": vectors(2)})
    (tmp_path / "two.ids.txt").write_text("x\ny\n")
    with pytest.raises(stemmatic.InvalidInputError, match="embeddings"):
        repo.add_file(tmp_path / "two.safetensors")
    (tmp_path / "data.csv").write_text("nope")
    with pytest.raises(stemmatic.InvalidInputError, match=r"expected \.npy"):
        repo.add_file(tmp_path / "data.csv")


def test_lineage_arguments(repo: stemmatic.Repo) -> None:
    n = 3
    assert (
        repo.add(
            ["a", "b", "c"],
            vectors(n),
            texts=["alpha", None, "gamma"],
            source_hashes=[b"\x01" * 32, "02" * 32, None],
            store_text=True,
        )
        == n
    )
    repo.commit("with lineage")
    with pytest.raises(stemmatic.InvalidInputError, match="texts has 1 entries for 3 ids"):
        repo.add(["a", "b", "c"], vectors(n), texts=["only one"])
    with pytest.raises(stemmatic.InvalidInputError, match="64 hex"):
        repo.add(["a"], vectors(1), source_hashes=["xyz"])
    with pytest.raises(stemmatic.InvalidInputError, match="32 bytes"):
        repo.add(["a"], vectors(1), source_hashes=[b"short"])


def test_cli_adds_safetensors(tmp_path: Path) -> None:
    write_safetensors(tmp_path / "v.safetensors", {"embeddings": vectors(3)})
    (tmp_path / "v.ids.txt").write_text("a\nb\nc\n")
    stemmatic.Repo.init(tmp_path).set_model("m@r1", local=True)
    cwd = Path.cwd()
    os.chdir(tmp_path)
    try:
        assert run_cli(["stem", "add", "v.safetensors"]) == 0
        assert run_cli(["stem", "commit", "-m", "st"]) == 0
    finally:
        os.chdir(cwd)
    assert stemmatic.Repo.open(tmp_path).log()[0].rows == 3
