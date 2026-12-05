"""`Repo.diff`: what changed between two revisions, on one model or across models."""

from pathlib import Path

import numpy as np
import pytest

import stemmatic

N, D = 300, 32
RNG = np.random.default_rng(0)
DOCS = RNG.standard_normal((N, D), dtype=np.float32)
ROTATION, _ = np.linalg.qr(RNG.standard_normal((D, D)))  # model B: same geometry, other basis
IDS = [f"doc{i:03d}" for i in range(N)]


def unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


@pytest.fixture
def repo(tmp_path: Path) -> stemmatic.Repo:
    """`main` on model-a, `model/b` on an orphan branch with model-b."""
    repo = stemmatic.Repo.init(tmp_path)
    repo.add(IDS, unit(DOCS), model="model-a", normalized=True)
    repo.commit("model a")
    repo.checkout("model/b", orphan=True)
    repo.add(IDS, unit(DOCS @ ROTATION), model="model-b", normalized=True)
    repo.commit("model b")
    repo.checkout("main")
    return repo


def test_cross_model(repo: stemmatic.Repo) -> None:
    r = repo.diff("main", "model/b")
    assert not r.same_space
    assert r.drift is None, "no drift across models"
    assert (r.added, r.removed, r.reembedded, r.unchanged) == (0, 0, N, 0)


def test_same_model_reembed_and_self_diff(repo: stemmatic.Repo) -> None:
    redo = ["doc010", "doc120", "doc250"]
    repo.add(redo, unit(np.ones((3, D))), model="model-a", normalized=True)
    repo.commit("re-embed three")

    r = repo.diff("HEAD~1")  # b defaults to HEAD
    assert r.same_space
    assert (r.added, r.removed, r.reembedded, r.unchanged) == (0, 0, 3, N - 3)
    assert r.drift is not None
    assert r.drift.count == 3
    assert {m.chunk_id for m in r.drift.most_moved} == set(redo)
    assert all(m.distance > 0 for m in r.drift.most_moved)
    assert r.drift.max == r.drift.most_moved[0].distance

    same = repo.diff("main", "main")
    assert (same.added, same.removed, same.reembedded) == (0, 0, 0)
    assert same.drift is not None
    assert (same.drift.count, same.drift.max) == (0, 0.0)

    assert len(repo.diff("HEAD~1", top=1).drift.most_moved) == 1, "top caps the list"


def test_diff_errors(repo: stemmatic.Repo) -> None:
    with pytest.raises(stemmatic.RevisionError):
        repo.diff("no-such-branch")
