"""Eval sets: query vectors per embedding space, for `diff --eval`."""

from pathlib import Path

import numpy as np
import pytest

import qvr


def unit(n: int, dims: int, seed: int) -> np.ndarray:
    x = np.random.default_rng(seed).standard_normal((n, dims), dtype=np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


@pytest.fixture
def repo(tmp_path: Path) -> qvr.Repo:
    """`main` in a 16-dim space (model-a) and `model/b` in an 8-dim one (model-b)."""
    repo = qvr.Repo.init(tmp_path)
    ids = [f"doc{i}" for i in range(20)]
    repo.add(ids, unit(20, 16, 0), model="model-a", normalized=True)
    repo.commit("a")
    repo.checkout("model/b", orphan=True)
    repo.add(ids, unit(20, 8, 1), model="model-b", normalized=True)
    repo.commit("b")
    repo.checkout("main")
    return repo


def test_save_by_revision_and_load(repo: qvr.Repo) -> None:
    qa, qb = unit(3, 16, 2), unit(3, 8, 3)
    repo.eval_save(
        "faq",
        ["q1", "q2", "q3"],
        {"main": qa, "model/b": qb.astype(np.float64)},
        texts=["reset password", None, "billing"],
        k=5,
    )
    assert repo.evals() == ["faq"]

    loaded = repo.eval_load("faq")
    assert (loaded.name, loaded.k) == ("faq", 5)
    assert loaded.query_ids == ["q1", "q2", "q3"]
    assert loaded.texts == ["reset password", None, "billing"]
    fa, fb = repo.show("main").fingerprint, repo.show("model/b").fingerprint
    assert set(loaded.vectors) == {fa, fb}
    np.testing.assert_array_equal(loaded.vectors[fa], qa)
    np.testing.assert_array_equal(loaded.vectors[fb], qb.astype(np.float32))
    assert loaded.vectors[fb].dtype == np.float32

    # Loading by path works too; the same space can be keyed by its fingerprint.
    assert repo.eval_load(repo.root / "evals" / "faq.json").query_ids == loaded.query_ids
    with pytest.raises(qvr.InvalidInputError, match="already exists"):
        repo.eval_save("faq", ["q1"], {fa: qa[:1]})
    repo.eval_save("faq", ["q1"], {fa: qa[:1]}, force=True)
    assert set(repo.eval_load("faq").vectors) == {fa}


def test_bad_input(repo: qvr.Repo) -> None:
    q = unit(2, 16, 4)
    ids = ["q1", "q2"]
    with pytest.raises(qvr.InvalidInputError, match="neither a revision nor a space fingerprint"):
        repo.eval_save("e", ids, {"BAAI/bge-m3": q})
    with pytest.raises(qvr.InvalidInputError, match="has 8 dims"):
        repo.eval_save("e", ids, {"model/b": q})
    with pytest.raises(qvr.InvalidInputError, match="already given, with different vectors"):
        repo.eval_save("e", ids, {"main": q, "HEAD": q + 1})
    with pytest.raises(qvr.InvalidInputError, match="1 vectors for 2 queries"):
        repo.eval_save("e", ids, {"main": q[:1]})
    with pytest.raises(qvr.InvalidInputError, match="duplicate query id"):
        repo.eval_save("e", ["q1", "q1"], {"main": q})
    with pytest.raises(qvr.InvalidInputError, match="2-D"):
        repo.eval_save("e", ids, {"main": q[0]})
    with pytest.raises(qvr.InvalidInputError, match="1 texts for 2 query ids"):
        repo.eval_save("e", ids, {"main": q}, texts=["x"])
    with pytest.raises(qvr.InvalidInputError, match="invalid eval set name"):
        repo.eval_save("../e", ids, {"main": q})
    with pytest.raises(qvr.InvalidInputError, match="no eval set"):
        repo.eval_load("e")
    assert repo.evals() == []
