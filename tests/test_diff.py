"""`Repo.diff`, including the cross-model demo: one branch per model, compared by search results."""

import zlib
from pathlib import Path

import numpy as np
import pytest

import qvr

N, D, K = 300, 32, 5
RNG = np.random.default_rng(0)
DOCS = RNG.standard_normal((N, D), dtype=np.float32)  # the "meaning" of each document
ROTATION, _ = np.linalg.qr(RNG.standard_normal((D, D)))  # model B: same geometry, other basis
NOISE = RNG.standard_normal((N, D), dtype=np.float32)
IDS = [f"doc{i:03d}" for i in range(N)]
TEXTS = ["reset my password", "billing address", "cancel subscription", "api rate limits"]


def unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def meaning(texts: list[str]) -> np.ndarray:
    """A stand-in embedding of each text, near a few documents (deterministic per text)."""
    rows = []
    for t in texts:
        r = np.random.default_rng(zlib.crc32(t.encode()))
        near = r.choice(N, 3, replace=False)
        rows.append(DOCS[near].mean(axis=0) + 0.1 * r.standard_normal(D))
    return np.array(rows, dtype=np.float32)


# Three "models": B is A rotated (a different space with the same neighbours); C is A plus noise.
MODELS = {
    "model-a": lambda x: unit(x),
    "model-b": lambda x: unit(x @ ROTATION),
    "model-c": lambda x: unit(x + 1.5 * NOISE[: len(x)]),
}


@pytest.fixture
def repo(tmp_path: Path) -> qvr.Repo:
    repo = qvr.Repo.init(tmp_path)
    repo.add(IDS, MODELS["model-a"](DOCS), model="model-a", normalized=True)
    repo.commit("model a")
    for branch, model in [("model/b", "model-b"), ("model/c", "model-c")]:
        repo.checkout(branch, orphan=True)
        repo.add(IDS, MODELS[model](DOCS), model=model, normalized=True)
        repo.commit(model)
    repo.checkout("main")
    return repo


def embed_for(repo: qvr.Repo, calls: list[str]):
    """The callback a user would write: embed the texts with that revision's model."""

    def embed(texts: list[str], revision: str) -> np.ndarray:
        calls.append(revision)
        model = repo.show(revision).model
        q = meaning(texts)
        # Model C's queries carry no document noise; it is the documents that got worse.
        return unit(q) if model == "model-c" else MODELS[model](q)

    return embed


def test_cross_model_demo(repo: qvr.Repo) -> None:
    calls: list[str] = []
    embed = embed_for(repo, calls)

    same = repo.diff("main", "model/b", texts=TEXTS, embed=embed, k=K)
    assert calls == ["main", "model/b"], "one call per space"
    assert not same.same_space
    assert same.drift is None, "no drift across models"
    assert (same.added, same.removed, same.reembedded) == (0, 0, N)
    assert same.eval is not None
    assert same.eval.k == K
    assert same.eval.queries == len(TEXTS)
    assert same.eval.jaccard == pytest.approx(1.0)
    assert same.eval.recall == pytest.approx(1.0)
    assert same.eval.most_changed == []

    worse = repo.diff("main", "model/c", texts=TEXTS, embed=embed, k=K)
    assert worse.eval is not None
    assert worse.eval.jaccard < 0.9
    assert worse.eval.recall < 0.9
    changed = worse.eval.most_changed
    assert changed, "the noisy model changes results"
    assert [c.jaccard for c in changed] == sorted(c.jaccard for c in changed)
    for c in changed:
        assert c.text in TEXTS
        assert len(c.entered) == len(c.left) > 0, "k in, k out"
        assert c.recall == pytest.approx((K - len(c.left)) / K)

    # The same comparison from pre-embedded queries.
    q = meaning(TEXTS)
    direct = repo.diff(
        "main",
        "model/b",
        queries={"main": MODELS["model-a"](q), "model/b": MODELS["model-b"](q)},
        k=K,
    )
    assert direct.eval is not None
    assert direct.eval.name == "queries"
    assert direct.eval.jaccard == pytest.approx(1.0)


def test_same_model_reembed_and_self_diff(repo: qvr.Repo) -> None:
    redo = ["doc010", "doc120", "doc250"]
    repo.add(redo, unit(np.ones((3, D))), model="model-a", normalized=True)
    repo.commit("re-embed three")

    r = repo.diff("HEAD~1")  # b defaults to HEAD
    assert r.same_space
    assert r.eval is None
    assert (r.added, r.removed, r.reembedded, r.unchanged) == (0, 0, 3, N - 3)
    assert r.drift is not None
    assert r.drift.count == 3
    assert {m.chunk_id for m in r.drift.most_moved} == set(redo)
    assert all(m.distance > 0 for m in r.drift.most_moved)
    assert r.drift.max == r.drift.most_moved[0].distance

    # Exit criterion 2, through a saved eval set.
    repo.eval_save("faq", ["q0", "q1", "q2", "q3"], {"main": MODELS["model-a"](meaning(TEXTS))})
    r = repo.diff("main", "main", eval="faq")
    assert (r.added, r.removed, r.reembedded) == (0, 0, 0)
    assert r.drift is not None
    assert (r.drift.count, r.drift.max) == (0, 0.0)
    assert r.eval is not None
    assert (r.eval.jaccard, r.eval.recall, r.eval.most_changed) == (1.0, 1.0, [])

    # `top` caps the list; the same-space callback runs once.
    assert len(repo.diff("HEAD~1", top=1).drift.most_moved) == 1
    calls: list[str] = []
    repo.diff("HEAD~1", texts=TEXTS, embed=embed_for(repo, calls))
    assert calls == ["HEAD~1"]


def test_diff_errors(repo: qvr.Repo) -> None:
    q = MODELS["model-a"](meaning(TEXTS))
    repo.eval_save("faq", ["q0", "q1", "q2", "q3"], {"main": q})
    with pytest.raises(qvr.InvalidInputError, match="no query vectors for space"):
        repo.diff("main", "model/b", eval="faq")
    with pytest.raises(qvr.InvalidInputError, match="pass one of"):
        repo.diff("main", eval="faq", queries={"main": q})
    with pytest.raises(qvr.InvalidInputError, match="embed needs texts"):
        repo.diff("main", embed=lambda texts, rev: q)
    with pytest.raises(qvr.InvalidInputError, match="no eval set"):
        repo.diff("main", eval="nope")
    with pytest.raises(qvr.RevisionError):
        repo.diff("no-such-branch")
