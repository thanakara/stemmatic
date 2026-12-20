"""push / fetch / pull from Python, through a local-directory remote (no network)."""

from pathlib import Path

import numpy as np
import pytest

import stemmatic


def embeddings(n: int, dims: int = 16, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).random((n, dims), dtype=np.float32)


def ids(n: int, start: int = 0) -> list[str]:
    return [f"doc-{i:06}" for i in range(start, start + n)]


@pytest.fixture
def pair(tmp_path: Path) -> tuple[stemmatic.Repo, stemmatic.Repo]:
    url = str(tmp_path / "origin")
    a, b = stemmatic.Repo.init(tmp_path / "a"), stemmatic.Repo.init(tmp_path / "b")
    for repo in (a, b):
        repo.remote_add("origin", url)
    a.set_model("small@r1", local=True)
    return a, b


class Recorder:
    def __init__(self) -> None:
        self.started: list[tuple[int, int]] = []
        self.advanced = 0
        self.finished = 0

    def start(self, files: int, total: int) -> None:
        self.started.append((files, total))

    def advance(self, n: int) -> None:
        self.advanced += n

    def finish(self) -> None:
        self.finished += 1


def test_push_then_pull_round_trips(pair: tuple[stemmatic.Repo, stemmatic.Repo]) -> None:
    a, b = pair
    a.add(ids(100), embeddings(100))
    tip = a.commit("first")

    pushed = a.push(progress=False)
    assert (pushed.branch, pushed.old, pushed.new) == ("main", None, tip)
    assert pushed.objects > 0
    assert pushed.bytes > 0
    assert not pushed.up_to_date
    assert a.push(progress=False).up_to_date

    pulled = b.pull()  # with the tqdm bar
    assert (pulled.branch, pulled.old, pulled.new) == ("main", None, tip)
    assert pulled.fetch.updated == [("main", None, tip)]
    assert b.resolve("origin/main") == tip
    ids_a, vecs_a = a.vectors()
    ids_b, vecs_b = b.vectors()
    assert ids_a == ids_b
    np.testing.assert_array_equal(vecs_a, vecs_b)
    assert [c.id for c in b.log()] == [c.id for c in a.log()]

    assert b.pull(progress=False).up_to_date
    assert b.fetch(progress=False) == stemmatic.FetchResult(updated=[], objects=0, bytes=0)


def test_progress_callbacks_see_every_byte(pair: tuple[stemmatic.Repo, stemmatic.Repo]) -> None:
    a, _ = pair
    a.add(ids(200), embeddings(200))
    a.commit("first")
    rec = Recorder()
    d = a._inner.push("origin", None, False, rec)
    assert rec.started == [(d["objects"], d["bytes"])]
    assert rec.advanced == d["bytes"]
    assert rec.finished == 1


def test_non_fast_forward_and_diverged(pair: tuple[stemmatic.Repo, stemmatic.Repo]) -> None:
    a, b = pair
    a.add(ids(10), embeddings(10))
    a.commit("first")
    a.push(progress=False)
    b.pull(progress=False)

    b.add(ids(5, start=100), embeddings(5, seed=1))
    b.commit("b")
    b.push(progress=False)
    a.add(ids(5, start=200), embeddings(5, seed=2))
    ours = a.commit("a")

    with pytest.raises(stemmatic.NonFastForwardError, match="is not an ancestor"):
        a.push(progress=False)
    assert issubclass(stemmatic.NonFastForwardError, stemmatic.RemoteError)
    assert a.push(force=True, progress=False).new == ours

    with pytest.raises(stemmatic.RemoteError, match="diverged"):
        b.pull(progress=False)
    with pytest.raises(stemmatic.RemoteError, match="unknown remote"):
        a.push("nope", progress=False)


def test_promote_another_model_then_push_pull_and_delete(
    pair: tuple[stemmatic.Repo, stemmatic.Repo],
) -> None:
    a, b = pair
    a.add(ids(50), embeddings(50, dims=8))
    old = a.commit("small")
    a.push(progress=False)
    b.pull(progress=False)

    a.checkout("model/large", orphan=True)
    a.set_model("large@r1", local=True)
    a.add(ids(48), embeddings(48, dims=32, seed=1))  # from an older corpus
    large = a.commit("large")
    a.push("origin", "model/large", progress=False)
    a.checkout("main")

    promoted = a.promote("model/large")
    assert (promoted.branch, promoted.old, promoted.fast_forward) == ("main", old, False)
    assert (promoted.added, promoted.removed, promoted.lost_hashes) == (0, 2, [])
    info = a.show("main")
    assert info.parents == [old, large]
    assert (info.model, info.dims) == ("large", 32)
    assert info.message == f"promote {large[:12]}"
    assert a.promote("model/large").up_to_date

    assert a.push(progress=False).old == old  # a fast-forward: no force needed
    pulled = b.pull(progress=False)
    assert (pulled.old, pulled.new) == (old, promoted.new)
    np.testing.assert_array_equal(b.vectors("main")[1], a.vectors("model/large")[1])

    b.fetch(progress=False)
    a.delete_branch("model/large")
    assert a.push_delete("model/large") == large
    # b keeps origin/model/large until it fetches with prune.
    assert b.fetch(progress=False).gone == [("model/large", large)]
    assert b.resolve("origin/model/large") == large
    pruned = b.fetch(prune=True, progress=False)
    assert pruned == stemmatic.FetchResult(
        updated=[], objects=0, bytes=0, gone=[("model/large", large)], pruned=["model/large"]
    )
    with pytest.raises(stemmatic.RevisionError):
        b.resolve("origin/model/large")
    assert b.fetch(prune=True, progress=False).gone == []
    with pytest.raises(stemmatic.RevisionError):
        a.resolve("origin/model/large")
    with pytest.raises(stemmatic.RemoteError, match="no branch"):
        a.push_delete("model/large")
