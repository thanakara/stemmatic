from pathlib import Path

import numpy as np
import pytest

import stemmatic


@pytest.fixture
def repo(tmp_path: Path) -> stemmatic.Repo:
    """A new repository with main's model configured (local models: no network)."""
    repo = stemmatic.Repo.init(tmp_path)
    repo.set_model("m@r1", local=True)
    return repo


def embeddings(n: int, dims: int = 16, seed: int = 0) -> np.ndarray:
    x = np.random.default_rng(seed).standard_normal((n, dims), dtype=np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def ids(n: int, start: int = 0) -> list[str]:
    return [f"doc{i:04d}" for i in range(start, start + n)]


def test_round_trip_sorted_by_id(repo: stemmatic.Repo) -> None:
    x = embeddings(100)
    names = ids(100)[::-1]  # unsorted input
    assert repo.add(names, x) == 100
    commit_id = repo.commit("first")

    out_ids, out = repo.vectors()
    assert out_ids == sorted(names)
    assert out.dtype == np.float32
    assert out.shape == (100, 16)
    order = [names.index(i) for i in out_ids]
    np.testing.assert_array_equal(out, x[order])
    assert repo.resolve("HEAD") == commit_id


def test_model_is_configured_per_branch(tmp_path: Path) -> None:
    # Local models only: a Hub name would need the network.
    repo = stemmatic.Repo.init(tmp_path)
    assert repo.model() is None
    with pytest.raises(stemmatic.InvalidInputError, match='branch "main" has no model configured'):
        repo.add(ids(2), embeddings(2))
    with pytest.raises(stemmatic.InvalidInputError, match="a local model needs a revision"):
        repo.set_model("my/model", local=True)
    m = repo.set_model("my/model@v3", local=True)
    assert m == stemmatic.Model("my/model", "v3")
    assert str(m) == "my/model@v3"
    assert repo.model() == m

    repo.checkout("model/b", orphan=True)
    assert repo.model() is None


def test_other_dtypes_and_strided_views_are_converted(repo: stemmatic.Repo) -> None:
    x64 = embeddings(10, 32).astype(np.float64)
    view = x64[:, ::2]  # float64, non-contiguous, 16 dims
    repo.add(ids(10), view)
    repo.commit("converted")
    _, out = repo.vectors()
    np.testing.assert_allclose(out, view.astype(np.float32))


def test_history_time_travel_and_log(repo: stemmatic.Repo) -> None:
    x = embeddings(20)
    repo.add(ids(20), x)
    first = repo.commit("one")
    repo.add(["doc0003"], np.full((1, 16), 0.25, dtype=np.float32), patch=True)  # unit length
    repo.rm(["doc0004"])
    second = repo.commit("two")

    log = repo.log()
    assert [c.id for c in log] == [second, first]
    assert log[0].parents == [first]
    assert log[0].rows == 19
    assert log[0].dims == 16
    assert log[1].message == "one"
    assert log[1].short_id == first[:12]
    assert len(repo.log(max_count=1)) == 1

    now_ids, now = repo.vectors()
    assert "doc0004" not in now_ids
    assert (now[now_ids.index("doc0003")] == 0.25).all()
    old_ids, old = repo.vectors("HEAD~1")
    assert old_ids == ids(20)
    np.testing.assert_array_equal(old, x)


def test_export_is_readable_by_numpy(repo: stemmatic.Repo, tmp_path: Path) -> None:
    x = embeddings(50)
    repo.add(ids(50), x)
    repo.commit("x")
    assert repo.export(tmp_path / "out.npy") == 50
    np.testing.assert_array_equal(np.load(tmp_path / "out.npy"), x)
    assert (tmp_path / "out.ids.txt").read_text().split() == ids(50)


def test_iter_vectors_streams_batches_in_id_order(repo: stemmatic.Repo) -> None:
    x = embeddings(50)
    repo.add(ids(50), x)
    repo.commit("x")
    batches = repo.iter_vectors(batch_rows=16)
    assert (batches.rows, batches.dims) == (50, 16)
    got = list(batches)
    assert [len(b_ids) for b_ids, _ in got] == [16, 16, 16, 2]
    assert [i for b_ids, _ in got for i in b_ids] == ids(50)
    np.testing.assert_array_equal(np.concatenate([v for _, v in got]), x)
    assert list(batches) == []
    with pytest.raises(stemmatic.InvalidInputError):
        repo.iter_vectors(batch_rows=0)


def test_threads_can_share_one_iterator(repo: stemmatic.Repo) -> None:
    from concurrent.futures import ThreadPoolExecutor

    repo.add(ids(5000), embeddings(5000))
    repo.commit("x")
    batches = repo.iter_vectors(batch_rows=5)

    def drain() -> list[str]:
        return [i for b_ids, _ in batches for i in b_ids]

    with ThreadPoolExecutor(8) as pool:
        drained = [f.result() for f in [pool.submit(drain) for _ in range(8)]]
    assert sorted(i for got in drained for i in got) == ids(5000)


def test_ids_must_not_be_a_bare_str(repo: stemmatic.Repo) -> None:
    for call in (
        lambda: repo.add("ab", embeddings(2)),
        lambda: repo.add(["a"], embeddings(1), texts="x"),
        lambda: repo.rm("12"),
        lambda: repo.plan("ab"),
        lambda: repo.plan(["a"], texts="x"),
    ):
        with pytest.raises(TypeError, match="not a str"):
            call()
    with pytest.raises(stemmatic.InvalidInputError, match="exclusive"):
        repo.checkout("x", create=True, orphan=True)
    assert repo.head == "main"


def test_open_discovers_from_subdirectories(repo: stemmatic.Repo, tmp_path: Path) -> None:
    sub = tmp_path / "a" / "b"
    sub.mkdir(parents=True)
    assert stemmatic.Repo.open(sub).root == repo.root


def test_errors_map_to_exception_classes(
    repo: stemmatic.Repo, tmp_path_factory: pytest.TempPathFactory
) -> None:
    # A separate temp dir: anything under tmp_path would discover `repo` upward.
    with pytest.raises(stemmatic.NotARepoError):
        stemmatic.Repo.open(tmp_path_factory.mktemp("elsewhere"))
    with pytest.raises(stemmatic.RevisionError, match="no commits yet"):
        repo.vectors()
    with pytest.raises(stemmatic.InvalidInputError, match="nothing to commit"):
        repo.commit("empty")
    with pytest.raises(stemmatic.InvalidInputError, match="duplicate"):
        repo.add(["a", "a"], embeddings(2))
    with pytest.raises(stemmatic.InvalidInputError, match="2-D"):
        repo.add(["a"], np.zeros(16, dtype=np.float32))
    with pytest.raises(stemmatic.InvalidInputError, match="contains a line break"):
        repo.add(["a\nb"], embeddings(1))
    repo.add(ids(2), embeddings(2, 16))
    with pytest.raises(
        stemmatic.InvalidInputError, match=r"space mismatch: staged vectors are 16-d$"
    ):
        repo.add(ids(1, 5), embeddings(1, 32))
    assert issubclass(stemmatic.RevisionError, stemmatic.StemmaticError)


def test_damaged_store_files_are_corrupt_errors(repo: stemmatic.Repo, tmp_path: Path) -> None:
    repo.add(ids(3), embeddings(3))
    repo.commit("one")
    for shard in (tmp_path / ".stem/objects").rglob("*.arrow"):
        shard.unlink()
    with pytest.raises(stemmatic.CorruptError, match=r"object .+ is missing$"):
        repo.vectors()
    ref = tmp_path / ".stem/refs/heads/main"
    ref.write_bytes(b"\xef\xbb\xbf" + ref.read_bytes())
    with pytest.raises(stemmatic.CorruptError, match=r"main: doesn't hold a commit id$"):
        repo.vectors()


def test_every_error_has_its_class(repo: stemmatic.Repo, tmp_path: Path) -> None:
    with pytest.raises(stemmatic.InvalidInputError, match=r"missing\.npy"):
        repo.add_file(tmp_path / "missing.npy")
    repo.add(ids(2), embeddings(2))
    first = repo.commit("one")
    repo.checkout("side", create=True)
    repo.add(ids(1, 5), embeddings(1, seed=1), patch=True)
    repo.commit("side")
    repo.checkout("main")
    repo.add(ids(1, 6), embeddings(1, seed=2), patch=True)
    repo.commit("main")
    with pytest.raises(stemmatic.InvalidInputError, match="have diverged"):
        repo.merge("side")
    with pytest.raises(stemmatic.InvalidInputError, match="already a stemmatic repository"):
        stemmatic.Repo.init(tmp_path)

    repo.checkout(first)
    for call in (
        repo.model,
        lambda: repo.set_model("m@r2", local=True),
        lambda: repo.merge("side"),
        lambda: repo.promote("side"),
        lambda: repo.rollback(first),
    ):
        with pytest.raises(stemmatic.RevisionError, match="HEAD is detached"):
            call()

    stem = tmp_path / ".stem"
    for name, text, message in [
        ("HEAD", "garbage\n", "invalid HEAD"),
        ("config.toml", "format_version = 99\n", "unsupported format version 99"),
        ("config.toml", "[[[\n", "invalid config"),
    ]:
        (stem / name).write_bytes(text.encode())
        with pytest.raises(stemmatic.CorruptError, match=message):
            stemmatic.Repo.open(tmp_path).status()


def test_errors_pickle(tmp_path: Path) -> None:
    import pickle

    with pytest.raises(stemmatic.NotARepoError) as raised:
        stemmatic.Repo.open(tmp_path)
    e = raised.value
    assert type(e).__module__ == "stemmatic"
    back = pickle.loads(pickle.dumps(e))
    assert type(back) is stemmatic.NotARepoError
    assert back.args == e.args


def test_remotes(repo: stemmatic.Repo) -> None:
    assert repo.remotes() == {}
    repo.remote_add("origin", "hf://buckets/me/b")
    assert repo.remotes() == {"origin": "hf://buckets/me/b"}
    with pytest.raises(stemmatic.InvalidInputError):
        repo.remote_add("origin", "x")
    repo.remote_remove("origin")
    with pytest.raises(stemmatic.RemoteError):
        repo.remote_remove("origin")


def test_branches_checkout_and_merge(repo: stemmatic.Repo) -> None:
    repo.add(ids(10), embeddings(10))
    first = repo.commit("first")
    assert repo.head == "main"
    assert repo.branch("side") == first
    co = repo.checkout("side")
    assert (co.branch, co.commit, co.discarded_index) == ("side", first, False)
    repo.rm(ids(1))
    second = repo.commit("drop one")

    repo.checkout("main")
    m = repo.merge("side")
    assert (m.old, m.new, m.up_to_date) == (first, second, False)
    assert repo.branches() == {"main": second, "side": second}
    repo.delete_branch("side")

    assert repo.checkout(first[:8]).branch is None
    assert repo.head is None
    co = repo.checkout("model/other", orphan=True)
    assert (co.branch, co.commit) == ("model/other", None)
    repo.set_model("other@r1", local=True)
    repo.add(ids(5), embeddings(5, dims=8))
    with pytest.raises(stemmatic.InvalidInputError, match="staged changes"):
        repo.checkout("main")
    assert repo.checkout("main", force=True).discarded_index
    with pytest.raises(stemmatic.InvalidInputError):
        repo.merge("main", ff_only=False)


def test_gc_removes_only_unreachable_objects(repo: stemmatic.Repo) -> None:
    repo.add(ids(10), embeddings(10))
    first = repo.commit("first")
    assert repo.gc().objects == []

    repo.add(ids(5, start=100), embeddings(5, seed=1))  # staged, never committed
    repo.checkout("main", force=True)  # same branch: the index stays
    assert repo.gc(dry_run=True).objects == []
    assert repo.reset()  # discards it, leaving its shard for gc
    assert repo.status().new == 0
    assert not repo.reset()

    dry = repo.gc(dry_run=True)
    assert dry.dry_run
    assert [kind for _, kind, _ in dry.objects] == ["arrow"]
    real = repo.gc()
    assert real.objects == dry.objects
    assert real.bytes == dry.bytes > 0
    assert real.skipped == []
    assert repo.gc().objects == []
    assert len(repo.vectors(first)[0]) == 10


def test_show_chunk_and_history(repo: stemmatic.Repo) -> None:
    x = embeddings(3)
    repo.add(["a", "b", "c"], x, texts=["A", "B", "C"])
    first = repo.commit("first")
    repo.add(["b"], embeddings(1, seed=5), texts=["B"], patch=True)
    repo.add(["c"], x[2:3], texts=["C2"], patch=True)  # same vector
    with pytest.raises(
        stemmatic.InvalidInputError, match=r"space mismatch: branch main is normalized$"
    ):
        repo.add(["d"], 2 * embeddings(1), patch=True)
    second = repo.commit("second")

    info = repo.show()
    assert (info.id, info.parents, info.rows) == (second, [first], 3)
    assert repo.show("HEAD~1").chunker_fp is None  # only commits before 0.11 have one
    assert info.fingerprint == repo.log()[0].fingerprint
    assert len(info.fingerprint) == 64

    a = repo.chunk("a", first)
    assert a is not None
    assert a.commit == first
    assert a.text is None
    np.testing.assert_array_equal(a.vector, x[0])
    assert repo.chunk("zzz") is None

    def kinds(chunk_id: str) -> list[tuple[str, str, bool, bool]]:
        h = repo.chunk_history(chunk_id)
        return [(c.commit, c.kind, c.vector_changed, c.text_changed) for c in h]

    assert kinds("a") == [(first, "added", False, False)]
    assert kinds("b") == [(second, "modified", True, False), (first, "added", False, False)]
    assert kinds("c") == [(second, "modified", False, True), (first, "added", False, False)]


def test_rollback(repo: stemmatic.Repo) -> None:
    repo.add(ids(3), embeddings(3))
    first = repo.commit("a")
    repo.checkout("model/b", orphan=True)
    repo.set_model("b@r1", local=True)
    repo.add(ids(2), embeddings(2, dims=8))
    repo.commit("b")
    repo.checkout("main")
    promoted = repo.promote("model/b").new

    with pytest.raises(stemmatic.RevisionError, match="not in main's first-parent history"):
        repo.rollback("model/b")
    back = repo.rollback("HEAD~1")
    assert (back.old, back.fast_forward, back.added, back.removed) == (promoted, False, 1, 0)
    assert repo.show().parents == [promoted]
    assert repo.show().message == f"rollback {first[:12]}"
    with pytest.raises(stemmatic.InvalidInputError, match="empty commit message"):
        repo.rollback(first, message=" \n")
    assert repo.vectors()[0] == repo.vectors(first)[0]


def test_status_and_plan(repo: stemmatic.Repo) -> None:
    s = repo.status()
    assert (s.branch, s.commit, s.clean) == ("main", None, True)
    texts = [f"text {i}" for i in range(6)]
    p = repo.plan(ids(6), texts=texts)
    assert (p.commit, p.new) == (None, ids(6))

    repo.add(ids(6), embeddings(6), texts=texts)
    s = repo.status()
    assert (s.new, s.existing, s.deleted, s.clean, s.patch) == (6, 0, 0, False, False)
    first = repo.commit("first")
    assert repo.status().clean

    # Edit two texts, drop one chunk, add one: plan says exactly that.
    edited = [*texts[:5], "text 6"]
    edited[1] = "changed"
    edited[3] = "changed too"
    names = [*ids(5), "doc0006"]
    p = repo.plan(names, texts=edited)
    assert p.commit == first
    assert (p.new, p.stale, p.deleted, p.unchanged) == (
        ["doc0006"],
        ["doc0001", "doc0003"],
        ["doc0005"],
        3,
    )
    assert p.all_stale is None

    # The committed hashes, passed back as precomputed text hashes (hex or bytes): unchanged.
    stored = [repo.chunk(i).text_hash for i in ids(6)]
    as_bytes = [bytes.fromhex(h) for h in stored]
    assert repo.plan(ids(6), text_hashes=stored).unchanged == 6
    assert repo.plan(ids(6), text_hashes=as_bytes).unchanged == 6
    # Only source hashes, but the commit recorded text hashes: every kept chunk is stale.
    no_text = repo.plan(ids(6), source_hashes=["ab" * 32] * 6)
    assert (no_text.unchanged, no_text.all_stale) == (0, "text_hash")

    repo.rm(p.deleted)
    s = repo.status()
    assert (s.deleted, s.new, s.patch) == (1, 0, True)
    # rm is a patch: a whole set can't join it.
    with pytest.raises(
        stemmatic.InvalidInputError, match="staged changes are a patch; this add is a whole set"
    ):
        repo.add(ids(6), embeddings(6, seed=9))

    # The other way round: vectors added without lineage record no text hash.
    repo.add(ids(6), embeddings(6, seed=9), patch=True)
    repo.commit("no lineage")
    assert repo.plan(ids(6), texts=texts).all_stale == "unrecorded_text_hash"


def test_normalization_is_detected_and_nan_refused(repo: stemmatic.Repo) -> None:
    repo.add(ids(4), embeddings(4))
    repo.commit("unit rows")
    info = repo.show()
    assert (info.normalized, info.model, info.model_revision) == (True, "m", "r1")
    x = 3 * embeddings(4, seed=1)
    x[0] /= 3  # one unit-length row of four: not a normalized set
    with pytest.raises(stemmatic.InvalidInputError, match=r"branch main is normalized$"):
        repo.add(ids(4, start=10), x)
    x = embeddings(4, seed=2)
    x[3] *= 2  # three of four: refused
    with pytest.raises(stemmatic.InvalidInputError, match="3 of 4 vectors have unit length"):
        repo.add(ids(4, start=20), x)
    x[3, 0] = np.nan
    with pytest.raises(stemmatic.InvalidInputError, match='vector "doc0023" has a NaN'):
        repo.add(ids(4, start=20), x)


def test_a_branch_that_isnt_normalized_takes_unit_rows(repo: stemmatic.Repo) -> None:
    repo.add(ids(4), 3 * embeddings(4))
    repo.commit("not normalized")
    repo.add(ids(2), embeddings(2, seed=1), patch=True)  # unit length by chance
    repo.commit("patch")
    assert repo.show().normalized is False
