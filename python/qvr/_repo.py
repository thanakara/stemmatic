"""Typed Python API over the Rust core (`qvr._qvr`)."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from qvr import _qvr

logger = logging.getLogger(__name__)


def _hex(h: bytes | str | None) -> str | None:
    """A 32-byte hash as 64 hex characters (hex strings pass through)."""
    if h is None or isinstance(h, str):
        return h
    if len(h) != 32:
        raise _qvr.InvalidInputError(f"a hash must be 32 bytes, got {len(h)}")
    return h.hex()


@dataclass(frozen=True)
class CommitInfo:
    id: str
    parents: list[str]
    message: str
    created_at: str
    rows: int
    dims: int
    dtype: str
    normalized: bool
    model: str | None
    model_revision: str | None
    segments: int
    shards: int
    fingerprint: str
    """blake3 of the embedding space (model, dims, dtype, normalized)."""
    chunker_fp: str | None

    @property
    def short_id(self) -> str:
        return self.id[:12]


@dataclass(frozen=True)
class Upstream:
    remote: str
    commit: str
    """The remote-tracking ref `<remote>/<branch>`."""
    ahead: int
    behind: int


@dataclass(frozen=True)
class Status:
    branch: str | None
    """The current branch (None when HEAD is detached)."""
    commit: str | None
    """The commit HEAD points to (None on a branch with no commits)."""
    new: int
    updated: int
    deleted: int
    """What committing the staged changes would do, relative to HEAD."""
    snapshot: bool
    upstreams: list[Upstream]

    @property
    def clean(self) -> bool:
        """Nothing is staged."""
        return not (self.new or self.updated or self.deleted or self.snapshot)


@dataclass(frozen=True)
class Plan:
    commit: str | None
    """The commit compared with (None: nothing committed, everything is new)."""
    new: list[str]
    stale: list[str]
    """In both, but the text or source changed (or is known on one side only): re-embed."""
    deleted: list[str]
    unchanged: int
    all_stale: str | None
    """Set to "model" or "chunker" when that change makes every chunk stale."""


@dataclass(frozen=True)
class ChunkInfo:
    id: str
    commit: str
    """The commit it was looked up in."""
    shard: str
    row: int
    text_hash: str | None
    source_hash: str | None
    text: str | None
    """Only kept when added with `store_text=True`."""
    vector: np.ndarray


@dataclass(frozen=True)
class ChunkChange:
    commit: str
    kind: str
    """One of "added", "deleted" or "modified"."""
    vector_changed: bool
    """Re-embedded: the vector bytes differ (a new location alone doesn't count)."""
    text_changed: bool
    source_changed: bool


@dataclass(frozen=True)
class EvalSet:
    name: str
    k: int
    """Results compared per query."""
    query_ids: list[str]
    texts: list[str | None]
    vectors: dict[str, np.ndarray]
    """Space fingerprint → query vectors in that space, one row per query id."""


@dataclass(frozen=True)
class Moved:
    chunk_id: str
    distance: float
    """Cosine distance, 1 - cos(a, b)."""


@dataclass(frozen=True)
class Drift:
    """Cosine distance of the re-embedded chunks (all zero when none were)."""

    count: int
    mean: float
    p50: float
    p95: float
    max: float
    most_moved: list[Moved]
    """Largest distance first."""


@dataclass(frozen=True)
class QueryChange:
    id: str
    text: str | None
    jaccard: float
    recall: float
    entered: list[str]
    """In B's top-k but not A's, in B's rank order."""
    left: list[str]
    """In A's top-k but not B's, in A's rank order."""


@dataclass(frozen=True)
class EvalReport:
    name: str
    k: int
    queries: int
    jaccard: float
    """Mean over queries of the top-k ids' intersection size over their union size."""
    recall: float
    """Mean over queries of the share of A's top-k that B's top-k still contains."""
    most_changed: list[QueryChange]
    """Only queries whose results changed, lowest Jaccard first."""


@dataclass(frozen=True)
class DiffReport:
    a: str
    b: str
    same_space: bool
    """Both commits have the same space fingerprint (model, dims, dtype, normalized)."""
    added: int
    removed: int
    reembedded: int
    """In both, with different vector bytes."""
    unchanged: int
    drift: Drift | None
    """None across spaces: vectors from different models aren't comparable."""
    eval: EvalReport | None

    @classmethod
    def _from(cls, d: dict) -> DiffReport:
        drift, ev = d.pop("drift"), d.pop("eval")
        if drift is not None:
            drift["most_moved"] = [Moved(*m) for m in drift["most_moved"]]
            drift = Drift(**drift)
        if ev is not None:
            ev["most_changed"] = [QueryChange(**q) for q in ev["most_changed"]]
            ev = EvalReport(**ev)
        return cls(**d, drift=drift, eval=ev)


@dataclass(frozen=True)
class CheckoutResult:
    branch: str | None
    """The branch HEAD is on (None when detached)."""
    commit: str | None
    """The commit HEAD points to (None on a branch with no commits)."""
    discarded_index: bool


@dataclass(frozen=True)
class MergeResult:
    branch: str
    old: str | None
    new: str

    @property
    def up_to_date(self) -> bool:
        return self.old == self.new


@dataclass(frozen=True)
class PromoteResult:
    branch: str
    old: str | None
    new: str
    fast_forward: bool
    """The branch moved to the revision itself (same lineage); no commit was written."""

    @property
    def up_to_date(self) -> bool:
        return self.old == self.new


@dataclass(frozen=True)
class GcResult:
    objects: list[tuple[str, str, int]]
    """Unreachable objects as (id, kind, bytes); kind is "arrow" or "json"."""
    skipped: list[tuple[str, str, str]]
    """Objects that couldn't be deleted (e.g. still mapped on Windows) as (id, kind, reason)."""
    tmp_files: int
    tmp_bytes: int
    dry_run: bool

    @property
    def bytes(self) -> int:
        """Bytes freed (or that would be freed) by the deleted objects."""
        return sum(size for _, _, size in self.objects)


@dataclass(frozen=True)
class PushResult:
    branch: str
    old: str | None
    """The remote branch before the push (None if it was new)."""
    new: str
    objects: int
    bytes: int

    @property
    def up_to_date(self) -> bool:
        return self.old == self.new


@dataclass(frozen=True)
class FetchResult:
    updated: list[tuple[str, str | None, str]]
    """Remote branches whose tracking ref moved: (branch, old, new)."""
    objects: int
    bytes: int


@dataclass(frozen=True)
class PullResult:
    branch: str
    old: str | None
    new: str
    fetch: FetchResult

    @property
    def up_to_date(self) -> bool:
        return self.old == self.new


def _fetch_result(d: dict) -> FetchResult:
    return FetchResult(
        updated=[tuple(u) for u in d["updated"]], objects=d["objects"], bytes=d["bytes"]
    )


class _Tqdm:
    """Transfer progress as a tqdm bar on stderr (one bar per transfer)."""

    def __init__(self) -> None:
        self._bar = None

    def start(self, files: int, total: int) -> None:
        from tqdm.auto import tqdm

        self.finish()
        self._bar = tqdm(
            total=total,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=f"{files} objects",
            leave=False,
        )

    def advance(self, n: int) -> None:
        if self._bar is not None:
            self._bar.update(n)

    def finish(self) -> None:
        if self._bar is not None:
            self._bar.close()
            self._bar = None


class Repo:
    """A qvr repository (a `.qvr/` directory and the working directory around it)."""

    def __init__(self, inner: _qvr.Repo) -> None:
        self._inner = inner

    @classmethod
    def init(cls, path: str | os.PathLike[str] = ".") -> Repo:
        """Create an empty repository in `path`."""
        return cls(_qvr.Repo.init(Path(path)))

    @classmethod
    def open(cls, path: str | os.PathLike[str] = ".") -> Repo:
        """Open the repository at or above `path`."""
        return cls(_qvr.Repo.open(Path(path)))

    @property
    def root(self) -> Path:
        """The `.qvr/` directory."""
        return Path(self._inner.root)

    def add(
        self,
        ids: Sequence[str],
        vectors: np.ndarray,
        *,
        model: str | None = None,
        model_revision: str | None = None,
        normalized: bool = False,
        snapshot: bool = False,
        threads: int | None = None,
        texts: Sequence[str | None] | None = None,
        source_hashes: Sequence[bytes | str | None] | None = None,
        store_text: bool = False,
    ) -> int:
        """Stage `vectors` (rows x dims) under `ids`; returns the number of rows staged.

        A C-contiguous float32 array is read in place, without copying; don't modify it while
        `add` runs. Anything else (other dtypes, strided views) is converted first, which copies.

        Lineage (optional, one entry per id): `texts` are hashed (blake3) to detect stale chunks
        and kept only with `store_text=True`; `source_hashes` identify each chunk's source
        document (32 bytes or 64 hex characters).
        """
        array = np.asarray(vectors)
        if array.ndim != 2:
            raise _qvr.InvalidInputError(
                f"vectors must be 2-D (rows, dims), got shape {array.shape}"
            )
        converted = np.ascontiguousarray(array, dtype=np.float32)
        if converted is not array:
            logger.debug(
                "converted vectors (%s, %s) to C-contiguous float32", array.dtype, array.shape
            )
        rows, shards = self._inner.add(
            list(ids),
            converted,
            model=model,
            model_revision=model_revision,
            normalized=normalized,
            snapshot=snapshot,
            threads=threads,
            texts=None if texts is None else list(texts),
            source_hashes=None if source_hashes is None else [_hex(h) for h in source_hashes],
            store_text=store_text,
        )
        logger.info("staged %d rows in %d shard(s)", rows, shards)
        return rows

    def add_file(
        self,
        path: str | os.PathLike[str],
        *,
        ids_path: str | os.PathLike[str] | None = None,
        model: str | None = None,
        model_revision: str | None = None,
        normalized: bool = False,
        snapshot: bool = False,
        threads: int | None = None,
        store_text: bool = False,
    ) -> int:
        """Stage a file: `.npy` / `.safetensors` (ids from `ids_path`, default `<stem>.ids.txt`)
        or a `.parquet` / `.arrow` table (`id`, `vector`, optional lineage columns)."""
        rows, shards = self._inner.add_file(
            Path(path),
            ids=None if ids_path is None else Path(ids_path),
            model=model,
            model_revision=model_revision,
            normalized=normalized,
            snapshot=snapshot,
            threads=threads,
            store_text=store_text,
        )
        logger.info("staged %d rows from %s in %d shard(s)", rows, path, shards)
        return rows

    def rm(self, ids: Sequence[str]) -> int:
        """Stage deletion of `ids`."""
        return self._inner.rm(list(ids))

    def commit(self, message: str, *, chunker_fp: str | None = None) -> str:
        """Commit the staged changes; returns the commit id."""
        commit_id = self._inner.commit(message, chunker_fp=chunker_fp)
        logger.info("committed %s", commit_id[:12])
        return commit_id

    def remotes(self) -> dict[str, str]:
        """Configured remotes as `{name: url}`."""
        return self._inner.remotes()

    def remote_add(self, name: str, url: str) -> None:
        """Add a remote: `hf://buckets/<user>/<bucket>[/<prefix>]` or a local directory."""
        self._inner.remote_add(name, url)

    def remote_remove(self, name: str) -> None:
        """Remove a remote and its tracking refs."""
        self._inner.remote_remove(name)

    def push(
        self,
        remote: str = "origin",
        branch: str | None = None,
        *,
        force: bool = False,
        progress: bool = True,
    ) -> PushResult:
        """Upload `branch`'s (default: the current one) missing objects, then move the remote
        branch. Raises NonFastForwardError if the remote moved on, unless `force`."""
        d = self._inner.push(remote, branch, force, _Tqdm() if progress else None)
        result = PushResult(**d)
        logger.info(
            "pushed %s to %s: %d objects, %d bytes", result.branch, remote, d["objects"], d["bytes"]
        )
        return result

    def push_delete(self, branch: str, remote: str = "origin") -> str:
        """Delete `branch` on `remote` (`push --delete`) and its tracking ref; returns the
        commit it pointed to. Its objects stay on the remote."""
        old = self._inner.push_delete(remote, branch)
        logger.info("deleted %s/%s (was %s)", remote, branch, old[:12])
        return old

    def fetch(self, remote: str = "origin", *, progress: bool = True) -> FetchResult:
        """Download everything on `remote`'s branches and update `<remote>/<branch>`."""
        return _fetch_result(self._inner.fetch(remote, _Tqdm() if progress else None))

    def pull(
        self, remote: str = "origin", branch: str | None = None, *, progress: bool = True
    ) -> PullResult:
        """Fetch, then fast-forward the current branch to `<remote>/<branch>` (default: the
        same name). Raises RemoteError if the histories have diverged."""
        d = self._inner.pull(remote, branch, _Tqdm() if progress else None)
        return PullResult(
            branch=d["branch"], old=d["old"], new=d["new"], fetch=_fetch_result(d["fetch"])
        )

    @property
    def head(self) -> str | None:
        """The current branch, or None when HEAD is detached."""
        return self._inner.head

    def branches(self) -> dict[str, str]:
        """Every branch as `{name: commit id}`, sorted by name."""
        return dict(self._inner.branches())

    def branch(self, name: str, start: str = "HEAD") -> str:
        """Create branch `name` at revision `start`; returns its commit id."""
        return self._inner.branch(name, start)

    def delete_branch(self, name: str, *, force: bool = False) -> str:
        """Delete `name` (refused if its commits are on no other branch, unless `force`)."""
        return self._inner.delete_branch(name, force)

    def checkout(
        self, target: str, *, create: bool = False, orphan: bool = False, force: bool = False
    ) -> CheckoutResult:
        """Point HEAD at branch `target`, or detach it at any other revision.

        `create` makes branch `target` at the current commit first (staged changes carry
        over); `orphan` starts a branch with no commits, e.g. for another model. Staged
        changes are otherwise refused unless `force`, which discards them.
        """
        return CheckoutResult(**self._inner.checkout(target, create, orphan, force))

    def merge(self, revision: str, *, ff_only: bool = True) -> MergeResult:
        """Fast-forward the current branch to `revision` (the only kind of merge)."""
        if not ff_only:
            raise _qvr.InvalidInputError("only fast-forward merges are supported")
        return MergeResult(**self._inner.merge_ff_only(revision))

    def promote(self, revision: str, *, message: str | None = None) -> PromoteResult:
        """Switch the current branch to `revision`'s vectors, e.g. `repo.promote("model/b")`
        on `main` once model b won the comparison.

        Writes one commit with `revision`'s content and the branch tip plus `revision` as
        parents. Nothing is mixed: the branch then holds exactly `revision`'s vectors. Its
        history is kept, so it pushes, and other clones pull it, as a fast-forward. Promoting a
        revision already in the branch's history (e.g. `"main~1"`) rolls a promotion back.
        """
        result = PromoteResult(**self._inner.promote(revision, message=message))
        logger.info("promoted %s onto %s: %s", revision, result.branch, result.new[:12])
        return result

    def status(self) -> Status:
        """The current branch, staged changes, and how it compares with each remote."""
        d = self._inner.status()
        d["upstreams"] = [Upstream(*u) for u in d["upstreams"]]
        return Status(**d)

    def plan(
        self,
        ids: Sequence[str],
        *,
        texts: Sequence[str | None] | None = None,
        text_hashes: Sequence[bytes | str | None] | None = None,
        source_hashes: Sequence[bytes | str | None] | None = None,
        model: str | None = None,
        model_revision: str | None = None,
        chunker_fp: str | None = None,
        revision: str | None = None,
    ) -> Plan:
        """What to re-embed: compare your current chunks with `revision` (default HEAD).

        Pass one entry per id: `texts` (hashed exactly as `add` does) or precomputed
        `text_hashes`, and optionally `source_hashes`. No vectors are needed. A different
        `model` or `chunker_fp` than the commit recorded makes every chunk stale.
        """
        d = self._inner.plan(
            list(ids),
            texts=None if texts is None else list(texts),
            text_hashes=None if text_hashes is None else [_hex(h) for h in text_hashes],
            source_hashes=None if source_hashes is None else [_hex(h) for h in source_hashes],
            model=model,
            model_revision=model_revision,
            chunker_fp=chunker_fp,
            revision=revision,
        )
        plan = Plan(**d)
        logger.info(
            "plan: %d new, %d stale, %d deleted, %d unchanged",
            len(plan.new),
            len(plan.stale),
            len(plan.deleted),
            plan.unchanged,
        )
        return plan

    def show(self, revision: str = "HEAD") -> CommitInfo:
        """The commit `revision` resolves to."""
        return CommitInfo(**self._inner.show(revision))

    def chunk(self, chunk_id: str, revision: str = "HEAD") -> ChunkInfo | None:
        """`chunk_id`'s record, lineage and vector in `revision`, or None if it isn't there."""
        d = self._inner.chunk(chunk_id, revision)
        return None if d is None else ChunkInfo(**d)

    def chunk_history(self, chunk_id: str, revision: str = "HEAD") -> list[ChunkChange]:
        """Commits from `revision` back where `chunk_id` was added, deleted, re-embedded or had
        its text/source change, newest first."""
        return [ChunkChange(**d) for d in self._inner.chunk_history(chunk_id, revision)]

    def eval_save(
        self,
        name: str,
        query_ids: Sequence[str],
        vectors: Mapping[str, np.ndarray],
        *,
        texts: Sequence[str | None] | None = None,
        k: int = 10,
        force: bool = False,
    ) -> None:
        """Store eval set `name` in `.qvr/evals/`, for comparing revisions by search results.

        `vectors` maps a revision (e.g. `"main"`, `"model/b"`) to the query vectors embedded
        with that revision's model, one row per query id. qvr stores them under the revision's
        space fingerprint, so they stay valid while the branch keeps that model. A fingerprint
        works as a key too. An existing set is replaced only with `force`.
        """
        pairs = []
        for key, value in vectors.items():
            array = np.asarray(value)
            if array.ndim != 2:
                raise _qvr.InvalidInputError(
                    f"vectors[{key!r}] must be 2-D (queries, dims), got shape {array.shape}"
                )
            pairs.append((key, np.ascontiguousarray(array, dtype=np.float32)))
        self._inner.eval_save(
            name,
            list(query_ids),
            pairs,
            texts=None if texts is None else list(texts),
            k=k,
            force=force,
        )
        logger.info("saved eval set %s: %d queries, %d space(s)", name, len(query_ids), len(pairs))

    def evals(self) -> list[str]:
        """Names of the stored eval sets, sorted."""
        return self._inner.evals()

    def eval_load(self, name: str | os.PathLike[str]) -> EvalSet:
        """Eval set `name` from `.qvr/evals/`, or the eval set file at that path."""
        return EvalSet(**self._inner.eval_load(os.fspath(name)))

    def diff(
        self,
        a: str,
        b: str = "HEAD",
        *,
        eval: str | os.PathLike[str] | None = None,
        queries: Mapping[str, np.ndarray] | None = None,
        texts: Sequence[str] | None = None,
        embed: Callable[[list[str], str], np.ndarray] | None = None,
        query_ids: Sequence[str] | None = None,
        k: int | None = None,
        top: int = 10,
    ) -> DiffReport:
        """Compare revision `a` with `b`: added / removed / re-embedded chunks, cosine drift
        (same model only), and optionally how each side's top-k search results differ.

        Search results are compared with one of:

        - `eval`: a saved eval set (name from `evals()`, or a path).
        - `queries`: `{revision: vectors}`, the queries embedded with each side's model, one
          row per query (a space fingerprint works as a key too).
        - `texts` + `embed`: `embed(texts, revision)` returns the vectors for that revision's
          model (see `show(revision).model`); it's called once per space.

        This works across models, e.g. `diff("main", "model/b", ...)` on a branch per model.
        `k` defaults to the eval set's (10 for ad-hoc queries); `top` caps the most-moved and
        most-changed lists. `query_ids` names ad-hoc queries (default q0, q1, ...).
        """
        if sum(x is not None for x in (eval, queries, embed)) > 1:
            raise _qvr.InvalidInputError("pass one of eval, queries or embed")
        if embed is not None:
            if texts is None:
                raise _qvr.InvalidInputError("embed needs texts")
            texts = list(texts)
            queries = {a: embed(texts, a)}
            if self.show(b).fingerprint != self.show(a).fingerprint:
                queries[b] = embed(texts, b)
        pairs = None
        if queries is not None:
            pairs = []
            for key, value in queries.items():
                array = np.asarray(value)
                if array.ndim != 2:
                    raise _qvr.InvalidInputError(
                        f"queries[{key!r}] must be 2-D (queries, dims), got shape {array.shape}"
                    )
                pairs.append((key, np.ascontiguousarray(array, dtype=np.float32)))
        report = DiffReport._from(
            self._inner.diff(
                a,
                b,
                eval=None if eval is None else os.fspath(eval),
                queries=pairs,
                query_ids=None if query_ids is None else list(query_ids),
                texts=None if texts is None else list(texts),
                k=k,
                top=top,
            )
        )
        logger.info(
            "diff %s..%s: %d added, %d removed, %d re-embedded, %d unchanged",
            a,
            b,
            report.added,
            report.removed,
            report.reembedded,
            report.unchanged,
        )
        return report

    def gc(self, *, dry_run: bool = False) -> GcResult:
        """Delete objects no branch, remote-tracking ref, HEAD or staged change can reach.
        With `dry_run`, only report them."""
        result = GcResult(**self._inner.gc(dry_run))
        logger.info(
            "gc%s: %d objects, %d bytes",
            " (dry run)" if dry_run else "",
            len(result.objects),
            result.bytes,
        )
        return result

    def resolve(self, revision: str = "HEAD") -> str:
        """Commit id for `revision` (HEAD, HEAD~n, branch, remote/branch, hash prefix)."""
        return self._inner.resolve(revision)

    def log(self, revision: str = "HEAD", max_count: int | None = None) -> list[CommitInfo]:
        """History from `revision`, newest first."""
        return [CommitInfo(**d) for d in self._inner.log(revision, max_count)]

    def vectors(self, revision: str = "HEAD") -> tuple[list[str], np.ndarray]:
        """(ids, vectors) of `revision`, sorted by id."""
        return self._inner.vectors(revision)

    def export(
        self,
        path: str | os.PathLike[str],
        revision: str = "HEAD",
        ids_path: str | os.PathLike[str] | None = None,
    ) -> int:
        """Write `revision` to a `.npy` file plus ids (default `<stem>.ids.txt`)."""
        out = Path(path)
        ids_out = Path(ids_path) if ids_path is not None else out.with_name(f"{out.stem}.ids.txt")
        return self._inner.export(revision, out, ids_out)
