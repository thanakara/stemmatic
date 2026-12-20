"""Typed Python API over the Rust core (`stemmatic._stemmatic`)."""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from stemmatic import _stemmatic

logger = logging.getLogger(__name__)


def _hex(h: bytes | str | None) -> str | None:
    """A 32-byte hash as 64 hex characters (hex strings pass through)."""
    if h is None or isinstance(h, str):
        return h
    if len(h) != 32:
        raise _stemmatic.InvalidInputError(f"a hash must be 32 bytes, got {len(h)}")
    return h.hex()


def _hexes(hashes: Sequence[bytes | str | None] | None) -> list[str | None] | None:
    return None if hashes is None else [_hex(h) for h in hashes]


def _strs[T: str | None](name: str, values: Sequence[T]) -> list[T]:
    """`values` as a list; a bare str is refused, since it would split into 1-char entries."""
    if isinstance(values, str):
        raise TypeError(f"{name} must be a sequence of str, not a str")
    return list(values)


@dataclass(frozen=True)
class Model:
    name: str
    revision: str | None
    """The full commit sha for a Hub model; as given for a local one."""

    def __str__(self) -> str:
        return self.name if self.revision is None else f"{self.name}@{self.revision}"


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
    """Only on commits made before 0.11, which recorded a chunker fingerprint."""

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
    existing: int
    """Staged ids HEAD already has; their vectors are compared with HEAD's at commit."""
    deleted: int
    """What committing the staged changes would do, relative to HEAD, counted by id."""
    patch: bool
    """The staged changes are a patch (`add(patch=True)`, `rm`); otherwise a whole set."""
    upstreams: list[Upstream]

    @property
    def clean(self) -> bool:
        """Nothing is staged."""
        return not (self.new or self.existing or self.deleted)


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
    """Why every kept chunk is stale: "text_hash" / "source_hash" (the input has none of that
    hash, but the commit records it), or "unrecorded_text_hash" / "unrecorded_source_hash" (the
    input has that hash, but the commit records none, e.g. its vectors were added without
    lineage)."""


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
class Moved:
    chunk_id: str
    distance: float
    """Cosine distance, 1 - cos(a, b)."""


@dataclass(frozen=True)
class Drift:
    """Cosine distance of the changed chunks (all zero when none were)."""

    count: int
    mean: float
    p50: float
    p95: float
    max: float
    most_moved: list[Moved]
    """Largest distance first."""


@dataclass(frozen=True)
class DiffReport:
    a: str
    b: str
    same_space: bool
    """Both commits have the same space fingerprint (model, dims, dtype, normalized)."""
    added: int
    removed: int
    changed: int
    """In both, with different vector bytes."""
    unchanged: int
    drift: Drift | None
    """None across spaces: vectors from different models aren't comparable."""

    @classmethod
    def _from(cls, d: dict) -> DiffReport:
        drift = d.pop("drift")
        if drift is not None:
            drift["most_moved"] = [Moved(*m) for m in drift["most_moved"]]
            drift = Drift(**drift)
        return cls(**d, drift=drift)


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
    added: int
    """Chunk ids the branch gained (all of them on a branch with no commits)."""
    removed: int
    """Chunk ids the branch lost: promote replaces the whole set."""
    lost_hashes: list[str]
    """Hash kinds ("text_hash", "source_hash") the branch recorded and the revision doesn't."""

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
    gone: list[tuple[str, str]] = field(default_factory=list)
    """Tracking refs whose branch is gone from the remote: (branch, last known commit)."""
    pruned: list[str] = field(default_factory=list)
    """The branches of `gone` whose tracking ref was deleted: all of them with
    `fetch(prune=True)`; otherwise those in the way of a remote branch's (`x` once the remote
    has `x/y`, or the reverse)."""


@dataclass(frozen=True)
class PullResult:
    branch: str
    old: str | None
    new: str
    fetch: FetchResult

    @property
    def up_to_date(self) -> bool:
        return self.old == self.new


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
    """A stemmatic repository (a `.stem/` directory and the working directory around it)."""

    def __init__(self, inner: _stemmatic.Repo) -> None:
        self._inner = inner

    @classmethod
    def init(cls, path: str | os.PathLike[str] = ".") -> Repo:
        """Create an empty repository in `path`."""
        return cls(_stemmatic.Repo.init(Path(path)))

    @classmethod
    def open(cls, path: str | os.PathLike[str] = ".") -> Repo:
        """Open the repository at or above `path`."""
        return cls(_stemmatic.Repo.open(Path(path)))

    @property
    def root(self) -> Path:
        """The `.stem/` directory."""
        return Path(self._inner.root)

    def add(
        self,
        ids: Sequence[str],
        vectors: np.ndarray,
        *,
        patch: bool = False,
        threads: int | None = None,
        texts: Sequence[str | None] | None = None,
        source_hashes: Sequence[bytes | str | None] | None = None,
        store_text: bool = False,
    ) -> int:
        """Stage `vectors` (rows x dims) under `ids`; returns the number of rows staged.

        By default the adds staged together are the whole set: on commit, ids none of them has
        are deleted. With `patch=True` only these ids change; `rm` is a patch too, and the two
        kinds don't mix in one staging (InvalidInputError).

        A C-contiguous float32 array is read in place, without copying; don't modify it while
        `add` runs. Anything else (other dtypes, strided views) is converted first, which copies.

        The rows get the branch's configured model (`set_model`; none raises
        InvalidInputError). Normalization is detected: all rows unit length means normalized;
        most but not all raises InvalidInputError, as does a NaN or infinite value. A
        normalized branch takes unit-length rows only; one that isn't takes any rows.

        Lineage (optional, one entry per id): `texts` are hashed (blake3) to detect stale chunks
        and kept only with `store_text=True`; `source_hashes` identify each chunk's source
        document (32 bytes or 64 hex characters).
        """
        array = np.asarray(vectors)
        if array.ndim != 2:
            raise _stemmatic.InvalidInputError(
                f"vectors must be 2-D (rows, dims), got shape {array.shape}"
            )
        converted = np.ascontiguousarray(array, dtype=np.float32)
        if converted is not array:
            logger.debug(
                "converted vectors (%s, %s) to C-contiguous float32", array.dtype, array.shape
            )
        rows, shards = self._inner.add(
            _strs("ids", ids),
            converted,
            patch=patch,
            threads=threads,
            texts=None if texts is None else _strs("texts", texts),
            source_hashes=_hexes(source_hashes),
            store_text=store_text,
        )
        logger.info("staged %d rows in %d shard(s)", rows, shards)
        return rows

    def add_file(
        self,
        path: str | os.PathLike[str],
        *,
        ids_path: str | os.PathLike[str] | None = None,
        patch: bool = False,
        threads: int | None = None,
        store_text: bool = False,
    ) -> int:
        """Stage a file: `.npy` / `.safetensors` (ids from `ids_path`, default `<stem>.ids.txt`)
        or a `.parquet` / `.arrow` table (`id`, `vector`, optional lineage columns). Whole set
        or patch, model and normalization as in `add`."""
        rows, shards = self._inner.add_file(
            Path(path),
            ids=None if ids_path is None else Path(ids_path),
            patch=patch,
            threads=threads,
            store_text=store_text,
        )
        logger.info("staged %d rows from %s in %d shard(s)", rows, path, shards)
        return rows

    def rm(self, ids: Sequence[str]) -> int:
        """Stage deletion of `ids` (a patch) on the current branch; returns how many of them
        the branch has."""
        return self._inner.rm(_strs("ids", ids))

    def reset(self) -> bool:
        """Discard all staged changes, e.g. a whole set added without `patch=True`; returns
        whether anything was staged. Commits and branches stay as they are."""
        discarded = self._inner.reset()
        if discarded:
            logger.info("discarded staged changes")
        return discarded

    def commit(self, message: str) -> str:
        """Commit the staged changes; returns the commit id.

        The message is cleaned up as git does (trailing whitespace, outer blank lines); one with
        nothing left raises InvalidInputError, as does an empty `message` to promote or rollback.
        """
        commit_id = self._inner.commit(message)
        logger.info("committed %s", commit_id[:12])
        return commit_id

    def remotes(self) -> dict[str, str]:
        """Configured remotes as `{name: url}`."""
        return self._inner.remotes()

    def remote_add(self, name: str, url: str) -> None:
        """Add a remote: `hf://buckets/<user>/<bucket>[/<prefix>]` or a local directory.

        A relative path is from the folder holding `.stem/`, not the current directory.
        """
        self._inner.remote_add(name, url)

    def remote_remove(self, name: str) -> None:
        """Remove a remote and its tracking refs."""
        self._inner.remote_remove(name)

    def model(self) -> Model | None:
        """The current branch's configured model."""
        m = self._inner.model()
        return None if m is None else Model(*m)

    def set_model(self, model: str, *, local: bool = False) -> Model:
        """Configure the current branch's model, `NAME[@REVISION]`, and return it as written.

        A Hugging Face Hub model is pinned to the full commit sha of REVISION (default: its
        default branch); the token for gated or private models comes from HF_TOKEN or
        `hf auth login`. With `local`, the model is kept as given and needs a revision. A
        branch whose commits use another model raises InvalidInputError: switch models with
        `promote`. Load the model at `revision` when you embed.
        """
        m = Model(*self._inner.set_model(model, local=local))
        logger.info("model %s", m)
        return m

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
            "pushed %s to %s: %d objects, %d bytes",
            result.branch,
            remote,
            result.objects,
            result.bytes,
        )
        return result

    def push_delete(self, branch: str, remote: str = "origin") -> str:
        """Delete `branch` on `remote` (`push --delete`) and its tracking ref; returns the
        commit it pointed to. Its objects stay on the remote."""
        old = self._inner.push_delete(remote, branch)
        logger.info("deleted %s/%s (was %s)", remote, branch, old[:12])
        return old

    def fetch(
        self, remote: str = "origin", *, prune: bool = False, progress: bool = True
    ) -> FetchResult:
        """Download everything on `remote`'s branches and update `<remote>/<branch>`. With
        `prune`, also delete the tracking refs of branches gone from the remote (local branches
        stay); without it they are kept, unless one is in the way of a remote branch's. All
        are listed in `gone`, the deleted ones in `pruned`."""
        d = self._inner.fetch(remote, _Tqdm() if progress else None, prune)
        for branch in d["pruned"]:
            logger.info("deleted %s/%s (gone from the remote)", remote, branch)
        return FetchResult(**d)

    def pull(
        self, remote: str = "origin", branch: str | None = None, *, progress: bool = True
    ) -> PullResult:
        """Fetch, then fast-forward the current branch to `<remote>/<branch>` (default: the
        same name). Raises RemoteError if the histories have diverged, InvalidInputError while
        changes are staged."""
        d = self._inner.pull(remote, branch, _Tqdm() if progress else None)
        d["fetch"] = FetchResult(**d["fetch"])
        return PullResult(**d)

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
        over); `orphan` starts a branch with no commits and no model, e.g. for another model.
        The two don't combine (InvalidInputError). Staged changes are otherwise refused unless
        `force`, which discards them.
        """
        if create and orphan:
            raise _stemmatic.InvalidInputError("create and orphan are exclusive")
        return CheckoutResult(**self._inner.checkout(target, create, orphan, force))

    def merge(self, revision: str, *, ff_only: bool = True) -> MergeResult:
        """Fast-forward the current branch to `revision` (the only kind of merge). Raises
        InvalidInputError while changes are staged."""
        if not ff_only:
            raise _stemmatic.InvalidInputError("only fast-forward merges are supported")
        return MergeResult(**self._inner.merge_ff_only(revision))

    def promote(self, revision: str, *, message: str | None = None) -> PromoteResult:
        """Switch the current branch to `revision`'s vectors, e.g. `repo.promote("model/b")`
        on `main` once model b won the comparison.

        Writes one commit with `revision`'s content and the branch tip plus `revision` as
        parents. Nothing is mixed: the branch then holds exactly `revision`'s vectors. Its
        history is kept, so it pushes, and other clones pull it, as a fast-forward. To go back,
        use `rollback`.
        """
        result = PromoteResult(**self._inner.promote(revision, message=message))
        logger.info("promoted %s onto %s: %s", revision, result.branch, result.new[:12])
        return result

    def rollback(self, revision: str, *, message: str | None = None) -> PromoteResult:
        """Switch the current branch back to `revision`'s vectors, e.g. `repo.rollback("HEAD~1")`
        right after a promote.

        Like `promote`, one new commit with `revision`'s content, so the branch still only moves
        forward. `revision` must be in the branch's first-parent history (its own earlier tips);
        anything else raises RevisionError.
        """
        result = PromoteResult(**self._inner.rollback(revision, message=message))
        logger.info("rolled %s back to %s: %s", result.branch, revision, result.new[:12])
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
        revision: str | None = None,
    ) -> Plan:
        """What to re-embed: compare your current chunks with `revision` (default HEAD).

        Pass one entry per id: `texts` (hashed exactly as `add` does) or precomputed
        `text_hashes`, and optionally `source_hashes`. No vectors are needed.
        """
        d = self._inner.plan(
            _strs("ids", ids),
            texts=None if texts is None else _strs("texts", texts),
            text_hashes=_hexes(text_hashes),
            source_hashes=_hexes(source_hashes),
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
        """Commits from `revision` back where `chunk_id` was added, deleted, or had its vector
        or text/source change, newest first."""
        return [ChunkChange(**d) for d in self._inner.chunk_history(chunk_id, revision)]

    def diff(self, a: str, b: str = "HEAD", *, top: int = 10) -> DiffReport:
        """Compare revision `a` with `b`: added / removed / changed chunks (vector bytes
        differ), and cosine drift when both are in the same embedding space (`same_space`).
        `top` caps the most-moved list.

        stemmatic reports what changed, not whether it got better: to judge a model, search
        `vectors(rev)` with your own queries and metrics.
        """
        report = DiffReport._from(self._inner.diff(a, b, top=top))
        logger.info(
            "diff %s..%s: %d added, %d removed, %d changed, %d unchanged",
            a,
            b,
            report.added,
            report.removed,
            report.changed,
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

    def iter_vectors(
        self, revision: str = "HEAD", *, batch_rows: int = 65_536
    ) -> _stemmatic.VectorBatches:
        """(ids, vectors) of `revision` in id order, `batch_rows` rows at a time.

        Memory stays near one batch, where `vectors()` holds the whole revision. The iterator
        has `rows` (total over all batches) and `dims`.
        """
        return self._inner.iter_vectors(revision, batch_rows)

    def export(
        self,
        path: str | os.PathLike[str],
        revision: str = "HEAD",
        ids_path: str | os.PathLike[str] | None = None,
    ) -> int:
        """Write `revision` to a `.npy` file plus ids (default `<stem>.ids.txt`).

        Both are written beside their targets and renamed into place at the end, so an export
        that fails part way leaves the earlier files as they were. A path inside a store's
        `.stem/`, or `ids_path` equal to `path`, raises InvalidInputError.
        """
        out = Path(path)
        ids_out = Path(ids_path) if ids_path is not None else out.with_name(f"{out.stem}.ids.txt")
        return self._inner.export(revision, out, ids_out)
