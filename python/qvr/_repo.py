"""Typed Python API over the Rust core (`qvr._qvr`)."""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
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
        raise _qvr.InvalidInputError(f"source hash must be 32 bytes, got {len(h)}")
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

    @property
    def short_id(self) -> str:
        return self.id[:12]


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
