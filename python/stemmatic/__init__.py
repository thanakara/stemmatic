"""stemmatic: version control for embeddings."""

from typing import TYPE_CHECKING

from stemmatic._stemmatic import (
    CorruptError,
    InvalidInputError,
    LockedError,
    NonFastForwardError,
    NotARepoError,
    RemoteError,
    RevisionError,
    StemmaticError,
)

if TYPE_CHECKING:
    from stemmatic._repo import (
        CheckoutResult,
        ChunkChange,
        ChunkInfo,
        CommitInfo,
        DiffReport,
        Drift,
        FetchResult,
        GcResult,
        MergeResult,
        Model,
        Moved,
        Plan,
        PromoteResult,
        PullResult,
        PushResult,
        Repo,
        Status,
        Upstream,
    )

__all__ = [
    "CheckoutResult",
    "ChunkChange",
    "ChunkInfo",
    "CommitInfo",
    "CorruptError",
    "DiffReport",
    "Drift",
    "FetchResult",
    "GcResult",
    "InvalidInputError",
    "LockedError",
    "MergeResult",
    "Model",
    "Moved",
    "NonFastForwardError",
    "NotARepoError",
    "Plan",
    "PromoteResult",
    "PullResult",
    "PushResult",
    "RemoteError",
    "Repo",
    "RevisionError",
    "Status",
    "StemmaticError",
    "Upstream",
]


def __getattr__(name: str) -> object:
    # The `stem` console script imports this package too: load `_repo` (and numpy) on first use.
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from stemmatic import _repo

    return getattr(_repo, name)


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
