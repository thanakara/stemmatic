# qvr

Version control for embeddings: a fast, minimal, DVC-style CLI (Rust core, Python bindings) that
versions embedding sets locally and on [Hugging Face Storage Buckets](https://huggingface.co/docs/hub/storage-buckets),
for any model.

> **Status: pre-alpha.** The on-disk format and benchmarks are in place; the local store (M1) is in progress.
> Nothing here is usable yet.

## What it's for

- **Fast storage**: write embeddings at close to disk speed, push only what changed (Xet dedups the rest).
- **Lineage**: every vector records the source content, chunker config and model that produced it.
- **Incremental re-embedding**: find exactly which chunks are new or stale.
- **Semantic diff**: compare two versions by their effect on retrieval, not by bytes.
- **Model migration**: one branch per embedding model, compared side by side, then promoted.

qvr never runs models or chunks text: you embed however you like and hand it the arrays.

## Building from source

Requirements: Rust (stable, via [rustup](https://rustup.rs)), [uv](https://docs.astral.sh/uv/), GNU Make.
On Windows, Rust also needs the Visual Studio C++ Build Tools.

```sh
make sync     # dev tools (pre-commit, ruff, pytest, numpy) on Python 3.14
make hooks    # install git hooks
make check    # lint + test
make bench    # raw-disk / numpy baselines (writes ~40 GB transiently to bench-data/)
```

## Layout

```
crates/qvr-core/    format, store, ingest, remote (in progress)
crates/qvr-bench/   throughput benchmarks on synthetic SOTA-shaped embeddings
experiments/        one-off measurements (e.g. Xet bucket wire cost)
tools/              dev tooling
```

## License

Not yet licensed. A license will be chosen before the first public release.
