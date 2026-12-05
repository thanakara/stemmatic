# qvr

Version control for embeddings: a fast, minimal, DVC-style CLI (Rust core, Python bindings) that
versions embedding sets locally and on [Hugging Face Storage Buckets](https://huggingface.co/docs/hub/storage-buckets),
for any model.

> **Status: pre-alpha.** The local store, branches (`promote`, rollback) and remotes (local directories and
> Hugging Face buckets: `push` / `fetch` / `pull`) work end to end, in the `qvr` CLI and `import qvr`. The
> on-disk format (v1) is pinned by golden fixtures.

## What it's for

- **Fast storage**: write embeddings at close to disk speed, push only what changed (Xet dedups the rest).
- **Lineage**: every vector records the source content, chunker config and model that produced it.
- **Incremental re-embedding**: find exactly which chunks are new or stale.
- **Diff**: which chunks were added, removed or re-embedded between two versions, and how far they moved.
- **Model migration**: one branch per embedding model; promote one to `main` when you decide, roll back with
  `rollback HEAD~1`.

qvr never runs models, chunks text or judges which model is better: you embed and evaluate however you like.
Hand it the arrays, or a `.npy` / `.safetensors` file (+ ids), or a `.parquet` / `.arrow` table with `id`,
`vector` and optional `text` / `text_hash` / `source_hash` lineage columns. The vectors can come from any
modality: text, images, audio.

```sh
qvr init
qvr add emb.npy --model BAAI/bge-m3 --normalized   # ids from emb.ids.txt
qvr commit -m "first embeddings"
qvr log --oneline
qvr export HEAD~1 -o before.npy

qvr remote add origin hf://buckets/<user>/<bucket>   # or a local directory
qvr push                                             # fetch / pull later, fast-forward only
```

```python
import qvr

repo = qvr.Repo.open(".")
repo.add(ids, vectors, model="BAAI/bge-m3", texts=chunks)  # numpy in, no copy
repo.commit("re-embed changed docs")
ids, x = repo.vectors("HEAD~1")
```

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
crates/qvr-core/    format, store, ingest, commit, diff, read path, remote trait + local remote
crates/qvr-hf/      the Hugging Face bucket remote (the only network code)
crates/qvr-cli/     the `qvr` command
crates/qvr-py/      Python bindings (`qvr._qvr`); typed API in python/qvr/
crates/qvr-bench/   throughput benchmarks on synthetic SOTA-shaped embeddings
python/qvr/         the Python package
tests/              Python tests (Rust tests live in each crate)
experiments/        one-off measurements and proving runs on real embeddings
tools/              dev tooling
```

## License

Not yet licensed. A license will be chosen before the first public release.
