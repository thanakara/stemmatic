# <img src="https://raw.githubusercontent.com/thanakara/stemmatic/main/docs/img/stem-apricot.png" alt="" width="32"> stemmatic

[![CI](https://github.com/thanakara/stemmatic/actions/workflows/ci.yml/badge.svg)](https://github.com/thanakara/stemmatic/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/stemmatic)](https://pypi.org/project/stemmatic/)
[![Python](https://img.shields.io/pypi/pyversions/stemmatic)](https://pypi.org/project/stemmatic/)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue)](#license)

**Version control for embeddings.** A fast, minimal CLI tool (Rust core, Python bindings)
that versions embedding sets locally and on
[Hugging Face Storage Buckets](https://huggingface.co/docs/hub/storage-buckets), for any model.

![Your pipeline stages vectors with stem add, records them with stem commit in .stem/, and syncs
with a remote with stem push and stem pull; stem plan tells the pipeline which chunks are new or
stale](https://raw.githubusercontent.com/thanakara/stemmatic/main/docs/img/workflow.drawio.png)

> **Status: pre-alpha.** The local store, branches (`promote`, `rollback`) and remotes (local
> directories and Hugging Face buckets) work end to end, in the `stem` CLI and `import stemmatic`.
> The on-disk format (v1) is pinned by golden fixtures.

## What it's for

- **Fast storage**: write embeddings at close to disk speed, push only what changed.
- **Lineage**: every commit records the model, and every vector can carry hashes of its input.
- **Incremental re-embedding**: find exactly which chunks are new or stale.
- **Diff**: which chunks were added, removed or changed (vector bytes differ) between two versions,
  and how far they moved.
- **Model migration**: one branch per embedding model; promote one to `main` when you decide, roll
  back with one command.

stemmatic never runs models, chunks text or judges which model is better: you embed and evaluate
however you like. Hand it numpy arrays, a `.npy` / `.safetensors` file (+ ids), or a `.parquet` /
`.arrow` table with `id`, `vector` and optional `text` / `text_hash` / `source_hash` lineage
columns. The vectors can come from any modality: text, images, audio.

## Install

```sh
pip install stemmatic      # or: uv add stemmatic
```

One package gives you both the `stem` command and `import stemmatic`. Wheels cover Linux (x86_64,
aarch64), macOS (Apple silicon) and Windows (x64), for Python 3.12 and later.

## Quick start

```sh
stem init
stem config model BAAI/bge-m3       # once per branch: pinned to the model's current Hub commit
stem add emb.npy                    # the whole set; ids from emb.ids.txt
stem commit -m "first embeddings"

stem plan chunks.parquet -o todo/   # after your docs change: new / stale / deleted ids
stem add changed.parquet --patch    # re-embedded chunks only
stem rm --from todo/deleted.txt
stem commit -m "re-embed changed docs"

stem log --oneline
stem diff HEAD~1                    # added / removed / changed, cosine drift
stem export HEAD~1 -o before.npy

stem remote add origin hf://buckets/<user>/<bucket>   # or a local directory
stem push                                             # fetch / pull later, fast-forward only
```

```python
import stemmatic

repo = stemmatic.Repo.open(".")
model = repo.model()  # set once: `stem config model` or repo.set_model(...)
# embed with model.name at model.revision, e.g. SentenceTransformer(model.name, revision=model.revision)

plan = repo.plan(chunk_ids, texts=chunks)  # what to (re-)embed
repo.add(ids, vectors, texts=texts, patch=True)  # numpy in, no copy
repo.rm(plan.deleted)
repo.commit("re-embed changed docs")

ids, x = repo.vectors("HEAD~1")
for batch_ids, batch in repo.iter_vectors("main"):  # bounded memory
    ...
```

## Guarantees

- **Your vectors come back bit for bit.** `export`, `vectors()` and `iter_vectors()` return the
  float32 values you added.
- **Every commit is kept.** Nothing a commit holds is deleted while a branch, remote-tracking ref or
  `HEAD` reaches it, and only `gc` deletes anything.
- **Bad input is refused, and nothing is staged or committed**: an add on a branch with no model,
  rows of which most but not all have unit length (normalization is detected), rows that aren't
  unit length on a normalized branch, NaN or infinite values, a whole set staged together with a
  patch, an empty commit message.
- **`diff` compares bytes.** "Changed" means the vector bytes differ, float noise included. Cosine
  drift is given only between commits in the same embedding space.
- **`push` and `pull` move only what's missing.** Objects are named by their hash, so data both
  sides have is never sent again.

## Mechanism and policy

stemmatic never runs your model or your chunker – it records and compares. The rest is up to you.

| stemmatic | you |
|---|---|
| Pins the model to its Hub revision and records it in every commit. | Name the model once per branch (`stem config model`); a model not on the Hub needs `--local` and `NAME@REVISION`. |
| Trusts that revision: it can't tell which model made a vector. | Embed with the pinned revision (`revision=` when loading the model), every run. |
| Matches rows by id. | Keep ids stable: the same id means the same item. |
| Deletes the rows a whole-set add lacks; a patch leaves them. | Say which one each add is: the whole set (the default) or `--patch`; `stem reset` discards a wrong one. |
| Says what changed (`diff`, `plan`). | Decide which model is better, and what to promote or roll back. |

A branch's model, revision included, is fixed by its first commit. A new model or a new revision
goes on its own branch, which you then promote.

> **Recommended:** give each row the hash of what the model actually saw: its `text` (with any prefix
> or template you embed), a `text_hash`, or a `source_hash` (for images and audio, a hash of the
> file). Then `plan` says exactly which chunks to re-embed; without hashes it compares ids only.

## Scope

- One dense float32 vector per id, from any modality. Multi-vector (ColBERT-style) and sparse
  (SPLADE-style) embeddings don't fit; float16 and bfloat16 may come later.
- One embedding space (model, dimensions, normalized or not) per commit; one branch per model.
- `export` and `vectors()` return rows sorted by id, not in the order you added them.
- A push refuses to replace a remote branch that moved since it started. A Hugging Face bucket has
  no conditional write, so two pushes to one branch there that finish at the same moment can still
  both succeed, the later one replacing the other: push to a bucket branch from one place at a time.

## How it stores versions

![A commit points to manifest segments, which point to rows in shards; a commit that
re-embeds 1% of the chunks writes one new segment and one new shard and shares the rest with its
parent](https://raw.githubusercontent.com/thanakara/stemmatic/main/docs/img/storage.drawio.png)

A commit is a small JSON file. Its manifest is split into segments whose boundaries depend only on
the chunk ids, so a small change rewrites only the segments it touches. Vectors live in
write-once, uncompressed Arrow IPC shards that are memory-mapped on read. Every object is named by
its BLAKE3 hash, so two versions share everything they have in common, on disk and on the remote.

## One branch per model

![main holds bge-m3 commits; an orphan branch e5 holds e5-large vectors; stem promote e5 makes
main hold e5's vectors with one new commit, and stem rollback HEAD~1 goes back to bge-m3, keeping
history](https://raw.githubusercontent.com/thanakara/stemmatic/main/docs/img/branches.drawio.png)

Embed with a new model on its own branch, compare it however you like, then `promote` it: `main`
switches to its vectors in one commit, so it still pushes and pulls as a fast-forward. `rollback`
switches back the same way.

```sh
stem checkout --orphan e5           # a new branch with no commits and no model
stem config model intfloat/e5-large-v2
stem add e5.npy
stem commit -m "e5-large"

stem checkout main
stem promote e5                     # main now holds e5's vectors
stem rollback HEAD~1                # back to bge-m3, if you change your mind
```

## Commands

| | |
|---|---|
| Record | `init` `config` `add` `rm` `reset` `commit` `status` `plan` |
| Inspect | `log` `show` `diff` `export` |
| Branches | `branch` `checkout` `merge` `promote` `rollback` |
| Remotes | `remote` `push` `fetch` `pull` |
| Maintenance | `gc` |

`stem <command> --help` describes each one. Logs go to stderr when `STEM_LOG` is set (for example
`STEM_LOG=debug`).

## Building from source

Requirements: Rust (stable, via [rustup](https://rustup.rs)), [uv](https://docs.astral.sh/uv/),
GNU Make. On Windows, Rust also needs the Visual Studio C++ Build Tools.

```sh
make sync     # dev tools (pre-commit, ruff, pytest, numpy) on Python 3.14
make hooks    # install git hooks
make check    # lint + test
make bench    # raw-disk / numpy baselines (writes ~40 GB transiently to bench-data/)
```

Releases are cut by merging a release PR; see [RELEASING.md](https://github.com/thanakara/stemmatic/blob/main/RELEASING.md).

## Layout

```
crates/stemmatic-core/    format, store, ingest, commit, diff, read path, remote trait + local remote
crates/stemmatic-hf/      the Hugging Face bucket remote (the only network code)
crates/stemmatic-cli/     the `stem` command
crates/stemmatic-py/      Python bindings (`stemmatic._stemmatic`); typed API in python/stemmatic/
crates/stemmatic-bench/   throughput benchmarks on synthetic SOTA-shaped embeddings
python/stemmatic/         the Python package
tests/                    Python tests (Rust tests live in each crate)
docs/img/                 README diagrams (draw.io PNGs with the diagram embedded: open them in draw.io to edit)
experiments/              one-off measurements and proving runs on real embeddings
tools/                    dev tooling
```

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/thanakara/stemmatic/blob/main/LICENSE-APACHE) or
[MIT license](https://github.com/thanakara/stemmatic/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in
this project by you, as defined in the Apache-2.0 license, shall be dual licensed as above,
without any additional terms or conditions.
