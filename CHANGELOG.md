# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.12.0](https://github.com/thanakara/stemmatic/compare/v0.11.1...v0.12.0) - 2026-12-25

### <!-- 2 -->Bug Fixes

- *(tables)* read lz4/zstd Arrow IPC files; name the file in table errors
- *(py)* refuse a bare str for ids; release the GIL in reset; guard VectorBatches
- *(py)* exception classes that fit and pickle
- *(store)* name damaged files in errors; recreate tmp/
- *(remote)* replace stale tracking refs, report missing remotes and branches
- *(remote)* move a remote branch only if it is where push found it
- *(refs)* [**breaking**] lowercase-only branch and remote names
- *(gc)* skip temp files that vanish during a sweep
- *(remote)* stream pushed copies so their temp files are new
- *(export)* rename the .npy before the ids
- *(refs)* keep branches named by older stores; ignore ref dirs with no refs
- *(cli)* state each fact once
- *(rm)* refuse on a detached HEAD and count only ids that exist
- *(export)* write through temp files; refuse outputs inside the store
- *(add)* start no more writer threads than shards
- *(ids)* one id reader and one id check for add, rm and plan
- *(ingest)* check safetensors offsets and shape
- *(add)* normalized branches need unit rows; others take any rows
- *(index)* report a damaged staging index instead of panicking
- *(gc)* refuse when a ref can't be read
- *(remote)* verify objects before pushing them
- *(core)* verify commit ids on read
- *(remote)* sweep stale temp files on the remote
- [**breaking**] pull and merge refuse while changes are staged
- *(remote)* upload commits after their data, oldest first
- *(remote)* resolve relative urls against the store; refuse a store as a remote
- *(config)* lock config writes in remote add/remove; drop an abandoned unborn branch's model
- *(config)* keep keys stemmatic doesn't use
- *(branch)* mark promoted only while that promote is current
- *(refs)* read invalid or directory refs as missing

## [0.11.1](https://github.com/thanakara/stemmatic/compare/v0.11.0...v0.11.1) - 2026-12-20

### <!-- 2 -->Bug Fixes

- *(branch)* mark promoted only while the current branch serves its space

### <!-- 3 -->Refactoring

- *(py)* simplify code changed since v0.10.1
- *(core)* simplify code changed since v0.10.1
- *(hf)* simplify code changed since v0.10.1
- tidy branch grouping and the commit bench report
- *(cli)* put the current branch first in one pass

## [0.11.0](https://github.com/thanakara/stemmatic/compare/v0.10.2...v0.11.0) - 2026-12-14

### <!-- 0 -->Features

- [**breaking**] add stem reset; drop plan --model
- [**breaking**] add takes the whole set by default; --patch for a partial add
- [**breaking**] add takes the branch's configured model and detects normalization
- stem config model pins a branch's model on the Hub
- *(cli)* branch --show-current; list the current branch first in its group

### <!-- 1 -->Performance

- *(core)* commit drops dead rows from staged shards

### <!-- 2 -->Bug Fixes

- *(core)* refuse empty commit messages; default promote/rollback message names the commit
- *(core)* say "not on a branch" for a detached HEAD, with no hint
- *(cli)* print diff drift in significant digits

### <!-- 3 -->Refactoring

- [**breaking**] drop the chunker fingerprint
- *(diff)* [**breaking**] rename re-embedded to changed
- *(status)* [**breaking**] rename re-added to existing

### <!-- 4 -->Documentation

- README setup step, guarantees, mechanism and policy, scope

## [0.10.2](https://github.com/thanakara/stemmatic/compare/v0.10.1...v0.10.2) - 2026-12-08

### <!-- 2 -->Bug Fixes

- *(cli)* drop the wrong reason from plan's unrecorded-hash message

## [0.10.1](https://github.com/thanakara/stemmatic/compare/v0.10.0...v0.10.1) - 2026-12-07

### <!-- 3 -->Refactoring

- *(py)* dedupe report dicts and helpers in the Python bindings
- share shard open, ref scan and branch lookup after the simplify review
- *(core)* reuse ref file reads and local_size in the remote code
- *(core)* share the shard row check and corrupt-shard error in reads
- *(core)* dedupe ingest errors and lineage check, drop dead merge
- *(core)* dedupe ref file io and revision errors, use blake3 hex
- *(hf)* dedupe remote errors and ref keys, drop unused tracing
- *(cli)* dedupe commit subjects, plan revision and test table writers

## [0.10.0](https://github.com/thanakara/stemmatic/compare/v0.9.0...v0.10.0) - 2026-12-06

The project is renamed from `qvr` to stemmatic, and this is its first release on PyPI. Releases
v0.1.0 to v0.9.0 were tagged under the earlier name; their notes are on the GitHub releases page.

### Breaking changes

- Rename to stemmatic: package and import `stemmatic`, command `stem`, store `.stem/`, crates
  `stemmatic-*`, environment variables `STEM_*`, Python base error `StemmaticError`. Stores and
  remote buckets written by `qvr` are not readable.

### Packaging

- Published on PyPI as `stemmatic`, with the `stem` command included: abi3 wheels for Python 3.12+
  on Linux (x86_64, aarch64), macOS (Apple silicon) and Windows (x64), plus an sdist.
- Licensed under MIT OR Apache-2.0.

### Documentation

- README with diagrams of the workflow, the storage format and model branches.
