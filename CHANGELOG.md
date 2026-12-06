# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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
