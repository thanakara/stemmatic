# Releasing

Every release is a merged pull request. Nothing is tagged or published by hand.

1. On each push to `main`, `release-plz.yml` opens or updates the **release PR** (branch
   `release-plz-…`): the next version in `Cargo.toml` / `Cargo.lock` and its `CHANGELOG.md` entry,
   both computed from Conventional Commits since the last `v*` tag.
2. CI and the wheel builds (`python.yml`) run on that PR. Review the version and notes (edit them
   in the PR if needed), then merge.
3. The merge runs `release-plz.yml` again: it tags `vX.Y.Z` and drafts the GitHub release.
4. The tag runs `python.yml`: wheels for Linux (x86_64, aarch64), macOS (arm64) and Windows (x64),
   plus an sdist, then PyPI via trusted publishing. Once PyPI succeeds, it publishes the draft.

## Versions

Always 0.x, one version for every crate and the Python package (maturin reads it from the Cargo
workspace):

- `feat` or a breaking change (`!` or a `BREAKING CHANGE` footer) bumps the minor version.
- Anything else that touches a crate bumps the patch version.
- `chore`, `ci`, `test`, `style` and `build` commits are left out of the notes, and changes outside
  `crates/` (README, `python/`, workflows) don't prepare a release on their own. To ship a
  Python-only fix, release it together with the next crate change, or add a changelog line to
  the release PR.

## One-time setup

- **Release token.** A fine-grained personal access token for this repository with *Contents:
  read and write* and *Pull requests: read and write*, stored as the Actions secret
  `RELEASE_PLZ_TOKEN`. (Tags and PRs created with the default `GITHUB_TOKEN` start no workflows.)
  Renew it before it expires.
- **PyPI.** On pypi.org, add a trusted publisher to `stemmatic`: owner `thanakara`, repository
  `stemmatic`, workflow `python.yml`, environment `pypi`. Create the GitHub environment `pypi`
  (Settings → Environments).

## When a release fails

PyPI and GitHub can't be updated atomically. Re-run the failed jobs of the same run
(`Re-run failed jobs`): never move a tag, re-upload a version with different files, or bump the
version only to retry. If only the last job failed, the GitHub release is still a draft;
re-running it publishes the draft.
