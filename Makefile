.DEFAULT_GOAL := help
.PHONY: help sync dev hooks fmt lint test check remote-e2e install bench-raw bench-numpy bench bench-remote

help:  ## List targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-8s %s\n", $$1, $$2}'

sync:  ## Install dev tools + build/install the stemmatic package into .venv
	uv sync

dev: sync  ## Rebuild the Rust extension after changes (alias of sync)

hooks: sync  ## Install git hooks (pre-commit, commit-msg, pre-push)
	uv run pre-commit install

fmt:  ## Format Rust and Python
	cargo fmt --all
	uv run ruff format .

lint:  ## Run every pre-commit gate on all files
	uv run pre-commit run --all-files

test:  ## Run Rust + Python tests
	cargo test --workspace
	uv run pytest -q

check: lint test  ## lint + test

remote-e2e:  ## Push/pull against a real bucket (needs STEM_TEST_BUCKET=<owner>/<bucket> + token)
	cargo test --release -p stemmatic-hf --test bucket -- --ignored --nocapture

install:  ## Install the `stem` CLI into ~/.cargo/bin
	cargo install --path crates/stemmatic-cli --locked

bench-raw:  ## Raw-disk + blake3 baselines (writes ~40 GB transiently to bench-data/)
	cargo run --release -q -p stemmatic-bench -- raw

bench-numpy:  ## numpy.save/load baseline (cases up to 8 GB in RAM)
	uv run python crates/stemmatic-bench/numpy_baseline.py

bench: bench-raw bench-numpy  ## All baselines

bench-remote:  ## Push/pull throughput on a real bucket (STEM_TEST_BUCKET=<owner>/<bucket>; ~8 GB traffic at 1M rows)
	cargo run --release -q -p stemmatic-bench -- remote --bucket $(STEM_TEST_BUCKET)
