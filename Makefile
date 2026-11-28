.DEFAULT_GOAL := help
.PHONY: help sync dev hooks fmt lint test check install bench-raw bench-numpy bench

help:  ## List targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-8s %s\n", $$1, $$2}'

sync:  ## Install dev tools + build/install the qvr package into .venv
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

install:  ## Install the qvr CLI into ~/.cargo/bin
	cargo install --path crates/qvr-cli --locked

bench-raw:  ## Raw-disk + blake3 baselines (writes ~40 GB transiently to bench-data/)
	cargo run --release -q -p qvr-bench -- raw

bench-numpy:  ## numpy.save/load baseline (cases up to 8 GB in RAM)
	uv run python crates/qvr-bench/numpy_baseline.py

bench: bench-raw bench-numpy  ## All baselines
