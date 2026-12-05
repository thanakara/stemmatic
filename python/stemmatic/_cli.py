"""The `stem` console script: the Rust CLI, shipped inside the Python package."""

import sys

from stemmatic._stemmatic import run_cli


def main() -> None:
    raise SystemExit(run_cli(sys.argv))
