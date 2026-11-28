"""The `qvr` console script: the Rust CLI, shipped inside the Python package."""

import sys

from qvr._qvr import run_cli


def main() -> None:
    raise SystemExit(run_cli(sys.argv))
