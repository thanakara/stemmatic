"""Run cargo from git hooks even when ~/.cargo/bin isn't on PATH.

Git GUIs and editors started before rustup was installed keep a stale PATH, so plain
`cargo` hooks fail with "Executable `cargo` not found". This finds cargo on PATH, then
in $CARGO_HOME/bin (default ~/.cargo/bin), and runs it with that directory on PATH so
cargo's own proxies (rustfmt, clippy-driver) resolve too.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path


def find_cargo() -> Path:
    if found := shutil.which("cargo"):
        return Path(found)
    bin_dir = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo")) / "bin"
    for name in ("cargo.exe", "cargo"):
        if (candidate := bin_dir / name).is_file():
            return candidate
    sys.exit(f"cargo not found on PATH or in {bin_dir}: install rustup (https://rustup.rs)")


def main() -> int:
    cargo = find_cargo()
    env = os.environ | {"PATH": f"{cargo.parent}{os.pathsep}{os.environ.get('PATH', '')}"}
    return subprocess.call([str(cargo), *sys.argv[1:]], env=env)


if __name__ == "__main__":
    sys.exit(main())
