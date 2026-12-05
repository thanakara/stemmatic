"""numpy.save / numpy.load baseline: what stemmatic has to beat for "just dump an array".

Same cases and output shape as `stemmatic-bench raw`. Arrays must fit in RAM, so cases above
--max-gb are skipped (default 8 GB).
"""

import argparse
import json
import logging
import os
import time
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


def vectors(seed: int, rows: int, dims: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.random((rows, dims), dtype=np.float32) * 2 - 1
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x


def run_case(directory: Path, seed: int, dims: int, rows: int) -> dict:
    arr = vectors(seed, rows, dims)
    path = directory / f"numpy-{dims}x{rows}.npy"

    start = time.perf_counter()
    with path.open("wb") as f:
        np.save(f, arr)
        f.flush()
        os.fsync(f.fileno())
    write_s = time.perf_counter() - start

    start = time.perf_counter()
    loaded = np.load(path)
    read_s = time.perf_counter() - start

    assert loaded.shape == arr.shape
    path.unlink()
    nbytes = arr.nbytes
    return {
        "dims": dims,
        "rows": rows,
        "bytes": nbytes,
        "write_s": write_s,
        "read_s": read_s,
        "write_gbps": nbytes / 1e9 / write_s,
        "read_gbps": nbytes / 1e9 / read_s,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dims", default="768,1024,2560,4096")
    p.add_argument("--rows", default="100000,1000000")
    p.add_argument("--dir", type=Path, default=Path("bench-data"))
    p.add_argument("--max-gb", type=float, default=8.0)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    args.dir.mkdir(parents=True, exist_ok=True)
    io, skipped = [], []
    logger.info("%5s %10s %8s %10s %10s", "dims", "rows", "GB", "write GB/s", "read GB/s")
    for rows in map(int, args.rows.split(",")):
        for dims in map(int, args.dims.split(",")):
            gb = rows * dims * 4 / 1e9
            if gb > args.max_gb:
                logger.info("%5d %10d %8.2f   skipped", dims, rows, gb)
                skipped.append(f"{dims}x{rows}: {gb:.1f} GB (max {args.max_gb})")
                continue
            r = run_case(args.dir, args.seed, dims, rows)
            logger.info(
                "%5d %10d %8.2f %10.2f %10.2f", dims, rows, gb, r["write_gbps"], r["read_gbps"]
            )
            io.append(r)

    created = int(time.time())
    report = {
        "kind": "numpy",
        "created_unix": created,
        "seed": args.seed,
        "numpy": np.__version__,
        "io": io,
        "skipped": skipped,
    }
    out = args.dir / "results" / f"numpy-{created}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    logger.info("results: %s", out)


if __name__ == "__main__":
    main()
