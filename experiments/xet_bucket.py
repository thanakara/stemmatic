"""M0 Xet experiment: what does the native HF bucket API cost on the wire? (Design §7.2)

Uploads synthetic shard-like files to a bucket under a unique prefix and measures, per step,
wall time and machine-wide network bytes (psutil). Steps:

  base      new random file (no dedup possible)
  identical same bytes, new path               -> expect ~0 sent
  append    base + 1% new rows at the end       -> expect ~1% sent
  modify    base with 1% of rows changed inside -> expect ~1% (+ chunk boundaries) sent
  copy      server-side copy by xet hash        -> expect ~0 sent
  download  fresh download of base, verified    -> download throughput
  refs      tiny overwrite + immediate read-back, N times -> latency, read-after-write

Everything under the prefix is deleted at the end unless --keep. Network counters are
machine-wide, so keep other traffic quiet while it runs.

Run:
  uv run --with huggingface_hub --with psutil --with numpy \
      python experiments/xet_bucket.py --bucket <user>/<bucket>
"""

import argparse
import hashlib
import json
import logging
import os
import time
from collections.abc import Callable
from pathlib import Path

# Before importing huggingface_hub: quiet progress bars, and disable hf_xet's local chunk
# cache so the download step measures the network, not the disk.
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_XET_CHUNK_CACHE_SIZE_BYTES", "0")

import numpy as np
import psutil
from huggingface_hub import HfApi

logger = logging.getLogger(__name__)
DIMS = 1024
ROW_BYTES = DIMS * 4


def rows(seed: int, n: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.random((n, DIMS), dtype=np.float32) * 2 - 1
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x


def make_files(workdir: Path, size_mb: int) -> dict[str, Path]:
    n = size_mb * 2**20 // ROW_BYTES
    one_pct = max(1, n // 100)
    base = rows(1, n)

    modified = base.copy()
    start = n // 2  # contiguous block in the middle of the file
    modified[start : start + one_pct] = rows(3, one_pct)

    files = {
        "base": base,
        "append": np.concatenate([base, rows(2, one_pct)]),
        "modify": modified,
    }
    paths = {}
    for name, arr in files.items():
        path = workdir / f"{name}.bin"
        path.write_bytes(arr.tobytes())
        paths[name] = path
    return paths


def measure(step: Callable[[], object]) -> tuple[float, int, int]:
    """Run `step`, return (seconds, bytes_sent, bytes_recv) across all interfaces."""
    before = psutil.net_io_counters()
    start = time.perf_counter()
    step()
    elapsed = time.perf_counter() - start
    after = psutil.net_io_counters()
    return elapsed, after.bytes_sent - before.bytes_sent, after.bytes_recv - before.bytes_recv


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(8 << 20):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--bucket", required=True, help="<user>/<bucket>")
    p.add_argument("--size-mb", type=int, default=1024, help="base file size (MiB)")
    p.add_argument("--ref-writes", type=int, default=5)
    p.add_argument("--workdir", type=Path, default=Path("bench-data/xet"))
    p.add_argument("--keep", action="store_true", help="don't delete uploaded files")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    api = HfApi()
    stamp = int(time.time())
    prefix = f"xet-experiment/{stamp}"
    args.workdir.mkdir(parents=True, exist_ok=True)
    logger.info("generating %d MiB test files in %s", args.size_mb, args.workdir)
    files = make_files(args.workdir, args.size_mb)
    results: list[dict] = []

    def upload(local: Path, remote: str) -> None:
        api.batch_bucket_files(args.bucket, add=[(str(local), f"{prefix}/{remote}")])

    def record(step: str, local_bytes: int, fn: Callable[[], object]) -> dict:
        secs, sent, recv = measure(fn)
        r = {
            "step": step,
            "file_bytes": local_bytes,
            "seconds": round(secs, 2),
            "sent_bytes": sent,
            "recv_bytes": recv,
            "sent_pct_of_file": round(100 * sent / local_bytes, 2) if local_bytes else None,
            "mbps_up": round(sent * 8 / 1e6 / secs, 1),
        }
        logger.info(
            "%-9s %8.1f MB file | %7.2f s | sent %8.1f MB (%6.2f%%) | recv %7.1f MB",
            step,
            local_bytes / 1e6,
            secs,
            sent / 1e6,
            r["sent_pct_of_file"] or 0,
            recv / 1e6,
        )
        results.append(r)
        return r

    try:
        size = {k: v.stat().st_size for k, v in files.items()}
        record("base", size["base"], lambda: upload(files["base"], "base.bin"))
        record("identical", size["base"], lambda: upload(files["base"], "identical.bin"))
        record("append", size["append"], lambda: upload(files["append"], "append.bin"))
        record("modify", size["modify"], lambda: upload(files["modify"], "modify.bin"))

        tree = {
            f.path.removeprefix(f"{prefix}/"): f
            for f in api.list_bucket_tree(args.bucket, prefix=prefix, recursive=True)
            if getattr(f, "type", "file") == "file"
        }
        base_hash = tree["base.bin"].xet_hash
        record(
            "copy",
            size["base"],
            lambda: api.batch_bucket_files(
                args.bucket, copy=[("bucket", args.bucket, base_hash, f"{prefix}/copy.bin")]
            ),
        )

        downloaded = args.workdir / "downloaded.bin"
        downloaded.unlink(missing_ok=True)
        dl = record(
            "download",
            size["base"],
            lambda: api.download_bucket_files(
                args.bucket, [(f"{prefix}/base.bin", downloaded)], raise_on_missing_files=True
            ),
        )
        dl["mbps_down"] = round(dl["recv_bytes"] * 8 / 1e6 / dl["seconds"], 1)
        dl["verified"] = sha256(downloaded) == sha256(files["base"])
        logger.info("download verified: %s (%.1f Mbit/s)", dl["verified"], dl["mbps_down"])

        # Ref-like tiny overwrites with immediate read-back.
        refs = []
        ref_local = args.workdir / "ref.txt"
        for i in range(args.ref_writes):
            value = f"{stamp}-{i}".encode()
            t0 = time.perf_counter()
            api.batch_bucket_files(args.bucket, add=[(value, f"{prefix}/refs/heads/main")])
            t1 = time.perf_counter()
            ref_local.unlink(missing_ok=True)
            api.download_bucket_files(args.bucket, [(f"{prefix}/refs/heads/main", ref_local)])
            t2 = time.perf_counter()
            refs.append(
                {
                    "write_s": round(t1 - t0, 3),
                    "read_s": round(t2 - t1, 3),
                    "read_after_write_ok": ref_local.read_bytes() == value,
                }
            )
            logger.info("ref write %d: %s", i, refs[-1])

        final_tree = {
            f.path.removeprefix(f"{prefix}/"): {"size": f.size, "xet_hash": f.xet_hash}
            for f in api.list_bucket_tree(args.bucket, prefix=prefix, recursive=True)
            if getattr(f, "type", "file") == "file"
        }
    finally:
        if not args.keep:
            remote = [
                f.path
                for f in api.list_bucket_tree(args.bucket, prefix=prefix, recursive=True)
                if getattr(f, "type", "file") == "file"
            ]
            if remote:
                api.batch_bucket_files(args.bucket, delete=remote)
            logger.info("deleted %d remote files under %s", len(remote), prefix)
        for path in args.workdir.glob("*.bin"):
            path.unlink()

    report = {
        "kind": "xet",
        "created_unix": stamp,
        "bucket": args.bucket,
        "size_mb": args.size_mb,
        "steps": results,
        "refs": refs,
        "remote_files": final_tree,
    }
    out = args.workdir.parent / "results" / f"xet-{stamp}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    logger.info("results: %s", out)


if __name__ == "__main__":
    main()
