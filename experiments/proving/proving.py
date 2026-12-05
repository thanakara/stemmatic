# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "huggingface_hub",
#     "numpy>=2",
#     "sentence-transformers>=5",
#     "stemmatic",
# ]
#
# [tool.uv.sources]
# stemmatic = { path = "../.." }
# ///
"""M4 proving runs: real embeddings through stemmatic (CPU only).

SciFact (BEIR, via `mteb/scifact`): ~5.2k passages, 300 test queries. Vectors are embedded once
per model and cached in `bench-data/proving/<model>/` as `.npy` + ids; nothing re-embeds unless
`--force`. Results go to JSON next to the cache.

  throughput  time a sample per model on this CPU and extrapolate the full-corpus embed
  embed       embed corpus + test queries per model and cache them
  roundtrip   P2: orphan branch per model, cross-model diffs (and the harness's own top-10
              overlap on the test queries), then push every branch
              to a throwaway bucket prefix, fetch into a fresh repo, compare bit for bit, delete
  incremental P3: edit ~1% of the passages, `plan` them, re-embed only those, diff, push the
              change (vs the full push), pull it onto a fresh copy
  migrate     P4: main on the first model, the others on orphan branches; compare, promote the
              best, push, delete the candidate branches (local + remote), pull on other clones

Run (from the repo root; stemmatic builds in release, so remote timings are fair):
  uv run experiments/proving/proving.py throughput
  uv run experiments/proving/proving.py embed --models BAAI/bge-small-en-v1.5
  uv run experiments/proving/proving.py roundtrip --bucket <owner>/<bucket>   # or --local
"""

import argparse
import contextlib
import itertools
import json
import logging
import os
import platform
import shutil
import subprocess
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
from huggingface_hub import hf_hub_download, model_info

logger = logging.getLogger("proving")

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "bench-data" / "proving"
DATASET = "mteb/scifact"
# One model per width, three families; override with --models. Full-corpus embed time on the
# dev CPU (Ryzen 7 5700G, float32): ~5, ~26 and ~50 min. Qwen3-Embedding-0.6B was ~92 min.
MODELS = [
    "BAAI/bge-small-en-v1.5",  # 384
    "google/embeddinggemma-300m",  # 768 (gated: accept the license on the Hub)
    "mixedbread-ai/mxbai-embed-large-v1",  # 1024
]
MAX_SEQ = 512


@dataclass(frozen=True)
class Corpus:
    ids: list[str]
    texts: list[str]
    query_ids: list[str]
    queries: list[str]
    qrels: dict[str, dict[str, int]]
    """query id -> {corpus id: relevance} (test split)."""


def _jsonl(path: str) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_scifact() -> Corpus:
    def get(name: str) -> str:
        return hf_hub_download(DATASET, name, repo_type="dataset")

    docs = _jsonl(get("corpus.jsonl"))
    qrels: dict[str, dict[str, int]] = {}
    for row in _jsonl(get("qrels/test.jsonl")):
        qrels.setdefault(str(row["query-id"]), {})[str(row["corpus-id"])] = int(row["score"])
    queries = [q for q in _jsonl(get("queries.jsonl")) if str(q["_id"]) in qrels]
    corpus = Corpus(
        ids=[str(d["_id"]) for d in docs],
        # BEIR convention: title + text.
        texts=[f"{d['title']} {d['text']}".strip() for d in docs],
        query_ids=[str(q["_id"]) for q in queries],
        queries=[q["text"] for q in queries],
        qrels=qrels,
    )
    logger.info("scifact: %d passages, %d test queries", len(corpus.ids), len(corpus.query_ids))
    return corpus


def slug(model: str) -> str:
    return model.replace("/", "__")


def env_info() -> dict:
    import sentence_transformers
    import torch

    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return {
        "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "cpu": platform.processor(),
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "sentence_transformers": sentence_transformers.__version__,
        "stemmatic_commit": commit,
    }


def load_model(name: str):
    import torch
    from sentence_transformers import SentenceTransformer

    t = time.perf_counter()
    # float32 always: some models default to bfloat16, which Zen 3 emulates (~20x slower),
    # and the dtype changes the vector bytes.
    model = SentenceTransformer(name, device="cpu", model_kwargs={"dtype": torch.float32})
    model.max_seq_length = min(model.max_seq_length or MAX_SEQ, MAX_SEQ)
    return model, time.perf_counter() - t


def token_count(model, texts: list[str]) -> int:
    enc = model.tokenizer(texts, truncation=True, max_length=model.max_seq_length)
    return sum(len(ids) for ids in enc["input_ids"])


def encode(model, texts: list[str], *, query: bool, batch: int, progress: bool) -> np.ndarray:
    fn = model.encode_query if query else model.encode_document
    return fn(
        texts,
        batch_size=batch,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=progress,
    ).astype(np.float32, copy=False)


def _merge_json(path: Path, key: str, value: dict) -> None:
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    data[key] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(data, indent=2) + "\n").encode())


def cmd_throughput(args: argparse.Namespace) -> None:
    corpus = load_scifact()
    rng = np.random.default_rng(0)
    sample = [corpus.texts[i] for i in rng.choice(len(corpus.texts), args.sample, replace=False)]
    out = CACHE / "throughput.json"
    env = env_info()
    for name in args.models:
        logger.info("%s: loading", name)
        try:
            model, load_s = load_model(name)
        except OSError as e:  # gated or missing repo: report it, time the others
            logger.error("%s: can't load: %s", name, e)
            continue
        encode(
            model, sample[: args.batch], query=False, batch=args.batch, progress=False
        )  # warm-up
        t = time.perf_counter()
        vecs = encode(model, sample, query=False, batch=args.batch, progress=False)
        secs = time.perf_counter() - t
        sample_tokens = token_count(model, sample)
        corpus_tokens = token_count(model, corpus.texts)
        est = secs * corpus_tokens / sample_tokens
        result = {
            "dims": int(vecs.shape[1]),
            "max_seq": model.max_seq_length,
            "load_s": round(load_s, 2),
            "sample_docs": len(sample),
            "sample_s": round(secs, 2),
            "docs_per_s": round(len(sample) / secs, 1),
            "tokens_per_s": round(sample_tokens / secs),
            "corpus_docs": len(corpus.texts),
            "corpus_tokens": corpus_tokens,
            "est_corpus_min": round(est / 60, 1),
            "batch": args.batch,
            **env,
        }
        _merge_json(out, name, result)
        logger.info(
            "%s: %d dims, %.1f docs/s, %d tok/s -> full corpus ~%.1f min",
            name,
            result["dims"],
            result["docs_per_s"],
            result["tokens_per_s"],
            result["est_corpus_min"],
        )
        del model
    logger.info("wrote %s", out)


def _save(path: Path, ids: list[str], vectors: np.ndarray) -> None:
    """`<stem>.npy` + `<stem>.ids.txt`, written to temp files then renamed (no torn cache)."""
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, vectors)
    ids_path = path.with_name(f"{path.stem}.ids.txt")
    ids_tmp = ids_path.with_suffix(".tmp")
    ids_tmp.write_bytes(("\n".join(ids) + "\n").encode())
    tmp.replace(path)
    ids_tmp.replace(ids_path)


def cmd_embed(args: argparse.Namespace) -> None:
    corpus = load_scifact()
    env = env_info()
    for name in args.models:
        out = CACHE / slug(name)
        meta_path = out / "meta.json"
        if meta_path.exists() and not args.force:
            logger.info("%s: cached in %s (use --force to re-embed)", name, out)
            continue
        out.mkdir(parents=True, exist_ok=True)
        model, load_s = load_model(name)
        t = time.perf_counter()
        docs = encode(model, corpus.texts, query=False, batch=args.batch, progress=True)
        docs_s = time.perf_counter() - t
        _save(out / "corpus.npy", corpus.ids, docs)
        t = time.perf_counter()
        queries = encode(model, corpus.queries, query=True, batch=args.batch, progress=True)
        queries_s = time.perf_counter() - t
        _save(out / "queries.npy", corpus.query_ids, queries)
        meta = {
            "model": name,
            "revision": model_info(name).sha,
            "dims": int(docs.shape[1]),
            "normalized": True,
            "max_seq": model.max_seq_length,
            "docs": len(corpus.ids),
            "queries": len(corpus.query_ids),
            "load_s": round(load_s, 2),
            "corpus_s": round(docs_s, 1),
            "queries_s": round(queries_s, 1),
            "batch": args.batch,
            **env,
        }
        meta_path.write_bytes((json.dumps(meta, indent=2) + "\n").encode())
        logger.info("%s: %d x %d in %.1f min -> %s", name, *docs.shape, docs_s / 60, out)
        del model


class Timer:
    def __enter__(self) -> "Timer":
        self._t = time.perf_counter()
        return self

    def __exit__(self, *exc: object) -> None:
        self.s = round(time.perf_counter() - self._t, 3)


@dataclass(frozen=True)
class Cached:
    model: str
    meta: dict
    docs: np.ndarray
    queries: np.ndarray

    @property
    def branch(self) -> str:
        return f"model/{self.model.rsplit('/', 1)[-1].lower()}"


def load_cached(name: str, corpus: Corpus) -> Cached:
    out = CACHE / slug(name)
    if not (out / "meta.json").exists():
        raise SystemExit(f"{name} isn't embedded yet: run `embed --models {name}` first")
    for stem, ids in (("corpus", corpus.ids), ("queries", corpus.query_ids)):
        if (out / f"{stem}.ids.txt").read_text(encoding="utf-8").splitlines() != ids:
            raise SystemExit(f"{out / stem}: cached ids don't match the corpus; embed --force")
    return Cached(
        name,
        json.loads((out / "meta.json").read_text(encoding="utf-8")),
        np.load(out / "corpus.npy"),
        np.load(out / "queries.npy"),
    )


def ndcg_at_10(corpus: Corpus, c: Cached) -> float:
    """BEIR's headline metric, as a check that the cached vectors (and prompts) are sane."""
    top = np.argsort(-(c.queries @ c.docs.T), axis=1, kind="stable")[:, :10]
    discount = 1 / np.log2(np.arange(2, 12))
    total = 0.0
    for qi, qid in enumerate(corpus.query_ids):
        rel = corpus.qrels[qid]
        gains = np.array([rel.get(corpus.ids[d], 0) for d in top[qi]], dtype=float)
        ideal = np.sort(np.fromiter(rel.values(), float))[::-1][:10]
        total += (gains * discount).sum() / (ideal * discount[: len(ideal)]).sum()
    return total / len(corpus.query_ids)


def same_bits(a: np.ndarray, b: np.ndarray) -> bool:
    return a.shape == b.shape and np.array_equal(a.view(np.uint32), b.view(np.uint32))


def overlap(
    repo,
    a: tuple[str, np.ndarray],
    b: tuple[str, np.ndarray],
    texts: list[str],
    *,
    k: int = 10,
    top: int = 3,
) -> dict:
    """Top-k neighbour overlap between two revisions on the same queries, each side searched
    with its own model's query vectors (`(revision, queries)`). stemmatic doesn't evaluate: the
    harness does, from `repo.vectors`. Vectors are normalized, so the dot product is the
    cosine; ids come sorted, so a stable sort breaks ties toward the smaller id."""

    def top_k(rev: str, queries: np.ndarray) -> list[list[str]]:
        ids, x = repo.vectors(rev)
        best = np.argsort(-(queries @ x.T), axis=1, kind="stable")[:, :k]
        return [[ids[j] for j in row] for row in best]

    changed, jaccard, recall = [], [], []
    for text, ra, rb in zip(texts, top_k(*a), top_k(*b), strict=True):
        common = len(set(ra) & set(rb))
        jaccard.append(common / (len(ra) + len(rb) - common))
        recall.append(common / len(ra))
        if common < len(ra):
            entered = [i for i in rb if i not in ra]
            changed.append({"query": text, "jaccard": round(jaccard[-1], 3), "entered": entered})
    changed.sort(key=lambda c: c["jaccard"])  # stable: ties keep query order
    return {
        f"jaccard@{k}": round(float(np.mean(jaccard)), 4),
        f"recall@{k}": round(float(np.mean(recall)), 4),
        "most_changed": [c | {"entered": c["entered"][:3]} for c in changed[:top]],
    }


def cmd_roundtrip(args: argparse.Namespace) -> None:
    import stemmatic

    if not args.local and not args.bucket:
        raise SystemExit("pass --bucket <owner>/<bucket> (or set STEM_TEST_BUCKET), or --local")
    corpus = load_scifact()
    cached = [load_cached(m, corpus) for m in args.models]
    work = CACHE / "roundtrip"
    shutil.rmtree(work, ignore_errors=True)
    src = stemmatic.Repo.init(work / "src")
    report: dict = {"env": env_info(), "docs": len(corpus.ids), "queries": len(corpus.query_ids)}

    # One orphan branch per model; main starts on the first.
    report["models"] = {}
    for c in cached:
        src.checkout(c.branch, orphan=True)
        with Timer() as add:
            src.add(
                corpus.ids,
                c.docs,
                model=c.model,
                model_revision=c.meta["revision"],
                normalized=True,
                texts=corpus.texts,
            )
        with Timer() as commit:
            commit_id = src.commit(f"scifact: {c.model}")
        report["models"][c.model] = {
            "branch": c.branch,
            "commit": commit_id,
            "dims": int(c.docs.shape[1]),
            "ndcg@10": round(float(ndcg_at_10(corpus, c)), 4),
            "add_s": add.s,
            "commit_s": commit.s,
        }
        logger.info("%s: %s", c.branch, report["models"][c.model])
    src.branch("main", cached[0].branch)
    src.checkout("main")

    # Cross-model diffs, plus the harness's own top-10 overlap on the test queries.
    report["diff"] = []
    for a, b in itertools.combinations(cached, 2):
        with Timer() as t:
            d = src.diff(a.branch, b.branch, top=3)
        ov = overlap(src, (a.branch, a.queries), (b.branch, b.queries), corpus.queries)
        report["diff"].append(
            {
                "a": a.branch,
                "b": b.branch,
                "same_space": d.same_space,
                "unchanged": d.unchanged,
                "reembedded": d.reembedded,
                "s": t.s,
                **ov,
            }
        )
        logger.info(
            "diff %s..%s: jaccard@10 %.3f, recall@10 %.3f (diff %.2f s)",
            a.branch,
            b.branch,
            ov["jaccard@10"],
            ov["recall@10"],
            t.s,
        )

    if not args.local:
        report["remote"] = roundtrip_remote(args, src, cached, corpus, work)
    write_report("roundtrip", report)


def write_report(name: str, report: dict) -> None:
    out = CACHE / "results" / f"{name}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((json.dumps(report, indent=2) + "\n").encode())
    logger.info("wrote %s", out)


def transfer(result, t: Timer) -> dict:
    """Objects, bytes, seconds and Mbit/s of a push or fetch."""
    return {
        "objects": result.objects,
        "bytes": result.bytes,
        "s": t.s,
        "mbit_s": round(result.bytes * 8 / 1e6 / t.s, 1),
    }


@contextlib.contextmanager
def throwaway_remote(args: argparse.Namespace, name: str) -> Iterator[str]:
    """A fresh `hf://` prefix in `--bucket`; everything under it is deleted afterwards."""
    from huggingface_hub import HfApi

    prefix = f"proving-{name}-{time.strftime('%Y%m%d-%H%M%S')}"
    try:
        yield f"hf://buckets/{args.bucket}/{prefix}"
    finally:
        if args.keep:
            logger.info("kept %s", prefix)
        else:
            api = HfApi()
            files = [
                f.path
                for f in api.list_bucket_tree(args.bucket, prefix=prefix, recursive=True)
                if getattr(f, "type", "file") == "file"
            ]
            if files:
                api.batch_bucket_files(args.bucket, delete=files)
            logger.info("deleted %d remote files under %s", len(files), prefix)


def roundtrip_remote(args, src, cached: list[Cached], corpus: Corpus, work: Path) -> dict:
    """Push every branch under a throwaway prefix, fetch + pull into a fresh repo, and compare
    each branch bit for bit with the source repo and the `.npy` cache. Deletes the prefix."""
    import stemmatic

    with throwaway_remote(args, "roundtrip") as url:
        src.remote_add("origin", url)
        result: dict = {"url": url, "push": {}}
        # main last: it shares the first model's commit, so it should send nothing.
        for branch in [*(c.branch for c in cached), "main", cached[-1].branch]:
            with Timer() as t:
                p = src.push("origin", branch, progress=False)
            key = branch if branch not in result["push"] else f"{branch} (unchanged)"
            result["push"][key] = transfer(p, t)
            logger.info("push %s: %s", key, result["push"][key])

        dst = stemmatic.Repo.init(work / "dst")
        dst.remote_add("origin", url)
        with Timer() as t:
            f = dst.fetch("origin", progress=False)
        result["fetch"] = transfer(f, t)
        logger.info("fetch: %s", result["fetch"])
        pull = dst.pull("origin", "main", progress=False)
        result["pull_main"] = pull.new == src.resolve("main")

        position = {chunk_id: n for n, chunk_id in enumerate(corpus.ids)}
        result["identical"] = {}
        for c in cached:
            ids_src, v_src = src.vectors(c.branch)
            ids_dst, v_dst = dst.vectors(f"origin/{c.branch}")
            result["identical"][c.branch] = {
                "commit": dst.resolve(f"origin/{c.branch}") == src.resolve(c.branch),
                "vs_source": ids_src == ids_dst and same_bits(v_src, v_dst),
                "vs_npy_cache": same_bits(c.docs[[position[i] for i in ids_dst]], v_dst),
            }
            logger.info("%s identical: %s", c.branch, result["identical"][c.branch])
    return result


def revise(text: str) -> str:
    """A realistic correction: drop the last sentence (or add one to a one-sentence passage)."""
    head, sep, _ = text.rstrip().rpartition(". ")
    return f"{head}." if sep else f"{text} This passage was revised."


def cmd_incremental(args: argparse.Namespace) -> None:
    import stemmatic

    if not args.local and not args.bucket:
        raise SystemExit("pass --bucket <owner>/<bucket> (or set STEM_TEST_BUCKET), or --local")
    corpus = load_scifact()
    c = load_cached(args.model, corpus)
    lineage = {"model": c.model, "model_revision": c.meta["revision"], "normalized": True}
    work = CACHE / "incremental"
    shutil.rmtree(work, ignore_errors=True)
    src = stemmatic.Repo.init(work / "src")
    src.add(corpus.ids, c.docs, texts=corpus.texts, **lineage)
    src.commit("scifact base")
    report: dict = {"env": env_info(), "model": c.model, "docs": len(corpus.ids)}

    with contextlib.ExitStack() as stack:
        if not args.local:
            url = stack.enter_context(throwaway_remote(args, "incremental"))
            src.remote_add("origin", url)
            with Timer() as t:
                full = src.push("origin", "main", progress=False)
            report["push_full"] = transfer(full, t)
            dst = stemmatic.Repo.init(work / "dst")
            dst.remote_add("origin", url)
            dst.pull("origin", "main", progress=False)
            logger.info("full push: %s", report["push_full"])

        # Edit ~1% of the passages, delete a few and add a few (new ids, half a passage each).
        rng = np.random.default_rng(1)
        n = max(1, round(len(corpus.ids) * args.fraction))
        picked = [corpus.ids[i] for i in rng.choice(len(corpus.ids), n + 2 * args.churn, False)]
        edited, deleted, donors = picked[:n], picked[n : n + args.churn], picked[n + args.churn :]
        texts = dict(zip(corpus.ids, corpus.texts, strict=True))
        for chunk_id in edited:
            texts[chunk_id] = revise(texts[chunk_id])
        for chunk_id in deleted:
            del texts[chunk_id]
        added = [f"new-{k}" for k in range(len(donors))]
        for chunk_id, donor in zip(added, donors, strict=True):
            texts[chunk_id] = texts[donor][len(texts[donor]) // 2 :]
        ids = list(texts)

        lineage_only = {k: v for k, v in lineage.items() if k != "normalized"}
        with Timer() as t:
            plan = src.plan(ids, texts=[texts[i] for i in ids], **lineage_only)
        report["plan"] = {
            "stale": len(plan.stale),
            "new": len(plan.new),
            "deleted": len(plan.deleted),
            "unchanged": plan.unchanged,
            "exact": set(plan.stale) == set(edited)
            and set(plan.new) == set(added)
            and set(plan.deleted) == set(deleted),
            "s": t.s,
        }
        logger.info("plan: %s", report["plan"])

        # Re-embed only what the plan lists, with the real model.
        todo = plan.stale + plan.new
        model, _ = load_model(c.model)
        with Timer() as embed:
            vecs = encode(model, [texts[i] for i in todo], query=False, batch=32, progress=False)
        src.add(todo, vecs, texts=[texts[i] for i in todo], **lineage)
        src.rm(plan.deleted)
        with Timer() as commit:
            src.commit(f"revise {len(edited)} passages, -{len(deleted)} +{len(added)}")
        # An edit past the model's max_seq is truncated away: same input, same vector bytes, so
        # stemmatic rightly doesn't count it as re-embedded.
        position = {chunk_id: n for n, chunk_id in enumerate(corpus.ids)}
        new_vec = dict(zip(todo, vecs, strict=True))
        same = [i for i in edited if same_bits(new_vec[i], c.docs[position[i]])]
        tokens = model.tokenizer([corpus.texts[position[i]] for i in same], verbose=False)
        tokens = tokens["input_ids"]
        report["reembed"] = {
            "chunks": len(todo),
            "embed_s": embed.s,
            "full_embed_s": c.meta["corpus_s"],
            "commit_s": commit.s,
            "edited_same_bytes": len(same),
            "of_which_past_max_seq": sum(len(t) > model.max_seq_length for t in tokens),
        }
        logger.info("re-embed: %s", report["reembed"])

        d = src.diff("HEAD~1", "HEAD", top=10)
        assert d.drift is not None
        report["diff"] = {
            "added": d.added,
            "removed": d.removed,
            "reembedded": d.reembedded,
            "unchanged": d.unchanged,
            "only_edited": d.reembedded == len(edited) - len(same)
            and {m.chunk_id for m in d.drift.most_moved} <= set(edited) - set(same),
            "drift": {k: round(getattr(d.drift, k), 4) for k in ("mean", "p50", "p95", "max")},
            "most_moved": [(m.chunk_id, round(m.distance, 4)) for m in d.drift.most_moved[:5]],
        }
        logger.info("diff HEAD~1: %s", report["diff"])

        if not args.local:
            with Timer() as t:
                p = src.push("origin", "main", progress=False)
            report["push_incremental"] = transfer(p, t)
            report["push_fraction"] = round(p.bytes / full.bytes, 4)
            with Timer() as t:
                p = src.push("origin", "main", progress=False)
            report["push_unchanged"] = transfer(p, t)
            with Timer() as t:
                pull = dst.pull("origin", "main", progress=False)
            report["pull_incremental"] = transfer(pull.fetch, t)
            ids_src, v_src = src.vectors("main")
            ids_dst, v_dst = dst.vectors("main")
            report["identical"] = (
                pull.new == src.resolve("main") and ids_src == ids_dst and same_bits(v_src, v_dst)
            )
            for key in ("push_incremental", "push_unchanged", "pull_incremental", "identical"):
                logger.info("%s: %s", key, report[key])
    write_report("incremental", report)


def cmd_migrate(args: argparse.Namespace) -> None:
    """P4: the model-migration workflow, end to end, as a user would run it.

    Clone `a` has main on the first model and tries the others on orphan branches; clone `b`
    pulled main before the switch. `a` compares each candidate with main on the test queries,
    promotes the best one by nDCG@10, pushes, and cleans the candidate branches up locally and
    on the remote. `b` then pulls the promotion, a fresh clone `c` checks what the remote
    serves, and `a` rehearses a rollback locally. With `--local` the remote is a directory.
    """
    import stemmatic

    if not args.local and not args.bucket:
        raise SystemExit("pass --bucket <owner>/<bucket> (or set STEM_TEST_BUCKET), or --local")
    corpus = load_scifact()
    cached = [load_cached(m, corpus) for m in args.models]
    base, candidates = cached[0], cached[1:]
    work = CACHE / "migrate"
    shutil.rmtree(work, ignore_errors=True)
    a, b, c = (stemmatic.Repo.init(work / name) for name in "abc")

    def add_commit(repo, cached: Cached) -> str:
        repo.add(
            corpus.ids,
            cached.docs,
            model=cached.model,
            model_revision=cached.meta["revision"],
            normalized=True,
            texts=corpus.texts,
        )
        return repo.commit(f"scifact: {cached.model}")

    ndcg = {x.model: round(float(ndcg_at_10(corpus, x)), 4) for x in cached}
    report: dict = {"env": env_info(), "docs": len(corpus.ids), "ndcg@10": ndcg}
    with contextlib.ExitStack() as stack:
        url = (
            str(work / "origin")
            if args.local
            else stack.enter_context(throwaway_remote(args, "migrate"))
        )
        for repo in (a, b, c):
            repo.remote_add("origin", url)

        # 1. main holds the current model, and b has pulled it.
        old = add_commit(a, base)
        a.push(progress=False)
        b.pull(progress=False)

        # 2. Each candidate on its own orphan branch, pushed so others can compare too.
        for x in candidates:
            a.checkout(x.branch, orphan=True)
            add_commit(a, x)
            a.push("origin", x.branch, progress=False)
        a.checkout("main")

        # 3. Compare on the test queries: how much each candidate changes main's results
        # (the harness's own overlap; stemmatic's diff only says what changed).
        report["compare"] = {}
        for x in candidates:
            d = a.diff("main", x.branch)
            report["compare"][x.branch] = {"same_space": d.same_space} | overlap(
                a, ("main", base.queries), (x.branch, x.queries), corpus.queries
            )
            logger.info("main vs %s: %s", x.branch, report["compare"][x.branch])
        winner = max(cached, key=lambda x: ndcg[x.model])
        if winner is base:
            raise SystemExit(f"{base.model} already scores best; nothing to promote")

        # 4. Promote the winner onto main and push: a fast-forward, one new object.
        with Timer() as t:
            p = a.promote(winner.branch)
        info = a.show("main")
        report["promote"] = {
            "branch": winner.branch,
            "s": t.s,
            "parents": info.parents,
            "old_is_first_parent": info.parents[0] == old,
            "message": info.message,
            "model": info.model,
        }
        with Timer() as t:
            pushed = a.push(progress=False)
        report["push_promoted"] = transfer(pushed, t) | {"fast_forward": pushed.old == old}
        logger.info("promote: %s; push %s", report["promote"], report["push_promoted"])

        # 5. Clean up: the winner's branch is merged (reachable through main), the others
        # need force; delete them on the remote too, then gc what only they used.
        report["cleanup"] = {}
        for x in candidates:
            a.delete_branch(x.branch, force=x is not winner)
            with Timer() as t:
                a.push_delete(x.branch)
            report["cleanup"][x.branch] = {"push_delete_s": t.s}
        freed = a.gc()
        report["cleanup"]["gc_bytes"] = freed.bytes
        report["log_main"] = [i.message for i in a.log("main")]

        # 6. b pulled the old model: its next pull fast-forwards to the winner's vectors.
        with Timer() as t:
            pulled = b.pull(progress=False)
        ids_b, vb = b.vectors("main")
        order = {chunk_id: n for n, chunk_id in enumerate(corpus.ids)}
        report["other_clone"] = {
            "old_is_previous_main": pulled.old == old,
            "new": pulled.new == p.new,
            "model": b.show("main").model,
            "identical_to_cache": same_bits(winner.docs[[order[i] for i in ids_b]], vb),
        } | transfer(pulled.fetch, t)

        # 7. A fresh clone only sees main now, and downloads only what main reaches.
        with Timer() as t:
            fresh = c.pull(progress=False)
        report["fresh_clone"] = {
            "remote_branches": [u[0] for u in fresh.fetch.updated],
        } | transfer(fresh.fetch, t)
        logger.info("other clone: %s", report["other_clone"])
        logger.info("fresh clone: %s", report["fresh_clone"])

        # 8. Rollback rehearsal (local only): promote the previous main back.
        r = a.promote("main~1")
        rolled = a.show("main")
        ids_r, vr = a.vectors("main")
        report["rollback"] = {
            "parents": len(rolled.parents),
            "model": rolled.model,
            "identical_to_cache": same_bits(base.docs[[order[i] for i in ids_r]], vr),
            "up_to_date": r.up_to_date,
        }
        logger.info("rollback: %s", report["rollback"])
    write_report("migrate", report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name, fn, help_ in (
        ("throughput", cmd_throughput, "time a sample per model, extrapolate the full embed"),
        ("embed", cmd_embed, "embed corpus + test queries per model, cache as .npy"),
        ("roundtrip", cmd_roundtrip, "P2: branch per model, diff + overlap, push/pull"),
        ("incremental", cmd_incremental, "P3: edit ~1%%, plan, re-embed those, diff, push, pull"),
        ("migrate", cmd_migrate, "P4: compare models, promote the best, push, clean up, pull"),
    ):
        p = sub.add_parser(name, help=help_)
        p.set_defaults(fn=fn)
        if name == "incremental":
            p.add_argument("--model", default=MODELS[0])
            p.add_argument("--fraction", type=float, default=0.01, help="share of passages edited")
            p.add_argument("--churn", type=int, default=5, help="passages deleted, and added")
        else:
            p.add_argument("--models", nargs="+", default=MODELS)
            p.add_argument("--batch", type=int, default=32)
        if name in ("roundtrip", "incremental", "migrate"):
            p.add_argument("--bucket", default=os.environ.get("STEM_TEST_BUCKET"), help="o/b")
            p.add_argument("--local", action="store_true", help="no bucket (migrate: a dir remote)")
            p.add_argument("--keep", action="store_true", help="keep the remote prefix")
    sub.choices["throughput"].add_argument("--sample", type=int, default=256)
    sub.choices["embed"].add_argument("--force", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(name)s %(message)s")
    logger.setLevel(logging.INFO)
    args.fn(args)


if __name__ == "__main__":
    main()
