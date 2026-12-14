"""Download and load BRIGHT (xlangai/BRIGHT on the Hugging Face Hub) at a pinned revision.

Every parquet file is checked against the SHA-256 the Hub reports for that revision,
and the query counts are checked against the counts in the BRIGHT paper (Table 1).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq

REPO = "xlangai/BRIGHT"
REVISION = "8c3fa985016abc6b0e914d82dd01950e0669c0b7"  # current Hub commit (labels corrected 2026-11-07/18)
# The leaderboard numbers were computed before the label corrections. Scores are reported against both
# label sets; ORIGINAL_REVISION is the last commit before the corrections (2025-03-01).
ORIGINAL_REVISION = "3066d29c9651a576c8aba4832d249807b181ecae"
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

DOMAINS = ["biology", "earth_science", "economics", "psychology", "robotics", "stackoverflow",
           "sustainable_living", "leetcode", "pony", "aops", "theoremqa_questions", "theoremqa_theorems"]
STACKEXCHANGE = DOMAINS[:7]
CODING = ["leetcode", "pony"]
MATH = ["aops", "theoremqa_questions", "theoremqa_theorems"]

# Queries per domain as published in the BRIGHT paper (Su et al., 2024, Table 1); 1,384 in total.
EXPECTED_QUERIES = {"biology": 103, "earth_science": 116, "economics": 103, "psychology": 101,
                    "robotics": 101, "stackoverflow": 117, "sustainable_living": 108, "leetcode": 142,
                    "pony": 112, "aops": 111, "theoremqa_questions": 194, "theoremqa_theorems": 76}

CONFIGS = ("examples", "documents", "claude-3-opus_reason")


def _hub_files():
    from huggingface_hub import HfApi
    info = HfApi().dataset_info(REPO, revision=REVISION, files_metadata=True)
    out = {}
    for s in info.siblings:
        if s.rfilename.split("/")[0] in CONFIGS and s.rfilename.endswith(".parquet"):
            out[s.rfilename] = s.lfs.sha256 if s.lfs else None
    return out


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download() -> dict:
    from huggingface_hub import hf_hub_download
    files = _hub_files()
    report = {}
    for name, sha in sorted(files.items()):
        local = Path(hf_hub_download(REPO, name, repo_type="dataset", revision=REVISION, local_dir=DATA))
        got = _sha256(local)
        if sha and got != sha:
            raise RuntimeError(f"checksum mismatch for {name}: {got} != {sha}")
        report[name] = got
    for d in DOMAINS:  # pre-correction labels, for comparison with the leaderboard
        name = f"examples/{d}-00000-of-00001.parquet"
        hf_hub_download(REPO, name, repo_type="dataset", revision=ORIGINAL_REVISION, local_dir=DATA / "original")
        report["original/" + name] = _sha256(DATA / "original" / name)
    counts = {d: len(load_examples(d)) for d in DOMAINS}
    for d, n in counts.items():
        if n != EXPECTED_QUERIES[d]:
            raise RuntimeError(f"{d}: {n} queries, paper says {EXPECTED_QUERIES[d]}")
    manifest = {"repo": REPO, "revision": REVISION, "original_revision": ORIGINAL_REVISION, "sha256": report, "queries": counts,
                "total_queries": sum(counts.values()),
                "documents": {d: pq.read_metadata(_path("documents", d)).num_rows for d in DOMAINS}}
    (DATA / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    return manifest


def _path(config: str, domain: str) -> Path:
    return DATA / config / f"{domain}-00000-of-00001.parquet"


def load_examples(domain: str, config: str = "examples") -> list[dict]:
    """Queries with gold_ids and excluded_ids. config='claude-3-opus_reason' gives the official
    Claude-3-Opus reasoning queries (same ids, same qrels)."""
    return pq.read_table(_path(config, domain)).to_pylist()


def load_qrels(domain: str, labels: str = "original") -> dict[str, dict[str, int]]:
    """gold_ids as pytrec_eval qrels. labels='original' (leaderboard-comparable) or 'corrected'."""
    if labels == "original":
        rows = pq.read_table(DATA / "original" / "examples" / f"{domain}-00000-of-00001.parquet").to_pylist()
    elif labels == "corrected":
        rows = load_examples(domain)
    else:
        raise ValueError(labels)
    return {r["id"]: {g: 1 for g in r["gold_ids"]} for r in rows}


def load_excluded(domain: str) -> dict[str, list[str]]:
    return {r["id"]: list(r["excluded_ids"]) for r in load_examples(domain)}


def load_documents(domain: str) -> tuple[list[str], list[str]]:
    t = pq.read_table(_path("documents", domain), columns=["id", "content"])
    return t.column("id").to_pylist(), t.column("content").to_pylist()


if __name__ == "__main__":
    m = download()
    print(json.dumps({k: m[k] for k in ("revision", "queries", "total_queries", "documents")}, indent=2))
