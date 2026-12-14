"""BM25 runs for every query set that has queries but no run yet.

Query sets:
  original     the BRIGHT query as is (official BM25 baseline, leaderboard 14.5)
  claude3opus  the official Claude-3-Opus reasoning queries shipped with BRIGHT (leaderboard 26.8)
  haiku_reason the Claude Haiku 5.5 search text written by brightr.reason, alone
  haiku_concat the original query followed by that search text (ablation)
"""
from __future__ import annotations

import argparse
import json
import os
import time

from . import runs
from .data import DOMAINS, load_documents, load_examples
from .reason import load_reasoned


def query_sets(domain: str) -> dict[str, dict[str, str]]:
    ex = load_examples(domain)
    sets = {"original": {e["id"]: e["query"] for e in ex},
            "claude3opus": {e["id"]: e["query"] for e in load_examples(domain, "claude-3-opus_reason")}}
    orig = sets["original"]
    for who in ("haiku", "sonnet", "opus"):
        reasoned = load_reasoned(domain, who)
        if reasoned:
            if who == "haiku":
                sets["haiku_reason"] = {q: r for q, r in reasoned.items() if q in orig}
            sets[f"{who}_concat"] = {q: orig[q] + "\n" + r for q, r in reasoned.items() if q in orig}
    return sets


def wait_for_machine() -> None:
    """Optional courtesy on a shared machine: if BRIGHT_LOAD_FILE points to a JSON file with {"alto": true}
    (written by an external load monitor), wait before building a large index."""
    path = os.environ.get("BRIGHT_LOAD_FILE")
    if not path:
        return
    while True:
        try:
            if not json.loads(open(path, encoding="utf-8-sig").read()).get("alto"):
                return
        except (OSError, ValueError):
            return
        print("  machine busy, waiting 60 s before indexing", flush=True)
        time.sleep(60)


def run_domain(domain: str, only: list[str] | None = None, force: bool = False) -> dict:
    sets = query_sets(domain)
    todo = {n: qs for n, qs in sets.items() if (only is None or n in only)
            and (force or not runs.exists(domain, "bm25_" + n) or
                 len(runs.load(domain, "bm25_" + n)) < len(qs))}
    if not todo:
        return {}
    from .bm25 import BM25Index
    wait_for_machine()
    t0 = time.time()
    ids, docs = load_documents(domain)
    print(f"  {domain}: indexing {len(ids)} documents", flush=True)
    index = BM25Index(ids, docs)
    del docs
    timing = {"index_s": round(time.time() - t0, 1)}
    excluded = {e["id"]: e["excluded_ids"] for e in load_examples(domain)}
    for name, qs in todo.items():
        t = time.time()
        print(f"  {domain}: {name}, {len(qs)} queries", flush=True)
        run = {q: index.search(text, excluded[q]) for q, text in qs.items()}
        runs.save(domain, "bm25_" + name, run)
        timing[name + "_ms_per_query"] = round(1000 * (time.time() - t) / max(1, len(qs)), 1)
    return timing


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--domains", nargs="*", default=DOMAINS)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    for d in a.domains:
        print(d, json.dumps(run_domain(d, a.only, a.force)), flush=True)
