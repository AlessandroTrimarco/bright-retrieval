"""Paired bootstrap over queries for the 12-domain average nDCG@10 (original labels). No model calls.

Queries are resampled with replacement inside each domain (so every domain keeps its weight of 1/12, as on
the leaderboard), the same resample is applied to both systems, and the 12-domain average is recomputed.
Writes results/bootstrap.json.
"""
from __future__ import annotations

import json

import numpy as np

from .data import DOMAINS, load_qrels
from .evaluate import system_run
from .metrics import per_query_ndcg10
from .pipeline import MAIN, RESULTS

PAIRS = [(MAIN, "bm25_haiku_concat"), ("bm25_haiku_concat", "bm25_original"), (MAIN, "bm25_claude3opus")]


def per_query(name: str) -> dict[str, np.ndarray]:
    out = {}
    for d in DOMAINS:
        qrels = load_qrels(d)
        run = system_run(d, name)
        scores = per_query_ndcg10({q: run[q] for q in qrels}, qrels)
        out[d] = np.array([scores[q] for q in sorted(qrels)])
    return out


def paired(a: dict, b: dict, reps: int = 2000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    diffs = np.zeros(reps)
    for d in DOMAINS:
        n = len(a[d])
        idx = rng.integers(0, n, size=(reps, n))
        diffs += (a[d][idx].mean(1) - b[d][idx].mean(1)) / len(DOMAINS)
    point = float(np.mean([a[d].mean() - b[d].mean() for d in DOMAINS]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"delta_points": round(100 * point, 2), "ci95_points": [round(100 * lo, 2), round(100 * hi, 2)],
            "share_of_resamples_below_zero": round(float((diffs <= 0).mean()), 4)}


def main() -> dict:
    cache = {}
    out = {"note": "nDCG@10 points, 12-domain average, original labels, paired bootstrap with 2,000 resamples "
                   "of queries within each domain (seed 0)."}
    for a, b in PAIRS:
        for n in (a, b):
            cache.setdefault(n, per_query(n))
        out[f"{a} - {b}"] = paired(cache[a], cache[b])
    zero = {d: np.zeros_like(v) for d, v in cache[MAIN].items()}
    absolute = paired(cache[MAIN], zero)
    out[MAIN] = {"avg_nDCG@10": absolute["delta_points"], "ci95": absolute["ci95_points"]}
    (RESULTS / "bootstrap.json").write_text(json.dumps(out, indent=2), encoding="utf8")
    return out


if __name__ == "__main__":
    print(json.dumps(main(), indent=1))
