"""Reciprocal Rank Fusion (Cormack et al., 2009)."""
from __future__ import annotations


def rrf(runs: list[dict[str, dict[str, float]]], k: int = 60, depth: int = 1000) -> dict[str, dict[str, float]]:
    """Fuse runs by RRF. Exact ties are broken by first appearance (the first run's order, then the next run's),
    and the returned scores are strictly decreasing ranks, so the official scorer sees this order and does not
    re-break ties by document id."""
    out = {}
    for q in runs[0]:
        acc: dict[str, float] = {}
        for run in runs:
            ranked = sorted(run.get(q, {}).items(), key=lambda x: -x[1])[:depth]
            for r, (d, _) in enumerate(ranked, 1):
                acc[d] = acc.get(d, 0.0) + 1.0 / (k + r)
        seen = {d: i for i, d in enumerate(acc)}
        order = sorted(acc, key=lambda d: (-round(acc[d], 12), seen[d]))[:depth]
        out[q] = {d: float(len(order) - p) for p, d in enumerate(order)}
    return out
