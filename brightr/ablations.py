"""Pilot ablations (150 queries: 75 biology + 75 leetcode), rebuilt from cached runs and grades only.

Writes results/pilot_ablations.json. No model calls.
"""
from __future__ import annotations

import json

from . import runs
from .data import load_qrels
from .evaluate import RERANK_CONFIGS, system_run
from .metrics import score
from .pipeline import MAIN, PILOT_SUBSETS, RESULTS, pilot_ids
from .rerank import load_cache, reranked_run


def _m(run, domain, qids):
    m = score({q: run[q] for q in qids}, load_qrels(domain, "original"))
    return {"n": len(qids), "nDCG@10": round(100 * m["NDCG@10"], 1), "Recall@50": round(100 * m["Recall@50"], 1)}


def main() -> dict:
    ids = pilot_ids()
    out = {"note": "nDCG@10 and Recall@50 in %, original labels. Pilot queries are part of the test set.",
           "first_stage": {}, "fusion": {}, "paired": {}}
    first = ["bm25_original", "bm25_claude3opus", "bm25_haiku_reason", "bm25_haiku_concat",
             "bm25_sonnet_concat", "bm25_opus_concat", "rrf", "rrf3"]
    for d, q in ids.items():
        for name in first:
            out["first_stage"].setdefault(name, {})[d] = _m(system_run(d, name), d, q)
    for d, q in ids.items():
        base = system_run(d, RERANK_CONFIGS[MAIN][0])
        cache = load_cache(MAIN, d)
        for label, kw in (("first stage only", None), ("grade first (pure rerank)", {"fusion": "grade"}),
                          ("RRF k=60", {"fusion": "rrf", "rrf_k": 60}), ("RRF k=10 (chosen)", {"fusion": "rrf", "rrf_k": 10})):
            run = base if kw is None else reranked_run(base, cache, **kw)
            out["fusion"].setdefault(label, {})[d] = _m(run, d, q)
    for cfg, n in PILOT_SUBSETS.items():
        for d, q in ids.items():
            qs = [x for x in q[:n] if x in load_cache(cfg, d)]
            first_name = RERANK_CONFIGS[cfg][0]
            row = {first_name: _m(system_run(d, first_name), d, qs),
                   MAIN: _m(system_run(d, MAIN), d, qs), MAIN + "@grade": _m(system_run(d, MAIN + "@grade"), d, qs),
                   cfg: _m(system_run(d, cfg), d, qs), cfg + "@grade": _m(system_run(d, cfg + "@grade"), d, qs)}
            if first_name != "bm25_haiku_concat":
                row["bm25_haiku_concat"] = _m(system_run(d, "bm25_haiku_concat"), d, qs)
            out["paired"].setdefault(cfg, {})[d] = row
    (RESULTS / "pilot_ablations.json").write_text(json.dumps(out, indent=2), encoding="utf8")
    return out


if __name__ == "__main__":
    print(json.dumps(main(), indent=1))
