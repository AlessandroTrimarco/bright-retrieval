"""End-to-end runner. Every step is cached, so any command can be stopped and rerun.

  python -m brightr.pipeline baselines        BM25 with the original and the official Claude-3-Opus queries
  python -m brightr.pipeline pilot            150 queries (75 biology + 75 leetcode), all ablations
  python -m brightr.pipeline full             all 12 domains with the frozen configuration
  python -m brightr.pipeline report           results/*.json and the README table
"""
from __future__ import annotations

import argparse
import json
import random
import time

from . import retrieve
from .data import CODING, DOMAINS, MATH, ROOT, STACKEXCHANGE, load_examples
from .evaluate import RERANK_CONFIGS, evaluate, hints, system_run
from .llm import LOG
from .reason import reason_domain
from .rerank import rerank_domain

RESULTS = ROOT / "results"
PILOT_DOMAINS = {"biology": 75, "leetcode": 75}
# Ablations run on the first n pilot queries of each domain to stay inside the 2,000-call budget.
PILOT_SUBSETS = {"rerank_haiku_orig": 50, "rerank_haiku_concat": 25, "rerank_sonnet_concat_hint": 20}
MAIN = "rerank_haiku_concat_hint"         # frozen after the pilot, see results/pilot.json
FIRST_STAGE_SYSTEMS = ["bm25_original", "bm25_claude3opus", "bm25_haiku_reason", "bm25_haiku_concat", "rrf", "rrf3"]


def pilot_ids() -> dict[str, list[str]]:
    out = {}
    for d, n in PILOT_DOMAINS.items():
        ids = [e["id"] for e in load_examples(d)]
        out[d] = sorted(random.Random(2026).sample(ids, n), key=ids.index)
    return out


def _calls_since(t0: str) -> dict:
    n, s, cost, by_stage = 0, 0.0, 0.0, {}
    if LOG.exists():
        for line in LOG.read_text(encoding="utf8").splitlines():
            e = json.loads(line)
            if e["ts"] >= t0:
                n += 1
                s += e.get("seconds", 0)
                cost += e.get("cost_usd") or 0
                k = e["stage"].split(":")[0] + ":" + e["model"]
                by_stage[k] = by_stage.get(k, 0) + 1
    return {"calls": n, "model_seconds": round(s, 1), "list_price_usd": round(cost, 2), "by_stage": by_stage}


def _write(name: str, obj: dict) -> None:
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / name).write_text(json.dumps(obj, indent=2), encoding="utf8")


def run_pilot(configs: list[str], subset: dict[str, int] | None = None) -> dict:
    t0, wall = time.strftime("%Y-%m-%dT%H:%M:%S"), time.time()
    ids = pilot_ids()
    for d, q in ids.items():
        print(reason_domain(d, q), flush=True)
        print(d, retrieve.run_domain(d, only=["original", "claude3opus", "haiku_reason", "haiku_concat"]), flush=True)
        for c in configs:
            first, model, use_hint, k = RERANK_CONFIGS[c]
            qsub = q[: subset[c]] if subset and c in subset else q
            print(rerank_domain(d, c, system_run(d, first), model, k, hints(d) if use_hint else None, qsub), flush=True)
    res = {"pilot_ids": ids, "systems": {}}
    for name in FIRST_STAGE_SYSTEMS + configs:
        res["systems"][name] = {d: evaluate(d, name, q, require_complete=False) for d, q in ids.items()}
    res["paired_subsets"] = {}
    for c, n in (subset or {}).items():
        if c in configs:
            res["paired_subsets"][c] = {d: {name: evaluate(d, name, q[:n], require_complete=False)
                                            for name in ("bm25_haiku_concat", MAIN, c)} for d, q in ids.items()}
    res["usage_this_invocation"] = _calls_since(t0)
    res["wall_minutes_this_invocation"] = round((time.time() - wall) / 60, 1)
    return res


def run_full(domains: list[str]) -> None:
    for d in domains:
        t0, wall = time.strftime("%Y-%m-%dT%H:%M:%S"), time.time()
        print(reason_domain(d), flush=True)
        print(d, retrieve.run_domain(d, only=["original", "claude3opus", "haiku_reason", "haiku_concat"]), flush=True)
        first, model, use_hint, k = RERANK_CONFIGS[MAIN]
        print(rerank_domain(d, MAIN, system_run(d, first), model, k, hints(d) if use_hint else None), flush=True)
        log = RESULTS / "full_progress.jsonl"
        RESULTS.mkdir(exist_ok=True)
        with open(log, "a", encoding="utf8") as f:
            f.write(json.dumps({"domain": d, "usage": _calls_since(t0),
                                "wall_minutes": round((time.time() - wall) / 60, 1)}) + "\n")


def report() -> dict:
    systems = FIRST_STAGE_SYSTEMS + [MAIN]
    table = {}
    for name in systems:
        table[name] = {}
        for d in DOMAINS:
            try:
                table[name][d] = evaluate(d, name)
            except (RuntimeError, FileNotFoundError, KeyError) as e:
                table[name][d] = {"error": str(e)}
    for name, per in table.items():
        ok = [d for d in DOMAINS if "error" not in per[d]]
        for labels in ("original", "corrected"):
            unseen = [d for d in DOMAINS if d not in PILOT_DOMAINS]  # never looked at before the frozen run
            for group, ds in (("avg12", DOMAINS), ("stackexchange", STACKEXCHANGE), ("coding", CODING), ("math", MATH),
                              ("unseen10", unseen)):
                if all(d in ok for d in ds):
                    # Four decimals, so that rounding to one decimal for display rounds only once.
                    per.setdefault("_summary", {}).setdefault(labels, {})[group] = round(
                        100 * sum(per[d][labels]["nDCG@10"] for d in ds) / len(ds), 4)
    return table


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["baselines", "pilot", "full", "report"])
    ap.add_argument("--configs", nargs="*", default=list(RERANK_CONFIGS))
    ap.add_argument("--domains", nargs="*", default=DOMAINS)
    a = ap.parse_args()
    if a.cmd == "baselines":
        for d in a.domains:
            print(d, retrieve.run_domain(d, only=["original", "claude3opus"]), flush=True)
    elif a.cmd == "pilot":
        res = run_pilot(a.configs, subset=PILOT_SUBSETS)
        _write("pilot.json", res)
        print(json.dumps({k: {d: v[d]["original"]["nDCG@10"] for d in v} for k, v in res["systems"].items()}, indent=1))
        print(res["usage_this_invocation"], res["wall_minutes_this_invocation"])
    elif a.cmd == "full":
        run_full(a.domains)
    else:
        _write("full.json", report())
