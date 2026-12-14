"""Copy the numbers behind the results page from results/*.json into site/data/results.json.

The page (site/index.html + app.js) reads only this file, so nothing on it is typed by hand.
Run after `python -m brightr.report` and `python -m brightr.bootstrap`. No model calls, no data download.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "site" / "data" / "results.json"

DOMAINS = ["biology", "earth_science", "economics", "psychology", "robotics", "stackoverflow", "sustainable_living",
           "leetcode", "pony", "aops", "theoremqa_questions", "theoremqa_theorems"]
SHORT = ["Bio", "Earth", "Econ", "Psy", "Rob", "Stack", "Sus", "Leet", "Pony", "AoPS", "TheoQ", "TheoT"]
MAIN = "rerank_haiku_concat_hint"
SYSTEMS = [
    ("bm25_original", "BM25, original query (official baseline)"),
    ("bm25_claude3opus", "BM25, official Claude-3-Opus reasoning query (2024)"),
    ("bm25_haiku_reason", "BM25, Haiku 5.5 search text alone"),
    ("bm25_haiku_concat", "BM25, original query + Haiku 5.5 search text"),
    ("rrf", "RRF(original, Haiku search text)"),
    ("rrf3", "RRF(original, Haiku search text, concatenated query)"),
    (MAIN, "+ Haiku 5.5 listwise reranker, top 50 (submitted system)"),
]


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf8"))


def ordinal(n: int) -> str:
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def build() -> dict:
    full, boot, board, usage = load("full.json"), load("bootstrap.json"), load("leaderboard_snapshot.json"), \
        load("usage.json")

    systems = []
    for key, label in SYSTEMS:
        per = full[key]
        summ = per["_summary"]["original"]
        systems.append({
            "key": key, "label": label, "main": key == MAIN,
            "domains": [round(100 * per[d]["original"]["nDCG@10"], 1) for d in DOMAINS],
            "avg12": summ["avg12"], "stackexchange": summ["stackexchange"], "coding": summ["coding"],
            "math": summ["math"], "unseen10": summ["unseen10"],
            "recall50": round(100 * sum(per[d]["original"]["Recall@50"] for d in DOMAINS) / len(DOMAINS), 1),
        })
    by = {s["key"]: s for s in systems}
    main = full[MAIN]
    n_queries = sum(main[d]["n"] for d in DOMAINS)
    ours = main["_summary"]["original"]["avg12"]
    lo, hi = boot[MAIN]["ci95"]

    entries = sorted(board["entries"], key=lambda e: e["rank"])
    m = re.search(r"full board has (\d+) entries", board["note"])
    total_entries = int(m.group(1)) if m else None
    rank = 1 + sum(1 for e in entries if e["score"] > ours)
    above = [e for e in entries if e["score"] > ours][-1]
    below = [e for e in entries if e["score"] < ours][0]
    in_ci = [e["rank"] for e in entries if lo <= e["score"] <= hi]
    # Placement at each end of the interval: 1 + the number of entries scoring above that bound.
    place_at_hi = 1 + sum(1 for e in entries if e["score"] > hi)
    place_at_lo = 1 + sum(1 for e in entries if e["score"] > lo)
    c3o = next(e for e in entries if "Claude-3-Opus" in e["system"])
    xrr2 = next(e for e in entries if e["system"].startswith("XRR2"))
    # Neighbourhood for the chart: ranks 1-18 of the snapshot plus this system, plus the two 2024 baselines.
    chart = [{"label": e["system"], "score": e["score"], "rank": e["rank"]} for e in entries if e["rank"] <= 18]
    chart.append({"label": "This repo: BM25 + Haiku 5.5 query + Haiku 5.5 reranker (not submitted)", "score": ours,
                  "rank": None, "ours": True})
    chart += [{"label": e["system"], "score": e["score"], "rank": e["rank"]} for e in (c3o,)
              ] + [{"label": e["system"], "score": e["score"], "rank": e["rank"]} for e in entries
                   if e["system"].startswith("BM25 (")]
    chart.sort(key=lambda r: -r["score"])

    def delta(k: str) -> dict:
        d = boot[k]
        return {"delta": d["delta_points"], "lo": d["ci95_points"][0], "hi": d["ci95_points"][1]}

    st = usage["by_stage"]
    frozen = [st["reason:claude-haiku-5-5"], st[f"rerank:{MAIN}"]]
    frozen_calls = sum(s["calls"] for s in frozen)
    frozen_usd = round(sum(s["list_price_usd"] for s in frozen), 2)
    total_usd = round(sum(s["list_price_usd"] for s in st.values()), 2)

    aops = DOMAINS.index("aops")
    facts = {
        "avg12": f"{ours:.1f}", "avg12_2": f"{ours:.2f}",
        "ci_lo": f"{lo:.1f}", "ci_hi": f"{hi:.1f}", "boot_mean": f"{boot[MAIN]['avg_nDCG@10']:.2f}",
        "bm25": f"{by['bm25_original']['avg12']:.1f}", "c3o": f"{by['bm25_claude3opus']['avg12']:.1f}",
        "concat": f"{by['bm25_haiku_concat']['avg12']:.1f}",
        "unseen10": f"{by[MAIN]['unseen10']:.1f}", "corrected": f"{main['_summary']['corrected']['avg12']:.1f}",
        "recall50": f"{by['bm25_haiku_concat']['recall50']:.1f}",
        "aops_r50": f"{100 * full['bm25_haiku_concat']['aops']['original']['Recall@50']:.1f}",
        "aops_ndcg": f"{by[MAIN]['domains'][aops]:.1f}",
        "theot_bm25": f"{by['bm25_original']['domains'][-1]:.1f}", "theot_main": f"{by[MAIN]['domains'][-1]:.1f}",
        "n_queries": f"{n_queries:,}", "rank": str(rank), "rank_ord": ordinal(rank), "total_entries": str(total_entries),
        "above_name": above["system"], "above_score": f"{above['score']:.1f}", "above_rank": str(above["rank"]),
        "below_name": below["system"], "below_score": f"{below['score']:.1f}",
        "ci_entries_lo": str(min(in_ci)), "ci_entries_hi": str(max(in_ci)),
        "ci_place_lo": ordinal(place_at_hi), "ci_place_hi": ordinal(place_at_lo),
        "xrr2": f"{xrr2['score']:.1f}", "xrr2_rank": str(xrr2["rank"]),
        "c3o_rank": str(c3o["rank"]), "board_date": board["retrieved"],
        "gain_c3o": f"{boot[MAIN + ' - bm25_claude3opus']['delta_points']:.1f}",
        "frozen_calls": f"{frozen_calls:,}", "frozen_usd": f"{frozen_usd:.2f}",
        "usd_per_query": f"{frozen_usd / n_queries:.4f}",
        "total_calls": f"{usage['total_calls']:,}", "total_usd": f"{total_usd:.2f}",
    }
    return {
        "generated_from": ["results/full.json", "results/bootstrap.json", "results/leaderboard_snapshot.json",
                           "results/usage.json"],
        "domains": SHORT, "systems": systems, "facts": facts,
        "deltas": [
            {"label": "Reasoned query (BM25 with original + Haiku text vs BM25 alone)",
             **delta("bm25_haiku_concat - bm25_original")},
            {"label": "Reranker on top of the reasoned query", **delta(MAIN + " - bm25_haiku_concat")},
            {"label": "Full system vs BM25 with the official Claude-3-Opus queries",
             **delta(MAIN + " - bm25_claude3opus")},
        ],
        "leaderboard": chart,
    }


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(build(), indent=1), encoding="utf8", newline="\n")
    print(f"wrote {OUT.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
