"""Write results/full.json, results/usage.json, the submission run and the README results tables."""
from __future__ import annotations

import gzip
import json
import re

from .data import CODING, DOMAINS, MATH, ROOT, STACKEXCHANGE
from .evaluate import system_run
from .llm import LOG, reached_model
from .pipeline import FIRST_STAGE_SYSTEMS, MAIN, RESULTS, report
from .runs import top

LABEL = {
    "bm25_original": "BM25, original query (official baseline)",
    "bm25_claude3opus": "BM25, official Claude-3-Opus reasoning query (2024)",
    "bm25_haiku_reason": "BM25, Haiku 5.5 search text alone",
    "bm25_haiku_concat": "BM25, original query + Haiku 5.5 search text",
    "rrf": "RRF(original, Haiku search text)",
    "rrf3": "RRF(original, Haiku search text, concatenated query)",
    MAIN: "**+ Haiku 5.5 listwise reranker, top 50**",
}
SHORT = {"biology": "Bio", "earth_science": "Earth", "economics": "Econ", "psychology": "Psy", "robotics": "Rob",
         "stackoverflow": "Stack", "sustainable_living": "Sus", "leetcode": "Leet", "pony": "Pony", "aops": "AoPS",
         "theoremqa_questions": "TheoQ", "theoremqa_theorems": "TheoT"}


def usage() -> dict:
    stages: dict[str, dict] = {}
    for line in LOG.read_text(encoding="utf8").splitlines():
        e = json.loads(line)
        kind, *rest = e["stage"].split(":")
        key = f"reason:{e['model']}" if kind == "reason" else f"rerank:{rest[0]}"
        s = stages.setdefault(key, {"calls": 0, "failed": 0, "rejected_before_model": 0, "model_seconds": 0.0,
                                     "input_tokens": 0, "output_tokens": 0, "list_price_usd": 0.0, "models": set()})
        if not reached_model(e):
            s["rejected_before_model"] += 1
            continue
        s["calls"] += 1
        s["failed"] += 0 if e.get("ok") else 1
        s["model_seconds"] += e.get("seconds", 0)
        s["input_tokens"] += e.get("input_tokens", 0) or 0
        s["output_tokens"] += e.get("output_tokens", 0) or 0
        s["list_price_usd"] += e.get("cost_usd") or 0
        s["models"].add(e["model"])
    for s in stages.values():
        s["models"] = sorted(s["models"])
        s["model_seconds"] = round(s["model_seconds"], 1)
        s["list_price_usd"] = round(s["list_price_usd"], 2)
    total = sum(s["calls"] for s in stages.values())
    rejected = sum(s["rejected_before_model"] for s in stages.values())
    return {"total_calls": total, "rejected_attempts": rejected, "by_stage": stages,
            "note": "total_calls counts calls that reached the model (the 2,000-call budget). "
                    "rejected_attempts were refused by Claude Code before any model time (duration_api_ms 0, "
                    "zero tokens) during a subscription usage-limit window on 2026-12-13 and were retried later. "
                    "The rerank:rerank_haiku_rrf_hint calls belong to a first pilot attempt on RRF candidates that "
                    "was stopped and discarded when BM25-only results showed the concatenated query is the better "
                    "first stage."}


def public_call_log(text: str) -> str:
    """Published copy of the call log. The error text of rejected attempts embeds Claude Code's JSON reply, which
    carries a session id; the whole session_id field is dropped, and any other UUID is masked. Timestamps are cut
    to the date. None of this says anything about the run."""
    text = re.sub(r'"ts": "(\d{4}-\d{2}-\d{2})T[0-9:]+"', r'"ts": "\1"', text)
    text = re.sub(r'\\"session_id\\":\\"[^"\\]*\\",?', "", text)
    return re.sub(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", "<id removed>", text)


def markdown_table(full: dict) -> str:
    head = "| System | " + " | ".join(SHORT[d] for d in DOMAINS) + " | **Avg** |\n"
    head += "|---|" + "---:|" * (len(DOMAINS) + 1) + "\n"
    rows = []
    for name in FIRST_STAGE_SYSTEMS + [MAIN]:
        per = full[name]
        if any("error" in per[d] for d in DOMAINS):
            continue
        vals = [f"{100 * per[d]['original']['nDCG@10']:.1f}" for d in DOMAINS]
        avg = per["_summary"]["original"]["avg12"]
        rows.append(f"| {LABEL[name]} | " + " | ".join(vals) + f" | **{avg:.1f}** |")
    return head + "\n".join(rows)


def write_submission() -> None:
    out = {}
    for d in DOMAINS:
        run = system_run(d, MAIN)
        out[d] = {q: top(s, 100) for q, s in run.items()}
    sub = RESULTS / "submission"
    sub.mkdir(exist_ok=True)
    with gzip.open(sub / f"{MAIN}_top100.json.gz", "wt", encoding="utf8") as f:
        json.dump(out, f)


def main() -> None:
    full = report()
    (RESULTS / "full.json").write_text(json.dumps(full, indent=2), encoding="utf8")
    (RESULTS / "usage.json").write_text(json.dumps(usage(), indent=2), encoding="utf8")
    (RESULTS / "llm_calls.jsonl").write_text(public_call_log(LOG.read_text(encoding="utf8")), encoding="utf8",
                                             newline="\n")
    if all("error" not in full[MAIN][d] for d in DOMAINS):
        write_submission()
    table = markdown_table(full)
    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf8")
    text = re.sub(r"<!-- RESULTS -->.*<!-- /RESULTS -->", "<!-- RESULTS -->\n" + table + "\n<!-- /RESULTS -->",
                  text, flags=re.S)
    readme.write_text(text, encoding="utf8")
    print(table)


if __name__ == "__main__":
    main()
