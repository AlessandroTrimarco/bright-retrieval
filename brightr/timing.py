"""Copy the BM25 timings printed by the runs (logs/*.log, not committed) into results/bm25_timing.json.

`retrieve.run_domain` prints one line per domain with the indexing time and the mean time per query for each query
kind, and the runs print the number of documents indexed. This module only collects those lines, so the README
can cite a committed file. No model calls, no data download.
"""
from __future__ import annotations

import ast
import json
import re

from .data import ROOT

LOGS = ROOT / "logs"
OUT = ROOT / "results" / "bm25_timing.json"
RUNS = {
    "baselines": ("bm25_baselines.log", "official BM25 baselines: original and Claude-3-Opus queries"),
    "full": ("full.log", "full run: Haiku search text alone and original + Haiku text; the machine was shared with "
                         "other work during this run"),
    "pilot_leetcode_reasoners": ("leetcode_reasoners.log", "pilot: LeetCode with Sonnet and Opus query writers"),
}
TIMING = re.compile(r"^(\w+) (\{.*'?index_s'?.*\})\s*$")
DOCS = re.compile(r"^\s*(\w+): indexing (\d+) documents")


def collect() -> dict:
    out: dict = {"note": "Wall-clock seconds on an i5 laptop CPU. index_s is the time to build the BM25 index of one "
                         "domain; *_ms_per_query is the mean time per query for that query kind. Copied from the run "
                         "logs by brightr/timing.py.",
                 "n_documents": {}, "runs": {}}
    for run, (name, what) in RUNS.items():
        per: dict = {}
        for line in (LOGS / name).read_text(encoding="utf8").splitlines():
            if m := DOCS.match(line):
                out["n_documents"][m.group(1)] = int(m.group(2))
            elif m := TIMING.match(line):
                per[m.group(1)] = ast.literal_eval(m.group(2))
        out["runs"][run] = {"what": what, "domains": per}
    out["n_documents"] = dict(sorted(out["n_documents"].items()))
    return out


def main() -> None:
    OUT.write_text(json.dumps(collect(), indent=1), encoding="utf8", newline="\n")
    print(f"wrote {OUT.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
