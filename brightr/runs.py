"""Run files: {query_id: {doc_id: score}} as JSON, one per domain and system, under runs/ (git-ignored)."""
from __future__ import annotations

import json
from pathlib import Path

from .data import ROOT

RUNS = ROOT / "runs"


def path(domain: str, name: str) -> Path:
    return RUNS / domain / f"{name}.json"


def exists(domain: str, name: str) -> bool:
    return path(domain, name).exists()


def save(domain: str, name: str, run: dict) -> None:
    p = path(domain, name)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(run), encoding="utf8")
    tmp.replace(p)


def load(domain: str, name: str) -> dict:
    return json.loads(path(domain, name).read_text(encoding="utf8"))


def top(run_q: dict[str, float], k: int) -> list[str]:
    return [d for d, _ in sorted(run_q.items(), key=lambda x: -x[1])[:k]]
