"""Step 1: Claude writes a reasoning search text per query, five queries per call.

Results are cached in cache/reason/<domain>.json for Haiku and cache/reason/<who>/<domain>.json for the
other models ({query_id: search_text}); reruns only fill gaps.
"""
from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor

from . import prompts
from .data import ROOT, load_examples
from .llm import BudgetExceeded, ServiceRejected, complete_json

CACHE = ROOT / "cache" / "reason"
REASONERS = {"haiku": "claude-haiku-5-5", "sonnet": "claude-sonnet-5-5", "opus": "claude-opus-5-5"}
BATCH = 5
MAX_QUERY_CHARS = 6000  # a handful of robotics/stackoverflow posts carry long logs; the head keeps the question
_lock = threading.Lock()


def _path(domain, who="haiku"):
    return CACHE / f"{domain}.json" if who == "haiku" else CACHE / who / f"{domain}.json"


def load_reasoned(domain: str, who: str = "haiku") -> dict[str, str]:
    p = _path(domain, who)
    return json.loads(p.read_text(encoding="utf8")) if p.exists() else {}


def _save(domain, data, who="haiku"):
    p = _path(domain, who)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf8")
    tmp.replace(p)


def build_prompt(domain: str, batch: list[dict]) -> str:
    qs = "\n\n".join(f'<query id="{e["id"]}">\n{e["query"][:MAX_QUERY_CHARS]}\n</query>' for e in batch)
    return prompts.REASON_PROMPT.format(corpus=prompts.CORPUS[domain], queries=qs)


def reason_domain(domain: str, query_ids: list[str] | None = None, workers: int = 2, who: str = "haiku") -> dict:
    examples = load_examples(domain)
    if query_ids is not None:
        keep = set(query_ids)
        examples = [e for e in examples if e["id"] in keep]
    done = load_reasoned(domain, who)
    todo = [e for e in examples if e["id"] not in done]
    batches = [todo[i:i + BATCH] for i in range(0, len(todo), BATCH)]

    stop = threading.Event()  # set on budget or service rejection: queued batches return without calling

    def work(batch):
        if stop.is_set():
            return 0
        want = {e["id"] for e in batch}
        try:
            out = complete_json(build_prompt(domain, batch), prompts.REASON_SCHEMA, prompts.REASON_SYSTEM,
                                REASONERS[who], stage=f"reason:{domain}" + ("" if who == "haiku" else f":{who}"))
        except (BudgetExceeded, ServiceRejected):
            stop.set()
            raise
        except Exception as e:
            print(f"  reason {domain}: batch failed ({e})", flush=True)
            return 0
        got = {it["id"]: it["search_text"] for it in out["items"] if it["id"] in want and it["search_text"].strip()}
        with _lock:
            done.update(got)
            _save(domain, done, who)
        return len(got)

    with ThreadPoolExecutor(workers) as ex:
        n = sum(ex.map(work, batches))
    missing = [e["id"] for e in examples if e["id"] not in done]
    return {"domain": domain, "who": who, "calls_batches": len(batches), "new": n, "missing": missing}
