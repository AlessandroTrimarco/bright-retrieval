"""Step 2: listwise reranking of the top-K candidates by Claude, one call per query.

The model grades each candidate 0-3 (it lists only grades 1-3). The final order fuses the reranked order
with the first-stage order (see reranked_run); documents below the top K keep the first-stage order.
Cached in cache/rerank/<config>/<domain>.json; reruns only fill gaps.
"""
from __future__ import annotations

import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor

import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import prompts
from .data import DATA, ROOT, load_examples
from .llm import BudgetExceeded, ServiceRejected, complete_json
from .runs import top

CACHE = ROOT / "cache" / "rerank"
DOC_CHARS = 1200      # about 300 tokens per passage
QUERY_CHARS = 6000
HINT_CHARS = 1500
_lock = threading.Lock()


def doc_texts(domain: str, ids: set[str]) -> dict[str, str]:
    t = pq.read_table(DATA / "documents" / f"{domain}-00000-of-00001.parquet", columns=["id", "content"])
    t = t.filter(pc.is_in(t.column("id"), value_set=__import__("pyarrow").array(sorted(ids))))
    return dict(zip(t.column("id").to_pylist(), t.column("content").to_pylist()))


def _clip(text: str, n: int) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= n else text[:n] + " …"


def build_prompt(domain: str, query: str, cands: list[str], texts: dict[str, str], hint: str | None) -> str:
    passages = "\n\n".join(f"[{i}] {_clip(texts.get(d, ''), DOC_CHARS)}" for i, d in enumerate(cands, 1))
    h = f"\nANALYSIS OF THE QUERY (written by another model, may be wrong):\n{_clip(hint, HINT_CHARS)}\n" if hint else ""
    return prompts.RERANK_PROMPT.format(corpus=prompts.CORPUS[domain], query=query[:QUERY_CHARS].strip(),
                                        hint=h, passages=passages)


def _path(config, domain):
    return CACHE / config / f"{domain}.json"


def load_cache(config: str, domain: str) -> dict:
    p = _path(config, domain)
    return json.loads(p.read_text(encoding="utf8")) if p.exists() else {}


def rerank_domain(domain: str, config: str, first_stage: dict, model: str, k: int = 50,
                  hints: dict[str, str] | None = None, query_ids: list[str] | None = None, workers: int = 2) -> dict:
    examples = {e["id"]: e for e in load_examples(domain)}
    qids = query_ids if query_ids is not None else list(examples)
    cache = load_cache(config, domain)
    # A query whose first stage is missing (its reasoned text failed) cannot be reranked yet; it is reported.
    todo = [q for q in qids if q not in cache and q in first_stage]
    cands = {q: top(first_stage[q], k) for q in todo}
    texts = doc_texts(domain, {d for c in cands.values() for d in c}) if todo else {}

    stop = threading.Event()  # set on budget or service rejection: queued queries return without calling

    def work(q):
        if stop.is_set():
            return 0
        prompt = build_prompt(domain, examples[q]["query"], cands[q], texts, (hints or {}).get(q))
        try:
            out = complete_json(prompt, prompts.RERANK_SCHEMA, prompts.RERANK_SYSTEM, model,
                                stage=f"rerank:{config}:{domain}")
        except (BudgetExceeded, ServiceRejected):
            stop.set()
            raise
        except Exception as e:
            print(f"  rerank {config} {domain} {q}: failed ({e})", flush=True)
            return 0
        grades = {}
        for g in out["graded"]:
            if 1 <= g["n"] <= len(cands[q]):
                d = cands[q][g["n"] - 1]
                grades[d] = max(grades.get(d, 0), int(g["grade"]))
        with _lock:
            cache[q] = {"cands": cands[q], "grades": grades}
            p = _path(config, domain)
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(cache), encoding="utf8")
            tmp.replace(p)
        return 1

    with ThreadPoolExecutor(workers) as ex:
        n = sum(ex.map(work, todo))
    return {"domain": domain, "config": config, "new": n, "missing": [q for q in qids if q not in cache]}


def reranked_run(first_stage: dict, cache: dict, fusion: str = "rrf", rrf_k: int = 10) -> dict:
    """Combine the reranker's grades with the first-stage order.

    fusion="grade": grade first, first-stage rank second (pure reranking).
    fusion="rrf":   reciprocal-rank fusion (k=rrf_k) of the first-stage order and the reranked order, so the
                    reranker moves documents without discarding the first stage. Chosen on the pilot.
    Documents below the top K, and queries without a cached rerank, keep the first-stage order.

    RRF with a small k gives many exact score ties (e.g. ranks (1, 6) and (6, 1)). Ties are broken by the
    first-stage rank, and the returned scores are strictly decreasing ranks, so the order the official scorer
    sees (pytrec_eval would otherwise break ties by document id) is exactly the system's own order, the one
    written to the submission file.
    """
    out = {}
    for q, scores in first_stage.items():
        ranked = top(scores, len(scores))
        if q not in cache:
            out[q] = {d: float(len(ranked) - i) for i, d in enumerate(ranked)}
            continue
        cands, grades = cache[q]["cands"], cache[q]["grades"]
        k = len(cands)
        if fusion == "grade":
            s = {d: grades.get(d, 0) + (k - i) / (k + 1) for i, d in enumerate(cands)}
        elif fusion == "rrf":
            order = sorted(range(k), key=lambda i: (-grades.get(cands[i], 0), i))
            rerank_pos = {cands[i]: p for p, i in enumerate(order)}
            s = {d: 1.0 / (rrf_k + i + 1) + 1.0 / (rrf_k + rerank_pos[d] + 1) for i, d in enumerate(cands)}
        else:
            raise ValueError(fusion)
        first_rank = {d: i for i, d in enumerate(ranked)}
        # round() so that mathematically equal sums (1/12+1/60 == 1/15+1/30) tie exactly despite float error
        head = sorted(s, key=lambda d: (-round(s[d], 12), first_rank.get(d, len(ranked))))
        final = head + [d for d in ranked if d not in s]
        out[q] = {d: float(len(final) - p) for p, d in enumerate(final)}
    return out
