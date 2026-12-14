"""Build each system's run from cached pieces and score it with the official scorer."""
from __future__ import annotations

from . import runs
from .data import load_qrels
from .fusion import rrf
from .metrics import score
from .reason import load_reasoned
from .rerank import load_cache, reranked_run

# name: (first-stage system, model, reasoning hint shown to the reranker?, candidates)
# The first pilot attempt reranked RRF(original, reasoned) candidates; the BM25-only pilot comparison
# (results/pilot.json, "first_stage") showed the concatenated query is the stronger first stage, so the
# reranker configurations were switched to it before any further reranking calls.
RERANK_CONFIGS = {
    "rerank_haiku_concat_hint": ("bm25_haiku_concat", "claude-haiku-5-5", True, 50),
    "rerank_haiku_concat": ("bm25_haiku_concat", "claude-haiku-5-5", False, 50),
    "rerank_haiku_orig": ("bm25_original", "claude-haiku-5-5", False, 50),
    "rerank_sonnet_concat_hint": ("bm25_haiku_concat", "claude-sonnet-5-5", True, 50),
}


def system_run(domain: str, name: str) -> dict:
    if name.startswith("bm25_"):
        return runs.load(domain, name)
    if name in ("rrf", "rrf3"):  # RRF(original, reasoned) as specified up front; rrf3 also adds the concatenation
        parts = ["bm25_original", "bm25_haiku_reason"] + (["bm25_haiku_concat"] if name == "rrf3" else [])
        loaded = [runs.load(domain, p) for p in parts]
        both = [q for q in loaded[0] if all(q in r for r in loaded)]
        return rrf([{q: r[q] for q in both} for r in loaded])
    if name.endswith("@grade") and name[:-6] in RERANK_CONFIGS:  # ablation: pure reranking, no fusion
        first = RERANK_CONFIGS[name[:-6]][0]
        return reranked_run(system_run(domain, first), load_cache(name[:-6], domain), fusion="grade")
    if name in RERANK_CONFIGS:
        first, _, _, _ = RERANK_CONFIGS[name]
        return reranked_run(system_run(domain, first), load_cache(name, domain), fusion="rrf", rrf_k=10)
    raise KeyError(name)


def hints(domain: str) -> dict[str, str]:
    return load_reasoned(domain)


def evaluate(domain: str, name: str, query_ids: list[str] | None = None, require_complete: bool = True) -> dict:
    run = system_run(domain, name)
    if name.split("@")[0] in RERANK_CONFIGS:
        cache = load_cache(name.split("@")[0], domain)
        covered = set(cache)
    else:
        covered = set(run)
    qids = list(query_ids) if query_ids is not None else list(load_qrels(domain))
    missing = [q for q in qids if q not in covered]
    if missing and require_complete:
        raise RuntimeError(f"{name} on {domain}: {len(missing)} queries not computed")
    qids = [q for q in qids if q in covered]
    sub = {q: run[q] for q in qids}
    out = {"n": len(qids)}
    for labels in ("original", "corrected"):
        m = score(sub, load_qrels(domain, labels))
        out[labels] = {"nDCG@10": m["NDCG@10"], "Recall@10": m["Recall@10"], "Recall@50": m["Recall@50"],
                       "Recall@100": m["Recall@100"], "MRR": m["MRR"]}
    return out
