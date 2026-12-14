"""Offline tests: no model calls, no downloads."""
import math

import pytest

from brightr.fusion import rrf
from brightr.llm import _strict
from brightr.metrics import calculate_retrieval_metrics
from brightr.rerank import build_prompt, reranked_run


def test_ndcg_matches_hand_computation():
    qrels = {"q": {"a": 1, "b": 1}}
    run = {"q": {"x": 3.0, "a": 2.0, "y": 1.0, "b": 0.5}}
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    idcg = 1 + 1 / math.log2(3)
    m = calculate_retrieval_metrics(run, qrels)
    assert m["NDCG@10"] == pytest.approx(round(dcg / idcg, 5))
    assert m["Recall@1"] == 0.0 and m["Recall@5"] == 1.0


def test_rrf_rewards_agreement():
    a = {"q": {"d1": 3, "d2": 2, "d3": 1}}
    b = {"q": {"d2": 9, "d4": 8, "d1": 7}}
    fused = rrf([a, b])["q"]
    assert list(fused)[:2] == ["d2", "d1"]
    assert set(fused) == {"d1", "d2", "d3", "d4"}


def test_pure_rerank_orders_by_grade_then_first_stage_rank():
    first = {"q": {f"d{i}": float(100 - i) for i in range(10)}}
    cache = {"q": {"cands": ["d0", "d1", "d2", "d3"], "grades": {"d3": 3, "d1": 2, "d2": 2}}}
    ranked = sorted(reranked_run(first, cache, fusion="grade")["q"].items(), key=lambda x: -x[1])
    assert [d for d, _ in ranked] == ["d3", "d1", "d2", "d0", "d4", "d5", "d6", "d7", "d8", "d9"]


def test_rrf_fusion_keeps_strong_first_stage_and_lifts_graded():
    first = {"q": {f"d{i}": float(100 - i) for i in range(10)}}
    cache = {"q": {"cands": ["d0", "d1", "d2", "d3"], "grades": {"d3": 3}}}
    ranked = [d for d, _ in sorted(reranked_run(first, cache, fusion="rrf", rrf_k=10)["q"].items(), key=lambda x: -x[1])]
    # d3: first-stage rank 4, reranked rank 1 -> 1/14 + 1/11; d0: 1/11 + 1/12
    assert ranked[:2] == ["d0", "d3"] and ranked[4:] == ["d4", "d5", "d6", "d7", "d8", "d9"]


def test_rerank_without_cache_keeps_first_stage_order():
    first = {"q": {"a": 1.0, "b": 3.0, "c": 2.0}}
    ranked = sorted(reranked_run(first, {})["q"].items(), key=lambda x: -x[1])
    assert [d for d, _ in ranked] == ["b", "c", "a"]


def test_rerank_prompt_numbers_candidates_and_clips():
    p = build_prompt("biology", "why?", ["x", "y"], {"x": "a " * 2000, "y": "short\n\ntext"}, hint=None)
    assert "[1] " in p and "[2] short text" in p and "ANALYSIS" not in p
    assert len(p) < 4000


def test_strict_schema_closes_every_object():
    s = _strict({"type": "object", "properties": {"items": {"type": "array", "items": {
        "type": "object", "properties": {"n": {"type": "integer"}}}}}})
    assert s["additionalProperties"] is False
    assert s["properties"]["items"]["items"]["additionalProperties"] is False


def test_budget_counts_only_calls_that_reached_the_model():
    from brightr.llm import reached_model
    assert reached_model({"ok": True})
    assert reached_model({"ok": False, "error": 'claude exited with 1: {"duration_api_ms":5120,"x":1}'})
    assert not reached_model({"ok": False, "error": 'claude exited with 1: {"duration_api_ms":0,"stop_reason":""}'})
    assert not reached_model({"ok": False, "reached_model": False, "error": "anything"})


def test_rejected_call_stops_the_queue(monkeypatch):
    import brightr.rerank as rr
    from brightr.llm import ServiceRejected
    calls = []

    def fake(*a, **k):
        calls.append(1)
        raise ServiceRejected("usage limit")

    monkeypatch.setattr(rr, "complete_json", fake)
    monkeypatch.setattr(rr, "load_examples", lambda d: [{"id": str(i), "query": "q"} for i in range(20)])
    monkeypatch.setattr(rr, "load_cache", lambda c, d: {})
    monkeypatch.setattr(rr, "doc_texts", lambda d, ids: {})
    first = {str(i): {"a": 1.0} for i in range(20)}
    with pytest.raises(ServiceRejected):
        rr.rerank_domain("biology", "test", first, "m", workers=2)
    assert len(calls) <= 2  # the other 18 queued queries never call the model


def test_rerank_skips_queries_without_first_stage(monkeypatch):
    import brightr.rerank as rr
    monkeypatch.setattr(rr, "load_examples", lambda d: [{"id": "1", "query": "q"}, {"id": "2", "query": "q"}])
    monkeypatch.setattr(rr, "load_cache", lambda c, d: {"1": {"cands": ["a"], "grades": {}}})
    out = rr.rerank_domain("biology", "test", {"1": {"a": 1.0}}, "m")
    assert out["new"] == 0 and out["missing"] == ["2"]


def test_rrf_fusion_breaks_exact_ties_by_first_stage_rank():
    # d0 (first-stage rank 1, reranked rank 6) and d5 (rank 6, reranked rank 1) have the same RRF score.
    first = {"q": {f"d{i}": float(100 - i) for i in range(10)}}
    cache = {"q": {"cands": [f"d{i}" for i in range(6)], "grades": {"d5": 3, "d1": 2, "d2": 2, "d3": 2, "d4": 2}}}
    run = reranked_run(first, cache, fusion="rrf", rrf_k=10)["q"]
    ranked = [d for d, _ in sorted(run.items(), key=lambda x: -x[1])]
    assert ranked.index("d0") < ranked.index("d5")
    assert len(set(run.values())) == len(run)  # no ties left for the scorer to break by document id


def test_mathematically_equal_rrf_sums_tie_exactly():
    # 1/12 + 1/60 == 1/15 + 1/30 in exact arithmetic; float error must not decide the order.
    first = {"q": {f"d{i:02d}": float(100 - i) for i in range(60)}}
    cands = [f"d{i:02d}" for i in range(50)]
    # with rrf_k=10: d01 (first rank 2, reranked rank 50 -> 1/12 + 1/60), d04 (rank 5, reranked rank 20 -> 1/15 + 1/30)
    order = [d for d in cands if d not in ("d01", "d04")]
    grades = {d: 3 for d in order[:19]} | {"d04": 2} | {d: 1 for d in order[19:]}
    cache = {"q": {"cands": cands, "grades": grades}}
    run = reranked_run(first, cache, fusion="rrf", rrf_k=10)["q"]
    ranked = [d for d, _ in sorted(run.items(), key=lambda x: -x[1])]
    assert ranked.index("d01") < ranked.index("d04")


def test_scored_run_equals_submission_order():
    """The nDCG of the scored run must equal the nDCG of the ranked list that goes into the submission file."""
    import random
    from brightr.metrics import per_query_ndcg10
    from brightr.runs import top
    rng = random.Random(0)
    first, cache, qrels = {}, {}, {}
    for qi in range(200):
        q = f"q{qi}"
        docs = [f"q{qi}d{i:03d}" for i in range(120)]
        rng.shuffle(docs)  # doc ids in no particular relation to rank, as in BRIGHT
        first[q] = {d: float(120 - i) for i, d in enumerate(docs)}
        cands = docs[:50]
        cache[q] = {"cands": cands, "grades": {d: rng.choice([1, 2, 3]) for d in rng.sample(cands, 8)}}
        qrels[q] = {d: 1 for d in rng.sample(docs[:60], 3)}
    run = reranked_run(first, cache, fusion="rrf", rrf_k=10)
    submission = {q: top(s, 100) for q, s in run.items()}
    as_scores = {q: {d: float(100 - r) for r, d in enumerate(ids)} for q, ids in submission.items()}
    a, b = per_query_ndcg10(run, qrels), per_query_ndcg10(as_scores, qrels)
    assert all(a[q] == pytest.approx(b[q], abs=1e-12) for q in qrels)


def test_real_submission_file_matches_scored_run():
    """Same check on the real run, when the git-ignored runs/ and the submission file are present."""
    import gzip
    import json
    from pathlib import Path
    from brightr.data import DOMAINS, load_qrels
    from brightr.metrics import per_query_ndcg10
    root = Path(__file__).resolve().parents[1]
    sub_path = root / "results" / "submission" / "rerank_haiku_concat_hint_top100.json.gz"
    if not (root / "runs").exists() or not sub_path.exists():
        pytest.skip("runs/ or submission file not available")
    from brightr.evaluate import system_run
    from brightr.pipeline import MAIN
    with gzip.open(sub_path, "rt", encoding="utf8") as f:
        sub = json.load(f)
    for d in DOMAINS:
        qrels = load_qrels(d)
        run = system_run(d, MAIN)
        a = per_query_ndcg10({q: run[q] for q in qrels}, qrels)
        b = per_query_ndcg10({q: {x: float(100 - r) for r, x in enumerate(sub[d][q])} for q in qrels}, qrels)
        assert all(a[q] == pytest.approx(b[q], abs=1e-12) for q in qrels), d
