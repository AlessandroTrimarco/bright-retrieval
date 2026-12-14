# bright-retrieval

**Results page:** https://alessandrotrimarco.github.io/bright-retrieval/ (same numbers as below, read from `results/`).

[![Results page](docs/screenshot.png)](https://alessandrotrimarco.github.io/bright-retrieval/)

BM25 plus Claude on **BRIGHT**, the public benchmark for retrieval that needs reasoning: the relevant document often shares almost no words with the question. No model is trained and no vectors are used. Everything runs on a laptop CPU, and Claude is called through headless Claude Code.

The idea is the one behind [foodcode-rag](https://github.com/AlessandroTrimarco/foodcode-rag), a RAG over the FDA Food Code: Claude adds context, BM25 retrieves, Claude Haiku reranks. There it took hit@1 from 49% to 88% without vectors (93% with them), with the context added to the documents; here it is added to the query, and the result is measured on a third-party leaderboard with its official scorer.

**Result: 39.5 average nDCG@10 on the 12 short-document domains** (95% bootstrap interval 37.7 to 41.2), up from 14.5 for plain BM25 and 26.8 for BM25 with Claude-3-Opus reasoning (2024), the highest-ranked leaderboard entry whose listing names a Claude model (most recent entries do not name their LLM). On the public leaderboard that would place 12th on the 113-entry board, not submitted ([details](#where-it-would-sit-on-the-leaderboard)).

The recipe is not new. [XRR2](https://github.com/jataware/XRR2) (rank 10, 40.3) does the same thing with no training and no vectors: GPT-4o expands the query, BM25 retrieves the top 100, Gemini 2.5 Flash reranks (39.7 with one rerank, 40.3 with a second rerank pass; its README notes that the Gemini preview model it used has been retired, so those numbers cannot be rerun exactly). What this repo adds is the same simple pipeline with a cheap current Claude model (Haiku 5.5, about USD 0.007 per query at list price), measured with the official scorer, ablated piece by piece, and landing within about one point of XRR2.

## Results

nDCG@10 (%) on the 12 short-document domains of BRIGHT, scored with the official BRIGHT code (pytrec_eval, `ndcg_cut_10`, `excluded_ids` removed). 1,384 queries in total. "Avg" is the plain mean over the 12 domains, which is what the [leaderboard](https://brightbenchmark.github.io/) ranks by. Labels are the original ones the leaderboard was scored with (see Limits).

<!-- RESULTS -->
| System | Bio | Earth | Econ | Psy | Rob | Stack | Sus | Leet | Pony | AoPS | TheoQ | TheoT | **Avg** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25, original query (official baseline) | 18.9 | 27.2 | 14.9 | 12.5 | 13.6 | 18.4 | 15.0 | 24.4 | 7.9 | 6.2 | 10.4 | 4.9 | **14.5** |
| BM25, official Claude-3-Opus reasoning query (2024) | 54.2 | 52.1 | 23.5 | 38.4 | 22.5 | 24.1 | 26.0 | 20.0 | 19.6 | 4.1 | 19.0 | 18.1 | **26.8** |
| BM25, Haiku 5.5 search text alone | 61.3 | 58.7 | 28.3 | 37.9 | 31.4 | 38.1 | 31.1 | 22.2 | 13.4 | 8.2 | 34.8 | 38.8 | **33.7** |
| BM25, original query + Haiku 5.5 search text | 62.4 | 60.4 | 27.5 | 37.3 | 26.8 | 35.8 | 31.6 | 27.4 | 15.7 | 10.6 | 33.9 | 32.1 | **33.5** |
| RRF(original, Haiku search text) | 41.0 | 47.2 | 21.5 | 26.0 | 23.9 | 29.3 | 23.7 | 29.9 | 12.4 | 8.1 | 23.3 | 14.2 | **25.0** |
| RRF(original, Haiku search text, concatenated query) | 46.7 | 51.5 | 23.0 | 27.8 | 25.4 | 32.5 | 25.7 | 29.6 | 14.1 | 8.5 | 26.8 | 18.8 | **27.5** |
| **+ Haiku 5.5 listwise reranker, top 50** | 62.8 | 59.3 | 34.7 | 42.5 | 35.2 | 40.5 | 39.9 | 34.5 | 23.3 | 13.4 | 41.1 | 46.2 | **39.5** |
<!-- /RESULTS -->

The last row is the submitted system: the concatenated query as first stage, then the reranker. The rows above it are its ablations on the full 1,384 queries. The two RRF rows are first-stage alternatives that fuse separate BM25 runs with reciprocal-rank fusion (k=60) instead of searching with one concatenated query. RRF(original, Haiku search text) was the plan before the pilot. The second RRF row adds the concatenated-query run as a third input, to check whether fusing on top of concatenation helps; it does not (27.5, against 33.5 for the concatenated query alone), so neither RRF variant is used.

| Group | BM25 | BM25, Claude-3-Opus text | BM25, original + Haiku 5.5 text | **+ Haiku 5.5 reranker** |
|---|---:|---:|---:|---:|
| StackExchange (7 domains) | 17.2 | 34.4 | 40.3 | **45.0** |
| Coding (LeetCode, Pony) | 16.1 | 19.8 | 21.6 | **28.9** |
| Math (AoPS, TheoremQA x2) | 7.1 | 13.7 | 25.5 | **33.6** |
| 10 domains unseen in the pilot | 13.1 | 24.7 | 31.2 | **37.6** |
| All 12 domains | 14.5 | 26.8 | 33.5 | **39.5** |
| Recall@50 of the first stage, avg | 31.6 | 46.8 | 59.1 | (ceiling: 59.1) |

The two middle columns are different query constructions, as in the main table: the Claude-3-Opus column searches with the official reasoning text alone, the Haiku column with the original query followed by the Haiku text (the Haiku text alone scores 33.7).

What each piece adds, with 95% paired-bootstrap intervals over queries ([`results/bootstrap.json`](results/bootstrap.json)):

- **Reasoned query** (BM25 with original + Haiku text vs BM25 alone): **+18.95 points** (17.52 to 20.44).
- **Reranker** on top of it: **+6.00 points** (5.26 to 6.76). It raises 11 of 12 domains (biology only by +0.4) and slightly lowers Earth Science (-1.0).
- Against BM25 with the official Claude-3-Opus queries: **+12.67 points** (11.08 to 14.28).

### Where it would sit on the leaderboard

Not submitted. On the [short-document leaderboard](https://brightbenchmark.github.io/) as checked on 2026-12-13 ([`results/leaderboard_snapshot.json`](results/leaderboard_snapshot.json)), 39.5 would place 12th on the 113-entry board: just below MRE-T1 (Forward AI Labs, 39.6, rank 11), just above RaDeR with Qwen reranking (39.2, rank 12 today), below XRR2 (40.3) and ReasonRank (40.8), and 12.7 points above BM25 with Claude-3-Opus reasoning (rank 27). The 95% interval (37.7 to 41.2) covers the entries ranked 9 to 16, so the honest reading is that the system would place somewhere between 9th and 17th (at 37.7 it would sit just below the 16th entry, 37.8). The interval comes from `brightr/bootstrap.py`, which averages unrounded per-query scores and gives 39.46; the table uses the official function, which rounds each domain to five decimals first, and gives 39.47. The top entries are far ahead: GRAIL 69.4, NVIDIA's NeMo Agentic Retrieval 50.9.

**Tie handling.** RRF with k=10 produces many exact score ties, and pytrec_eval breaks ties by document id, while the system's own order breaks them by BM25 rank. An audit before publication found that the scored run and the submission file therefore disagreed on some queries. The fusion now returns strictly decreasing scores with ties broken by BM25 rank (fused sums that are equal in exact arithmetic, such as 1/12 + 1/60 = 1/15 + 1/30, also count as ties), so the scored run and `results/submission/` are the same ranking; a test checks this on the real files (`tests/test_offline.py`). Every number in this README and on the results page comes from the corrected code; `results/pilot.json` keeps the pilot-time record, made before the fix.

## How a query flows

```mermaid
flowchart LR
  Q[BRIGHT query] --> H[Claude Haiku 5.5<br/>writes a 250-400 word<br/>search text, 5 queries per call]
  Q --> C[query + search text]
  H --> C
  C --> B[BM25<br/>official BRIGHT settings]
  B --> T[top 50]
  T --> R[Claude Haiku 5.5<br/>grades each passage 0-3<br/>one call per query]
  R --> F[RRF k=10 of<br/>BM25 order and graded order]
  B --> F
  F --> O[ranking]
```

1. **Reasoned query.** Haiku reads five queries at a time and, for each, names what the question hinges on (the concept, theorem, algorithm, API or fact) and writes a 250-400 word passage in the vocabulary of the document that would answer it. It is told what the corpus contains, in one line per domain (`brightr/prompts.py`), in the spirit of the per-task instructions in BRIGHT's own configs.
2. **BM25** searches with the original query followed by that text. BM25 is BRIGHT's own: pyserini's Lucene English analyzer and gensim's `LuceneBM25Model` with k1=0.9, b=0.4.
3. **Reranker.** Haiku sees the original query, the search text marked as "may be wrong", and the top 50 passages cut to about 300 tokens each. It grades every candidate from 0 to 3.
4. **Fusion.** The graded order and the BM25 order are merged with reciprocal-rank fusion (k=10). Ranking by grade alone helped code and hurt biology; fusion kept most of both gains in the pilot (see below).

## Reproducing the official baselines first

Before measuring anything new, the official baselines were rerun with the same code path:

| | This repo | Leaderboard |
|---|---:|---:|
| BM25, original query | **14.51** | 14.5 |
| BM25, official Claude-3-Opus reasoning queries (shipped with the dataset) | **26.80** | 26.8 |

For the Claude-3-Opus row, 11 of the 12 per-domain values are identical to the BRIGHT paper ([arXiv 2407.12883v4](https://arxiv.org/html/2407.12883v4)); Stack Overflow is 24.1 here vs 24.2 in the paper (24.146 before rounding). The BM25 numbers match because the same analyzer (pyserini 0.21.0, Lucene) and the same gensim model are used; only the top-k selection was vectorised, with a stable sort that gives the same order as the official loop.

## The pilot and what it changed

BRIGHT has no development split. The configuration was chosen on a pilot of 150 queries (75 biology + 75 leetcode, fixed seed) and then frozen for the other ten domains. Those 150 queries are part of the test set, so the biology and leetcode numbers are slightly optimistic; the other ten domains were never looked at before the frozen run. All pilot numbers are in [`results/pilot_ablations.json`](results/pilot_ablations.json) (nDCG@10, %), regenerated after the tie-break correction; `results/pilot.json` is the record written at pilot time.

**First stage** (75 + 75 queries):

| First stage | Biology | LeetCode |
|---|---:|---:|
| BM25, original query | 18.0 | 28.5 |
| BM25, Claude-3-Opus query (official) | 54.8 | 21.2 |
| BM25, Haiku 5.5 text alone | 60.7 | 22.6 |
| **BM25, original + Haiku 5.5 text** | **62.4** | 30.1 |
| BM25, original + Sonnet 5.5 text | 62.0 | 30.7 |
| BM25, original + Opus 5.5 text | 61.9 | 33.1 |
| RRF(original, Haiku text), the plan before the pilot | 41.4 | 32.0 |

The plan was to fuse the original and the reasoned query with RRF. The pilot showed that concatenating them is clearly better (RRF scores 21 points lower on biology), so the reranker was moved onto the concatenated first stage before any further reranking calls; 36 reranker calls made on RRF candidates were discarded and are counted in the budget. Sonnet and Opus as query writers were not worth their cost on these two domains, so Haiku stayed.

**Fusion of the reranker with BM25** (same 150 queries, Haiku reranker with the hint):

| Final order | Biology | LeetCode |
|---|---:|---:|
| First stage only | 62.4 | 30.1 |
| Grade first (pure rerank) | 56.8 | 41.3 |
| RRF k=60 | 62.3 | 35.4 |
| **RRF k=10 (chosen)** | **63.1** | **37.0** |

These are the numbers after the tie-break correction. The choice was made with the earlier tie handling, and it still holds: RRF k=10 has the best two-domain mean (50.1, vs 49.0 for grade first and 48.8 for RRF k=60).

**Reranker ablations** (paired subsets of the pilot, to stay inside the call budget; RRF k=10 unless noted):

| Comparison | n per domain | Biology | LeetCode |
|---|---:|---:|---:|
| Reranker on the *original* BM25 top 50 (fused / grade only) | 50 | 21.4 / 25.5 | 38.0 / 43.4 |
| Reranker on the *reasoned* BM25 top 50, chosen system | 50 | 65.0 | 40.2 |
| Reranker without the search text as hint vs with it | 25 | 66.7 vs 68.4 | 41.3 vs 40.0 |
| Sonnet 5.5 reranker vs Haiku 5.5 reranker | 20 | 71.0 vs 70.0 | 42.9 vs 43.5 |

Reading: on biology the reranker cannot make up for the first stage. On the original top 50 it lifts 15.8 to 21.4 (25.5 grade only), far below the 64.8 that the reasoned query reaches before any reranking, because most relevant passages are not in the original top 50 (Recall@50 35.5%). On code the reranker alone already helps, and grading without fusion is even better there; fusion was kept because it protects the domains where the first stage is already strong. As reranker, Sonnet was +1.0 on biology and -0.6 on LeetCode at about 12 times the list price per call, so the cheaper Haiku was frozen. The hint (showing the reranker the search text) was frozen when it looked slightly better on both domains; after the tie-break correction it is +1.7 on biology and -1.3 on LeetCode on 25 queries each, so it is a wash, not a measured gain.

## Cost

Every call is in [`results/llm_calls.jsonl`](results/llm_calls.jsonl) and summarised in [`results/usage.json`](results/usage.json).

| | Calls | Model time (s) | List price reported by Claude Code (USD) |
|---|---:|---:|---:|
| Haiku 5.5 search texts, 1,384 queries | 284 | 5,393 | 0.66 |
| Haiku 5.5 reranker, 1,384 queries | 1,384 | 13,693 | 9.61 |
| **Frozen system, all 1,384 queries** | **1,668** | **19,085** | **10.27** |
| Pilot ablations (other rerankers, Sonnet and Opus query writers, discarded RRF attempt) | 286 | 2,335 | 6.84 |
| **Total** | **1,954** | 21,420 | 17.11 |

- Per query: 1.2 calls, about 14 s of model time (two calls run in parallel, so about 7 s of wall time), USD 0.0074 at list price. The runs used a Claude subscription through `claude -p`, so the list price is what the same tokens would cost on the API, not money spent.
- Budget: 2,000 calls, 1,954 used. In addition, 315 attempts were refused by Claude Code before reaching the model (a subscription usage-limit window on 2026-12-13, zero tokens, zero model time); they are logged but not counted, and the affected queries were rerun later. The runner now stops at the first such refusal instead of walking through the queue.
- Wall time: about 4 hours in total for the pilot and the full run, including time spent waiting for a busy shared machine before building the largest indexes. BM25 itself is cheap ([`results/bm25_timing.json`](results/bm25_timing.json)): in the baseline run, indexing took 1.7 s (Pony, 7,894 documents) to 265 s (LeetCode, 413,932 documents) on an i5 laptop CPU, and an original query took 7 to 376 ms. The reasoned queries are longer and slower (up to 853 ms per query on LeetCode in the full run, which shared the machine with other work).

## Limits

- **Biology and LeetCode were seen during the pilot.** They are part of the test set and the configuration was chosen on 150 of their queries. The other ten domains were run once with the frozen configuration; their average is **37.6**, against 39.5 for all 12 (`results/full.json`, `_summary.original.unseen10`).
- **Possible memorisation.** BRIGHT was published in 2024 and its sources (StackExchange, LeetCode, TheoremQA, ProofWiki) are public, so the Claude 5.5 models may have seen queries or gold documents in training. This is most likely to help in coding and math, where the gains are largest relative to BM25 (TheoremQA theorems 4.9 to 46.2). It cannot be separated with this setup; the coding and math groups are reported apart for that reason.
- **One run, one seed.** LLM outputs are not deterministic, so a rerun gives slightly different numbers. The bootstrap intervals cover query sampling, not model variance.
- **The ceiling is the first stage.** The reranker only reorders the BM25 top 50, whose Recall@50 averages 59.1%. AoPS (24.6% Recall@50, 13.4 nDCG@10) and Pony stay low because the right documents are rarely retrieved at all.
- **Label versions.** In November 2026 the dataset maintainers corrected some gold labels. The table uses the labels from before the corrections (Hub revision `3066d29`), which is what the leaderboard was scored on; with the corrected labels (revision `8c3fa98`) the same system scores 39.7 (`results/full.json`, key `corrected`).
- **Not tried:** local embedding models for the small domains (step 3 of the original plan) and a Sonnet reranker on the full set. Both were left out to stay within the CPU, disk and call budget.
- **Not submitted.** The leaderboard accepts submissions by email; whether to send this one is the author's decision. The top-100 run per query is ready in `results/submission/`.

## Run it

```bash
python3.11 -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install pyserini==0.21.0 --no-deps                   # only its Lucene analyzer is used; needs Java 11+ (JAVA_HOME)

python -m brightr.data                       # downloads BRIGHT at a pinned Hub revision, checks SHA-256 and query counts
python -m brightr.pipeline baselines         # official BM25 and BM25 + Claude-3-Opus reasoning (no model calls)
python -m brightr.pipeline pilot             # 150-query pilot with the ablations
python -m brightr.pipeline full              # all 12 domains with the frozen configuration (resumable)
python -m brightr.ablations                  # results/pilot_ablations.json from the caches
python -m brightr.report                     # results/full.json, usage.json, submission run, README table
python -m brightr.bootstrap                  # results/bootstrap.json, paired confidence intervals
python -m brightr.site                       # site/data/results.json, the numbers the results page shows
python -m pytest -q                          # offline tests, no model calls
```

Claude is called with `claude -p` (no tools, no MCP servers, no user settings, empty working directory), so a Claude subscription is enough. `BRIGHT_BACKEND=api` sends the same prompts through the Anthropic SDK instead; that path was not used for the numbers here. Every call is appended to `logs/llm_calls.jsonl`, and `BRIGHT_MAX_CALLS` (default 2000) stops a run that would exceed the budget. All steps are cached under `cache/`, so an interrupted run picks up where it stopped. The cached search texts and grades behind every number are committed in `cache/` (every query of the 12 domains is covered), so `baselines`, `full` and `report` only fill gaps and the tables can be rebuilt without calling any model. What is not committed: the BRIGHT data (`data/`, downloaded by `brightr.data`) and the BM25 runs (`runs/`, about 300 MB, rebuilt on CPU from the data).

## Layout

```
brightr/data.py       download at a pinned revision, SHA-256 and query-count checks, original vs corrected labels
brightr/bm25.py       BRIGHT's BM25 (pyserini analyzer + gensim LuceneBM25Model)
brightr/metrics.py    BRIGHT's official calculate_retrieval_metrics (pytrec_eval)
brightr/prompts.py    every prompt and JSON schema
brightr/reason.py     step 1, reasoned search texts
brightr/rerank.py     step 3-4, listwise grades and the fusion
brightr/llm.py        claude -p / API, call log and budget guard
brightr/pipeline.py   pilot and full runs
brightr/ablations.py  pilot tables
brightr/report.py     results/*.json and the table above
brightr/bootstrap.py  paired bootstrap intervals
brightr/site.py       copies the page's numbers from results/ to site/data/results.json
brightr/timing.py     copies the BM25 timings from the run logs to results/bm25_timing.json
cache/                Haiku search texts and reranker grades for every query (rebuild without model calls)
results/              scores, pilot ablations, bootstrap, call log, leaderboard snapshot, BM25 timings, submission run (top 100 per query)
site/                 the static results page (GitHub Pages); index.html at the root redirects to it
```

## License

MIT for the code in this repository. `brightr/metrics.py` copies one function from [BRIGHT](https://github.com/xlang-ai/BRIGHT) (CC BY 4.0, by the BRIGHT authors; the change is noted in the file header), and `brightr/bm25.py` reimplements BRIGHT's BM25 settings. The BRIGHT data (CC BY 4.0, [xlangai/BRIGHT](https://huggingface.co/datasets/xlangai/BRIGHT)) is downloaded from the Hugging Face Hub, not redistributed; `cache/` and `results/submission/` contain document ids from it and text generated by Claude, not BRIGHT text.
