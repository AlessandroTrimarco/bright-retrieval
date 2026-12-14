"""The results page and the README must show the numbers in results/ (no model calls, no downloads)."""
import json

from brightr.site import OUT, ROOT, build


def test_page_data_is_up_to_date():
    assert json.loads(OUT.read_text(encoding="utf8")) == build()


def test_readme_headline_matches_page_data():
    f = build()["facts"]
    readme = (ROOT / "README.md").read_text(encoding="utf8")
    assert f"**Result: {f['avg12']} average nDCG@10 on the 12 short-document domains**" in readme
    assert f"95% bootstrap interval {f['ci_lo']} to {f['ci_hi']}" in readme
    assert f"would place {f['rank_ord']} on the {f['total_entries']}-entry board" in readme
    assert (f"The 95% interval ({f['ci_lo']} to {f['ci_hi']}) covers the entries ranked {f['ci_entries_lo']} to "
            f"{f['ci_entries_hi']}, so the honest reading is that the system would place somewhere between "
            f"{f['ci_place_lo']} and {f['ci_place_hi']}") in readme
    assert f"their average is **{f['unseen10']}**" in readme
    assert f"scores {f['corrected']} (`results/full.json`" in readme


def test_readme_group_table_and_deltas_match_page_data():
    d = build()
    readme = (ROOT / "README.md").read_text(encoding="utf8")
    s = {x["key"]: x for x in d["systems"]}
    cols = ["bm25_original", "bm25_claude3opus", "bm25_haiku_concat", "rerank_haiku_concat_hint"]
    for label, k in (("StackExchange (7 domains)", "stackexchange"), ("Coding (LeetCode, Pony)", "coding"),
                     ("Math (AoPS, TheoremQA x2)", "math"), ("10 domains unseen in the pilot", "unseen10"),
                     ("All 12 domains", "avg12")):
        v = [f"{s[c][k]:.1f}" for c in cols]
        assert f"| {label} | {v[0]} | {v[1]} | {v[2]} | **{v[3]}** |" in readme, label
    for x in d["deltas"]:
        assert f"**+{x['delta']:.2f} points** ({x['lo']:.2f} to {x['hi']:.2f})" in readme, x["label"]


def test_ci_placement_counts_entries_above_each_bound():
    f = build()["facts"]
    board = json.loads((ROOT / "results" / "leaderboard_snapshot.json").read_text(encoding="utf8"))["entries"]
    lo, hi = float(f["ci_lo"]), float(f["ci_hi"])
    assert f["ci_place_lo"].startswith(str(1 + sum(e["score"] > hi for e in board)))
    assert f["ci_place_hi"].startswith(str(1 + sum(e["score"] > lo for e in board)))


def test_share_preview_title_matches_page_data():
    f = build()["facts"]
    for page in ("index.html", "site/index.html"):
        html = (ROOT / page).read_text(encoding="utf8")
        assert f'content="BM25 + Claude on BRIGHT: {f["avg12"]} nDCG@10 with the official scorer"' in html, page
