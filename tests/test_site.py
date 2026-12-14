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
    assert f"would be {f['rank_ord']} of {f['total_entries']} entries" in readme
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
