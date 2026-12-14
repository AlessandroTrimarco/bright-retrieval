"use strict";
// Every number on the page comes from data/results.json, written by `python -m brightr.site` from results/.
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const f1 = (x) => Number(x).toFixed(1);
const f2 = (x) => Number(x).toFixed(2);

function fillFacts(facts) {
  document.querySelectorAll("[data-k]").forEach((el) => {
    const v = facts[el.dataset.k];
    if (v !== undefined) el.textContent = v;
  });
}

function kpis(d) {
  const F = d.facts;
  const tiles = [
    [F.avg12, "avg nDCG@10, this system"],
    [F.c3o, "BM25 + Claude-3-Opus queries (2024)"],
    [F.bm25, "plain BM25 (official baseline)"],
    [F.unseen10, "avg on the 10 domains unseen in the pilot"],
  ];
  $("#kpis").innerHTML = tiles.map(([v, l], i) => `<div class="kpi${i === 0 ? " hi" : ""}"><b>${esc(v)}</b><span>${esc(l)}</span></div>`).join("");
}

// Horizontal bars, one series. Value label at the end of each bar; this system highlighted.
function bars(el, rows, max, fmt, cls = () => "") {
  el.innerHTML = rows.map((r) => {
    const w = Math.max(0, (r.value / max) * 100);
    return `<div class="row ${cls(r)}" role="listitem" tabindex="0" data-tip="${esc(r.tip)}">
      <div class="lbl">${r.rank ? `<span class="rk">#${r.rank}</span>` : `<span class="rk">-</span>`}${esc(r.label)}</div>
      <div class="track"><div class="b" style="width:${w.toFixed(2)}%"></div><span class="v">${esc(fmt(r))}</span></div>
    </div>`;
  }).join("");
}

function board(d) {
  const rows = d.leaderboard.map((e) => ({
    label: e.label, rank: e.rank, value: e.score, ours: !!e.ours,
    tip: e.ours ? `This repo, not submitted: ${f2(d.facts.avg12_2)} (95% CI ${d.facts.ci_lo} to ${d.facts.ci_hi})`
                : `Rank ${e.rank}: ${f1(e.score)}`,
  }));
  const max = 1.1 * Math.max(...rows.map((r) => r.value));  // room for the value label after the longest bar
  bars($("#board"), rows, max, (r) => f1(r.value), (r) => (r.ours ? "best" : ""));
}

function systemsTable(d) {
  const head = `<thead><tr><th>System</th>${d.domains.map((x) => `<th>${esc(x)}</th>`).join("")}<th>Avg</th></tr></thead>`;
  const body = d.systems.map((s) => `<tr class="${s.main ? "main" : ""}"><td>${esc(s.label)}</td>${s.domains.map((v) => `<td>${f1(v)}</td>`).join("")}<td><b>${f1(s.avg12)}</b></td></tr>`).join("");
  $("#systems").innerHTML = head + `<tbody>${body}</tbody>`;

  // The reranker only reorders the top 50, so its Recall@50 is the first stage's: shown as the ceiling, not as a gain.
  const cell = (v, i, k) => (i !== 3 ? f1(v) : k === "recall50" ? `<span class="ceil">(ceiling: ${f1(v)})</span>` : `<b>${f1(v)}</b>`);
  const pick = ["bm25_original", "bm25_claude3opus", "bm25_haiku_concat", "rerank_haiku_concat_hint"];
  const S = Object.fromEntries(d.systems.map((s) => [s.key, s]));
  const cols = ["BM25", "BM25, Claude-3-Opus text", "BM25, original + Haiku 5.5 text", "+ Haiku 5.5 reranker"];
  const rows = [
    ["StackExchange (7 domains)", "stackexchange"], ["Coding (LeetCode, Pony)", "coding"],
    ["Math (AoPS, TheoremQA x2)", "math"], ["10 domains unseen in the pilot", "unseen10"],
    ["All 12 domains", "avg12"], ["Recall@50 of the first stage", "recall50"],
  ];
  $("#groups").innerHTML = `<thead><tr><th>Group</th>${cols.map((c) => `<th>${esc(c)}</th>`).join("")}</tr></thead><tbody>` +
    rows.map(([lbl, k]) => `<tr><td>${esc(lbl)}</td>${pick.map((p, i) => `<td>${cell(S[p][k], i, k)}</td>`).join("")}</tr>`).join("") +
    `</tbody>`;
}

function deltas(d) {
  const rows = d.deltas.map((x) => ({ label: x.label, value: x.delta, lo: x.lo, hi: x.hi, tip: `+${f2(x.delta)} points, 95% CI ${f2(x.lo)} to ${f2(x.hi)}` }));
  const max = 1.05 * Math.max(...rows.map((r) => r.hi));
  const pc = (v) => (v / max * 100).toFixed(2);
  $("#deltas").innerHTML = rows.map((r) => `<div class="row" role="listitem" tabindex="0" data-tip="${esc(r.tip)}">
      <div class="lbl">${esc(r.label)}<span class="dv"><b>+${f2(r.value)}</b> points (95% CI ${f2(r.lo)} to ${f2(r.hi)})</span></div>
      <div class="track"><div class="b" style="width:${pc(r.value)}%"></div>
        <div class="ci" style="left:${pc(r.lo)}%;width:${pc(r.hi - r.lo)}%"></div></div>
    </div>`).join("");
}

// Tooltip for any [data-tip] row (mouse and keyboard focus).
function tooltips() {
  const tip = $("#tip");
  const show = (el, x, y) => { tip.textContent = el.dataset.tip; tip.style.opacity = 1; tip.style.left = `${Math.min(x + 12, innerWidth - tip.offsetWidth - 8)}px`; tip.style.top = `${y + 14}px`; };
  document.addEventListener("mousemove", (e) => { const el = e.target.closest("[data-tip]"); if (el) show(el, e.clientX, e.clientY); else tip.style.opacity = 0; });
  document.addEventListener("focusin", (e) => { const el = e.target.closest("[data-tip]"); if (el) { const r = el.getBoundingClientRect(); show(el, r.left, r.bottom - 10); } });
  document.addEventListener("focusout", () => { tip.style.opacity = 0; });
}

fetch("data/results.json")
  .then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); })
  .then((d) => { fillFacts(d.facts); kpis(d); board(d); systemsTable(d); deltas(d); tooltips(); })
  .catch((e) => { $("#kpis").innerHTML = `<p class="note">Could not load data/results.json (${esc(e.message)}).</p>`; });
