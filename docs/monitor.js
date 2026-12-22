"use strict";

// Charts and replay for the model monitor page. All numbers come from
// data/summary.json and data/replay.json, written by the training run.

const COLORS = { logreg: "#257de0", xgboost: "#f47230" };
const NAMES = { logreg: "Logistic regression", xgboost: "XGBoost" };
const MODELS = ["logreg", "xgboost"];
const PAGE_SIZE = 25;
const MIN_MATCHES_FOR_CHART = 12;

const $ = (id) => document.getElementById(id);
const tip = $("tip");
const pct = (x, d = 1) => (x * 100).toFixed(d) + "%";
const fixed = (x, d = 3) => x.toFixed(d);
const SVGNS = "http://www.w3.org/2000/svg";

function svg(tag, attrs = {}, text) {
  const node = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  return node;
}

function html(tag, attrs = {}, text) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  return node;
}

// ---------- a small line chart with direct labels, tooltip and table view ----------
// spec: { series: [{key, name, pts: [[x, y]]}], xTicks: [[x, label]], yTicks: [[y, label]],
//         xDomain, yDomain, xTitle, yTitle, diagonal, tooltip(x, rows) -> string[],
//         table: {head: [...], rows: [[...]]}, label: "accessible description" }
function lineChart(host, spec) {
  host.replaceChildren();
  const W = Math.max(300, Math.min(720, host.clientWidth - 24));
  const narrow = W < 520;
  const H = narrow ? 270 : 320, m = { l: narrow ? 50 : 52, r: narrow ? 70 : 128, t: 12, b: narrow ? 52 : 44 };
  const [x0, x1] = spec.xDomain, [y0, y1] = spec.yDomain;
  const sx = (x) => m.l + ((x - x0) / (x1 - x0)) * (W - m.l - m.r);
  const sy = (y) => H - m.b - ((y - y0) / (y1 - y0)) * (H - m.t - m.b);

  const legend = html("div", { class: "chart-head" });
  for (const s of spec.series) {
    const k = html("span", { class: "key" });
    k.append(html("i", { class: "k-" + s.key }), document.createTextNode(s.name));
    legend.append(k);
  }
  host.append(legend);

  const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": spec.label });
  for (const [y, label] of spec.yTicks) {
    root.append(svg("line", { class: "grid", x1: m.l, x2: W - m.r, y1: sy(y), y2: sy(y) }));
    root.append(svg("text", { x: m.l - 8, y: sy(y) + 4, "text-anchor": "end" }, label));
  }
  root.append(svg("line", { class: "axis", x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b }));
  for (const [x, label] of spec.xTicks) {
    root.append(svg("text", { x: sx(x), y: H - m.b + 18, "text-anchor": "middle" }, label));
  }
  root.append(svg("text", { x: (m.l + W - m.r) / 2, y: H - 6, "text-anchor": "middle" }, spec.xTitle));
  root.append(svg("text", { x: 12, y: (m.t + H - m.b) / 2, "text-anchor": "middle",
    transform: `rotate(-90 12 ${(m.t + H - m.b) / 2})` }, spec.yTitle));
  if (spec.diagonal) {
    root.append(svg("line", { class: "ref", x1: sx(x0), y1: sy(x0), x2: sx(x1), y2: sy(x1) }));
  }

  const guide = svg("line", { class: "guide", y1: m.t, y2: H - m.b, opacity: 0 });
  root.append(guide);

  const xs = [...new Set(spec.series.flatMap((s) => s.pts.map((p) => p[0])))].sort((a, b) => a - b);
  const manyPoints = xs.length > 40;
  const markers = [];
  for (const s of spec.series) {
    const d = s.pts.map((p, i) => `${i ? "L" : "M"}${sx(p[0]).toFixed(1)} ${sy(p[1]).toFixed(1)}`).join("");
    root.append(svg("path", { d, fill: "none", stroke: COLORS[s.key], "stroke-width": 2,
      "stroke-linejoin": "round", "stroke-linecap": "round" }));
    if (!manyPoints) {
      for (const p of s.pts) {
        root.append(svg("circle", { cx: sx(p[0]), cy: sy(p[1]), r: 4, fill: COLORS[s.key], stroke: "#ffffff", "stroke-width": 2 }));
      }
    }
    const ring = svg("circle", { r: 5, fill: COLORS[s.key], stroke: "#ffffff", "stroke-width": 2, opacity: 0 });
    root.append(ring);
    markers.push(ring);
  }

  // Direct labels at the right end, nudged apart when the lines finish close together.
  const ends = spec.series.map((s) => ({ s, y: sy(s.pts[s.pts.length - 1][1]) }))
    .sort((a, b) => a.y - b.y);
  for (let i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < 15) ends[i].y = ends[i - 1].y + 15;
  for (const e of ends) {
    const last = e.s.pts[e.s.pts.length - 1];
    root.append(svg("text", { class: "dl", x: sx(last[0]) + 8, y: e.y + 4 }, narrow ? e.s.name.split(" ")[0] : e.s.name));
  }

  const hit = svg("rect", { class: "hit", x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b });
  root.append(hit);
  const show = (evt) => {
    const box = root.getBoundingClientRect();
    const px = ((evt.clientX - box.left) / box.width) * W;
    const xv = x0 + ((px - m.l) / (W - m.l - m.r)) * (x1 - x0);
    let best = xs[0];
    for (const x of xs) if (Math.abs(x - xv) < Math.abs(best - xv)) best = x;
    const rows = spec.series.map((s, i) => {
      const p = s.pts.reduce((a, q) => (Math.abs(q[0] - xv) < Math.abs(a[0] - xv) ? q : a), s.pts[0]);
      if (p) { markers[i].setAttribute("cx", sx(p[0])); markers[i].setAttribute("cy", sy(p[1])); markers[i].setAttribute("opacity", 1); }
      else markers[i].setAttribute("opacity", 0);
      return { name: s.name, y: p ? p[1] : null, p };
    });
    guide.setAttribute("x1", sx(best)); guide.setAttribute("x2", sx(best)); guide.setAttribute("opacity", 1);
    tip.replaceChildren(...spec.tooltip(best, rows).map((line, i) => {
      const d = html("div", {}, line); if (i === 0) d.style.fontWeight = "700"; return d;
    }));
    tip.classList.add("on");
    const w = tip.offsetWidth;
    const left = Math.min(evt.clientX + 14, window.innerWidth - w - 8);
    tip.style.left = Math.max(8, left) + "px";
    tip.style.top = Math.max(8, evt.clientY - tip.offsetHeight - 10) + "px";
  };
  const hide = () => {
    tip.classList.remove("on"); guide.setAttribute("opacity", 0);
    markers.forEach((r) => r.setAttribute("opacity", 0));
  };
  hit.addEventListener("pointermove", show);
  hit.addEventListener("pointerleave", hide);
  host.append(root);

  const details = html("details");
  details.append(html("summary", {}, "View as table"));
  const wrap = html("div", { class: "table-wrap" });
  const table = html("table");
  const thead = html("thead"), hr = html("tr");
  for (const h of spec.table.head) hr.append(html("th", { scope: "col" }, h));
  thead.append(hr); table.append(thead);
  const tbody = html("tbody");
  for (const r of spec.table.rows) {
    const tr = html("tr");
    for (const c of r) tr.append(html("td", {}, String(c)));
    tbody.append(tr);
  }
  table.append(tbody); wrap.append(table); details.append(wrap); host.append(details);
}

// ---------- performance section ----------
function renderPerformance(summary) {
  const lr = summary.models.logreg, xg = summary.models.xgboost;
  $("perf-intro").textContent =
    `Each season from ${summary.seasons[0]} on was predicted using only earlier seasons. Across ${summary.matches.toLocaleString()} ` +
    `matches, logistic regression picked the winner ${pct(lr.pooled.accuracy)} of the time and XGBoost ${pct(xg.pooled.accuracy)}.`;

  const head = $("season-table").querySelector("thead");
  head.innerHTML = "<tr><th scope='col'>Season</th><th scope='col'>Matches</th><th scope='col'>Correct, logistic</th>" +
    "<th scope='col'>Correct, XGBoost</th><th scope='col'>Log loss, logistic</th><th scope='col'>Log loss, XGBoost</th></tr>";
  const body = $("season-table").querySelector("tbody");
  const row = (label, a, b) => {
    const tr = html("tr");
    [label, a.n.toLocaleString(), pct(a.accuracy), pct(b.accuracy), fixed(a.log_loss), fixed(b.log_loss)]
      .forEach((c) => tr.append(html("td", {}, c)));
    return tr;
  };
  for (const season of summary.seasons) body.append(row(season, lr.by_season[season], xg.by_season[season]));
  const total = row("All seasons", lr.pooled, xg.pooled);
  total.style.fontWeight = "700";
  body.append(total);

  $("perf-note").textContent =
    "Each match counts once, using the average of the two sides' predictions, which is what the predictor page shows. " +
    "The table on the predictor page counts each match twice (once from each team's side), so its figures differ a little.";

  renderCalibration(summary);
  renderEarly(summary);
  const d = summary.data || {};
  $("data-line").textContent = d.source_repo
    ? `Match data: ${d.source_repo} (${d.ref}, commit ${String(d.commit_sha || "").slice(0, 7)}), MIT license.` : "";
}

function renderCalibration(summary) {
  const series = MODELS.map((k) => ({
    key: k, name: NAMES[k],
    pts: summary.models[k].calibration.filter((b) => b.n > 0).map((b) => [b.predicted, b.actual, b.n]),
  }));
  lineChart($("chart-cal"), {
    series, xDomain: [0.5, 1], yDomain: [0.5, 1], diagonal: true,
    xTicks: [0.5, 0.6, 0.7, 0.8, 0.9, 1].map((v) => [v, pct(v, 0)]),
    yTicks: [0.5, 0.6, 0.7, 0.8, 0.9, 1].map((v) => [v, pct(v, 0)]),
    xTitle: "Confidence in the favorite", yTitle: "Favorite actually won",
    label: "Calibration chart. For both models, how often the favorite won stays close to the confidence stated.",
    tooltip: (x, rows) => [`Confidence near ${pct(x, 0)}`, ...rows.filter((r) => r.p).map((r) => `${r.name}: favorite won ${pct(r.y)} (${r.p[2].toLocaleString()} matches)`)],
    table: { head: ["Model", "Confidence", "Favorite won", "Matches"],
      rows: series.flatMap((s) => s.pts.map((p) => [s.name, pct(p[0]), pct(p[1]), p[2].toLocaleString()])) },
  });
}

function renderEarly(summary) {
  const labels = summary.models.logreg.by_games_in.map((b) => b.label);
  const series = MODELS.map((k) => ({
    key: k, name: NAMES[k],
    pts: summary.models[k].by_games_in.map((b, i) => [i, b.accuracy, b.n]),
  }));
  const all = series.flatMap((s) => s.pts.map((p) => p[1]));
  const lo = Math.floor((Math.min(...all) - 0.02) * 50) / 50, hi = Math.ceil((Math.max(...all) + 0.02) * 50) / 50;
  const ticks = []; for (let v = lo; v <= hi + 1e-9; v += 0.02) ticks.push([v, pct(v, 0)]);
  lineChart($("chart-early"), {
    series, xDomain: [-0.3, labels.length - 0.7], yDomain: [lo, hi],
    xTicks: labels.map((l, i) => [i, l]), yTicks: ticks,
    xTitle: "Matches already played this season", yTitle: "Picked the winner",
    label: "Accuracy rises from the first matches of a season to later in the season for both models.",
    tooltip: (x, rows) => [`${labels[x]} matches in`, ...rows.filter((r) => r.p).map((r) => `${r.name}: ${pct(r.y)} (${r.p[2].toLocaleString()} matches)`)],
    table: { head: ["Matches played", "Model", "Picked the winner", "Matches"],
      rows: series.flatMap((s) => s.pts.map((p) => [labels[p[0]], s.name, pct(p[1]), p[2].toLocaleString()])) },
  });
}

// ---------- replay ----------
const replay = { rows: [], shown: PAGE_SIZE, filtered: [] };
const norm = (s) => s.toLowerCase().replace(/\./g, "").replace(/\bstate\b/g, "st").replace(/\s+/g, " ").trim();

function toMatch(r) {
  const [date, team, opponent, location, pl, px, won, score] = r;
  return { date, team, opponent, location, p: { logreg: pl, xgboost: px }, won: !!won, score };
}

function currentModel() { return document.querySelector("input[name='replay-model']:checked").value; }

function selectedTeam() {
  const typed = norm($("team-filter").value);
  if (!typed) return { all: true };
  const hit = replay.teams.find((t) => norm(t) === typed);
  return hit ? { team: hit } : { unknown: true };
}

function updateReplay() {
  const sel = selectedTeam();
  const status = $("replay-status");
  status.textContent = "";
  let rows = replay.rows;
  if (sel.unknown) {
    status.textContent = "No team by that name. Pick one from the list, or clear the box for all teams.";
    rows = [];
  } else if (sel.team) {
    rows = rows.filter((m) => m.team === sel.team || m.opponent === sel.team);
  }
  replay.filtered = rows;
  replay.shown = PAGE_SIZE;
  renderTiles(rows);
  renderRunning(rows, sel);
  renderUpsets(rows);
  renderMatches();
}

// Probability the model gave the match's actual winner, and the winner's side.
function winnerProb(m, model) { return m.won ? m.p[model] : 1 - m.p[model]; }
function pickedRight(m, model) { return winnerProb(m, model) > 0.5; }
function winnerName(m) { return m.won ? m.team : m.opponent; }
function loserName(m) { return m.won ? m.opponent : m.team; }

function renderTiles(rows) {
  const model = currentModel();
  const tiles = $("tiles");
  tiles.replaceChildren();
  const add = (label, value, sub) => {
    const d = html("div"), dt = html("dt", {}, label), dd = html("dd", {}, value);
    if (sub) dd.append(html("small", {}, " " + sub));
    d.append(dt, dd); tiles.append(d);
  };
  if (!rows.length) { add("Matches", "0"); return; }
  const right = rows.filter((m) => pickedRight(m, model)).length;
  const ll = rows.reduce((a, m) => a - Math.log(Math.min(Math.max(winnerProb(m, model), 1e-6), 1)), 0) / rows.length;
  const upsets = rows.filter((m) => winnerProb(m, model) < 0.3).length;
  add("Matches", rows.length.toLocaleString());
  add("Favorite won", pct(right / rows.length), `${right.toLocaleString()} of ${rows.length.toLocaleString()}`);
  add("Log loss", fixed(ll));
  add("Big upsets", upsets.toLocaleString(), "winner under 30%");
}

function renderRunning(rows, sel) {
  const host = $("chart-run");
  if (rows.length < MIN_MATCHES_FOR_CHART) {
    host.replaceChildren(html("p", { class: "note" }, rows.length
      ? "Too few matches to chart a running average. The table below lists them all."
      : "No matches to chart."));
    return;
  }
  const start = Math.min(40, Math.floor(rows.length / 4));
  const series = MODELS.map((k) => {
    let right = 0; const pts = [];
    rows.forEach((m, i) => {
      if (pickedRight(m, k)) right++;
      if (i + 1 >= start) pts.push([i + 1, right / (i + 1), m.date]);
    });
    const step = Math.max(1, Math.ceil(pts.length / 150));
    const thin = pts.filter((_, i) => i % step === 0 || i === pts.length - 1);
    return { key: k, name: NAMES[k], pts: thin };
  });
  const all = series.flatMap((s) => s.pts.map((p) => p[1]));
  const lo = Math.max(0, Math.floor((Math.min(...all) - 0.03) * 20) / 20);
  const hi = Math.min(1, Math.ceil((Math.max(...all) + 0.03) * 20) / 20);
  const ticks = []; for (let v = lo; v <= hi + 1e-9; v += 0.05) ticks.push([v, pct(v, 0)]);
  const n = rows.length;
  const xTicks = [start, Math.round((start + n) / 2), n].map((v) => [v, String(v)]);
  const who = sel.team || "all teams";
  lineChart(host, {
    series, xDomain: [start, n], yDomain: [lo, hi], xTicks, yTicks: ticks,
    xTitle: "Matches into the season", yTitle: "Share where the favorite won",
    label: `Running share of matches where the favored team won, for ${who}, for both models.`,
    tooltip: (x, r) => [`After ${x} matches`, ...r.filter((q) => q.p).map((q) => `${q.name}: ${pct(q.y)} (${q.p[2]})`)],
    table: { head: ["Matches", "Date", "Model", "Share where the favorite won"],
      rows: series.flatMap((s) => s.pts.filter((_, i, a) => i % Math.ceil(a.length / 20) === 0 || i === a.length - 1)
        .map((p) => [p[0], p[2], s.name, pct(p[1])])) },
  });
}

function renderUpsets(rows) {
  const model = currentModel();
  const list = $("upsets");
  list.replaceChildren();
  const worst = [...rows].sort((a, b) => winnerProb(a, model) - winnerProb(b, model)).slice(0, 8);
  if (!worst.length) { list.append(html("li", {}, "No matches to show.")); return; }
  for (const m of worst) {
    const li = html("li");
    li.append(html("strong", {}, `${winnerName(m)} beat ${loserName(m)}`));
    li.append(document.createTextNode(` ${m.score} `));
    li.append(html("span", { class: "meta" }, `on ${m.date}. The model gave the winner ${pct(winnerProb(m, model), 0)}.`));
    list.append(li);
  }
}

function matchLabel(m) {
  const where = m.location === "Home" ? " (at " + m.team + ")" : m.location === "Away" ? "" : " (neutral site)";
  return `${m.team} vs ${m.opponent}${where}`;
}

function renderMatches() {
  const model = currentModel();
  const body = $("match-table").querySelector("tbody");
  body.replaceChildren();
  const rows = replay.filtered.slice(0, replay.shown);
  if (!rows.length) {
    const tr = html("tr"); const td = html("td", { colspan: 5 }, "No matches to show."); tr.append(td); body.append(tr);
  }
  for (const m of rows) {
    const tr = html("tr");
    tr.append(html("td", {}, m.date), html("td", {}, matchLabel(m)),
      html("td", {}, `${winnerName(m)} ${m.score}`), html("td", {}, pct(m.p[model], 0)));
    const ok = pickedRight(m, model);
    tr.append(html("td", { class: ok ? "hit-mark" : "miss-mark" }, ok ? "Right" : "Missed"));
    body.append(tr);
  }
  $("more").hidden = replay.shown >= replay.filtered.length;
}

async function loadJson(name) {
  const res = await fetch(`data/${name}`);
  if (!res.ok) throw new Error(`${name}: ${res.status}`);
  return res.json();
}

async function main() {
  try {
    const [summary, rep] = await Promise.all([loadJson("summary.json"), loadJson("replay.json")]);
    renderPerformance(summary);
    replay.rows = rep.rows.map(toMatch);
    replay.teams = [...new Set(replay.rows.flatMap((m) => [m.team, m.opponent]))].sort();
    const list = $("replay-teams");
    for (const t of replay.teams) list.append(html("option", { value: t }));
    $("replay-title").textContent = `Replay the ${rep.season.replace("-", "\u2013")} season`;
    $("team-filter").addEventListener("input", updateReplay);
    document.querySelectorAll("input[name='replay-model']").forEach((r) => r.addEventListener("change", updateReplay));
    $("more").addEventListener("click", () => { replay.shown += PAGE_SIZE; renderMatches(); });
    updateReplay();
  } catch (err) {
    $("perf-intro").textContent = "The monitoring data could not be loaded. Run the training and export steps, then reload.";
    console.error(err);
  }
}

main();
