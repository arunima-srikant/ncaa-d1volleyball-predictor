"use strict";

// The tournament replay page. Everything comes from data/tournaments.json,
// written by `python -m vbpredict.tournament`.

const ROUND = ["First round", "Second round", "Sweet 16", "Regional final", "National semifinal", "National final"];
const REACH = ["Second round", "Sweet 16", "Elite Eight", "Final Four", "Championship match", "Champion"];
const LOST_IN = ["Lost in the first round", "Lost in the second round", "Lost in the Sweet 16",
  "Lost in the regional final", "Lost in the Final Four", "Runner-up", "Champion"];
const SHOWN_TEAMS = 16, SHOWN_MATCHES = 20;
const COLOR = "#3d4b5c";

const $ = (id) => document.getElementById(id);
const state = { data: null, index: 0, allTeams: false, allMatches: false };

function pct(x) {
  if (x < 0.005) return "<1%";
  if (x > 0.995) return ">99%";
  return Math.round(x * 100) + "%";
}
const whole = (x) => Math.round(x * 100);
const yearOf = (season) => season.split("-")[0];
const seasonLabel = (s) => { const [a, b] = s.split("-"); return `${a}\u2013${b.slice(-2)}`; };

function node(tag, attrs = {}, text) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (text !== undefined) n.textContent = text;
  return n;
}
function td(content, cls, tag = "td") {
  const c = node(tag, cls ? { class: cls } : {});
  if (content instanceof Node) c.append(content); else if (content !== undefined) c.textContent = content;
  return c;
}
function row(...cells) { const r = node("tr"); r.append(...cells); return r; }

// ---------- a bar for the chance, with a line for its range (when there is one) ----------
const SVGNS = "http://www.w3.org/2000/svg";
function s(tag, attrs = {}) {
  const n = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  return n;
}
function rangeBar(r, max, label) {
  const W = 150, H = 18, pad = 2;
  const sx = (v) => pad + Math.min(1, Math.max(0, v / max)) * (W - 2 * pad);
  const svg = s("svg", { class: "rbar", viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "img", "aria-label": label });
  const t = s("title"); t.textContent = label; svg.append(t);
  svg.append(s("line", { x1: pad, x2: pad, y1: 1, y2: H - 1, stroke: "#c2c2c2", "stroke-width": 1 }));
  svg.append(s("rect", { x: pad, y: 5, width: Math.max(1, sx(r.p) - pad), height: 8, rx: 2, fill: COLOR }));
  if (r.high - r.low >= 0.01) {
    const mid = H / 2;
    svg.append(s("line", { x1: sx(r.low), x2: sx(r.high), y1: mid, y2: mid, stroke: "#18212b", "stroke-width": 1.5 }));
    for (const v of [r.low, r.high]) {
      svg.append(s("line", { x1: sx(v), x2: sx(v), y1: mid - 5, y2: mid + 5, stroke: "#18212b", "stroke-width": 1.5 }));
    }
  }
  return svg;
}

// ---------- scorecard ----------
function renderScorecard() {
  const { summary: sm, seasons } = state.data;
  const b = sm.models.blend;
  $("score-intro").textContent =
    `${sm.matches} real tournament matches from ${sm.tournaments} tournaments (${seasons.map((x) => yearOf(x.season)).reverse().join(", ")}), ` +
    "each predicted before the first match was played.";
  const tiles = [
    [`${(b.accuracy * 100).toFixed(1)}%`, "Winner picked correctly, both models averaged"],
    [`${(sm.models.logreg.accuracy * 100).toFixed(1)}% / ${(sm.models.xgboost.accuracy * 100).toFixed(1)}%`, "Logistic regression / XGBoost"],
    [`${(sm.favorite_by_rating * 100).toFixed(1)}%`, "For comparison: the higher-rated team won"],
    [b.log_loss.toFixed(3), "Log loss (a coin flip scores 0.693; lower is better)"],
  ];
  $("tiles").replaceChildren(...tiles.map(([v, label]) => {
    const d = node("div");
    d.append(node("dt", {}, label), node("dd", {}, v));
    return d;
  }));
  $("champs").tBodies[0].replaceChildren(...sm.champions.slice().reverse().map((c) => row(
    td(`${yearOf(c.season)} (${seasonLabel(c.season)})`, "", "th"), td(c.champion, "left"), td(pct(c.chance), "num"),
    td(`${c.rank} of 64`, "num"), td(`${c.favorite} (${pct(c.favorite_chance)})`, "left"))));
  $("champs").tBodies[0].querySelectorAll("th").forEach((h) => h.setAttribute("scope", "row"));
  const avg = sm.champions.reduce((a, c) => a + c.chance, 0) / sm.champions.length;
  const favWins = sm.champions.filter((c) => c.favorite === c.champion).length;
  $("champ-note").innerHTML =
    `<strong>What to look for:</strong> on average the champion had a ${pct(avg)} chance beforehand, and the models&rsquo; favorite won ` +
    `${favWins} of ${sm.champions.length} times. In a 64-team bracket even the best team usually has well under a 50% chance, ` +
    "so a surprise champion is normal. The per-match numbers above are the better test of the models.";
}

// ---------- one tournament ----------
function renderYearChoice() {
  const box = $("year-choice");
  state.data.seasons.slice().reverse().forEach((sn, i) => {
    const idx = state.data.seasons.length - 1 - i;
    const label = node("label");
    const input = node("input", { type: "radio", name: "year", value: String(idx) });
    if (idx === state.index) input.checked = true;
    input.addEventListener("change", () => { state.index = idx; state.allTeams = false; state.allMatches = false; renderYear(); });
    label.append(input, node("span", {}, yearOf(sn.season)));
    box.append(label);
  });
}

function renderYear() {
  const sn = state.data.seasons[state.index];
  const sim = sn.simulation.blend;
  const title = (t) => sim[t][5];
  const order = Object.keys(sim).sort((a, b) => title(b).p - title(a).p);
  const champ = sn.champion;
  const rank = order.indexOf(champ) + 1;
  $("headline").textContent =
    `${champ} won the ${yearOf(sn.season)} title. Beforehand the models gave it ${pct(title(champ).p)}, ranking it ${rank} of 64. ` +
    `The favorite was ${order[0]} at ${pct(title(order[0]).p)}, and it ${sn.rounds_won[order[0]] === 6 ? "won" : "went " + LOST_IN[sn.rounds_won[order[0]]].replace("Lost in the ", "out in the ").replace("Runner-up", "out in the final").toLowerCase()}.`;
  $("year-note").textContent =
    `Trained on ${sn.trained_on.map(seasonLabel).join(", ")}. Ratings as of ${sn.first_match}, before the first match.`;

  const head = row(td("Team", "left", "th"), td("How far it went", "left", "th"), td("Sweet 16", "num", "th"),
    td("Final Four", "num", "th"), td("Chance to win the title", "left", "th"));
  head.querySelectorAll("th").forEach((h) => h.setAttribute("scope", "col"));
  $("teams").tHead.replaceChildren(head);

  const teams = Object.keys(sim).sort((a, b) =>
    sn.rounds_won[b] - sn.rounds_won[a] || title(b).p - title(a).p);
  const shown = state.allTeams ? teams : teams.slice(0, SHOWN_TEAMS);
  const max = Math.min(1, Math.max(0.1, Math.ceil(Math.max(...teams.map((t) => title(t).high)) * 10) / 10));
  const est = new Set(sn.estimated_teams);
  const reached = (t, k) => sn.rounds_won[t] >= k + 1;
  const chance = (t, k) => {
    const c = td("");
    c.className = "num";
    c.append(node("span", { class: "big" }, pct(sim[t][k].p)));
    if (reached(t, k)) c.append(node("span", { class: "rng block", "aria-label": "reached" }, "\u2713 reached"));
    return c;
  };
  $("teams").tBodies[0].replaceChildren(...shown.map((t) => {
    const r = row(td(t + (est.has(t) ? " *" : ""), "team-cell", "th"), td(LOST_IN[sn.rounds_won[t]], "left"), chance(t, 1), chance(t, 3));
    r.firstChild.setAttribute("scope", "row");
    const cell = node("td", { class: "bar-cell" });
    const nums = node("span", { class: "nums" });
    nums.append(node("span", { class: "big" }, pct(title(t).p)));
    if (title(t).high - title(t).low >= 0.01) nums.append(node("span", { class: "rng" }, ` (${whole(title(t).low)}\u2013${whole(title(t).high)}%)`));
    if (sn.rounds_won[t] === 6) nums.append(node("span", { class: "rng" }, "  \u2713 won"));
    cell.append(rangeBar(title(t), max, `${t}: ${pct(title(t).p)} to win the title`), nums);
    r.append(cell);
    return r;
  }));
  const more = $("show-all");
  more.textContent = state.allTeams ? "Show only the top 16 finishers" : "Show all 64 teams";

  // upsets
  const real = sn.matches.filter((m) => !m.estimated);
  const ups = real.slice().sort((a, b) => a.p.blend - b.p.blend).slice(0, 5);
  $("upsets").replaceChildren(...ups.map((m) => {
    const li = node("li");
    li.append(node("strong", {}, `${m.winner} beat ${m.loser}`),
      node("span", { class: "meta" }, ` (${m.score}, ${ROUND[m.round - 1].toLowerCase()}): the winner had a ${pct(m.p.blend)} chance.`));
    return li;
  }));

  renderMatches(sn);
}

function renderMatches(sn) {
  const rows = sn.matches.slice().sort((a, b) => a.round - b.round || a.p.blend - b.p.blend);
  const shown = state.allMatches ? rows : rows.slice(0, SHOWN_MATCHES);
  $("match-table").tBodies[0].replaceChildren(...shown.map((m) => {
    const match = node("td", { class: "match-cell" });
    match.append(node("strong", {}, m.winner), ` beat ${m.loser}` + (m.estimated ? " *" : ""));
    const detail = `logistic regression ${pct(m.p.logreg)}, XGBoost ${pct(m.p.xgboost)}`;
    const chance = td(pct(m.p.blend), "num"); chance.title = detail;
    return row(td(ROUND[m.round - 1], "left"), match, td(m.score, "num"), chance);
  }));
  const more = $("show-matches");
  more.hidden = rows.length <= SHOWN_MATCHES;
  more.textContent = state.allMatches ? "Show fewer matches" : `Show all ${rows.length} matches`;
  const hasEstimate = sn.estimated_teams.length > 0;
  $("estimated-note").textContent = hasEstimate
    ? `* ${sn.estimated_teams.join(", ")} ${sn.estimated_teams.length === 1 ? "is" : "are"} missing from the ${yearOf(sn.season)} match data, so ` +
      "their ratings are estimated (the middle of the field\u2019s 16 lowest-rated teams) and the matches they played are left out of the scores."
    : "";
}

// ---------- calibration ----------
function renderCalibration() {
  const sm = state.data.summary;
  const rows = sm.advancement;
  $("cal-table").tBodies[0].replaceChildren(...rows.map((r) => row(
    td(`${whole(r.low)}\u2013${whole(r.high)}%`, "left"), td(String(r.n), "num"), td(pct(r.predicted), "num"), td(pct(r.actual), "num"))));
  const group = (keep) => {
    const g = rows.filter(keep);
    const n = g.reduce((a, r) => a + r.n, 0);
    return n ? { n, predicted: g.reduce((a, r) => a + r.predicted * r.n, 0) / n, actual: g.reduce((a, r) => a + r.actual * r.n, 0) / n } : null;
  };
  const strong = group((r) => r.low >= 0.5), middle = group((r) => r.low >= 0.05 && r.high <= 0.5);
  const fav = sm.favorite_calibration;
  let text = `<strong>What to look for:</strong> the last two columns should be close. `;
  if (strong && middle) {
    text += `Teams given 50% or better advanced ${pct(strong.actual)} of the time against ${pct(strong.predicted)} predicted, ` +
      `and teams given between 5% and 50% advanced ${pct(middle.actual)} against ${pct(middle.predicted)}. `;
  }
  text += `With only ${sm.tournaments} tournaments, and every team-round in a bracket tied to the others, gaps this size could be chance. ` +
    `Match by match the picture is steadier: the favorite was given ${pct(fav.predicted)} on average and won ${pct(fav.actual)}.`;
  $("cal-note").innerHTML = text;
}

// ---------- start-up ----------
async function init() {
  try {
    const res = await fetch("data/tournaments.json");
    if (!res.ok) throw new Error("The replay data could not be loaded.");
    state.data = await res.json();
    state.index = state.data.seasons.length - 1;
    renderScorecard();
    renderYearChoice();
    renderYear();
    renderCalibration();
    const d = state.data.data || {};
    if (d.source_repo) $("data-line").textContent = `Match data: ${d.source_repo}, commit ${String(d.commit_sha).slice(0, 7)}.`;
  } catch (err) {
    $("score-intro").textContent = err.message || "The replay data could not be loaded.";
  }
}

$("show-all").addEventListener("click", () => { state.allTeams = !state.allTeams; renderYear(); });
$("show-matches").addEventListener("click", () => { state.allMatches = !state.allMatches; renderMatches(state.data.seasons[state.index]); });
init();
