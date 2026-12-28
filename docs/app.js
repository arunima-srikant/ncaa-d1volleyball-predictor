"use strict";

// Where the prediction API lives. For local testing, the address can be
// overridden with ?api=http://127.0.0.1:8000 (only honoured on localhost).
const DEFAULT_API = "https://ncaa-d1volleyball-predictor.onrender.com";
const LOCAL = ["localhost", "127.0.0.1"].includes(location.hostname);
const API = (LOCAL && new URLSearchParams(location.search).get("api")) || DEFAULT_API;

const MODEL_NAMES = { logreg: "Logistic regression", xgboost: "XGBoost" };
const VENUE_TO_API = { home: "Home", neutral: "Neutral", away: "Away" };
const WAKE_NOTICE_AFTER_MS = 4000;
const REQUEST_TIMEOUT_MS = 90000;
const TOSS_UP_MARGIN = 0.03; // within 3 points of 50%: too close to call
const AGREE_MARGIN = 0.03;   // models within 3 points of each other: "agree closely"

const $ = (id) => document.getElementById(id);
const el = { a: $("team-a"), b: $("team-b"), ledA: $("led-a"), ledB: $("led-b"),
  flagA: $("flag-a"), flagB: $("flag-b"), fillA: $("fill-a"), fillB: $("fill-b"),
  readout: $("readout"), h2h: $("h2h"), compare: $("compare"), roster: $("roster"), stylesLine: $("styles-line"), why: $("why"), status: $("status"), swap: $("swap"),
  venueHome: $("venue-home"), venueAway: $("venue-away"), list: $("team-list") };

const state = { teams: [], requestId: 0, last: null, timer: null };

// ---------- seven-segment digits ----------
// Each digit is drawn from seven hexagonal segments (a to g). Unlit segments
// stay faintly visible, like a real LED board.
const SEGMENTS = {
  a: "8,4 12,0 28,0 32,4 28,8 12,8",
  b: "34,6 38,10 38,30 34,34 30,30 30,10",
  c: "34,38 38,42 38,62 34,66 30,62 30,42",
  d: "8,68 12,64 28,64 32,68 28,72 12,72",
  e: "6,38 10,42 10,62 6,66 2,62 2,42",
  f: "6,6 10,10 10,30 6,34 2,30 2,10",
  g: "8,36 12,32 28,32 32,36 28,40 12,40",
};
const DIGITS = { 0: "abcdef", 1: "bc", 2: "abdeg", 3: "abcdg", 4: "bcfg",
  5: "acdfg", 6: "acdefg", 7: "abc", 8: "abcdefg", 9: "abcdfg" };

function digitSvg(d) {
  const lit = d === null ? "" : DIGITS[d];
  const segs = Object.entries(SEGMENTS)
    .map(([name, pts]) => `<polygon class="seg${lit.includes(name) ? " on" : ""}" points="${pts}"/>`)
    .join("");
  return `<svg class="digit" viewBox="0 0 40 72" aria-hidden="true">${segs}</svg>`;
}

function drawLed(target, value) {
  // value: whole number 1-99, or null for the idle display
  const tens = value === null ? null : (value >= 10 ? Math.floor(value / 10) : null);
  const ones = value === null ? null : value % 10;
  target.innerHTML = digitSvg(tens) + digitSvg(ones) + '<span class="pct" aria-hidden="true">%</span>';
}

// ---------- number formatting ----------
function wholePercents(p) {
  // Whole numbers that add to 100, kept between 1 and 99 so no side reads 0 or 100.
  const a = Math.min(99, Math.max(1, Math.round(p * 100)));
  return [a, 100 - a];
}
function exactPercent(p) {
  if (p >= 0.995) return "over 99%";
  if (p < 0.005) return "under 1%";
  return (p * 100).toFixed(1) + "%";
}

// ---------- API ----------
async function api(path, options = {}) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
  try {
    const res = await fetch(API + path, { ...options, signal: options.signal || controller.signal });
    const body = await res.json().catch(() => null);
    if (!res.ok) {
      const err = new Error((body && body.detail && body.detail.message) || "The server could not answer.");
      err.status = res.status;
      throw err;
    }
    return body;
  } finally {
    clearTimeout(timeout);
  }
}

function setStatus(text, { error = false, retry = null } = {}) {
  el.status.className = "status" + (error ? " error" : "");
  el.status.textContent = text;
  if (retry) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.textContent = "Try again";
    btn.addEventListener("click", retry);
    el.status.append(btn);
  }
}

// ---------- team inputs ----------
// "Penn State" and "Penn St." should find the same team.
function norm(text) {
  return text.trim().toLowerCase().replace(/\bstate\b/g, "st.").replace(/\bsaint\b/g, "st.").replace(/\s+/g, " ");
}
function canonicalTeam(text) {
  const t = norm(text);
  return state.teams.find((name) => norm(name) === t) || null;
}
function suggestions(text) {
  const t = norm(text);
  if (!t) return [];
  return state.teams.filter((n) => norm(n).includes(t)).slice(0, 3);
}
// Replace what was typed with the official spelling once it is recognised.
function tidy(input) {
  const team = canonicalTeam(input.value);
  if (team) input.value = team;
}
function updateVenueLabels() {
  const a = canonicalTeam(el.a.value) || "First team";
  const b = canonicalTeam(el.b.value) || "Second team";
  el.venueHome.textContent = a + " at home";
  el.venueAway.textContent = b + " at home";
}
function selected(name) {
  return document.querySelector(`input[name="${name}"]:checked`).value;
}

// ---------- predicting ----------
function validate() {
  const a = canonicalTeam(el.a.value), b = canonicalTeam(el.b.value);
  let problem = null;
  for (const [input, team] of [[el.a, a], [el.b, b]]) {
    const bad = input.value.trim() !== "" && !team;
    input.setAttribute("aria-invalid", bad ? "true" : "false");
    if (bad && !problem) {
      const s = suggestions(input.value);
      problem = `"${input.value.trim()}" is not a team in the data.` + (s.length ? ` Did you mean ${s.join(", ")}?` : "");
    }
  }
  if (!problem && a && b && a === b) problem = "Pick two different teams.";
  return { a, b, problem };
}

function clearResult() {
  state.last = null;
  state.requestId++; // any answer still on its way is out of date
  clearTimeout(state.timer);
  idle();
  el.readout.textContent = "";
  el.why.hidden = true;
}

async function predict() {
  tidy(el.a); tidy(el.b);
  updateVenueLabels();
  const { a, b, problem } = validate();
  if (problem) { clearResult(); setStatus(problem, { error: true }); return; }
  if (!a || !b) { clearResult(); setStatus("Choose both teams to see the odds."); return; }

  const id = ++state.requestId;
  clearTimeout(state.timer);
  setStatus("Calculating");
  state.timer = setTimeout(() => {
    if (id === state.requestId) setStatus("Waking the prediction server. The first visit can take up to a minute.");
  }, WAKE_NOTICE_AFTER_MS);

  try {
    const data = await api("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ team: a, opponent: b, location: VENUE_TO_API[selected("venue")] }),
    });
    if (id !== state.requestId) return; // a newer request replaced this one
    clearTimeout(state.timer);
    state.last = data;
    setStatus("");
    render();
  } catch (err) {
    if (id !== state.requestId) return;
    clearTimeout(state.timer);
    const unreachable = !err.status;
    setStatus(
      unreachable ? "Can't reach the prediction server. It may still be starting." : err.message,
      { error: true, retry: unreachable ? predict : null },
    );
  }
}

function render() {
  const d = state.last;
  if (!d) return;
  const model = selected("model");
  const other = model === "logreg" ? "xgboost" : "logreg";
  const p = d.models[model].win_probability;
  const [pa, pb] = wholePercents(p);

  drawLed(el.ledA, pa);
  drawLed(el.ledB, pb);
  el.fillA.style.width = (p * 100) + "%";
  el.fillB.style.width = ((1 - p) * 100) + "%";

  const close = Math.abs(p - 0.5) < TOSS_UP_MARGIN;
  el.flagA.textContent = close ? "Too close to call" : (p > 0.5 ? "Favored" : "");
  el.flagB.textContent = close ? "Too close to call" : (p < 0.5 ? "Favored" : "");

  const q = d.models[other].win_probability;
  const line = (m, prob) => `${MODEL_NAMES[m]}: ${d.team} ${exactPercent(prob)}, ${d.opponent} ${exactPercent(1 - prob)}`;
  el.readout.innerHTML = "";
  const main = document.createElement("span");
  main.textContent = line(model, p) + ".";
  const second = document.createElement("span");
  second.className = "other";
  second.textContent = " " + line(other, q) + ".";
  el.readout.append(main, second);
  el.h2h.textContent = headToHeadText(d);
  el.compare.textContent = compareText(d);
  el.roster.textContent = rosterText(d);
  el.stylesLine.textContent = stylesText(d);
  renderWhy(d, model);
}

// ---------- why this prediction ----------
function pts(x) { return Math.abs(x).toFixed(1); }
function statValue(v) {
  if (v === null || v === undefined) return "\u2013";
  const a = Math.abs(v);
  return a >= 100 ? Math.round(v).toLocaleString() : a >= 1 ? v.toFixed(2) : v.toFixed(3);
}

function renderWhy(d, model) {
  const ex = d.models[model].explanation;
  el.why.hidden = false;
  $("key-a").textContent = `\u2190 Favors ${d.team}`;
  $("key-b").textContent = `Favors ${d.opponent} \u2192`;
  $("th-a").textContent = d.team;
  $("th-b").textContent = d.opponent;

  const top = ex.groups[0], next = ex.groups[1];
  const who = (g) => (g.push >= 0 ? d.team : d.opponent);
  let lede = `Explained for ${MODEL_NAMES[model]}. Starting from an even match (50%), the biggest factor is ` +
    `${top.label.toLowerCase()}, which moves the chance ${pts(top.push)} points toward ${who(top)}.`;
  if (Math.abs(next.push) >= 1) {
    lede += ` Next is ${next.label.toLowerCase()}, ${pts(next.push)} points toward ${who(next)}.`;
  }
  $("why-lede").textContent = lede;

  const scale = Math.max(...ex.groups.map((g) => Math.abs(g.push)), 1);
  const list = $("pushes");
  list.replaceChildren();
  for (const g of ex.groups) {
    const li = document.createElement("li");
    const toA = g.push >= 0;
    const share = (Math.abs(g.push) / scale) * 50;
    const none = Math.abs(g.push) < 0.05;
    li.setAttribute("aria-label", none ? `${g.label}: no effect`
      : `${g.label}: favors ${toA ? d.team : d.opponent} by ${pts(g.push)} points`);
    li.innerHTML = `<span class="p-name">${g.label}<small>${g.description}</small></span>` +
      `<span class="p-track" aria-hidden="true"><i class="p-bar ${toA ? "bar-a" : "bar-b"}" style="width:${share}%"></i></span>` +
      `<span class="p-val ${none ? "" : toA ? "val-a" : "val-b"}" aria-hidden="true">${none ? "none" : (toA ? "\u2190 " : "") + pts(g.push) + (toA ? "" : " \u2192")}</span>`;
    list.append(li);
  }

  const rows = $("why-rows");
  rows.replaceChildren();
  for (const x of ex.details) {
    const tr = document.createElement("tr");
    const label = x.label.charAt(0).toUpperCase() + x.label.slice(1);
    const push = Math.abs(x.push) < 0.05 ? "none" : `${pts(x.push)} \u2192 ${x.push >= 0 ? d.team : d.opponent}`;
    for (const c of [label, statValue(x.team_value), statValue(x.opponent_value), push]) {
      const td = document.createElement("td"); td.textContent = c; tr.append(td);
    }
    rows.append(tr);
  }
}

// One plain sentence naming how each team plays (blank when the styles are not available).
function stylesText(d) {
  const a = d.styles && d.styles.team, b = d.styles && d.styles.opponent;
  if (!a || !b) return "";
  const tag = (x) => `${x.name.toLowerCase()}${x.borderline ? " (close to the line between two styles)" : ""}`;
  return `Playing style: ${d.team} is a team of ${tag(a)}; ${d.opponent} is a team of ${tag(b)}. See the Team styles page for what that means.`;
}

// How much of the previous season's scoring is back on each roster (blank when unknown).
function rosterText(d) {
  const [start] = String(d.season_context).split("-");
  const prev = `${Number(start) - 1}\u2013${String(start).slice(2)}`;
  const share = (r) => (r && r.returning_points !== null ? `${Math.round(r.returning_points * 100)}%` : null);
  const a = share(d.roster.team), b = share(d.roster.opponent);
  if (a && b) return `${d.team} returns ${a} of its ${prev} points, ${d.opponent} ${b}.`;
  if (a || b) return `${a ? d.team : d.opponent} returns ${a || b} of its ${prev} points. The other team's roster is not available.`;
  return "";
}

// One plain sentence on how far apart the two models are for this matchup.
function compareText(d) {
  const lr = d.models.logreg.win_probability, xg = d.models.xgboost.win_probability;
  const gap = Math.abs(lr - xg) * 100;
  if (gap < AGREE_MARGIN * 100) {
    return `The two models agree closely here (${gap.toFixed(1)} points apart), so each backs up the other.`;
  }
  const [hi, lo] = lr > xg ? ["logreg", "xgboost"] : ["xgboost", "logreg"];
  const probs = { logreg: lr, xgboost: xg };
  const split = (lr > 0.5) !== (xg > 0.5)
    ? ` They even disagree on who is favored, which makes this a genuinely close match.` : "";
  return `${MODEL_NAMES[hi]} likes ${d.team} more (${exactPercent(probs[hi])}) than ${MODEL_NAMES[lo]} does (${exactPercent(probs[lo])}), ${gap.toFixed(1)} points apart.${split} Why the models differ is explained below.`;
}

function headToHeadText(d) {
  const h = d.head_to_head;
  const since = seasonLabel(h.since);
  if (h.games === 0) {
    return `${d.team} and ${d.opponent} haven't played each other since ${since}, so this prediction comes from each team's rating and recent form alone.`;
  }
  const times = h.games === 1 ? "once" : `${h.games} times`;
  const record = `${d.team} and ${d.opponent} have played ${times} since ${since} (${d.team} ${h.team_wins}, ${d.opponent} ${h.opponent_wins}).`;
  // What that record actually did to this prediction, taken from each model's own breakdown.
  const push = (m) => { const g = d.models[m].explanation.groups.find((x) => x.key === "h2h"); return g ? g.push : null; };
  const say = (v) => (Math.abs(v) < 0.05 ? "did not move it" : `${v > 0 ? "raised" : "lowered"} ${d.team}'s chance by ${Math.abs(v).toFixed(1)} points`);
  const lr = push("logreg"), xg = push("xgboost");
  if (lr === null || xg === null) return record;
  return `${record} Their past meetings ${say(lr)} in the logistic regression and ${say(xg)} in XGBoost, so they count for very little next to team strength.`;
}

function idle() {
  el.h2h.textContent = "";
  el.compare.textContent = "";
  el.roster.textContent = "";
  el.stylesLine.textContent = "";
  el.flagA.textContent = el.flagB.textContent = "";
  drawLed(el.ledA, null);
  drawLed(el.ledB, null);
  el.fillA.style.width = el.fillB.style.width = "0";
}

// ---------- page sections ----------
function seasonLabel(s) { return s.replace(/^(\d{4})-\d{2}(\d{2})$/, "$1\u2013$2"); }

async function loadModelInfo() {
  try {
    const info = await api("/model-info");
    $("n-features").textContent = info.n_features;
    const rows = Object.entries(info.walk_forward).map(([key, m]) => `<tr>
      <td>${MODEL_NAMES[key] || key}</td><td>${m.n.toLocaleString()}</td>
      <td>${(m.accuracy * 100).toFixed(1)}%</td><td>${m.roc_auc.toFixed(3)}</td>
      <td>${m.log_loss.toFixed(3)}</td><td>${m.brier.toFixed(3)}</td></tr>`).join("");
    document.querySelector("#scores tbody").innerHTML = rows;

    const sha = info.data.commit_sha;
    const seasons = info.trained_on_seasons;
    const facts = [
      ["Data version", `<a href="https://github.com/${info.data.source_repo}/commit/${sha}">${sha.slice(0, 7)}</a> of ${info.data.source_repo}`],
      ["Final models trained on", `${seasonLabel(seasons[0])} to ${seasonLabel(seasons[seasons.length - 1])}, tuned on ${seasonLabel(info.validation_season)}`],
      ["Ratings set for", seasonLabel(info.season_context)],
      ["Last trained", new Date(info.trained_at).toLocaleDateString(undefined, { year: "numeric", month: "long", day: "numeric" })],
    ];
    $("facts").innerHTML = facts.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");
  } catch (err) {
    document.querySelector("#scores tbody").innerHTML =
      '<tr><td colspan="6">The scores could not be loaded. Reload the page to try again.</td></tr>';
  }
}

async function start() {
  $("api-docs").href = API + "/docs";
  idle();
  updateVenueLabels();
  setStatus("Loading teams. The first visit can take up to a minute while the server wakes.");
  try {
    const { teams } = await api("/teams");
    state.teams = teams;
    el.list.innerHTML = teams.map((t) => `<option value="${t.replace(/"/g, "&quot;")}">`).join("");
    el.a.value = teams.includes("Nebraska") ? "Nebraska" : teams[0];
    el.b.value = teams.includes("Wisconsin") ? "Wisconsin" : teams[1];
    await predict();
    loadModelInfo();
  } catch (err) {
    setStatus("Can't reach the prediction server. It may still be starting.", { error: true, retry: start });
    loadModelInfo();
  }
}

// ---------- events ----------
let typing = null;
function onTeamInput() {
  clearTimeout(typing);
  clearResult(); // the old result no longer matches what is typed
  setStatus("");
  typing = setTimeout(() => {
    if (canonicalTeam(el.a.value) && canonicalTeam(el.b.value)) predict(); else updateVenueLabels();
  }, 250);
}
el.a.addEventListener("input", onTeamInput);
el.b.addEventListener("input", onTeamInput);
for (const input of [el.a, el.b]) {
  input.addEventListener("blur", () => {
    clearTimeout(typing);
    if (input.value.trim() !== "") predict();
  });
  input.addEventListener("keydown", (e) => { if (e.key === "Enter") { clearTimeout(typing); predict(); } });
}
el.swap.addEventListener("click", () => {
  [el.a.value, el.b.value] = [el.b.value, el.a.value];
  const v = selected("venue");
  if (v !== "neutral") document.querySelector(`input[name="venue"][value="${v === "home" ? "away" : "home"}"]`).checked = true;
  predict();
});
document.querySelectorAll('input[name="venue"]').forEach((r) => r.addEventListener("change", predict));
$("why-toggle").addEventListener("click", () => {
  const open = $("why-details").hidden;
  $("why-details").hidden = !open;
  $("why-toggle").setAttribute("aria-expanded", String(open));
  $("why-toggle").textContent = open ? "Hide the individual stats" : "Show the individual stats";
});
document.querySelectorAll('input[name="model"]').forEach((r) => r.addEventListener("change", render));

start();
