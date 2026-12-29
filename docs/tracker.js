"use strict";

// The match tracker: replays of real tournament matches, a live "type in the score" tracker,
// and the evidence that the win probabilities can be trusted.
// Data: data/rally.json (rules and evidence), data/replays.json (the replays).
// The live tracker uses the same engine as the Python code (rally.js).

const DEFAULT_API = "https://ncaa-d1volleyball-predictor.onrender.com";
const LOCAL = ["localhost", "127.0.0.1"].includes(location.hostname);
const API = (LOCAL && new URLSearchParams(location.search).get("api")) || DEFAULT_API;

const $ = (id) => document.getElementById(id);
const SVGNS = "http://www.w3.org/2000/svg";
const pct = (p) => `${Math.round(p * 100)}%`;
const season = (s) => { const [a, b] = s.split("-"); return `${a}\u2013${b.slice(-2)}`; };

function node(tag, attrs = {}, text) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (text !== undefined) n.textContent = text;
  return n;
}
function svg(tag, attrs = {}, text) {
  const n = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (text !== undefined) n.textContent = text;
  return n;
}

const state = { rally: null, engine: null, replays: [], current: null, index: 0, timer: null };

// ---------- the chart ----------
// series: win chances (0 to 1) after each point; marks: indexes where a set ended; at: highlighted index
function drawChart(host, series, { marks = [], at = null, nameTop, nameBottom, label }) {
  const W = 720, H = 260, L = 44, R = 14, T = 22, B = 30;
  const x = (i) => L + (series.length <= 1 ? 0 : (i / (series.length - 1)) * (W - L - R));
  const y = (p) => T + (1 - p) * (H - T - B);
  const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": label });
  for (const g of [0, 0.25, 0.5, 0.75, 1]) {
    root.append(svg("line", { x1: L, x2: W - R, y1: y(g), y2: y(g), class: g === 0.5 ? "mid" : "grid" }));
    root.append(svg("text", { x: L - 6, y: y(g) + 4, class: "tick", "text-anchor": "end" }, `${g * 100}%`));
  }
  marks.forEach((m, i) => {
    root.append(svg("line", { x1: x(m), x2: x(m), y1: T, y2: H - B, class: "setline" }));
    root.append(svg("text", { x: x(m), y: H - B + 16, class: "tick", "text-anchor": "middle" }, `set ${i + 1} ends`));
  });
  root.append(svg("text", { x: L + 4, y: T - 7, class: "who" }, `${nameTop} favored`));
  root.append(svg("text", { x: L + 4, y: H - B - 5, class: "who" }, `${nameBottom} favored`));
  root.append(svg("polyline", { points: series.map((p, i) => `${x(i).toFixed(1)},${y(p).toFixed(1)}`).join(" "), class: "line" }));
  if (at !== null && series[at] !== undefined) {
    root.append(svg("circle", { cx: x(at), cy: y(series[at]), r: 5, class: "dot" }));
  }
  host.replaceChildren(root);
}

// ---------- replays ----------
function fillSeasons() {
  const seasons = [...new Set(state.replays.map((m) => m.season))].sort().reverse();
  $("r-season").replaceChildren(...seasons.map((s) => node("option", { value: s }, season(s))));
  fillMatches();
}
function matchLabel(m) {
  return `${m.round_name}: ${m.a} vs ${m.b}`;
}
function fillMatches() {
  const s = $("r-season").value;
  const list = state.replays.filter((m) => m.season === s).sort((x, y) => y.round - x.round || x.a.localeCompare(y.a));
  $("r-match").replaceChildren(...list.map((m) => node("option", { value: String(state.replays.indexOf(m)) }, matchLabel(m))));
  select(Number($("r-match").value));
}

function select(i) {
  stop();
  state.current = state.replays[i];
  state.index = 0;
  const m = state.current;
  $("r-body").hidden = false;
  $("r-a").textContent = m.a;
  $("r-b").textContent = m.b;
  $("r-scrub").max = String(m.p.length - 1);
  $("r-scrub").value = "0";
  const ends = [];
  m.rallies.set.forEach((s, k) => { if (k + 1 < m.rallies.set.length && m.rallies.set[k + 1] !== s) ends.push(k + 1); });
  m.setEnds = ends;
  $("r-moments").replaceChildren(...m.key_moments.map((k) => {
    const who = k.a_scored ? m.a : m.b;
    const li = node("li");
    const b = node("button", { type: "button", class: "linkish" },
      `Set ${k.set}, ${k.a}\u2013${k.b}: ${who} scored. ${m.a}'s chance of winning went from ${pct(k.before)} to ${pct(k.after)}.`);
    b.addEventListener("click", () => { stop(); show(k.index + 1); });
    li.append(b);
    return li;
  }));
  show(0);
}

function show(i) {
  const m = state.current;
  state.index = Math.max(0, Math.min(i, m.p.length - 1));
  i = state.index;
  const r = m.rallies;
  // the score after i points
  let sa = 0, sb = 0, a = 0, b = 0, setNo = 1, serving = m.set_scores[0].a_served_first;
  if (i > 0) {
    const k = i - 1;
    setNo = r.set[k]; a = r.a[k]; b = r.b[k];
    const done = m.set_scores.filter((s) => s.set < setNo);
    sa = done.filter((s) => s.a > s.b).length;
    sb = done.length - sa;
    const finished = (k === r.set.length - 1) || r.set[k + 1] !== setNo;
    if (finished) {
      const sc = m.set_scores.find((s) => s.set === setNo);
      if (sc.a > sc.b) sa += 1; else sb += 1;
      if (k < r.set.length - 1) { setNo = r.set[k + 1]; a = 0; b = 0; serving = r.a_served[k + 1] === 1; }
      else { serving = null; }
    } else serving = r.a_served[k + 1] === 1;
  }
  $("r-a-sets").textContent = sa; $("r-b-sets").textContent = sb;
  $("r-a-pts").textContent = a; $("r-b-pts").textContent = b;
  const over = i === m.p.length - 1;
  $("r-setlabel").textContent = over ? "Final" : `Set ${setNo}`;
  $("r-serve").textContent = over ? `${m.winner} wins ${m.sets}` : (serving === null ? "" : `${serving ? m.a : m.b} serving`);
  const p = m.p[i];
  $("r-chance").textContent = over
    ? `${m.winner} won the match ${m.sets}. Before the first serve, ${m.a} had a ${pct(m.p0)} chance.`
    : `${p >= 0.5 ? m.a : m.b} has a ${pct(p >= 0.5 ? p : 1 - p)} chance of winning the match from here. Before the first serve, ${m.a} had a ${pct(m.p0)} chance.`;
  $("r-scrub").value = String(i);
  drawChart($("r-chart"), m.p, { marks: m.setEnds, at: i, nameTop: m.a, nameBottom: m.b,
    label: `Chance that ${m.a} wins the match, after each point, for ${m.a} against ${m.b}` });
}

function stop() {
  if (state.timer) { clearInterval(state.timer); state.timer = null; }
  const b = $("r-play"); if (b) b.textContent = "Play";
}
function play() {
  if (state.timer) { stop(); return; }
  if (state.index >= state.current.p.length - 1) show(0);
  $("r-play").textContent = "Pause";
  state.timer = setInterval(() => {
    if (state.index >= state.current.p.length - 1) { stop(); return; }
    show(state.index + 1);
  }, 90);
}

// ---------- the live tracker ----------
const live = { events: [], theta0: 0, teams: [], requestId: 0 };

// Replay the list of rally winners ("A" or "B") into scores. Returns every state along the way.
function runEvents(events, firstS1, firstS5) {
  let sa = 0, sb = 0, a = 0, b = 0, first = firstS1, serving = firstS1, setNo = 1;
  const states = [{ sa, sb, a, b, serving, first, setNo, over: false }];
  for (const w of events) {
    const before = { sa, sb, a, b, serving, first };
    if (w === "A") a += 1; else b += 1;
    serving = w === "A" ? 1 : 0;
    const target = setNo === 5 ? 15 : 25;
    const setOver = (a >= target || b >= target) && Math.abs(a - b) >= 2;
    let over = false;
    if (setOver) {
      if (a > b) sa += 1; else sb += 1;
      if (sa === 3 || sb === 3) { over = true; }
      else {
        setNo += 1; a = 0; b = 0;
        first = setNo === 5 ? firstS5 : 1 - first;
        serving = first;
      }
    }
    states.push({ sa, sb, a, b, serving, first, setNo, over });
  }
  return states;
}

function liveProbabilities(states, events) {
  const eng = state.engine, rules = state.rally.rules, grid = eng.grid;
  const logp = grid.map((g) => -0.5 * ((g - live.theta0) / rules.spread) ** 2);
  const out = [];
  const chance = (st) => {
    const mx = Math.max(...logp);
    const e = logp.map((x) => Math.exp(x - mx));
    const total = e.reduce((s, x) => s + x, 0);
    let match = 0, set = 0;
    const stt = st;
    for (let i = 0; i < grid.length; i++) {
      match += (e[i] / total) * eng.matchWin(i, stt);
      set += (e[i] / total) * eng.setWin(i, stt);
    }
    return { match, set };
  };
  out.push(chance(states[0]));
  events.forEach((w, k) => {
    const st = states[k];
    for (let i = 0; i < grid.length; i++) {
      const p = 1 / (1 + Math.exp(-(grid[i] + rules.serve_effect * (st.serving ? 1 : -1))));
      logp[i] += Math.log(w === "A" ? p : 1 - p);
    }
    const next = states[k + 1];
    if (next.over) out.push({ match: next.sa === 3 ? 1 : 0, set: next.sa === 3 ? 1 : 0 });
    else out.push(chance(next));
  });
  return out;
}

function liveNames() {
  return { a: $("l-a").value.trim() || "Team A", b: $("l-b").value.trim() || "Team B" };
}

function renderLive() {
  if (!state.engine) return;
  const { a: nameA, b: nameB } = liveNames();
  const firstS1 = Number($("l-first").value);
  const firstS5 = Number($("l-first5").value);
  const p0 = Math.min(99, Math.max(1, Number($("l-p0").value) || 50)) / 100;
  live.theta0 = state.engine.dialFor(p0);
  const states = runEvents(live.events, firstS1, firstS5);
  const cur = states[states.length - 1];
  $("l-deciding").hidden = !states.some((s) => s.setNo === 5);
  const probs = liveProbabilities(states, live.events);
  $("l-a-name").textContent = nameA; $("l-b-name").textContent = nameB;
  $("l-a-sets").textContent = cur.sa; $("l-b-sets").textContent = cur.sb;
  $("l-a-pts").textContent = cur.a; $("l-b-pts").textContent = cur.b;
  $("l-pa").textContent = `Point for ${nameA}`; $("l-pb").textContent = `Point for ${nameB}`;
  $("l-pa").disabled = $("l-pb").disabled = cur.over;
  $("l-undo").disabled = live.events.length === 0;
  $("l-setlabel").textContent = cur.over ? "Final" : `Set ${cur.setNo}`;
  $("l-serve").textContent = cur.over ? `${cur.sa === 3 ? nameA : nameB} wins the match` : `${cur.serving ? nameA : nameB} serving`;
  const last = probs[probs.length - 1];
  const fav = last.match >= 0.5;
  $("l-chance").textContent = cur.over
    ? `${cur.sa === 3 ? nameA : nameB} won the match ${Math.max(cur.sa, cur.sb)}\u2013${Math.min(cur.sa, cur.sb)}.`
    : `${fav ? nameA : nameB} has a ${pct(fav ? last.match : 1 - last.match)} chance of winning the match, and ${last.set >= 0.5 ? nameA : nameB} has a ${pct(last.set >= 0.5 ? last.set : 1 - last.set)} chance of winning this set.`;
  if (live.events.length > 0) {
    const prev = probs[probs.length - 2];
    const who = live.events[live.events.length - 1] === "A" ? nameA : nameB;
    const d = Math.round((last.match - prev.match) * 100);
    $("l-why").textContent = `The last point went to ${who}. That moved ${nameA}'s chance of winning the match from ${pct(prev.match)} to ${pct(last.match)}` +
      (d === 0 ? " (a change of less than a percentage point)." : ".");
  } else {
    $("l-why").textContent = `Before the first serve, ${nameA} has a ${pct(probs[0].match)} chance. Serving first is slightly different from receiving first, so this can differ a little from the starting chance you typed.`;
  }
  const ends = [];
  states.forEach((s, k) => { if (k > 0 && (s.sa + s.sb) > (states[k - 1].sa + states[k - 1].sb)) ends.push(k); });
  drawChart($("l-chart"), probs.map((p) => p.match), { marks: ends, at: probs.length - 1, nameTop: nameA, nameBottom: nameB,
    label: `Chance that ${nameA} wins the match after each point you entered` });
}

function addPoint(w) {
  live.events.push(w);
  renderLive();
}

async function fetchStartingOdds() {
  const a = $("l-a").value.trim(), b = $("l-b").value.trim();
  const known = (t) => live.teams.some((x) => x.team === t);
  if (!a || !b || !known(a) || !known(b)) return;
  const id = ++live.requestId;
  $("l-status").textContent = "Getting the starting odds. The server may need up to a minute to wake up.";
  try {
    const res = await fetch(API + "/predict", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ team: a, opponent: b, location: $("l-loc").value }) });
    const data = await res.json();
    if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : "The server could not make that prediction.");
    if (id !== live.requestId) return;
    const p = (data.models.logreg.win_probability + data.models.xgboost.win_probability) / 2;
    $("l-p0").value = String(Math.round(p * 100));
    $("l-status").textContent = `Starting odds: the predictor gives ${a} a ${pct(p)} chance against ${b} (both models averaged). You can change the number above.`;
    live.events = [];
    renderLive();
  } catch (err) {
    if (id !== live.requestId) return;
    $("l-status").textContent = `Could not load the predictor's odds (${err.message}). Type your own starting chance instead.`;
  }
}

async function loadTeams() {
  try {
    const res = await fetch(API + "/team-info");
    if (!res.ok) throw new Error("bad response");
    live.teams = (await res.json()).teams;
    $("team-list").replaceChildren(...live.teams.map((t) => node("option", { value: t.team })));
  } catch (err) {
    $("l-status").textContent = "The team list could not be loaded yet (the server may be waking up). You can still type a starting chance yourself.";
  }
}

// ---------- the evidence ----------
function fillTable(id, rows) {
  $(id).tBodies[0].replaceChildren(...rows.map((cells) => {
    const tr = node("tr");
    cells.forEach((c, i) => tr.append(i === 0 ? node("th", { scope: "row", class: "left" }, c) : node("td", {}, c)));
    return tr;
  }));
}
function renderEvidence() {
  const r = state.rally, b = r.backtest, d = r.data;
  const n = (x) => x.toLocaleString("en-US");
  $("works-intro").textContent =
    `The rules were learned from ${n(d.rallies)} real rallies in ${n(d.matches)} matches (${d.seasons[0]} to ${d.seasons[1]} seasons). ` +
    `They were then tested on ${n(b.matches)} different matches, using only the odds that were available before each match and the points played so far.`;
  $("works-tiles").replaceChildren(...[
    ["Error score, odds alone", b.log_loss_before_match.toFixed(3), "averaged over every moment"],
    ["Error score, tracker", b.log_loss_tracker.toFixed(3), "lower is better"],
    ["Moments tested", n(b.states), `in ${n(b.matches)} matches`],
    ["Serving team wins a rally", `${(d.server_wins_rally * 100).toFixed(1)}%`, "so serving is a small disadvantage"],
  ].map(([t, v, s]) => { const x = node("div"); x.append(node("dt", {}, t), node("dd", {}, v), node("dd", { class: "sub" }, s)); return x; }));
  fillTable("stage-table", b.by_progress.map((s) => [s.stage, s.before_match.toFixed(3), s.tracker.toFixed(3), pct(s.accuracy)]));
  const calRows = (c) => c.map((x) => [`${Math.round(x.low * 100)}% to ${Math.round(x.high * 100)}%`, pct(x.predicted), pct(x.actual), n(x.n)]);
  fillTable("calib-table", calRows(b.calibration_match));
  fillTable("decider-table", calRows(b.calibration_decider));
  const mo = r.momentum;
  $("momentum-text").textContent =
    "People often say a team \u201chas momentum\u201d when it wins several points in a row. The first thing to check is whether a team that keeps the serve keeps winning more. It does: the serving team wins " +
    `${pct(mo[0].observed)} of rallies on its first serve, but ${pct(mo[mo.length - 1].observed)} once it has served ${mo[mo.length - 1].serves_in_a_row}+ times in a row. ` +
    "But the stronger team is the one that tends to stay on serve, so this could just be team strength. The model with one fixed strength per match and no momentum predicts almost exactly the same rates, so the streaks are explained by team strength, not by momentum.";
  fillTable("momentum-table", mo.map((m) => [m.serves_in_a_row === 6 ? "6 or more" : String(m.serves_in_a_row), pct(m.observed), pct(m.predicted), n(m.n)]));
}

// ---------- start ----------
function setMode(mode) {
  $("replay-section").hidden = mode !== "replay";
  $("live-section").hidden = mode !== "live";
  if (mode !== "replay") stop();
  if (mode === "live" && !live.teams.length) loadTeams();
}

async function init() {
  try {
    const res = await fetch("data/rally.json", { cache: "no-cache" });
    if (!res.ok) throw new Error("not found");
    state.rally = await res.json();
    state.engine = Rally.createEngine(state.rally.rules);
    renderEvidence();
  } catch (err) {
    $("works-intro").textContent = "The evidence could not be loaded. It is created by python -m vbpredict.rally_eval and exported with python -m vbpredict.export.";
    $("l-status").textContent = "The tracker engine could not be loaded.";
  }
  try {
    const res = await fetch("data/replays.json", { cache: "no-cache" });
    if (!res.ok) throw new Error("not found");
    state.replays = (await res.json()).matches;
    $("r-status").textContent = `${state.replays.length} matches from the last four NCAA tournaments.`;
    fillSeasons();
  } catch (err) {
    $("r-status").textContent = "The replays could not be loaded. They are created by python -m vbpredict.replays.";
  }
  renderLive();
}

document.querySelectorAll('input[name="mode"]').forEach((r) => r.addEventListener("change", () => { if (r.checked) setMode(r.value); }));
$("r-season").addEventListener("change", fillMatches);
$("r-match").addEventListener("change", () => select(Number($("r-match").value)));
$("r-play").addEventListener("click", play);
$("r-back").addEventListener("click", () => { stop(); show(state.index - 1); });
$("r-fwd").addEventListener("click", () => { stop(); show(state.index + 1); });
$("r-scrub").addEventListener("input", (e) => { stop(); show(Number(e.target.value)); });
$("l-pa").addEventListener("click", () => addPoint("A"));
$("l-pb").addEventListener("click", () => addPoint("B"));
$("l-undo").addEventListener("click", () => { live.events.pop(); renderLive(); });
$("l-reset").addEventListener("click", () => { live.events = []; $("l-deciding").hidden = true; renderLive(); });
for (const id of ["l-p0", "l-first", "l-first5"]) $(id).addEventListener("change", () => { if (id !== "l-first5") live.events = []; renderLive(); });
for (const id of ["l-a", "l-b", "l-loc"]) $(id).addEventListener("change", () => { renderLive(); fetchStartingOdds(); });
init();
