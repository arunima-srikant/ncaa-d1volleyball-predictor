"use strict";

// The simulator page: choose a field, ask the API to play it out, show the odds
// with their ranges. Everything numeric comes from POST /simulate.

const DEFAULT_API = "https://ncaa-d1volleyball-predictor.onrender.com";
const LOCAL = ["localhost", "127.0.0.1"].includes(location.hostname);
const API = (LOCAL && new URLSearchParams(location.search).get("api")) || DEFAULT_API;

const LIMITS = { round_robin: [3, 24], bracket: [2, 64] };
const WAKE_NOTICE_AFTER_MS = 4000;
const REQUEST_TIMEOUT_MS = 90000;
const BRACKET_ROWS_SHOWN = 16;
const BAR_COLORS = { blend: "#3d4b5c", logreg: "#257de0", xgboost: "#f47230" };
const MODEL_LABEL = { blend: "both models averaged", logreg: "logistic regression", xgboost: "XGBoost" };

const $ = (id) => document.getElementById(id);
const el = { field: $("field"), count: $("field-count"), run: $("run"), status: $("status"),
  conf: $("conf-select"), add: $("add-team"), addBtn: $("add-btn"), quick: $("quick"),
  help: $("format-help"), results: $("results"), table: $("result-table"), list: $("team-list") };

const state = {
  teams: [], byName: {}, conferences: {}, seasonContext: "",
  format: "round_robin", fields: { round_robin: [], bracket: [] },
  result: null, resultFormat: null, model: "blend", showAll: false, requestId: 0, stale: false,
};

// ---------- helpers ----------
function norm(text) {
  return text.trim().toLowerCase().replace(/\bstate\b/g, "st.").replace(/\bsaint\b/g, "st.").replace(/\s+/g, " ");
}
const canonical = (text) => state.teams.find((t) => norm(t.team) === norm(text)) || null;
const suggest = (text) => {
  const t = norm(text);
  return t ? state.teams.filter((x) => norm(x.team).includes(t)).slice(0, 3).map((x) => x.team) : [];
};
const seasonLabel = (s) => { const [a, b] = String(s).split("-"); return b ? `${a}\u2013${b.slice(-2)}` : s; };
const field = () => state.fields[state.format];

function pctText(x) {
  if (x < 0.005) return "<1%";
  if (x > 0.995) return ">99%";
  return Math.round(x * 100) + "%";
}
function pctNum(x) { return Math.round(Math.min(1, Math.max(0, x)) * 100); }
function rangeText(r) { return `${pctNum(r.low)}\u2013${pctNum(r.high)}%`; }
// "<1%" needs no range; for everything else "(35\u201396%)".
const withRange = (r) => (r.high < 0.005 ? pctText(r.p) : `${pctText(r.p)} (${rangeText(r)})`);
function el_(tag, attrs = {}, text) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (text !== undefined) n.textContent = text;
  return n;
}

// ---------- API ----------
async function api(path, options = {}) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
  try {
    const res = await fetch(API + path, { ...options, signal: controller.signal });
    const body = await res.json().catch(() => null);
    if (!res.ok) {
      const err = new Error((body && body.detail && body.detail.message) || "The server could not answer.");
      err.status = res.status;
      throw err;
    }
    return body;
  } catch (err) {
    if (err.name === "AbortError") throw new Error("The server took too long to answer.");
    throw err;
  } finally {
    clearTimeout(timeout);
  }
}

function setStatus(text, { error = false, retry = null } = {}) {
  el.status.className = "status" + (error ? " error" : "");
  el.status.textContent = text;
  if (retry) {
    const b = el_("button", { type: "button" }, "Try again");
    b.addEventListener("click", retry);
    el.status.append(b);
  }
}

// ---------- the field ----------
function renderField() {
  const [min, max] = LIMITS[state.format];
  const f = field();
  const bracket = state.format === "bracket";
  el.count.textContent = f.length === 0
    ? `No teams yet. Pick a conference or add teams (${min} to ${max}).`
    : `${f.length} ${f.length === 1 ? "team" : "teams"} (${min} to ${max} allowed)` +
      (bracket ? ". The first team is the top seed." : ".");
  el.field.className = "field " + (bracket ? "seeded" : "chips");
  el.field.replaceChildren(...f.map((name, i) => {
    const info = state.byName[name];
    const li = el_("li");
    if (bracket) li.append(el_("span", { class: "seed-no" }, String(i + 1)));
    li.append(el_("span", { class: "t-name" }, name),
      el_("span", { class: "t-conf" }, info ? info.conference + (info.style ? ` \u00b7 ${info.style.name}` : "") : ""));
    const tools = el_("span", { class: "tools" });
    if (bracket) {
      const up = el_("button", { type: "button", "aria-label": `Move ${name} up` }, "\u2191");
      const down = el_("button", { type: "button", "aria-label": `Move ${name} down` }, "\u2193");
      up.disabled = i === 0; down.disabled = i === f.length - 1;
      up.addEventListener("click", () => move(i, -1));
      down.addEventListener("click", () => move(i, 1));
      tools.append(up, down);
    }
    const rm = el_("button", { type: "button", "aria-label": `Remove ${name}` }, "\u00d7");
    rm.addEventListener("click", () => { f.splice(i, 1); changed(); });
    tools.append(rm);
    li.append(tools);
    return li;
  }));
  el.run.disabled = f.length < min || f.length > max;
}

function move(i, by) {
  const f = field();
  [f[i], f[i + by]] = [f[i + by], f[i]];
  changed();
  const buttons = el.field.querySelectorAll("li")[i + by]?.querySelectorAll("button");
  if (buttons) buttons[by < 0 ? 0 : 1].focus();
}

function changed() {
  $("style-select").value = "";  // the field is no longer exactly a style group
  renderField();
  if (state.result && state.resultFormat === state.format) {
    state.stale = true;
    el.results.classList.add("stale");
    setStatus("The field changed. Press Simulate to update the results.");
  }
}

function setField(names) {
  state.fields[state.format] = names.slice(0, LIMITS[state.format][1]);
  changed();
}

function addTeam() {
  const found = canonical(el.add.value);
  if (!el.add.value.trim()) return;
  const f = field();
  if (!found) {
    const s = suggest(el.add.value);
    setStatus(`"${el.add.value.trim()}" is not a team in the data.` + (s.length ? ` Did you mean ${s.join(", ")}?` : ""), { error: true });
    return;
  }
  if (f.includes(found.team)) { setStatus(`${found.team} is already in the field.`, { error: true }); return; }
  if (f.length >= LIMITS[state.format][1]) { setStatus(`The most this format takes is ${LIMITS[state.format][1]} teams.`, { error: true }); return; }
  f.push(found.team);
  el.add.value = "";
  setStatus("");
  changed();
}

const byRating = (names) => [...names].sort((a, b) => state.byName[b].rating - state.byName[a].rating);

function setFormat(format) {
  state.format = format;
  const bracket = format === "bracket";
  el.quick.hidden = !bracket;
  el.help.textContent = bracket
    ? "Single elimination on neutral courts. Seed 1 plays the last seed, seed 2 the next to last, and so on. Order the list to set your own seeds."
    : "Every team hosts every other team once, so each plays 2 \u00d7 (teams \u2212 1) matches. A conference, or any group you build.";
  if (!field().length) {
    if (bracket) state.fields.bracket = state.teams.slice(0, 16).map((t) => t.team);
    else state.fields.round_robin = [...(state.conferences[el.conf.value] || [])];
  }
  el.conf.value = field().length && field().every((t) => (state.conferences[el.conf.value] || []).includes(t)) ? el.conf.value : "";
  const showing = state.result && state.resultFormat === format;
  el.results.hidden = !showing;
  renderField();
  if (showing) render();
}

// ---------- running ----------
async function run() {
  const id = ++state.requestId;
  const format = state.format;
  const teams = [...field()];
  el.run.disabled = true;
  setStatus("Simulating\u2026");
  const wake = setTimeout(() => {
    if (id === state.requestId) setStatus("Waking the server (the free host sleeps when idle). This can take up to a minute.");
  }, WAKE_NOTICE_AFTER_MS);
  try {
    const body = await api("/simulate", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ format, teams }),
    });
    if (id !== state.requestId) return;
    state.result = body; state.resultFormat = format; state.showAll = false; state.stale = false;
    state.seasonContext = body.season_context || state.seasonContext;
    el.results.classList.remove("stale");
    el.results.hidden = false;
    setStatus("");
    render();
  } catch (err) {
    if (id !== state.requestId) return;
    setStatus(err.message || "Something went wrong.", { error: true, retry: run });
  } finally {
    clearTimeout(wake);
    if (id === state.requestId) renderField();
  }
}

// ---------- drawing the results ----------
const SVGNS = "http://www.w3.org/2000/svg";
function svgNode(tag, attrs = {}) {
  const n = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  return n;
}

// A bar for the chance, with a line through it for the 90% range.
function rangeBar(r, max, color, label) {
  const W = 150, H = 18, pad = 2;
  const sx = (v) => pad + Math.min(1, Math.max(0, v / max)) * (W - 2 * pad);
  const svg = svgNode("svg", { class: "rbar", viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "img",
    "aria-label": label });
  const title = svgNode("title"); title.textContent = label; svg.append(title);
  svg.append(svgNode("line", { x1: pad, x2: pad, y1: 1, y2: H - 1, stroke: "#c2c2c2", "stroke-width": 1 }));
  svg.append(svgNode("rect", { x: pad, y: 5, width: Math.max(1, sx(r.p) - pad), height: 8, rx: 2, fill: color }));
  const mid = H / 2;
  svg.append(svgNode("line", { x1: sx(r.low), x2: sx(r.high), y1: mid, y2: mid, stroke: "#18212b", "stroke-width": 1.5 }));
  for (const v of [r.low, r.high]) {
    svg.append(svgNode("line", { x1: sx(v), x2: sx(v), y1: mid - 5, y2: mid + 5, stroke: "#18212b", "stroke-width": 1.5 }));
  }
  return svg;
}

// Small bars, one per finishing place (1st at the left).
function placeStrip(probs, name) {
  const w = 7, gap = 1, H = 20;
  const top = Math.max(...probs);
  const svg = svgNode("svg", { class: "strip", viewBox: `0 0 ${probs.length * (w + gap)} ${H}`,
    width: probs.length * (w + gap), height: H, role: "img",
    "aria-label": `${name}: chance of each finishing place, 1st at the left` });
  const title = svgNode("title");
  title.textContent = probs.map((p, i) => `${ordinal(i + 1)}: ${pctText(p)}`).join(", ");
  svg.append(title);
  probs.forEach((p, i) => {
    const h = Math.max(1, (p / top) * (H - 2));
    svg.append(svgNode("rect", { x: i * (w + gap), y: H - h, width: w, height: h, fill: "#6b7785" }));
  });
  return svg;
}

function ordinal(n) {
  const s = ["th", "st", "nd", "rd"], v = n % 100;
  return n + (s[(v - 20) % 10] || s[v] || s[0]);
}

function niceMax(v) { return Math.min(1, Math.max(0.1, Math.ceil(v * 10) / 10)); }

function cell(tag, content, cls) {
  const c = el_(tag, cls ? { class: cls } : {});
  if (content instanceof Node) c.append(content);
  else if (content !== undefined) c.textContent = content;
  return c;
}

function rowOf(...cells) { const r = el_("tr"); r.append(...cells); return r; }

function chanceCell(r, max, color, label) {
  const td = el_("td", { class: "bar-cell" });
  const nums = el_("span", { class: "nums" });
  nums.append(el_("span", { class: "big" }, pctText(r.p)), el_("span", { class: "rng" }, r.high < 0.005 ? "" : ` (${rangeText(r)})`));
  td.append(rangeBar(r, max, color, `${label}: ${pctText(r.p)}, range ${rangeText(r)}`), nums);
  return td;
}

function seasonTable(res, model) {
  const m = res.models[model];
  const rows = m.teams;
  const max = niceMax(Math.max(...rows.map((r) => r.first.high)));
  const color = BAR_COLORS[model];
  const head = el_("tr");
  for (const [text, cls] of [["Team", "left"], ["Chance to finish first", "left"], [`Wins of ${m.games_each}`, "num"],
    ["Where it finishes", "left"], [`Top ${m.top_k}`, "num"]]) head.append(cell("th", text, cls));
  head.querySelectorAll("th").forEach((th) => th.setAttribute("scope", "col"));
  el.table.tHead.replaceChildren(head);
  el.table.tBodies[0].replaceChildren(...rows.map((r) => rowOf(
    cell("th", r.team, "team-cell"),
    chanceCell(r.first, max, color, `${r.team} finishes first`),
    cell("td", `${r.expected_wins.toFixed(1)} (${r.wins_low}\u2013${r.wins_high})`, "num"),
    cell("td", placeStrip(r.place_probs, r.team)),
    cell("td", withRange(r.top), "num"),
  )));
  el.table.tBodies[0].querySelectorAll("th.team-cell").forEach((th) => th.setAttribute("scope", "row"));
  $("table-caption").textContent = "Season simulation: each team's chance to finish first, expected wins and finishing places";
}

function bracketTable(res, model) {
  const m = res.models[model];
  const last = m.rounds.length - 1;
  const sorted = [...m.teams].sort((a, b) => b.reach[last].p - a.reach[last].p || a.seed - b.seed);
  const shown = state.showAll ? sorted : sorted.slice(0, BRACKET_ROWS_SHOWN);
  const max = niceMax(Math.max(...sorted.map((t) => t.reach[last].high)));
  const color = BAR_COLORS[model];
  const head = el_("tr");
  head.append(cell("th", "Seed", "num"), cell("th", "Team", "left"), cell("th", "Chance to win the title", "left"));
  for (let k = 0; k < last; k++) head.append(cell("th", roundShort(m.rounds[k]), "num"));
  head.querySelectorAll("th").forEach((th) => th.setAttribute("scope", "col"));
  el.table.tHead.replaceChildren(head);
  el.table.tBodies[0].replaceChildren(...shown.map((t) => {
    const tr = rowOf(cell("td", String(t.seed), "num"), cell("th", t.team, "team-cell"),
      chanceCell(t.reach[last], max, color, `${t.team} wins the title`));
    tr.children[1].setAttribute("scope", "row");
    for (let k = 0; k < last; k++) {
      const td = el_("td", { class: "num" });
      td.append(el_("span", { class: "big" }, pctText(t.reach[k].p)),
        el_("span", { class: "rng block" }, t.reach[k].high < 0.005 ? "" : rangeText(t.reach[k])));
      tr.append(td);
    }
    return tr;
  }));
  const more = $("show-all");
  more.hidden = sorted.length <= BRACKET_ROWS_SHOWN;
  more.textContent = state.showAll ? "Show only the top 16" : `Show all ${sorted.length} teams`;
  $("table-caption").textContent = "Bracket simulation: each team's chance of getting through each round";
}

function roundShort(name) {
  const s = name.replace(/^Reaches the /, "");
  return s.charAt(0).toUpperCase() + s.slice(1);
}

function headline(res, model) {
  const m = res.models[model];
  if (res.format === "round_robin") {
    const sorted = [...m.teams].sort((a, b) => b.first.p - a.first.p);
    const [a, b] = sorted;
    const first = `${a.team} is the most likely to finish first: ${pctText(a.first.p)} (range ${rangeText(a.first)}).`;
    const next = b ? ` ${b.team} is next at ${pctText(b.first.p)}.` : "";
    const wide = a.first.high - a.first.low > 0.3
      ? " The range is wide because a small mistake about a team\u2019s strength repeats in every one of its matches."
      : "";
    return first + next + wide;
  }
  const last = m.rounds.length - 1;
  const sorted = [...m.teams].sort((a, b) => b.reach[last].p - a.reach[last].p);
  const a = sorted[0];
  const p = a.reach[last];
  const lock = p.p < 0.5
    ? " No team is a lock: even the favorite wins the title less than half the time, since it has to win every round."
    : "";
  return `${a.team} (seed ${a.seed}) is the most likely champion: ${pctText(p.p)} (range ${rangeText(p)}).${lock}`;
}

// Where the two models disagree most, in the headline number.
function modelGap(res) {
  const lr = res.models.logreg, xg = res.models.xgboost;
  if (!lr || !xg) return "";
  const pick = res.format === "round_robin" ? (t) => t.first.p : (t) => t.reach[t.reach.length - 1].p;
  const other = new Map(xg.teams.map((t) => [t.team, pick(t)]));
  let best = null;
  for (const t of lr.teams) {
    const gap = Math.abs(pick(t) - other.get(t.team));
    if (!best || gap > best.gap) best = { team: t.team, gap, lr: pick(t), xg: other.get(t.team) };
  }
  const what = res.format === "round_robin" ? "finishing first" : "winning the title";
  if (!best || best.gap < 0.05) return `The two models give similar odds for ${what}, within 5 points for every team.`;
  return `The models disagree most about ${best.team}\u2019s chance of ${what}: ${pctText(best.lr)} with logistic regression and ${pctText(best.xg)} with XGBoost.`;
}

function render() {
  const res = state.result;
  if (!res) return;
  const model = state.model;
  const n = res.models.blend.teams.length;
  const unit = res.format === "round_robin" ? "seasons" : "brackets";
  el.table.hidden = false;
  $("run-line").textContent =
    `${n} teams, ${(res.worlds * res.runs_per_world).toLocaleString()} simulated ${unit} per model ` +
    `(${res.worlds} worlds \u00d7 ${res.runs_per_world}). Ratings are set to the start of ${seasonLabel(res.season_context)}.`;
  $("headline").textContent = headline(res, model);
  $("model-gap").textContent = modelGap(res);
  if (res.format === "round_robin") { $("show-all").hidden = true; seasonTable(res, model); }
  else bracketTable(res, model);
  $("lookfor").innerHTML = res.format === "round_robin"
    ? "<strong>What to look for:</strong> the bar is the chance to finish first and the line through it is the 90% range. The little bars show the whole spread of finishing places, 1st at the left; a team with one tall bar is predictable, and a flat shape means anything could happen. &ldquo;Wins&rdquo; shows the average, with the range that holds 90% of simulated seasons."
    : "<strong>What to look for:</strong> each column is the chance of getting through that round, from the earliest round to the final, with the title chance at the left. Numbers under each percentage are the 90% range. Compare how fast a team&rsquo;s chance falls from column to column: a favorite loses ground every round, because it has to keep winning.";
}

// ---------- start-up ----------
async function init() {
  try {
    const [teamInfo, modelInfo] = await Promise.all([api("/team-info"), api("/model-info").catch(() => null)]);
    state.teams = teamInfo.teams;
    state.byName = Object.fromEntries(teamInfo.teams.map((t) => [t.team, t]));
    state.conferences = teamInfo.conferences;
    el.list.replaceChildren(...state.teams.map((t) => el_("option", { value: t.team })));
    const names = Object.keys(state.conferences);
    el.conf.replaceChildren(el_("option", { value: "" }, "Choose a conference"),
      ...names.map((c) => el_("option", { value: c }, `${c} (${state.conferences[c].length})`)));
    const season = modelInfo && modelInfo.season_context;
    if (season) {
      state.seasonContext = season;
      document.querySelectorAll(".season-label").forEach((n) => { n.textContent = seasonLabel(season); });
    }
    if (modelInfo && modelInfo.data) {
      $("data-line").textContent = `Match data: ${modelInfo.data.source_repo}, commit ${String(modelInfo.data.commit_sha).slice(0, 7)}.`;
    }
    setupStyles();
    const start = names.includes("Big Ten") ? "Big Ten" : names[0];
    el.conf.value = start;
    setFormat("round_robin");
    state.fields.round_robin = [...state.conferences[start]];
    renderField();
    setStatus("");
    run();
  } catch (err) {
    setStatus(err.message || "Could not reach the server.", { error: true, retry: init });
  }
}

// Fill the field from teams of one playing style (the best-rated first), or a mix of all four.
function setupStyles() {
  const sel = $("style-select");
  const styles = new Map();
  for (const t of state.teams) if (t.style) styles.set(t.style.key, t.style.name);
  if (!styles.size) { sel.closest(".pick").hidden = true; return; }
  sel.replaceChildren(el_("option", { value: "" }, "Choose a style"),
    ...[...styles].sort((a, b) => a[1].localeCompare(b[1])).map(([k, n]) => el_("option", { value: k }, n)),
    el_("option", { value: "mix" }, "A mix of all four"));
  $("style-help").hidden = false;
}
function fillByStyle(value) {
  if (!value) return;
  const [, max] = LIMITS[state.format];
  const of = (k) => state.teams.filter((t) => t.style && t.style.key === k);  // already best-rated first
  let chosen;
  if (value === "mix") {
    const keys = [...new Set(state.teams.filter((t) => t.style).map((t) => t.style.key))];
    chosen = keys.flatMap((k) => of(k).slice(0, 6));
  } else chosen = of(value).slice(0, max);
  el.conf.value = "";
  let names = chosen.map((t) => t.team);
  if (state.format === "bracket") names = byRating(names);
  setField(names.slice(0, max));
  $("style-select").value = value;
}
$("style-select").addEventListener("change", (e) => fillByStyle(e.target.value));

document.querySelectorAll('input[name="format"]').forEach((r) =>
  r.addEventListener("change", () => { if (r.checked) setFormat(r.value); }));
document.querySelectorAll('input[name="model-choice"]').forEach((r) =>
  r.addEventListener("change", () => { if (r.checked) { state.model = r.value; render(); } }));
el.conf.addEventListener("change", () => {
  if (el.conf.value) { setField(state.conferences[el.conf.value]); if (state.format === "bracket") setField(byRating(field())); }
});
el.addBtn.addEventListener("click", addTeam);
el.add.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); addTeam(); } });
el.quick.querySelectorAll("[data-top]").forEach((b) =>
  b.addEventListener("click", () => { el.conf.value = ""; setField(state.teams.slice(0, Number(b.dataset.top)).map((t) => t.team)); }));
$("by-rating").addEventListener("click", () => setField(byRating(field())));
$("show-all").addEventListener("click", () => { state.showAll = !state.showAll; render(); });
el.run.addEventListener("click", run);

init();
