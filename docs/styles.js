"use strict";

// The team styles page. Everything comes from data/styles.json,
// written by `python -m vbpredict.styles`.

const $ = (id) => document.getElementById(id);
const state = { data: null, mode: "fair" };

function node(tag, attrs = {}, text) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (text !== undefined) n.textContent = text;
  return n;
}
const norm = (t) => t.toLowerCase().normalize("NFKD").replace(/[^a-z0-9]/g, "");
const seasonLabel = (s) => { const [a, b] = s.split("-"); return `${a}\u2013${String(b).slice(-2)}`; };
const pts = (x) => `${x >= 0 ? "+" : "\u2212"}${Math.abs(x * 100).toFixed(1)}`;

// ---------- the four style cards ----------
function renderCards() {
  const d = state.data;
  $("style-cards").replaceChildren(...d.styles.map((s) => {
    const c = node("article", { class: "style-card" });
    c.append(node("h3", {}, s.name), node("p", {}, s.summary));
    const meta = node("p", { class: "note" });
    meta.textContent = `${s.teams} teams. Average rating ${Math.round(s.average_rating)}. For example: ${s.examples.join(", ")}.`;
    c.append(meta);
    return c;
  }));
  const sc = d.scales;
  $("four-intro").textContent =
    `Every team is placed on two scales. Rally length is measured by ${sc.rally.toLowerCase()}: more of both means longer rallies. ` +
    `Serve aggression is measured by ${sc.serve.toLowerCase()}: a team that serves hard scores more aces and also misses more. ` +
    "Each team is compared with the other teams of the same season, so \u201clong\u201d means longer than most teams that year. " +
    "Crossing the two scales gives four styles.";
}

// ---------- team lookup ----------
const STAT_FORMAT = {
  attacks: (v) => v.toFixed(1), kill_rate: (v) => `${(v * 100).toFixed(1)}%`, error_rate: (v) => `${(v * 100).toFixed(1)}%`,
  blocks: (v) => v.toFixed(2), digs: (v) => v.toFixed(1), aces: (v) => v.toFixed(2), serve_err: (v) => v.toFixed(2),
};

function showTeam(name) {
  const d = state.data, t = d.teams[name];
  const style = d.styles.find((s) => s.key === t.style);
  $("team-card").hidden = false;
  $("team-title").textContent = `${name}: ${style.name.toLowerCase()}`;
  $("team-text").textContent = `${style.summary} Measured over ${t.matches} matches in ${seasonLabel(t.season)}.`;
  $("team-border").textContent = t.borderline
    ? "This team is close to the dividing line on at least one scale, so a small change in how it plays could put it in a neighboring style."
    : "";
  const rows = Object.entries(d.profile).map(([key, label]) => {
    const v = t.profile[key];
    const row = node("div", { class: "pbar" });
    const track = node("div", { class: "ptrack", role: "img", "aria-label": `${label}: higher than ${Math.round(v)}% of teams` });
    const fill = node("div", { class: "pfill" }); fill.style.width = `${Math.max(1, v)}%`;
    track.append(fill);
    row.append(node("span", { class: "plabel" }, label), track, node("span", { class: "pval" }, `${Math.round(v)}%`));
    return row;
  });
  $("profile").replaceChildren(...rows);
  $("team-stats").tBodies[0].replaceChildren(...Object.entries(d.stat_labels).map(([k, label]) => {
    const tr = node("tr");
    const th = node("th", { scope: "row", class: "left" }, label);
    tr.append(th, node("td", {}, STAT_FORMAT[k](t.stats[k])), node("td", {}, STAT_FORMAT[k](d.league[k])));
    return tr;
  }));
}

function lookup() {
  const text = $("team-input").value.trim();
  if (!text) { $("team-card").hidden = true; $("team-status").textContent = ""; return; }
  const names = Object.keys(state.data.teams);
  const hit = names.find((n) => norm(n) === norm(text)) || names.find((n) => norm(n).startsWith(norm(text)) && norm(text).length >= 4);
  if (hit) { $("team-status").textContent = ""; showTeam(hit); }
  else { $("team-card").hidden = true; $("team-status").textContent = `No team called \u201c${text}\u201d has a style yet. Pick one from the list.`; }
}

// ---------- the matchup table ----------
function renderMatrix() {
  const d = state.data;
  const m = state.mode === "fair" ? d.matchups : d.matchups_same_season;
  const keys = d.styles.map((s) => s.key);
  const name = Object.fromEntries(d.styles.map((s) => [s.key, s.name]));
  const cell = (r, c) => m.cells.find((x) => x.row === r && x.col === c);
  const head = node("tr");
  head.append(node("th", { scope: "col", class: "left" }, "Style of the team \u2193 against \u2192"),
    ...keys.map((k) => node("th", { scope: "col" }, name[k])));
  $("matrix").tHead.replaceChildren(head);
  $("matrix").tBodies[0].replaceChildren(...keys.map((r) => {
    const tr = node("tr");
    tr.append(node("th", { scope: "row", class: "left" }, name[r]));
    for (const c of keys) {
      const x = cell(r, c);
      const td = node("td", { "data-label": `Against ${name[c].toLowerCase()}` });
      if (!x || x.actual === null) td.append(node("span", { class: "rng block" }, "Same style"));
      else {
        const big = Math.abs(x.gap) > 2 * x.se;
        if (big) td.classList.add("flag");
        td.append(node("span", { class: "big" }, `${Math.round(x.actual * 100)}%`),
          node("span", { class: "rng block" }, `ratings predicted ${Math.round(x.expected * 100)}%`),
          node("span", { class: "rng block" }, `${pts(x.gap)} points${big ? ", clear gap" : ""}`),
          node("span", { class: "rng block" }, `${x.n.toLocaleString("en-US")} matches`));
      }
      tr.append(td);
    }
    return tr;
  }));
  $("matrix-caption").textContent = "How often each style beat each other style, next to what ratings alone predicted";
  const real = m.cells.filter((x) => x.actual !== null);
  const worst = real.reduce((a, b) => (Math.abs(b.gap) > Math.abs(a.gap) ? b : a));
  const clear = real.filter((x) => Math.abs(x.gap) > 2 * x.se).length / 2;  // each pair appears twice
  $("match-headline").textContent = state.mode === "fair"
    ? `Across ${m.matches.toLocaleString("en-US")} matches, no style does meaningfully better or worse than its ratings predict. The largest gap is ${Math.abs(worst.gap * 100).toFixed(1)} percentage points.`
    : `Measured this way, ${clear === 1 ? "one pairing looks" : `${clear} pairings look`} special: the largest gap is ${Math.abs(worst.gap * 100).toFixed(1)} percentage points (${name[worst.row]} against ${name[worst.col]}).`;
  $("matrix-read").textContent =
    "Read a row as: \u201cWhen a team of this style plays a team of the column\u2019s style, it wins this share of matches.\u201d " +
    "The line underneath says what the two teams\u2019 ratings alone would have predicted. A gap of a point or two is well within chance. A cell is marked as a clear gap only when it is more than two standard errors away from the prediction, the usual yardstick for \u201cunlikely to be luck\u201d.";
  $("match-trap").textContent = state.mode === "fair"
    ? "In this fair version, each team\u2019s style comes from the season before the match was played, so nothing about the match itself can leak into its label. Style adds nothing that the ratings had not already captured."
    : "This version looks exciting, but it is a trap. A team\u2019s style is measured over a whole season, including the very matches being judged. Winning teams get more kills and aces and fewer errors, so a team that won a lot gets labelled by the way it won. The gaps come from the labelling, not from style helping. Switch back to the fair test to see the real picture.";
}

// ---------- start ----------
async function init() {
  try {
    const res = await fetch("data/styles.json", { cache: "no-cache" });
    if (!res.ok) throw new Error("not found");
    state.data = await res.json();
  } catch (err) {
    $("style-cards").replaceChildren(node("p", { class: "note" },
      "The style data could not be loaded. It is created by running python -m vbpredict.styles and exported with python -m vbpredict.export."));
    return;
  }
  const names = Object.keys(state.data.teams).sort();
  $("team-list").replaceChildren(...names.map((n) => node("option", { value: n })));
  renderCards();
  renderMatrix();
  const start = names.includes("Nebraska") ? "Nebraska" : names[0];
  $("team-input").value = start;
  lookup();
}

$("team-input").addEventListener("input", lookup);
document.querySelectorAll('input[name="match-choice"]').forEach((r) =>
  r.addEventListener("change", () => { if (r.checked) { state.mode = r.value; renderMatrix(); } }));
init();
