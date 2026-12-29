"use strict";

// The win probability engine, a line-by-line mirror of src/vbpredict/rally.py.
// A test (tests/test_rally_js.py) runs both and checks they agree.
//
// Team A is the team the numbers are about. "Dial" = the strength dial: how much one team
// is favored in every rally, on the log-odds scale.

(function (root) {
  const TARGETS = [25, 15];
  const EXTRA = 30;
  const GRID = Array.from({ length: 61 }, (_, i) => Math.round((-3 + i * 0.1) * 1000) / 1000);
  const sigmoid = (z) => 1 / (1 + Math.exp(-z));

  function setValues(rules, target) {
    const m = target + EXTRA, n = GRID.length, side = m + 1;
    const idx = (i, a, b, s) => ((i * side + a) * side + b) * 2 + s;
    const v = new Float64Array(n * side * side * 2).fill(0.5);
    const done = (a, b) => (a >= target && a - b >= 2) ? 1 : (b >= target && b - a >= 2) ? 0 : -1;
    for (let i = 0; i < n; i++) {
      for (let a = 0; a <= m; a++) for (let b = 0; b <= m; b++) {
        const d = done(a, b);
        if (d >= 0) { v[idx(i, a, b, 0)] = d; v[idx(i, a, b, 1)] = d; }
      }
    }
    for (let i = 0; i < n; i++) {
      const pServe = sigmoid(GRID[i] + rules.serve_effect);
      const pReceive = sigmoid(GRID[i] - rules.serve_effect);
      for (let t = 2 * m - 1; t >= 0; t--) {
        for (let a = Math.max(0, t - m); a <= Math.min(m, t); a++) {
          const b = t - a;
          if (a >= m || b >= m || done(a, b) >= 0) continue;
          const win = v[idx(i, a + 1, b, 1)], lose = v[idx(i, a, b + 1, 0)];
          v[idx(i, a, b, 1)] = pServe * win + (1 - pServe) * lose;
          v[idx(i, a, b, 0)] = pReceive * win + (1 - pReceive) * lose;
        }
      }
    }
    return { v, side, idx };
  }

  function createEngine(rules) {
    const n = GRID.length;
    const sets = { 25: setValues(rules, 25), 15: setValues(rules, 15) };
    const at = (target, i, a, b, s) => sets[target].v[sets[target].idx(i, a, b, s)];
    // w[i][sa][sb][first]: chance A wins the match from sets sa-sb, with `first` serving first in the next set
    const w = Array.from({ length: n }, () => Array.from({ length: 4 }, () => Array.from({ length: 4 }, () => [0, 0])));
    for (let i = 0; i < n; i++) {
      const s15 = (at(15, i, 0, 0, 0) + at(15, i, 0, 0, 1)) / 2;
      for (let sa = 3; sa >= 0; sa--) for (let sb = 3; sb >= 0; sb--) {
        if (sa === 3 || sb === 3) { w[i][sa][sb] = sa === 3 ? [1, 1] : [0, 0]; continue; }
        const k = sa + sb + 1;
        for (const first of [0, 1]) {
          const p = k === 5 ? s15 : at(25, i, 0, 0, first);
          w[i][sa][sb][first] = p * w[i][sa + 1][sb][1 - first] + (1 - p) * w[i][sa][sb + 1][1 - first];
        }
      }
    }
    const prematch = GRID.map((_, i) => (w[i][0][0][0] + w[i][0][0][1]) / 2);

    function dialFor(p) {
      p = Math.min(Math.max(p, prematch[0] + 1e-6), prematch[n - 1] - 1e-6);
      for (let i = 1; i < n; i++) if (prematch[i] >= p) {
        const f = (p - prematch[i - 1]) / (prematch[i] - prematch[i - 1]);
        return GRID[i - 1] + f * (GRID[i] - GRID[i - 1]);
      }
      return GRID[n - 1];
    }

    // state: sa, sb (sets won), a, b (points in this set), serving (1 if A serves), first (1 if A served first this set)
    function setWin(i, st) {
      const k = st.sa + st.sb + 1;
      return at(k === 5 ? 15 : 25, i, st.a, st.b, st.serving);
    }
    function matchWin(i, st) {
      const pw = setWin(i, st), nxt = 1 - st.first;
      const sa1 = Math.min(st.sa + 1, 3), sb1 = Math.min(st.sb + 1, 3);
      return pw * w[i][sa1][st.sb][nxt] + (1 - pw) * w[i][st.sa][sb1][nxt];
    }
    // Weights on the dial grid after the rallies so far. history: [{won, serving}, ...]
    function weights(theta0, history) {
      const logp = GRID.map((g) => -0.5 * ((g - theta0) / rules.spread) ** 2);
      for (let i = 0; i < n; i++) {
        for (const r of history) {
          const p = sigmoid(GRID[i] + rules.serve_effect * (r.serving ? 1 : -1));
          logp[i] += Math.log(r.won ? p : 1 - p);
        }
      }
      const mx = Math.max(...logp);
      const e = logp.map((x) => Math.exp(x - mx));
      const total = e.reduce((s, x) => s + x, 0);
      return e.map((x) => x / total);
    }
    function probabilities(theta0, history, st) {
      const wt = weights(theta0, history);
      let match = 0, set = 0;
      for (let i = 0; i < n; i++) { match += wt[i] * matchWin(i, st); set += wt[i] * setWin(i, st); }
      return { match, set };
    }
    return { dialFor, probabilities, prematch, grid: GRID, matchWin, setWin, weights };
  }

  const api = { createEngine, GRID };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.Rally = api;
})(typeof self !== "undefined" ? self : this);
