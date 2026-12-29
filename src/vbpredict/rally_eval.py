"""Learn the rally rules from real play-by-play data and test the in-match win probabilities.

    python -m vbpredict.rally_eval

This is a one-time job (about 3 GB is streamed; each season is downloaded once and cached
as a small file). It writes docs/data/rally.json: the learned rules plus the evidence shown
on the Tracker page (how well the in-match probabilities matched what really happened).
Weekly retraining does not repeat it, because the rules of volleyball do not change.

The test is honest in two ways: the serving rule used for the test is learned from the
2021 season only, and the pre-match odds come from the walk-forward predictions that never
saw the match they predict.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from vbpredict.config import load_config
from vbpredict.pbp import FIRST_YEAR, load_rallies
from vbpredict.rally import Engine, Rules, fit_rules, posterior, rally_logit, rally_loglik, sigmoid

SPREADS = (0.0, 0.05, 0.1, 0.2, 0.3)
PROGRESS_BINS = (0, 0.25, 0.5, 0.75, 0.9, 1.0)
PROGRESS_NAMES = ("first 25% of the match", "25% to 50% through", "50% to 75% through", "75% to 90% through", "last 10% of the match")


def prepare(rallies: pd.DataFrame) -> pd.DataFrame:
    """Add a match id and the 'did the serving team win' flag; rows stay in play order."""
    r = rallies.copy()
    keys = ["year", "contestid", "date", "away", "home"]
    r["mid"] = r.groupby(keys).ngroup()
    r["tot"] = r["a"] + r["h"]
    r = r.sort_values(["mid", "set", "tot"], kind="stable").reset_index(drop=True)
    r["server_won"] = (r["server_home"] == r["point_home"]).astype(int)
    return r


def match_table(r: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    """One row per match that has a pre-match prediction and a complete result."""
    o = predictions.assign(p=(predictions["p_logreg"] + predictions["p_xgboost"]) / 2)
    o = o.drop_duplicates("match_key").set_index("match_key")
    m = r.groupby("mid").agg(key=("home", "first"), away=("away", "first"), date=("date", "first"), year=("year", "first"))
    m["key"] = m["key"] + "_" + m["away"] + "_" + m["date"]
    m["p"] = o["p"].reindex(m["key"]).to_numpy()
    m["home_won_data"] = o["win"].reindex(m["key"]).to_numpy()
    last = r.groupby(["mid", "set"]).tail(1)
    sets_h = last.groupby("mid")["point_home"].sum()
    sets_n = last.groupby("mid")["point_home"].count()
    m["sets_h"], m["sets_a"] = sets_h, sets_n - sets_h
    m = m.dropna(subset=["p", "home_won_data"])
    full = (m[["sets_h", "sets_a"]].max(axis=1) == 3) & ((m["sets_h"] > m["sets_a"]).astype(int) == m["home_won_data"])
    m = m[full].copy()
    m["home_won"] = (m["sets_h"] > m["sets_a"]).astype(int)
    return m


def match_states(g: pd.DataFrame) -> dict:
    """Everything the engine needs at each rally of one match (team A is the home team)."""
    st = g["set"].to_numpy()
    last = g.groupby("set")["point_home"].last()
    sa = np.zeros(len(g), int)
    sb = np.zeros(len(g), int)
    for s, home_took in last.items():
        later = st > s
        if home_took == 1:
            sa[later] += 1
        else:
            sb[later] += 1
    first = g.groupby("set")["server_home"].first().reindex(st).to_numpy().astype(int)
    return dict(sa=sa, sb=sb, a=g["h"].to_numpy(), b=g["a"].to_numpy(), srv=g["server_home"].to_numpy(),
                first=first, won=g["point_home"].to_numpy().astype(bool), set=st,
                set_won=last.reindex(st).to_numpy())


def backtest(r: pd.DataFrame, m: pd.DataFrame, rules: Rules, spreads=SPREADS) -> tuple[pd.DataFrame, dict]:
    """Win probabilities at every rally of every match, for each way of treating the strength dial.

    Returns (rows, rally_loglik per spread): the second is how well each spread predicts the next rally."""
    eng = Engine(rules)
    grid = eng.grid
    out, ll_sum, n_rallies = [], {s: 0.0 for s in spreads}, 0
    for mid, g in r[r["mid"].isin(m.index)].groupby("mid", sort=False):
        p0 = float(m.at[mid, "p"])
        th0 = eng.dial_for(p0)
        s = match_states(g)
        srv = s["srv"].astype(bool)
        ll = rally_loglik(grid, s["won"], srv, rules)
        before = np.cumsum(ll, axis=1) - ll  # evidence seen before each rally
        match_win = eng.match_win(s["sa"], s["sb"], s["a"], s["b"], s["srv"], s["first"])
        set_win = eng.set_win(s["sa"], s["sb"], s["a"], s["b"], s["srv"])
        frame = {"mid": mid, "progress": np.arange(len(g)) / len(g), "set": s["set"], "p0": p0,
                 "home_won": int(m.at[mid, "home_won"]), "set_home_won": s["set_won"]}
        nxt = sigmoid(rally_logit(grid[:, None], srv[None, :], rules))
        for sp in spreads:
            w = posterior(grid, th0, sp, before)
            frame[f"p_{sp}"] = (w * match_win).sum(axis=0)
            frame[f"set_{sp}"] = (w * set_win).sum(axis=0)
            pr = (w * nxt).sum(axis=0)
            ll_sum[sp] += float(np.where(s["won"], np.log(pr), np.log(1 - pr)).sum())
        out.append(pd.DataFrame(frame))
        n_rallies += len(g)
    return pd.concat(out, ignore_index=True), {sp: v / n_rallies for sp, v in ll_sum.items()}


def _logloss(p, y):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return float(np.mean(-(y * np.log(p) + (1 - y) * np.log(1 - p))))


def _calibration(pred, actual, edges):
    cut = pd.cut(pred, edges, include_lowest=True)
    t = pd.DataFrame({"pred": pred, "actual": actual}).groupby(cut, observed=True).agg(
        predicted=("pred", "mean"), actual=("actual", "mean"), n=("pred", "size"))
    return [{"low": float(i.left), "high": float(i.right), "predicted": round(float(row.predicted), 4),
             "actual": round(float(row.actual), 4), "n": int(row.n)} for i, row in t.iterrows()]


def summarize(rows: pd.DataFrame, spread: float, rally_ll: dict) -> dict:
    """The tables behind the Tracker page's 'does it work?' section."""
    col, y = f"p_{spread}", rows["home_won"].to_numpy()
    cut = pd.cut(rows["progress"], PROGRESS_BINS, include_lowest=True)
    by_progress = []
    for (interval, g), name in zip(rows.groupby(cut, observed=True), PROGRESS_NAMES):
        by_progress.append({"stage": name, "before_match": round(_logloss(g["p0"], g["home_won"]), 4),
                            "tracker": round(_logloss(g[col], g["home_won"]), 4),
                            "accuracy": round(float(((g[col] > 0.5) == g["home_won"]).mean()), 4)})
    decider = rows[rows["set"] == 5]
    edges = [0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0]
    return {
        "matches": int(rows["mid"].nunique()), "states": int(len(rows)), "spread": spread,
        "log_loss_before_match": round(_logloss(rows["p0"], y), 4),
        "log_loss_tracker": round(_logloss(rows[col], y), 4),
        "by_progress": by_progress,
        "calibration_match": _calibration(rows[col].to_numpy(), y, np.linspace(0, 1, 11)),
        "calibration_decider": _calibration(decider[col].to_numpy(), decider["home_won"].to_numpy(), edges),
        "calibration_set": _calibration(rows[f"set_{spread}"].to_numpy(), rows["set_home_won"].to_numpy(), np.linspace(0, 1, 11)),
        "decider_states": int(len(decider)),
        "spread_choice": [{"spread": sp, "log_loss_next_rally": round(v, 5)} for sp, v in rally_ll.items()],
    }


def momentum_check(r: pd.DataFrame, rules: Rules) -> list[dict]:
    """Does 'momentum' exist? Compare the serving team's real win rate, by how long it has held
    the serve, with what a plain fixed-strength model predicts for the same rallies."""
    mid = r["mid"].to_numpy()
    n = int(mid.max()) + 1
    y = r["point_home"].to_numpy(float)
    sign = np.where(r["server_home"].to_numpy() == 1, 1.0, -1.0)
    th = np.zeros(n)
    for _ in range(8):  # each match's own strength, fitted on that match's rallies
        p = sigmoid(th[mid] + rules.serve_effect * sign)
        th = np.clip(th + np.clip(np.bincount(mid, y - p, n) / (np.bincount(mid, p * (1 - p), n) + 1e-9), -2, 2), -4, 4)
    p_home = sigmoid(th[mid] + rules.serve_effect * sign)
    p_srv = np.where(r["server_home"].to_numpy() == 1, p_home, 1 - p_home)
    new_run = (r["server_home"] != r["server_home"].shift()) | (r["mid"] != r["mid"].shift()) | (r["set"] != r["set"].shift())
    pos = r.groupby(new_run.cumsum()).cumcount().clip(upper=5).to_numpy()
    t = pd.DataFrame({"pos": pos, "obs": r["server_won"].to_numpy(), "pred": p_srv}).groupby("pos").agg(
        observed=("obs", "mean"), predicted=("pred", "mean"), n=("obs", "size"))
    return [{"serves_in_a_row": int(i) + 1, "observed": round(float(x.observed), 4),
             "predicted": round(float(x.predicted), 4), "n": int(x.n)} for i, x in t.iterrows()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--cache", default="data/raw/pbp")
    ap.add_argument("--predictions", default="artifacts/oof_predictions.csv")
    ap.add_argument("--out", default="docs/data/rally.json")
    ap.add_argument("--last-year", type=int, default=2025)
    args = ap.parse_args()
    cfg = load_config(args.config)

    raw = load_rallies(range(FIRST_YEAR, args.last_year + 1), cfg, Path(args.cache))
    r = prepare(raw)
    print(f"{len(r):,} rallies in {r['mid'].nunique():,} matches")

    early = r[r["year"] == FIRST_YEAR].copy()
    early["mid"] = early.groupby("mid").ngroup()
    test_rules = fit_rules(early)  # the test only uses what was known before the test seasons
    final = fit_rules(r)
    print(f"serving effect: learned on {FIRST_YEAR} alone {test_rules.serve_effect:.3f}, on everything {final.serve_effect:.3f}")

    preds = pd.read_csv(args.predictions)
    m = match_table(r[r["year"] >= 2022], preds)
    print(f"{len(m):,} matches have a pre-match prediction and a complete result")
    rows, rally_ll = backtest(r, m, test_rules)
    spread = min(rally_ll, key=lambda s: -rally_ll[s] if s > 0 else 1e9)  # best of the non-zero choices
    summary = summarize(rows, spread, rally_ll)
    summary["log_loss_fixed_strength"] = round(_logloss(rows["p_0.0"], rows["home_won"]), 4)
    print(json.dumps({k: v for k, v in summary.items() if not k.startswith("calibration")}, indent=1)[:1500])

    serve_rate = float(r["server_won"].mean())
    out = {
        "rules": Rules(serve_effect=final.serve_effect, spread=spread).to_dict(),
        "data": {"seasons": [FIRST_YEAR, args.last_year], "rallies": int(len(r)), "matches": int(r["mid"].nunique()),
                 "server_wins_rally": round(serve_rate, 4)},
        "momentum": momentum_check(r, final),
        "backtest": summary,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
