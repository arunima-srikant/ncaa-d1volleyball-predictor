import json

import numpy as np
import pandas as pd
import pytest

from vbpredict import rally_eval as ev
from vbpredict import replays
from vbpredict.rally import Rules, sigmoid

RULES = Rules(serve_effect=-0.3, spread=0.1)


def simulate_match(rng, home, away, theta, cid, date="12/01/2025"):
    """Play one match rally by rally under the model's own rules and return pbp-style rally rows."""
    rows, sets_h, sets_a, k = [], 0, 0, 1
    home_first = bool(rng.random() < 0.5)
    first = home_first
    while sets_h < 3 and sets_a < 3:
        target = 15 if k == 5 else 25
        h = a = 0
        serving_home = first if k < 5 else bool(rng.random() < 0.5)
        while True:
            p_home = sigmoid(theta + RULES.serve_effect * (1 if serving_home else -1))
            home_scored = rng.random() < p_home
            rows.append([cid, date, k, away, home, a, h, int(serving_home), int(home_scored)])
            h, a = h + home_scored, a + (not home_scored)
            serving_home = home_scored
            if max(h, a) >= target and abs(h - a) >= 2:
                break
        sets_h, sets_a = sets_h + (h > a), sets_a + (a > h)
        first = not first
        k += 1
    return rows


@pytest.fixture(scope="module")
def world():
    rng = np.random.default_rng(11)
    rows, preds = [], []
    for i in range(500):
        pre = rng.uniform(-1.2, 1.2)  # what the pre-match model thought (log-odds)
        theta = pre + rng.normal(0, 0.1)  # the truth differs a little
        home, away, date = f"H{i}", f"A{i}", "12/01/2025"
        rows += simulate_match(rng, home, away, theta, str(i), date)
        p = float(sigmoid(pre))
        preds.append({"match_key": f"{home}_{away}_{date}", "p_logreg": p, "p_xgboost": p, "win": 0})
    frame = pd.DataFrame(rows, columns=["contestid", "date", "set", "away", "home", "a", "h", "server_home", "point_home"])
    frame["year"] = 2025
    r = ev.prepare(frame)
    preds = pd.DataFrame(preds)
    last = r.groupby(["mid", "set"]).tail(1)
    home_won = (last.groupby("mid")["point_home"].sum() >= 3).astype(int)
    key = r.groupby("mid").agg(h=("home", "first"), a=("away", "first"), d=("date", "first"))
    outcome = {f"{row.h}_{row.a}_{row.d}": int(home_won[mid]) for mid, row in key.iterrows()}
    preds["win"] = preds["match_key"].map(outcome)
    return r, preds


def test_match_table_keeps_complete_matches_with_predictions(world):
    r, preds = world
    m = ev.match_table(r, preds)
    assert len(m) == 500 and set(m["home_won"]) <= {0, 1}
    assert ((m["sets_h"] == 3) ^ (m["sets_a"] == 3)).all()


def test_backtest_beats_pre_match_odds_and_is_calibrated(world):
    r, preds = world
    m = ev.match_table(r, preds)
    rows, rally_ll = ev.backtest(r, m, RULES, spreads=(0.0, 0.1))
    s = ev.summarize(rows, 0.1, rally_ll)
    assert s["log_loss_tracker"] < s["log_loss_before_match"] - 0.1  # following the score helps a lot
    for row in s["calibration_match"]:
        if row["n"] > 15000:  # states from the same match move together, so only judge the big groups
            assert abs(row["predicted"] - row["actual"]) < 0.08
    assert len(s["by_progress"]) == 5
    assert s["by_progress"][-1]["tracker"] < s["by_progress"][0]["tracker"]  # more certain later on


def test_momentum_check_shows_no_extra_streak_effect(world):
    r, _ = world
    rows = ev.momentum_check(r, RULES)
    assert rows[0]["serves_in_a_row"] == 1 and len(rows) == 6
    for row in rows:
        if row["n"] > 3000:
            assert abs(row["observed"] - row["predicted"]) < 0.03


def tournament_dict(r, pairs):
    matches = [{"round": 1, "date": "2025-12-01", "winner": w, "loser": l, "score": "3-0", "location": "Home",
                "p": {"blend": 0.7}, "estimated": False} for w, l in pairs]
    return {"seasons": [{"season": "2025-2026", "matches": matches}]}


def test_replays_trace_ends_at_the_result_and_marks_key_moments(world):
    r, _ = world
    first = r.groupby("mid").agg(h=("home", "first"), a=("away", "first")).iloc[:3]
    t = tournament_dict(r, [(row.h, row.a) for row in first.itertuples()])
    extract = r[["contestid", "date", "set", "away", "home", "a", "h", "server_home", "point_home"]]
    out = replays.build_replays(extract, t, RULES)
    assert len(out) == 3
    for m in out:
        assert m["p"][-1] in (0.0, 1.0) and len(m["p"]) == len(m["rallies"]["a"]) + 1
        assert all(0 <= x <= 1 for x in m["p"]) and len(m["key_moments"]) == 5
        assert m["winner"] in (m["a"], m["b"]) and m["a"] in (first.h.tolist() + first.a.tolist())
        assert max(int(x) for x in m["sets"].split("-")) == 3
        last = m["set_scores"][-1]
        assert max(last["a"], last["b"]) >= 15
        json.dumps(m)


def test_tournament_table_skips_matches_with_estimated_teams():
    t = {"seasons": [{"season": "s", "matches": [
        {"round": 1, "date": "2025-12-01", "winner": "A", "loser": "B", "score": "3-0", "location": "Home", "p": {"blend": .6}, "estimated": True},
        {"round": 1, "date": "2025-12-01", "winner": "C", "loser": "D", "score": "3-0", "location": "Home", "p": {"blend": .6}, "estimated": False}]}]}
    assert list(replays.tournament_table(t)["winner"]) == ["C"]
