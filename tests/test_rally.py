import csv
import io

import numpy as np
import pandas as pd
import pytest

from vbpredict import pbp, rally
from vbpredict.rally import Engine, Rules, fit_rules, posterior, rally_loglik

RULES = Rules(serve_effect=-0.3, spread=0.1)


@pytest.fixture(scope="module")
def engine():
    return Engine(RULES)


def at_dial(engine, dial):
    return int(np.argmin(np.abs(engine.grid - dial)))


def test_equal_teams_are_a_coin_flip_before_serving_order_is_known(engine):
    assert engine.prematch[at_dial(engine, 0)] == pytest.approx(0.5, abs=1e-9)


def test_a_stronger_dial_always_helps_and_swapping_teams_mirrors_the_answer(engine):
    assert np.all(np.diff(engine.prematch) >= 0)  # flat only where the answer has saturated at 0 or 1
    middle = engine.prematch[(engine.grid > -1.5) & (engine.grid < 1.5)]
    assert np.all(np.diff(middle) > 0)
    mid = at_dial(engine, 0)
    for dial in (0.5, 1.2):
        i, j = at_dial(engine, dial), at_dial(engine, -dial)
        assert engine.prematch[i] + engine.prematch[j] == pytest.approx(1.0, abs=1e-9)
    assert mid == len(engine.grid) // 2


def test_dial_for_round_trips_the_pre_match_probability(engine):
    for p in (0.1, 0.35, 0.5, 0.8, 0.97):
        dial = engine.dial_for(p)
        i = np.searchsorted(engine.grid, dial)
        back = np.interp(dial, engine.grid, engine.prematch)
        assert back == pytest.approx(p, abs=2e-3) and i > 0


def test_set_rules_target_and_win_by_two(engine):
    v25, v15 = engine.v[25], engine.v[15]
    i = at_dial(engine, 0)
    assert v25[i, 25, 23, 0] == 1.0 and v25[i, 23, 25, 1] == 0.0  # 25-23 is a win; 25-24 is not over
    assert 0 < v25[i, 25, 24, 1] < 1 and 0 < v25[i, 24, 24, 0] < 1
    assert v15[i, 15, 13, 1] == 1.0 and 0 < v15[i, 15, 14, 1] < 1  # the fifth set stops at 15
    assert v25[i, 26, 24, 1] == 1.0  # the set can run past 25


def test_deuce_is_symmetric_for_equal_teams(engine):
    i = at_dial(engine, 0)
    v = engine.v[25]
    assert (v[i, 24, 24, 0] + v[i, 24, 24, 1]) / 2 == pytest.approx(0.5, abs=1e-6)


def test_match_ends_and_probabilities_stay_in_range(engine):
    st = dict(sa=2, sb=0, a=24, b=10, serving=1, first=1)
    p = engine.match_win(**st)
    assert np.all((p >= 0) & (p <= 1)) and p[at_dial(engine, 0)][0] > 0.99
    lost = engine.match_win(sa=0, sb=2, a=5, b=24, serving=0, first=0)
    assert lost[at_dial(engine, 0)][0] < 0.01


def test_leading_by_more_points_is_worth_more(engine):
    i = at_dial(engine, 0)
    probs = [engine.set_win(1, 1, a, 10, 1)[i, 0] for a in (10, 13, 16, 19)]
    assert probs == sorted(probs)


def test_serving_is_a_disadvantage_in_the_rules(engine):
    i = at_dial(engine, 0)
    assert engine.v[25][i, 0, 0, 1] < engine.v[25][i, 0, 0, 0]  # serving first costs a little


def test_evidence_moves_the_posterior_toward_the_team_that_wins():
    grid = Engine(RULES).grid
    won, serving = np.ones(12, bool), np.zeros(12, bool)  # team A wins twelve rallies on B's serve
    loglik = rally_loglik(grid, won, serving, RULES).sum(axis=1, keepdims=True)
    w = posterior(grid, 0.0, 0.1, loglik)[:, 0]
    assert w.sum() == pytest.approx(1.0) and (w * grid).sum() > 0.0
    flat = posterior(grid, 0.0, 0.1, np.zeros((len(grid), 1)))[:, 0]
    assert (flat * grid).sum() == pytest.approx(0.0, abs=1e-9)


def test_fit_rules_recovers_the_serving_effect_from_simulated_rallies():
    rng = np.random.default_rng(3)
    rows = []
    for mid in range(300):
        theta = rng.normal(0, 0.3)
        for _ in range(150):
            home_serves = rng.random() < 0.5
            p = rally.sigmoid(theta + (-0.3 if home_serves else 0.3))
            rows.append((mid, int(home_serves), int(rng.random() < p)))
    frame = pd.DataFrame(rows, columns=["mid", "server_home", "point_home"])
    assert fit_rules(frame).serve_effect == pytest.approx(-0.3, abs=0.05)


def test_rules_round_trip(tmp_path):
    path = tmp_path / "rules.json"
    rally.save_rules(RULES, {"note": "x"}, path)
    assert rally.load_rules(path) == RULES


# ---------- turning play-by-play into rallies ----------

HEADER = ["date", "contestid", "set", "away_team", "home_team", "score", "team", "event", "player", "description"]


def pbp_rows(plays):
    rows = [HEADER]
    for score, team, event in plays:
        rows.append(["08/29/2025", "9", "1", "Away U", "Home U", score, team, event, "", ""])
    return rows


def test_rallies_come_from_serves_and_score_changes():
    plays = [("0-0", "Away U", "Serve"), ("0-0", "Home U", "Reception"), ("0-1", "Home U", "Kill"),   # home wins on away serve
             ("0-1", "Home U", "Serve"), ("0-1", "Away U", "Dig"), ("1-1", "Away U", "Kill"),         # away wins on home serve
             ("1-1", "Away U", "Serve"), ("2-1", "Away U", "Ace")]                                    # away wins on own serve
    got = list(pbp.rallies_from_rows(pbp_rows(plays)))
    assert [r[5:] for r in got] == [[0, 0, 0, 1], [0, 1, 1, 0], [1, 1, 0, 0]]


def test_a_rally_with_an_unclear_score_is_skipped():
    plays = [("0-0", "Away U", "Serve"), ("3-0", "Away U", "Kill"), ("3-0", "Away U", "Serve"), ("4-0", "Away U", "Ace")]
    assert [r[5:] for r in pbp.rallies_from_rows(pbp_rows(plays))] == [[3, 0, 0, 0]]


def test_old_files_without_a_contest_id_still_work():
    header = [c for c in HEADER if c != "contestid"]
    rows = [header, ["08/29/2022", "1", "A", "H", "0-0", "A", "Serve", "", ""], ["08/29/2022", "1", "A", "H", "1-0", "A", "Ace", "", ""]]
    got = list(pbp.rallies_from_rows(rows))
    assert got and got[0][0] == "08/29/2022|A|H"


def test_duplicate_matches_are_dropped():
    rows = [["1", "d", 1, "A", "H", 0, 0, 0, 1], ["1", "d", 1, "A", "H", 0, 0, 0, 1], ["1", "d", 1, "A", "H", 0, 1, 1, 0]]
    frame = pbp.clean_rallies(pd.DataFrame(rows, columns=pbp.RALLY_COLUMNS), 2025)
    assert len(frame) == 2 and list(frame["tot"]) == [0, 1]
