import numpy as np
import pandas as pd
import pytest

from vbpredict import simulate as S
from vbpredict import tournament as T

TAG = "2024 NCAA Division I Women's Volleyball Championship"
DATES = ["2024-12-05", "2024-12-06", "2024-12-12", "2024-12-14", "2024-12-19", "2024-12-22"]


def team(i):
    return f"Team{i:02d}"


def synthetic_raw(upsets=()):
    """A full 64-team bracket as raw rows (two per match). The lower-numbered team
    wins unless the pair is in `upsets`. Slot 4p of each pod hosts rounds one and two."""
    rows = []

    def add(a, b, date, round_no, loc):
        """a beats b (unless upset)."""
        if (a, b) in upsets:
            a, b = b, a
        if loc == "Home":  # the lower-numbered slot of the pod hosts
            host, guest = (a, b) if a % 4 == 0 else (b, a)
            tag = {host: f"{team(guest)} {TAG}", guest: f"@{team(host)} {TAG}"}
        elif loc == "Neutral":
            tag = {a: f"{team(b)} @Somewhere, ST ({TAG})", b: f"{team(a)} @Somewhere, ST ({TAG})"}
        for t, o in ((a, b), (b, a)):
            win = t == a
            rows.append({"Season": "2024-2025", "Date": pd.Timestamp(date).strftime("%m/%d/%Y"),
                         "Team": team(t), "Opponent": tag[t], "Result": "W 3-1" if win else "L 1-3"})
        return a

    alive = list(range(64))
    for rnd in range(6):
        nxt = []
        for j in range(0, len(alive), 2):
            a, b = alive[j], alive[j + 1]
            lo, hi = min(a, b), max(a, b)
            if rnd == 0:
                loc = "Home" if (lo // 1) % 4 in (0,) and hi == lo + 1 else "Neutral"
            elif rnd == 1:
                loc = "Home" if min(a, b) % 4 == 0 else "Neutral"
            else:
                loc = "Neutral"
            nxt.append(add(lo, hi, DATES[rnd], rnd + 1, loc))
        alive = nxt
    return pd.DataFrame(rows)


def test_opponent_names_are_cleaned():
    assert T.clean_tournament_opponent("@#2 Wisconsin 2024 NCAA Division I Women's Volleyball Championship") == "Wisconsin"
    assert T.clean_tournament_opponent("#2 UCLA @Lexington, KY (NCAA Division I Volleyball Championship)") == "UCLA"
    assert T.clean_tournament_opponent("St. John's (NY) 2022 NCAA DI Volleyball Championship") == "St. John's (NY)"
    assert T.clean_tournament_opponent("Fresno St. 2023 Division I Women's Volleyball Championship") == "Fresno St."


def test_matches_are_built_once_with_scores_and_locations():
    m = T.tournament_matches(synthetic_raw())
    assert len(m) == 63 and set(m["season"]) == {"2024-2025"}
    first = m.iloc[0]
    assert first["score"] == "3-1" and first["winner_location"] in ("Home", "Neutral")
    assert (m["winner"].map(lambda t: int(t[4:])) < m["loser"].map(lambda t: int(t[4:]))).all()


def test_other_postseason_events_are_ignored():
    raw = synthetic_raw()
    extra = pd.DataFrame([{"Season": "2024-2025", "Date": "12/01/2024", "Team": "Team01",
                           "Opponent": "Team02 2024 National Invitational Volleyball Championship",
                           "Result": "W 3-0"},
                          {"Season": "2024-2025", "Date": "11/20/2024", "Team": "Team01",
                           "Opponent": "Team02", "Result": "W 3-0"}])
    assert len(T.tournament_matches(pd.concat([raw, extra]))) == 63


def test_a_match_seen_from_one_side_only_still_counts():
    raw = synthetic_raw().iloc[1:]  # drop one side of the first match
    assert len(T.tournament_matches(raw)) == 63


def test_bracket_is_rebuilt_from_the_results():
    b = T.build_bracket(T.tournament_matches(synthetic_raw()))
    assert sorted(b.slots) == [team(i) for i in range(64)]
    # neighbours meet in round one, and pods of four are contiguous
    first_round = b.matches[b.matches["round"] == 1]
    pairs = {frozenset(p) for p in zip(b.slots[0::2], b.slots[1::2])}
    assert {frozenset((r.winner, r.loser)) for r in first_round.itertuples()} == pairs
    assert b.rounds_won[team(0)] == 6 and b.rounds_won[team(63)] == 0
    assert sum(b.rounds_won.values()) == 63
    assert b.pod_hosts == [team(4 * p) for p in range(16)]


def test_upsets_do_not_break_the_reconstruction():
    b = T.build_bracket(T.tournament_matches(synthetic_raw(upsets={(0, 1), (2, 3)})))
    assert b.rounds_won[team(1)] >= 1 and b.rounds_won[team(0)] == 0
    assert sorted(b.slots) == [team(i) for i in range(64)]


def test_incomplete_brackets_are_rejected():
    m = T.tournament_matches(synthetic_raw())
    with pytest.raises(ValueError, match="63"):
        T.build_bracket(m.iloc[:-1])
    bad = m.copy()
    bad.loc[bad.index[-1], "loser"] = "Somebody Else"
    with pytest.raises(ValueError):
        T.build_bracket(bad)


# --- the engine's host support ---------------------------------------------------------
def test_bracket_slots_follow_the_given_order_and_hosts_help():
    n = 8
    even = np.full((n, n), 0.5)
    home = np.full((n, n), 0.7)  # whoever hosts wins 70%
    plain = S.simulate_bracket(even, list(range(n)), 0.0, np.random.default_rng(0), replicates=30, sims=400,
                               slots=np.arange(n))
    assert [r["reach"][0]["p"] for r in plain["teams"]] == pytest.approx([0.5] * n, abs=0.06)
    hosts = np.array([0, 4])  # teams 0 and 4 host their groups of four
    hosted = S.simulate_bracket(even, list(range(n)), 0.0, np.random.default_rng(0), replicates=30, sims=400,
                                slots=np.arange(n), hosts=hosts, home_win=home)
    assert hosted["teams"][0]["reach"][0]["p"] == pytest.approx(0.7, abs=0.06)
    assert hosted["teams"][1]["reach"][0]["p"] == pytest.approx(0.3, abs=0.06)
    assert hosted["teams"][0]["reach"][-1]["p"] > plain["teams"][0]["reach"][-1]["p"] + 0.05
    assert sum(r["reach"][-1]["p"] for r in hosted["teams"]) == pytest.approx(1.0)


def test_hosts_need_home_odds_and_a_power_of_two():
    even = np.full((8, 8), 0.5)
    with pytest.raises(ValueError):
        S.simulate_bracket(even, list(range(8)), 0.0, np.random.default_rng(0), slots=np.arange(8),
                           hosts=np.array([0, 4]))
    with pytest.raises(ValueError):
        S.simulate_bracket(np.full((6, 6), 0.5), list(range(6)), 0.0, np.random.default_rng(0), slots=np.arange(6))


# --- scoring -----------------------------------------------------------------------------
def test_scores_of_known_probabilities():
    s = T._scores(np.array([0.8, 0.8, 0.4]))
    assert s["accuracy"] == pytest.approx(2 / 3)
    assert s["brier"] == pytest.approx((0.04 + 0.04 + 0.36) / 3)
    assert s["log_loss"] == pytest.approx(-(2 * np.log(0.8) + np.log(0.4)) / 3)


def test_advancement_calibration_groups_by_predicted_chance():
    events = [(0.02, 0)] * 40 + [(0.02, 1)] * 0 + [(0.6, 1)] * 6 + [(0.6, 0)] * 4
    rows = T.calibration_of_advancement(events)
    assert rows[0]["predicted"] == pytest.approx(0.02) and rows[0]["actual"] == 0 and rows[0]["n"] == 40
    last = rows[-1]
    assert last["n"] == 10 and last["actual"] == pytest.approx(0.6)


def fake_season(name, champion_p):
    teams = [team(i) for i in range(64)]
    sim = {t: [{"p": 0.5 ** (k + 1) / 8 * (4 if i == 0 else 1), "low": 0, "high": 1} for k in range(6)]
           for i, t in enumerate(teams)}
    sim[team(0)][-1]["p"] = champion_p
    return {"season": name, "champion": team(0), "estimated_teams": [], "rounds_won": {t: (6 if i == 0 else 0) for i, t in enumerate(teams)},
            "simulation": {"blend": sim},
            "matches": [{"round": 1, "estimated": False, "p": {"logreg": 0.7, "xgboost": 0.6, "blend": 0.65}, "rating_edge": 20.0},
                        {"round": 2, "estimated": False, "p": {"logreg": 0.4, "xgboost": 0.45, "blend": 0.42}, "rating_edge": -5.0}]}


def test_summary_pools_tournaments_and_ranks_the_champion():
    s = T.summarize([fake_season("2023-2024", 0.3), fake_season("2024-2025", 0.1)])
    assert s["tournaments"] == 2 and s["matches"] == 4
    assert s["models"]["blend"]["accuracy"] == pytest.approx(0.5)
    assert s["favorite_by_rating"] == pytest.approx(0.5)
    assert [c["rank"] for c in s["champions"]] == [1, 1]
    assert {r["round"] for r in s["by_round"]} == {1, 2}


def test_replay_needs_enough_earlier_seasons(tmp_path):
    from types import SimpleNamespace
    table = SimpleNamespace(frame=pd.DataFrame({"season": ["2023-2024", "2024-2025"]}))
    with pytest.raises(ValueError, match="earlier seasons"):
        T.fold_predictor(table, pd.DataFrame(), "2024-2025", pd.Timestamp("2024-12-01"), None)


def test_missing_teams_get_estimated_ratings_and_are_left_out_of_scores():
    state = pd.DataFrame({"conference": ["A"] * 20, "team_elo": np.linspace(1700, 1400, 20),
                          "ret_pts": 0.7, "ret_sets": 0.7, "ret_known": 1.0},
                         index=pd.Index([team(i) for i in range(20)], name="team"))
    slots = [team(i) for i in range(20)] + ["Ghost U"]
    out = T.with_estimated_teams(state, slots, ["Ghost U"])
    assert "Ghost U" in out.index and out.at["Ghost U", "conference"] == "Not in the data"
    assert out.at["Ghost U", "ret_known"] == 0.0
    assert 1400 < out.at["Ghost U", "team_elo"] < 1600  # in the lower part of the field
    s = fake_season("2024-2025", 0.2)
    s["matches"].append({"round": 1, "estimated": True, "p": {"logreg": 0.01, "xgboost": 0.01, "blend": 0.01}, "rating_edge": 0.0})
    assert T.summarize([s])["matches"] == 2
