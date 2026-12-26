import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from vbpredict import simulate as S
from vbpredict.api import create_app
from vbpredict.export import BUNDLE_FILES, export_bundle
from vbpredict.serving import assemble_features

from test_predictor import predictor  # noqa: F401  (fixture)


def rng(seed=0):
    return np.random.default_rng(seed)


def even(n):
    m = np.full((n, n), 0.5)
    return m


# --- batch features and the pairwise table must equal the one-at-a-time path ------
@pytest.mark.parametrize("location", ["Home", "Away", "Neutral"])
def test_batch_features_equal_row_by_row_features(predictor, location):  # noqa: F811
    from vbpredict.serving import assemble_many
    names = predictor.teams[:6]
    a = [x for x in names for y in names if x != y]
    b = [y for x in names for y in names if x != y]
    many = assemble_many(predictor.state, a, b, predictor._h2h, location, predictor.location_columns)
    for k in (0, 7, 19, len(a) - 1):
        one = assemble_features(predictor.state.loc[a[k]], predictor.state.loc[b[k]], a[k], b[k],
                                predictor._h2h, location, predictor.location_columns)
        for name, value in one.items():
            expected = np.float64(value)
            got = many.loc[k, name]
            assert (np.isnan(expected) and np.isnan(got)) or got == pytest.approx(expected), name


@pytest.mark.parametrize("location", ["Home", "Neutral"])
def test_pair_matrix_equals_predict(predictor, location):  # noqa: F811
    names = predictor.teams[:7]
    tables = predictor.pair_matrices(names, location)
    for model, table in tables.items():
        for i, j in [(0, 1), (3, 5), (6, 2)]:
            ref = predictor.predict(names[i], names[j], location, model).win_probability
            assert table[i, j] == pytest.approx(ref, abs=1e-9)
        assert np.allclose(np.diag(table), 0.5)
    if location == "Neutral":
        assert np.allclose(tables["logreg"] + tables["logreg"].T, 1.0)


def test_pair_matrix_rejects_other_locations_and_unknown_teams(predictor):  # noqa: F811
    with pytest.raises(ValueError):
        predictor.pair_matrices(predictor.teams[:3], "Away")
    with pytest.raises(KeyError):
        predictor.pair_matrices([predictor.teams[0], "Nowhere State"], "Neutral")


# --- bracket layout -------------------------------------------------------------
def test_bracket_layout_is_standard():
    assert S.bracket_layout(8) == [1, 8, 4, 5, 2, 7, 3, 6]
    assert S.bracket_layout(2) == [1, 2]
    for size in (4, 16, 64):
        layout = S.bracket_layout(size)
        assert sorted(layout) == list(range(1, size + 1))
        assert layout[0] == 1 and layout[size // 2] == 2  # the top two seeds are in opposite halves


def test_round_names():
    assert S.round_names(8) == ["Reaches the semifinals", "Reaches the final", "Champion"]
    assert S.round_names(64)[0] == "Reaches the round of 32"


# --- single elimination -------------------------------------------------------------
def test_two_team_bracket_matches_the_probability():
    m = np.array([[0.5, 0.8], [0.2, 0.5]])
    out = S.simulate_bracket(m, [0, 1], 0.0, rng(), replicates=20, sims=2000)
    assert out["rounds"] == ["Champion"]
    p = out["teams"][0]["reach"][0]
    assert p["p"] == pytest.approx(0.8, abs=0.02)
    assert p["low"] == pytest.approx(p["high"], abs=1e-9)  # no strength uncertainty, no range


def test_champion_chances_sum_to_one_and_equal_teams_are_equal():
    out = S.simulate_bracket(even(8), list(range(8)), 0.0, rng(1), replicates=50, sims=400)
    champs = np.array([t["reach"][-1]["p"] for t in out["teams"]])
    assert champs.sum() == pytest.approx(1.0)
    assert champs.min() > 0.08 and champs.max() < 0.17  # about 1/8 each
    # round counts are consistent: each round halves the field
    for k in range(3):
        assert sum(t["reach"][k]["p"] for t in out["teams"]) == pytest.approx(8 / 2 ** (k + 1))


def test_byes_go_to_the_top_seeds_and_the_best_seed_is_favoured():
    n = 6
    strength = np.linspace(2, -2, n)
    m = S.sigmoid(strength[:, None] - strength[None, :])
    out = S.simulate_bracket(m, list(range(n)), 0.0, rng(2), replicates=40, sims=500)
    t = out["teams"]
    assert out["field_size"] == 8
    assert t[0]["reach"][0]["p"] == pytest.approx(1.0) and t[1]["reach"][0]["p"] == pytest.approx(1.0)  # byes
    assert sum(x["reach"][-1]["p"] for x in t) == pytest.approx(1.0)
    assert t[0]["reach"][-1]["p"] > t[5]["reach"][-1]["p"]


def test_strength_uncertainty_widens_the_range_and_pulls_favourites_down():
    n = 8
    strength = np.linspace(1.5, -1.5, n)
    m = S.sigmoid(strength[:, None] - strength[None, :])
    sure = S.simulate_bracket(m, list(range(n)), 0.0, rng(3), replicates=100, sims=300)
    unsure = S.simulate_bracket(m, list(range(n)), 0.5, rng(3), replicates=100, sims=300)
    a, b = sure["teams"][0]["reach"][-1], unsure["teams"][0]["reach"][-1]
    assert b["high"] - b["low"] > a["high"] - a["low"] + 0.1
    assert b["p"] < a["p"]  # the top team has more to lose than to gain


# --- round robin ------------------------------------------------------------------
def test_round_robin_numbers_are_consistent():
    n = 6
    out = S.simulate_round_robin(even(n), 0.0, rng(4), replicates=30, sims=400)
    assert out["games_each"] == 10
    rows = out["teams"]
    assert sum(r["first"]["p"] for r in rows) == pytest.approx(1.0)
    assert sum(r["expected_wins"] for r in rows) == pytest.approx(n * 10 / 2)  # every game has one winner
    for r in rows:
        assert r["first"]["p"] == pytest.approx(1 / n, abs=0.05)
        assert sum(r["place_probs"]) == pytest.approx(1.0)
        assert r["wins_low"] <= r["expected_wins"] <= r["wins_high"]
        assert r["place_low"] <= r["expected_place"] <= r["place_high"]
    assert out["top_k"] == 3


def test_round_robin_stronger_team_wins_more_and_home_edge_counts():
    n = 5
    strength = np.linspace(1.5, -1.5, n)
    m = S.sigmoid(strength[:, None] - strength[None, :])
    out = S.simulate_round_robin(m, 0.0, rng(5), replicates=30, sims=400)
    wins = [r["expected_wins"] for r in out["teams"]]
    assert wins == sorted(wins, reverse=True)
    assert out["teams"][0]["first"]["p"] > 0.5
    # three teams who win 99% at home and lose on the road: each wins its 2 home games, loses 2 away
    home_only = np.full((2 + 1, 2 + 1), 0.99)
    out = S.simulate_round_robin(home_only, 0.0, rng(6), replicates=10, sims=500, top_k=1)
    assert out["teams"][0]["expected_wins"] == pytest.approx(2.0, abs=0.1)  


def test_with_range_removes_counting_noise():
    # Every world is identical; the estimates differ only because each is a finite count.
    sims = 200
    r = np.random.default_rng(0)
    est = r.binomial(sims, 0.3, size=(500, 1)) / sims
    mean, low, high = S.with_range(est, sims)
    assert mean[0] == pytest.approx(0.3, abs=0.01)
    assert high[0] - low[0] < 0.02  # raw 5-95% spread would be about 0.06


def test_with_range_keeps_real_differences_between_worlds():
    sims = 2000
    r = np.random.default_rng(1)
    truth = r.uniform(0.1, 0.5, size=(400, 1))
    est = r.binomial(sims, truth) / sims
    _, low, high = S.with_range(est, sims)
    assert low[0] == pytest.approx(0.14, abs=0.03) and high[0] == pytest.approx(0.46, abs=0.03)


# --- measuring the spread ---------------------------------------------------------
def test_strength_spread_recovers_a_known_value():
    r = np.random.default_rng(7)
    rows, frame_rows = [], []
    true = 0.4
    for team in range(600):  # 600 team-seasons of 10 matches each
        delta = r.normal(0, true)
        base = r.normal(0, 1.0, 10)
        p_model = S.sigmoid(base)
        y = (r.random(10) < S.sigmoid(base + delta)).astype(int)
        for g in range(10):
            key = f"{team}_{g}"
            rows.append({"match_key": key, "team": f"t{team}", "season": "s", "win": y[g],
                         "p_logreg": p_model[g], "p_xgboost": p_model[g]})
            frame_rows.append({"match_key": key, "team": f"t{team}", "game_num": g + 1})
    out = S.estimate_strength_spread(pd.DataFrame(rows), pd.DataFrame(frame_rows))
    assert out["strength_spread"]["blend"] == pytest.approx(true, abs=0.12)
    assert out["team_seasons"] == 600 and "first 10" in out["basis"]


# --- the whole thing on the real (small) model --------------------------------------
def test_simulate_runs_end_to_end_and_is_repeatable(predictor):  # noqa: F811
    teams = predictor.teams[:8]
    a = S.simulate(predictor, "round_robin", teams)
    b = S.simulate(predictor, "round_robin", teams)
    assert a == b  # same request, same numbers
    assert set(a["models"]) == {"blend", "logreg", "xgboost"}
    blend = a["models"]["blend"]["teams"]
    assert sum(r["first"]["p"] for r in blend) == pytest.approx(1.0)


@pytest.mark.parametrize("kind,teams", [
    ("round_robin", ["A", "B"]), ("round_robin", [str(i) for i in range(25)]),
    ("bracket", ["A"]), ("bracket", ["A", "A"]), ("league", ["A", "B", "C"]),
])
def test_bad_fields_are_rejected(kind, teams):
    with pytest.raises(ValueError):
        S.check_field(kind, teams)


# --- API -----------------------------------------------------------------------------
@pytest.fixture(scope="module")
def client(predictor):  # noqa: F811
    with TestClient(create_app(predictor)) as c:
        yield c


def test_team_info_lists_teams_and_conferences(client, predictor):  # noqa: F811
    body = client.get("/team-info").json()
    assert [t["team"] for t in body["teams"]][0] in predictor.teams
    ratings = [t["rating"] for t in body["teams"]]
    assert ratings == sorted(ratings, reverse=True)
    assert sorted(x for v in body["conferences"].values() for x in v) == predictor.teams


def test_simulate_bracket_over_the_api(client, predictor):  # noqa: F811
    teams = predictor.teams[:8]
    r = client.post("/simulate", json={"format": "bracket", "teams": teams})
    assert r.status_code == 200
    body = r.json()
    assert body["interval"] == 0.9 and set(body["models"]) == {"blend", "logreg", "xgboost"}
    res = body["models"]["blend"]
    assert [t["team"] for t in res["teams"]] == teams  # seed order kept
    assert res["rounds"][-1] == "Champion"
    assert sum(t["reach"][-1]["p"] for t in res["teams"]) == pytest.approx(1.0)
    for t in res["teams"]:
        for rng_ in t["reach"]:
            assert 0 <= rng_["low"] <= rng_["p"] <= rng_["high"] <= 1


def test_simulate_season_over_the_api_and_caches(client, predictor):  # noqa: F811
    teams = predictor.teams[:6]
    r1 = client.post("/simulate", json={"format": "round_robin", "teams": teams})
    assert r1.status_code == 200
    res = r1.json()["models"]["xgboost"]
    wins = [t["expected_wins"] for t in res["teams"]]
    assert wins == sorted(wins, reverse=True) and res["games_each"] == 10
    assert client.post("/simulate", json={"format": "round_robin", "teams": teams}).json() == r1.json()


@pytest.mark.parametrize("payload,status", [
    ({"format": "bracket", "teams": ["Nowhere State", "Elsewhere U"]}, 404),
    ({"format": "round_robin", "teams": ["a", "b"]}, 404),
    ({"format": "league", "teams": ["a", "b"]}, 422),
    ({"format": "bracket", "teams": ["a"]}, 422),
    ({"format": "bracket", "teams": ["a", "b"], "runs": 5}, 422),
])
def test_simulate_rejects_bad_requests(client, payload, status):
    assert client.post("/simulate", json=payload).status_code == status


def test_duplicate_teams_are_422(client, predictor):  # noqa: F811
    t = predictor.teams[0]
    assert client.post("/simulate", json={"format": "bracket", "teams": [t, t]}).status_code == 422


def test_export_copies_the_simulation_settings_when_present(predictor, tmp_path):  # noqa: F811
    (predictor.source_dir / "simulation.json").write_text('{"strength_spread": {"blend": 0.3}}')
    try:
        written = export_bundle(predictor.source_dir, tmp_path / "model")
        names = {p.relative_to(tmp_path / "model").as_posix() for p in written}
        assert names == set(BUNDLE_FILES) | {"simulation.json"}
    finally:
        (predictor.source_dir / "simulation.json").unlink()


def test_late_season_spread_can_differ_from_the_early_one():
    r = np.random.default_rng(11)
    rows, frame_rows = [], []
    for team in range(500):
        delta = r.normal(0, 0.5)  # a hidden strength error that only shows up in the first 10 matches
        for g in range(1, 31):
            base = r.normal(0, 1.0)
            shift = delta if g <= 10 else 0.0
            y = int(r.random() < S.sigmoid(base + shift))
            key = f"{team}_{g}"
            rows.append({"match_key": key, "team": f"t{team}", "season": "s", "win": y,
                         "p_logreg": S.sigmoid(base), "p_xgboost": S.sigmoid(base)})
            frame_rows.append({"match_key": key, "team": f"t{team}", "game_num": g})
    out = S.estimate_spreads(pd.DataFrame(rows), pd.DataFrame(frame_rows))
    assert out["strength_spread"]["blend"] == pytest.approx(0.5, abs=0.15)
    assert out["strength_spread_late"]["blend"] < 0.15
    assert "21 onward" in out["basis_late"]


def test_export_copies_the_tournament_replay_when_present(predictor, tmp_path):  # noqa: F811
    from vbpredict.export import export_site_data
    art = tmp_path / "art"
    (art / "monitoring").mkdir(parents=True)
    for name in ("summary.json", "replay.json"):
        (art / "monitoring" / name).write_text("{}")
    out = tmp_path / "site"
    assert {p.name for p in export_site_data(art, out)} == {"summary.json", "replay.json"}
    (art / "tournaments.json").write_text("{}")
    assert {p.name for p in export_site_data(art, out)} == {"summary.json", "replay.json", "tournaments.json"}
