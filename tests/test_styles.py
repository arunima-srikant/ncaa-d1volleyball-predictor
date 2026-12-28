import json

import numpy as np
import pandas as pd

from vbpredict import styles as S


def raw_rows(seed=0):
    """Eight teams over two seasons, 12 matches each, with distinct playing styles."""
    rng = np.random.default_rng(seed)
    traits = {  # team: (attacks, digs, aces, serve errors) per match, roughly
        "A": (140, 70, 9, 14), "B": (140, 70, 3, 5), "C": (100, 40, 9, 14), "D": (100, 40, 3, 5),
        "E": (141, 71, 10, 15), "F": (139, 69, 2, 4), "G": (99, 39, 10, 15), "H": (101, 41, 2, 4),
    }
    rows = []
    for season in ("2023-2024", "2024-2025"):
        for team, (att, dig, ace, err) in traits.items():
            for _ in range(12):
                rows.append({"Season": season, "Team": team, "Result": "W 3-1", "S": 4,
                             "Kills": att * 0.4 + rng.normal(), "Errors": att * 0.15, "Total Attacks": att + rng.normal(),
                             "Aces": ace, "SErr": err, "Digs": dig, "RetAtt": 100, "RErr": 5,
                             "Block Solos": 3, "Block Assists": 6})
    return pd.DataFrame(rows)


def test_stats_need_enough_matches_and_are_per_set():
    raw = raw_rows()
    stats = S.team_season_stats(raw)
    assert len(stats) == 16
    assert abs(stats.loc[("2024-2025", "A"), "attacks"] - 35) < 0.5  # 140 attacks over 4 sets
    assert abs(stats.loc[("2024-2025", "A"), "blocks"] - (3 + 3) / 4) < 1e-9
    assert S.team_season_stats(raw, min_matches=13).empty


def test_scales_and_styles_follow_the_numbers():
    stats = S.team_season_stats(raw_rows())
    scores = S.style_scores(stats)
    teams = S.team_styles(stats, scores)
    assert teams["A"]["style"] == "LA" and teams["B"]["style"] == "LC"
    assert teams["C"]["style"] == "SA" and teams["D"]["style"] == "SC"
    for t in teams.values():
        assert set(t["profile"]) == set(S.PROFILE)
        assert all(0 <= v <= 100 for v in t["profile"].values())


def test_classify_and_borderline():
    assert S.classify(1.0, 1.0) == ("LA", False)
    assert S.classify(-1.0, -1.0) == ("SC", False)
    assert S.classify(0.1, 1.0) == ("LA", True)
    assert S.classify(1.0, -0.1) == ("LC", True)


def test_previous_season_label_is_shifted_one_season():
    labels = pd.Series({("2023-2024", "A"): "LA", ("2024-2025", "A"): "SC", ("2024-2025", "B"): "LC"})
    moved = S.previous_season_labels(labels)
    assert moved[("2024-2025", "A")] == "LA"  # going into 2024-25, A was last seen as LA
    assert ("2023-2024", "A") not in moved.index and ("2024-2025", "B") not in moved.index


def test_matchups_are_antisymmetric_and_flag_no_gap_when_ratings_are_right():
    rng = np.random.default_rng(1)
    labels = pd.Series({("S", t): k for t, k in zip("abcd", ["LA", "LC", "SA", "SC"])})
    rows = []
    for _ in range(4000):
        a, b = rng.choice(list("abcd"), 2, replace=False)
        p = rng.uniform(0.2, 0.8)
        rows.append({"season": "S", "team": a, "opponent": b, "p_logreg": p, "p_xgboost": p,
                     "first_won": float(rng.random() < p)})
    out = S.matchups(pd.DataFrame(rows), labels)
    cells = {(c["row"], c["col"]): c for c in out["cells"]}
    assert cells[("LA", "LA")]["actual"] is None
    for r in ("LA", "LC", "SA", "SC"):
        for c in ("LA", "LC", "SA", "SC"):
            if r != c:
                assert abs(cells[(r, c)]["actual"] + cells[(c, r)]["actual"] - 1) < 1e-9
                assert abs(cells[(r, c)]["gap"]) < 4 * cells[(r, c)]["se"]  # honest ratings: no gap beyond chance


def test_report_has_what_the_page_reads():
    raw = raw_rows()
    rep = S.build_report(raw, None, {t: 1500.0 + i for i, t in enumerate("ABCDEFGH")})
    assert {"styles", "teams", "profile", "stat_labels", "league", "scales"} <= set(rep)
    assert [s["key"] for s in rep["styles"]] == ["LA", "LC", "SA", "SC"]
    assert sum(s["teams"] for s in rep["styles"]) == 8
    assert set(rep["league"]) >= set(S.STAT_LABELS)
    json.dumps(rep)  # must be serialisable


def test_every_style_has_a_plain_name_and_summary():
    for key, s in S.STYLES.items():
        assert len(key) == 2 and s["name"] and len(s["summary"]) > 40


# ---- the API carries styles when the bundle has them ----
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from vbpredict.api import create_app  # noqa: E402
from test_predictor import predictor  # noqa: E402,F401  (fixture)


def test_predictor_and_api_report_styles(predictor):  # noqa: F811
    a, b = predictor.teams[0], predictor.teams[4]
    assert predictor.style_of(a) is None  # no styles file in this bundle
    predictor.styles = {"styles": [{"key": "LA", "name": "Hard servers, long rallies"}],
                        "teams": {a: {"style": "LA", "borderline": True}}}
    try:
        assert predictor.style_of(a) == {"key": "LA", "name": "Hard servers, long rallies", "borderline": True}
        with TestClient(create_app(predictor)) as c:
            body = c.post("/predict", json={"team": a, "opponent": b}).json()
            assert body["styles"]["team"]["key"] == "LA" and body["styles"]["opponent"] is None
            info = {t["team"]: t for t in c.get("/team-info").json()["teams"]}
            assert info[a]["style"]["name"] == "Hard servers, long rallies" and info[b]["style"] is None
    finally:
        predictor.styles = {}
