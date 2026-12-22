import json

import numpy as np
import pandas as pd
import pytest

from vbpredict.export import export_site_data
from vbpredict.monitoring import (
    build_monitoring, calibration, match_level, replay, save_monitoring, summarize,
)


def _fixture(matches):
    """matches: list of (key, season, date, home_team, away_team, home_won, p_home_view, p_away_view, location)."""
    preds, frame = [], []
    for key, season, date, a, b, a_won, pa, pb, loc in matches:
        la, lb = ("Home", "Away") if loc == "hosted" else ("Neutral", "Neutral")
        for team, opp, won, p, where in [(a, b, a_won, pa, la), (b, a, 1 - a_won, pb, lb)]:
            preds.append({"match_key": key, "team": team, "season": season, "win": won,
                          "p_logreg": p, "p_xgboost": p})
            result = f"{'W' if won else 'L'} {'3-1' if won else '1-3'}"
            frame.append({"match_key": key, "team": team, "date": pd.Timestamp(date), "opp_clean": opp,
                          "homeaway": where, "result": result, "game_num": 5})
    return pd.DataFrame(preds), pd.DataFrame(frame)


def test_displayed_probability_is_the_average_of_both_views():
    preds, frame = _fixture([("m1", "2024-2025", "2024-10-01", "Aaa", "Bbb", 1, 0.8, 0.3, "hosted")])
    m = match_level(preds, frame)
    assert len(m) == 1 and m.loc[0, "team"] == "Aaa" and m.loc[0, "location"] == "Home"
    assert m.loc[0, "p_logreg"] == pytest.approx(0.5 * (0.8 + (1 - 0.3)))  # 0.75


def test_first_team_is_the_home_team_or_alphabetical_at_neutral_sites():
    preds, frame = _fixture([
        ("m1", "2024-2025", "2024-10-01", "Zeta", "Alpha", 1, 0.6, 0.4, "hosted"),   # Zeta is home
        ("m2", "2024-2025", "2024-10-02", "Zeta", "Alpha", 1, 0.6, 0.4, "neutral"),  # neutral: Alpha first
    ])
    m = match_level(preds, frame).set_index("match_key")
    assert m.loc["m1", "team"] == "Zeta" and m.loc["m2", "team"] == "Alpha"
    assert m.loc["m2", "first_won"] == 0  # Alpha lost that match


def test_matches_with_a_missing_side_are_skipped():
    preds, frame = _fixture([("m1", "2024-2025", "2024-10-01", "A", "B", 1, 0.7, 0.3, "hosted")])
    preds, frame = preds.iloc[:1], frame.iloc[:1]
    assert match_level(preds, frame).empty


def test_score_is_reported_from_the_winners_side():
    preds, frame = _fixture([("m1", "2024-2025", "2024-10-01", "A", "B", 0, 0.4, 0.6, "hosted")])
    assert match_level(preds, frame).loc[0, "score"] == "3-1"


def test_calibration_is_seen_from_the_favorites_side():
    # Home team is a 20% underdog (so the visitor is an 80% favorite) and loses: favorite won.
    preds, frame = _fixture([("m1", "2024-2025", "2024-10-01", "A", "B", 0, 0.2, 0.8, "hosted")])
    row = calibration(match_level(preds, frame), "logreg")
    assert len(row) == 1 and row[0]["low"] == 0.8 and row[0]["actual"] == 1.0
    assert row[0]["predicted"] == pytest.approx(0.8)


def test_calibration_counts_add_up_and_probabilities_stay_above_one_half():
    rng = np.random.default_rng(1)
    games = []
    for i in range(300):
        p = float(rng.uniform(0.05, 0.95))
        games.append((f"m{i}", "2024-2025", "2024-10-01", f"H{i}", f"V{i}", int(rng.random() < p), p, 1 - p, "hosted"))
    m = match_level(*_fixture(games))
    cal = calibration(m, "logreg")
    assert sum(b["n"] for b in cal) == 300
    assert all(b["predicted"] >= 0.5 and 0 <= b["actual"] <= 1 for b in cal)
    # a well-calibrated synthetic model: actual is near predicted
    assert all(abs(b["actual"] - b["predicted"]) < 0.25 for b in cal if b["n"] >= 30)


def test_summary_and_replay_shapes():
    games = [("m1", "2023-2024", "2023-10-01", "A", "B", 1, 0.7, 0.3, "hosted"),
             ("m2", "2024-2025", "2024-10-01", "C", "D", 0, 0.7, 0.3, "hosted"),
             ("m3", "2024-2025", "2024-10-03", "C", "E", 1, 0.9, 0.1, "hosted")]
    preds, frame = _fixture(games)
    summary, rep = build_monitoring(preds, frame, {"commit_sha": "abc", "source_repo": "o/r", "ref": "main"})
    assert summary["seasons"] == ["2023-2024", "2024-2025"] and summary["matches"] == 3
    pooled = summary["models"]["logreg"]["pooled"]
    assert pooled["n"] == 3 and pooled["accuracy"] == pytest.approx(2 / 3)
    assert set(summary["models"]["logreg"]["by_season"]) == {"2023-2024", "2024-2025"}
    assert rep["season"] == "2024-2025" and len(rep["rows"]) == 2  # latest season only
    assert rep["rows"][0][:3] == ["2024-10-01", "C", "D"] and rep["rows"][0][6] == 0
    json.dumps(summary), json.dumps(rep)  # both serializable


def test_save_and_export_site_files(tmp_path):
    preds, frame = _fixture([("m1", "2024-2025", "2024-10-01", "A", "B", 1, 0.7, 0.3, "hosted"),
                             ("m2", "2024-2025", "2024-10-02", "C", "D", 0, 0.4, 0.6, "hosted")])
    summary, rep = build_monitoring(preds, frame, {})
    save_monitoring(tmp_path / "art" / "monitoring", summary, rep)
    written = export_site_data(tmp_path / "art", tmp_path / "site")
    assert [p.name for p in written] == ["summary.json", "replay.json"]
    assert json.loads((tmp_path / "site" / "replay.json").read_text())["season"] == "2024-2025"


def test_export_site_data_refuses_when_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="vbpredict.train"):
        export_site_data(tmp_path, tmp_path / "site")
