"""Tests for matching players and measuring returning production."""

import pandas as pd
import pytest

from vbpredict.players import (
    load_player_seasons, load_rosters, map_teams, match_label, name_key, returning_production, roster_label,
)


def stats(season, team, players):
    """Player-season rows: players is [(name, points, sets)]."""
    return pd.DataFrame([{"season": season, "team": team, "nk": name_key(n), "PTS": p, "S": s}
                         for n, p, s in players])


def roster(season, ncaa_id, names):
    return pd.DataFrame([{"season": season, "ncaa_id": ncaa_id, "nk": name_key(n)} for n in names])


def test_name_key_ignores_case_accents_and_punctuation():
    assert name_key("María O'Neil-Smith Jr.") == "mariaoneilsmithjr"
    assert name_key("ALLIE  Sczech") == name_key("allie sczech")


def test_season_labels_convert_both_ways():
    assert roster_label("2025-2026") == "2025-26"
    assert match_label("2025-26") == "2025-2026"
    assert match_label("2099-00") == "2099-2000"


def test_team_is_found_by_its_players_not_its_name():
    s = stats("2024-25", "Penn St.", [("a one", 1, 1), ("b two", 1, 1), ("c three", 1, 1), ("d four", 1, 1)])
    r = pd.concat([roster("2024-25", "7", ["a one", "b two", "c three", "x y"]),
                   roster("2024-25", "8", ["a one", "q r"])])
    mapped = map_teams(s, r)
    assert mapped.to_dict("records") == [{"season": "2024-25", "team": "Penn St.", "ncaa_id": "7"}]


def test_a_team_with_too_little_overlap_is_left_out_not_guessed():
    s = stats("2024-25", "Mystery", [(f"p{c} q", 1, 1) for c in "abcdefghij"])
    r = roster("2024-25", "7", ["pa q", "pb q", "zz zz"])  # 2 of 10 found
    assert map_teams(s, r).empty


def test_returning_production_is_the_share_of_points_and_sets_still_on_the_roster():
    last = stats("2024-25", "Team A", [("star one", 60, 90), ("mid two", 30, 80), ("gone three", 10, 40)])
    rosters = pd.concat([
        roster("2024-25", "1", ["star one", "mid two", "gone three"]),
        roster("2025-26", "1", ["star one", "new person"]),  # only the star is back
    ])
    out = returning_production(last, rosters)
    row = out.iloc[0]
    assert (row["season"], row["team"]) == ("2025-2026", "Team A")
    assert row["ret_pts"] == pytest.approx(0.60)
    assert row["ret_sets"] == pytest.approx(90 / 210)
    assert row["ret_players"] == pytest.approx(1 / 3)


def test_a_team_without_a_next_roster_gets_no_row():
    last = stats("2024-25", "Team A", [("a one", 5, 5), ("b two", 5, 5)])
    rosters = pd.concat([roster("2024-25", "1", ["a one", "b two"]), roster("2025-26", "2", ["c d"])])
    assert returning_production(last, rosters).empty


def test_a_season_with_no_stats_is_skipped():
    last = stats("2023-24", "Team A", [("a one", 5, 5)])
    rosters = pd.concat([roster("2023-24", "1", ["a one"]), roster("2024-25", "1", ["a one"]),
                         roster("2025-26", "1", ["a one"])])
    out = returning_production(last, rosters)
    assert out["season"].tolist() == ["2024-2025"]  # 2025-26 would need 2024-25 stats


def test_loaders_read_the_real_file_layouts(tmp_path):
    (tmp_path / "ps.csv").write_text('"Season","Team","Player","S","PTS"\n"2024-2025","A","Ali Natt","77","12.5"\n"2024-2025","A","Bo Lee","NA",""\n')
    (tmp_path / "r.csv").write_text("season,ncaa_id,name_key\n2024-25,5,alinatt\n2024-25,5,\n")
    s = load_player_seasons(tmp_path, ["ps.csv"])
    assert s["season"].tolist() == ["2024-25", "2024-25"] and s["PTS"].tolist() == [12.5, 0.0]
    assert s["S"].tolist() == [77.0, 0.0] and s["nk"].tolist() == ["alinatt", "bolee"]
    r = load_rosters(tmp_path, ["r.csv"])
    assert r["nk"].tolist() == ["alinatt"] and r["ncaa_id"].tolist() == ["5"]


def test_a_player_file_with_missing_columns_is_a_clear_error(tmp_path):
    (tmp_path / "ps.csv").write_text('"Season","Team"\n"2024-2025","A"\n')
    with pytest.raises(ValueError, match="missing columns"):
        load_player_seasons(tmp_path, ["ps.csv"])
