import math

import numpy as np
import pandas as pd
import pytest

from vbpredict.prepare import clean_matches, clean_opponent, parse_sets


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("@ Nebraska", "Nebraska"),
        ("#1 Nebraska", "Nebraska"),
        ("@ #3 Nebraska", "Nebraska"),
        ("Nebraska @Lincoln, NE (Devaney)", "Nebraska"),
        ("Nebraska 2025 D1WVB Tournament", "Nebraska"),
        ("Nebraska NCAA Division I Championship", "Nebraska"),
        ("  Nebraska  ", "Nebraska"),
        ("Nebraska", "Nebraska"),
    ],
)
def test_clean_opponent(raw, expected):
    assert clean_opponent(raw) == expected


def test_parse_sets():
    assert parse_sets("W 3-1") == (3, 1)
    assert parse_sets("L 0-3") == (0, 3)


@pytest.mark.parametrize("bad", ["", "W", "W 3", "nan", None])
def test_parse_sets_unreadable_is_nan(bad):
    won, lost = parse_sets(bad)
    assert math.isnan(won) and math.isnan(lost)


def _raw(rows):
    cols = ["Season", "Date", "Team", "Conference", "Opponent", "Result", "S", "Kills",
            "Errors", "Total Attacks", "Hit Pct", "Assists", "Aces", "Digs"]
    return pd.DataFrame(rows, columns=cols)


def _row(team, opp, result, date="09/01/2024"):
    return [2024, date, team, "C", opp, result, 4, 40, 10, 100, 0.3, 35, 3, 50]


def test_clean_keeps_a_complete_pair():
    raw = _raw([_row("A", "B", "W 3-1"), _row("B", "@ A", "L 1-3")])
    out = clean_matches(raw)
    assert sorted(out["team"]) == ["A", "B"]
    a = out[out["team"] == "A"].iloc[0]
    assert (a["win"], a["sets_won"], a["sets_lost"], a["set_margin"], a["sets_played"]) == (1, 3, 1, 2, 4)


def test_clean_drops_unplayed_and_unknown_opponents_and_unpaired():
    raw = _raw([
        _row("A", "B", "W 3-1"), _row("B", "A", "L 1-3"),          # kept
        _row("A", "B", "", date="09/08/2024"),                       # not played yet
        _row("A", "Nowhere State", "W 3-0", date="09/15/2024"),      # opponent not in data
        _row("A", "B", "W 3-0", date="09/22/2024"),                  # B's side missing
    ])
    out = clean_matches(raw)
    assert len(out) == 2


def test_clean_drops_optional_columns_and_lowercases():
    raw = _raw([_row("A", "B", "W 3-1"), _row("B", "A", "L 1-3")])
    raw["MS"] = 1
    raw["TeamID"] = 7
    out = clean_matches(raw)
    assert "ms" not in out.columns and "teamid" not in out.columns
    assert {"attempts", "kills", "team", "opp_clean", "date"} <= set(out.columns)
    assert pd.api.types.is_datetime64_any_dtype(out["date"])


def test_clean_handles_doubleheader_date_suffix():
    raw = _raw([_row("A", "B", "W 3-1", date="09/01/2024 (1)"),
                _row("B", "A", "L 1-3", date="09/01/2024 (1)")])
    assert out_date(clean_matches(raw)) == pd.Timestamp("2024-09-01")


def out_date(df):
    return df["date"].iloc[0]
