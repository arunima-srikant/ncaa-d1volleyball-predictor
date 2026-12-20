from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from vbpredict.features import (
    ALL_FEATURES, CORE_FEATURES, NEW_FEATURES, build_features, build_raw_features,
    calc_streak, get_location,
)
from vbpredict.prepare import clean_matches, load_matches

FIXTURES = Path(__file__).parent / "fixtures"
FILES = ["wvb_teammatch_div1_2023.csv", "wvb_teammatch_div1_2024.csv"]


@pytest.fixture(scope="module")
def matches():
    return clean_matches(load_matches(FIXTURES, FILES))


@pytest.fixture(scope="module")
def raw_features(matches):
    return build_raw_features(matches)[0]


def test_feature_lists_have_no_duplicates():
    assert len(ALL_FEATURES) == len(set(ALL_FEATURES))
    assert not set(CORE_FEATURES) & set(NEW_FEATURES)


def test_matches_reference_output(matches):
    """The port reproduces the thesis pipeline's features on a real two-season
    sample (14 Big Ten teams). Expected values were produced by the original
    thesis code (with a stable sort in the Elo step)."""
    table = build_features(matches)
    expected = pd.read_csv(FIXTURES / "expected_features.csv")
    cols = table.model_columns
    got = table.frame[["match_key", "team"] + cols].sort_values(["match_key", "team"]).reset_index(drop=True)
    expected = expected.sort_values(["match_key", "team"]).reset_index(drop=True)
    assert len(got) == len(expected)
    assert (got[["match_key", "team"]].values == expected[["match_key", "team"]].values).all()
    pd.testing.assert_frame_equal(
        got[cols].astype(float), expected[cols].astype(float), check_exact=False, rtol=1e-9, atol=1e-9
    )


def test_model_columns_are_features_plus_location(matches):
    table = build_features(matches)
    assert table.model_columns == ALL_FEATURES + ["loc_Home", "loc_Neutral"]


def test_finalized_features_have_no_gaps(matches):
    frame = build_features(matches).frame
    assert not frame[ALL_FEATURES].isna().any().any()
    assert np.isfinite(frame[ALL_FEATURES].to_numpy(dtype=float)).all()


def _perturb(matches, key):
    """Change a match's outcome and stats, on both teams' rows."""
    m = matches.copy()
    mask = m["match_key"] == key
    assert mask.sum() == 2
    for idx in m.index[mask]:
        won = m.at[idx, "win"]
        m.at[idx, "win"] = 1 - won
        m.at[idx, "sets_won"], m.at[idx, "sets_lost"] = m.at[idx, "sets_lost"], m.at[idx, "sets_won"]
        m.at[idx, "set_margin"] = -m.at[idx, "set_margin"]
        m.at[idx, "kills"] = m.at[idx, "kills"] + 25
        m.at[idx, "errors"] = m.at[idx, "errors"] + 9
        m.at[idx, "attempts"] = m.at[idx, "attempts"] + 40
        m.at[idx, "digs"] = m.at[idx, "digs"] + 30
    return m


def test_no_leakage_a_match_never_sees_its_own_outcome(matches, raw_features):
    """Flip one match's result and stats. Features of that match, and of every
    match played on or before its date, must not move; later matches of the
    two teams must (so the test is not vacuous)."""
    dates = matches["date"].sort_values().reset_index(drop=True)
    target_date = dates.iloc[len(dates) * 3 // 4]
    key = matches.loc[matches["date"] == target_date, "match_key"].iloc[0]
    teams = set(matches.loc[matches["match_key"] == key, "team"])

    changed_raw, _ = build_raw_features(_perturb(matches, key))
    cols = ALL_FEATURES
    base = raw_features.set_index(["match_key", "team"])
    new = changed_raw.set_index(["match_key", "team"]).reindex(base.index)

    up_to = base["date"] <= target_date
    before = base.loc[up_to, cols].astype(float)
    after = new.loc[up_to, cols].astype(float)
    pd.testing.assert_frame_equal(before, after, check_exact=False, rtol=1e-12, atol=1e-12)

    later = (base["date"] > target_date) & base.index.get_level_values("team").isin(teams)
    assert later.any()
    diff = ~np.isclose(base.loc[later, cols].astype(float), new.loc[later, cols].astype(float),
                       rtol=1e-9, atol=1e-9, equal_nan=True)
    assert diff.any(), "later matches should reflect the changed result"


@pytest.mark.parametrize(
    "opponent, expected",
    [("@ Ohio State", "Away"), ("Ohio State", "Home"),
     ("Ohio State @Las Vegas, NV", "Neutral"), ("#4 Ohio State", "Home")],
)
def test_location(opponent, expected):
    assert get_location(opponent) == expected


def test_streak_is_what_it_was_before_each_match():
    assert calc_streak([1, 1, 0, 0, 0, 1]) == [0, 1, 2, -1, -2, -3]
    assert calc_streak([]) == []


def test_elo_is_symmetric_at_the_start(raw_features):
    first = raw_features.sort_values("date").iloc[0]
    assert first["team_elo"] == 1500 and first["opp_elo"] == 1500
