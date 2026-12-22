from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from vbpredict.config import FeatureOptions
from vbpredict.features import ALL_FEATURES, build_raw_features
from vbpredict.prepare import clean_matches, load_matches
from vbpredict.serving import (
    DIFF_FEATURES, LOCATIONS, OPP_FEATURES, OWN_COLUMNS, STATE_COLUMNS, assemble_features,
    build_h2h, build_state, h2h_lookup, next_season_label, uncovered_features,
)

FIXTURES = Path(__file__).parent / "fixtures"
FILES = ["wvb_teammatch_div1_2023.csv", "wvb_teammatch_div1_2024.csv"]
LOC = ["loc_Home", "loc_Neutral"]
# Not exact by design (see serving.py): rest is assumed equal, conference average is approximate.
APPROXIMATE = {"rest_diff", "conf_avg_elo", "elo_vs_conf"}


@pytest.fixture(scope="module")
def matches():
    return clean_matches(load_matches(FIXTURES, FILES))


@pytest.fixture(scope="module")
def full_raw(matches):
    return build_raw_features(matches)[0]


def test_next_season_label():
    assert next_season_label("2025-2026") == "2026-2027"


def test_every_feature_can_be_assembled():
    assert uncovered_features() == []
    assert set(OWN_COLUMNS) <= set(STATE_COLUMNS)
    for base in [*OPP_FEATURES.values(), *DIFF_FEATURES.values()]:
        assert base in OWN_COLUMNS


def test_snapshot_reproduces_the_training_features_for_real_matches(matches, full_raw):
    """The key guarantee. For several real match days: use only matches before
    that day, build the snapshot, assemble each match's features, and compare with
    what the training pipeline computed for the same match."""
    latest = matches[matches["season"] == matches["season"].max()]
    dates = sorted(latest["date"].unique())
    checked = 0
    for day in [dates[len(dates) // 2], dates[len(dates) * 3 // 4], dates[-3]]:
        history = matches[matches["date"] < day]
        season = matches.loc[matches["date"] == day, "season"].iloc[0]
        state = build_state(history, season=season, date=day)
        h2h = h2h_lookup(build_h2h(history))

        rows = full_raw[full_raw["date"] == day]
        counts = rows.groupby("team").size()
        for _, row in rows.iterrows():
            team, opp = row["team"], row["opp_clean"]
            if counts[team] > 1 or counts.get(opp, 0) > 1 or team not in state.index or opp not in state.index:
                continue  # doubleheaders / teams new to the history are not comparable
            got = assemble_features(state.loc[team], state.loc[opp], team, opp, h2h,
                                    {"Home": "Home", "Away": "Away", "Neutral": "Neutral"}[row["homeaway"]], LOC)
            for name in ALL_FEATURES + LOC:
                if name in APPROXIMATE:
                    continue
                want = row[name]
                if pd.isna(want):
                    assert np.isnan(got[name]), (str(day)[:10], team, opp, name, got[name])
                else:
                    assert got[name] == pytest.approx(want, rel=1e-9, abs=1e-9), (str(day)[:10], team, opp, name)
            checked += 1
    assert checked >= 6  # the test must really compare something


def test_next_season_snapshot_applies_the_offseason_decay(matches):
    same = build_state(matches, season="2024-2025")  # no season change: no decay
    nxt = build_state(matches)  # default: the season after the latest
    expected = 1500 + 0.75 * (same["team_elo"] - 1500)
    np.testing.assert_allclose(nxt["team_elo"], expected, atol=1e-9)
    assert (nxt["game_num"] == 1).all()
    assert nxt["season_win_rate"].isna().all()  # no matches yet this season


def test_state_only_has_teams_active_in_the_latest_season(matches):
    state = build_state(matches)
    latest = matches[matches["season"] == matches["season"].max()]["team"].unique()
    assert sorted(state.index) == sorted(latest)
    assert list(state.columns) == STATE_COLUMNS


def test_h2h_table_counts_match_history(matches):
    h2h = build_h2h(matches)
    r = h2h.iloc[0]
    sub = matches[(matches["team"] == r["team"]) & (matches["opp_clean"] == r["opponent"])]
    assert (r["wins"], r["games"]) == (int(sub["win"].sum()), len(sub))
    # both directions exist and add up (no ties in volleyball)
    rev = h2h[(h2h["team"] == r["opponent"]) & (h2h["opponent"] == r["team"])].iloc[0]
    assert rev["wins"] + r["wins"] == r["games"] == rev["games"]


def test_assemble_rejects_bad_location(matches):
    state = build_state(matches)
    a, b = state.index[:2]
    with pytest.raises(ValueError):
        assemble_features(state.loc[a], state.loc[b], a, b, {}, "Mars", LOC)


def test_assemble_location_dummies_and_first_meeting(matches):
    state = build_state(matches)
    a, b = state.index[:2]
    home = assemble_features(state.loc[a], state.loc[b], a, b, {}, "Home", LOC)
    away = assemble_features(state.loc[a], state.loc[b], a, b, {}, "Away", LOC)
    neutral = assemble_features(state.loc[a], state.loc[b], a, b, {}, "Neutral", LOC)
    assert (home["loc_Home"], home["loc_Neutral"]) == (1.0, 0.0)
    assert (away["loc_Home"], away["loc_Neutral"]) == (0.0, 0.0)
    assert (neutral["loc_Home"], neutral["loc_Neutral"]) == (0.0, 1.0)
    assert np.isnan(home["h2h_win_rate"])  # empty head-to-head: filled later by training medians
    assert LOCATIONS == ("Home", "Away", "Neutral")
