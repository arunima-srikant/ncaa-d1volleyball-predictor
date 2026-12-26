"""Returning production inside the features, the serving snapshot and the config."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from vbpredict.config import ConfigError, FeatureOptions, PlayersConfig, load_config
from vbpredict.experiments import variants
from vbpredict.explain import describe_feature
from vbpredict.features import (
    ALL_FEATURES, RETURNING_FEATURES, RETURNING_NEUTRAL, build_features, build_raw_features,
    model_feature_names,
)
from vbpredict.prepare import clean_matches, load_matches
from vbpredict.serving import assemble_features, build_h2h, build_state, h2h_lookup

FIXTURES = Path(__file__).parent / "fixtures"
FILES = ["wvb_teammatch_div1_2023.csv", "wvb_teammatch_div1_2024.csv"]
ON = FeatureOptions(drop_count_features=True, train_only_medians=True, elo_single_update=True,
                    elo_k=64.0, returning_production=True)
LOC = ["loc_Home", "loc_Neutral"]


@pytest.fixture(scope="module")
def matches():
    return clean_matches(load_matches(FIXTURES, FILES))


@pytest.fixture(scope="module")
def returning(matches):
    """A believable table for every team and season, with one team deliberately missing."""
    rng = np.random.default_rng(3)
    rows = [(season, team, rng.uniform(0.3, 0.9), rng.uniform(0.3, 0.9))
            for season in [*sorted(matches["season"].unique()), "2025-2026"]
            for team in sorted(matches["team"].unique())]
    table = pd.DataFrame(rows, columns=["season", "team", "ret_pts", "ret_sets"])
    return table[table["team"] != sorted(matches["team"].unique())[0]]  # first team has no figures


def test_feature_names_include_the_returning_features_only_when_switched_on():
    assert model_feature_names(FeatureOptions()) == ALL_FEATURES
    assert model_feature_names(ON)[-len(RETURNING_FEATURES):] == RETURNING_FEATURES


def test_building_without_the_table_is_a_clear_error(matches):
    with pytest.raises(ValueError, match="returning-production table"):
        build_raw_features(matches, ON)


def test_returning_features_are_attached_to_the_right_team_and_opponent(matches, returning):
    frame = build_features(matches, ON, returning).frame
    table = returning.set_index(["season", "team"])
    row = frame[frame["team"] == sorted(matches["team"].unique())[1]].iloc[5]
    assert row["ret_pts"] == pytest.approx(table.loc[(row["season"], row["team"]), "ret_pts"])
    opp = row["opp_clean"]
    assert row["opp_ret_pts"] == pytest.approx(table.loc[(row["season"], opp), "ret_pts"])
    assert row["ret_pts_diff"] == pytest.approx(row["ret_pts"] - row["opp_ret_pts"])
    assert frame[RETURNING_FEATURES].notna().all(axis=None)


def test_a_team_without_a_figure_gets_the_neutral_share_and_a_zero_gap(matches, returning):
    missing = sorted(matches["team"].unique())[0]
    frame = build_features(matches, ON, returning).frame
    mine = frame[frame["team"] == missing]
    assert (mine["ret_pts"] == RETURNING_NEUTRAL).all() and (mine["ret_pts_diff"] == 0).all()
    assert (mine["ret_known"] == 0).all()
    theirs = frame[frame["opp_clean"] == missing]
    assert (theirs["opp_ret_sets"] == RETURNING_NEUTRAL).all() and (theirs["ret_sets_diff"] == 0).all()


def test_the_rest_of_the_features_do_not_change(matches, returning):
    base = ON.__class__(**{**ON.__dict__, "returning_production": False})
    with_ret = build_features(matches, ON, returning).frame.set_index(["match_key", "team"])
    without = build_features(matches, base).frame.set_index(["match_key", "team"])
    pd.testing.assert_frame_equal(with_ret[model_feature_names(base)].sort_index(),
                                  without[model_feature_names(base)].sort_index())


def test_serving_reproduces_the_training_returning_features(matches, returning):
    from test_serving import APPROXIMATE
    full = build_raw_features(matches, ON, returning)[0]
    day = sorted(matches[matches["season"] == matches["season"].max()]["date"].unique())[-3]
    history = matches[matches["date"] < day]
    season = matches.loc[matches["date"] == day, "season"].iloc[0]
    state = build_state(history, ON, season=season, date=day, returning=returning)
    h2h = h2h_lookup(build_h2h(history))
    rows = full[full["date"] == day]
    counts = rows.groupby("team").size()
    checked = 0
    for _, row in rows.iterrows():
        team, opp = row["team"], row["opp_clean"]
        if counts[team] > 1 or counts.get(opp, 0) > 1 or team not in state.index or opp not in state.index:
            continue
        got = assemble_features(state.loc[team], state.loc[opp], team, opp, h2h, row["homeaway"], LOC)
        for name in RETURNING_FEATURES:
            assert got[name] == pytest.approx(row[name], abs=1e-12), (team, opp, name)
        checked += 1
    assert checked >= 3


def test_the_state_marks_which_teams_have_a_real_figure(matches, returning):
    state = build_state(matches, ON, returning=returning)
    assert set(state.index[state["ret_known"] == 0]) <= {sorted(matches["team"].unique())[0]}
    assert (state.loc[state["ret_known"] == 1, "ret_pts"] != RETURNING_NEUTRAL).all()


def test_every_returning_feature_has_an_explanation_group():
    for name in RETURNING_FEATURES:
        assert describe_feature(name)[0] == "roster"


def test_the_impact_table_adds_the_players_step_only_when_it_is_configured():
    assert len(variants(FeatureOptions(elo_k=64.0))) == 5
    steps = variants(FeatureOptions(elo_k=64.0, returning_production=True))
    assert len(steps) == 6 and steps[-1][1].returning_production and not steps[4][1].returning_production


# --- configuration --------------------------------------------------------------------
def write(tmp_path, extra):
    text = (Path(__file__).parents[1] / "config.yaml").read_text() + extra
    path = tmp_path / "config.yaml"
    path.write_text(text)
    return path


def test_the_shipped_config_turns_returning_production_on():
    cfg = load_config()
    assert cfg.features.returning_production
    assert cfg.players.roster_repo == "Sports-Roster-Data/womens-volleyball"
    assert cfg.paths.players_dir == cfg.paths.raw_dir / "players"


def test_players_section_validation(tmp_path):
    text = (Path(__file__).parents[1] / "config.yaml").read_text()
    bad = {"roster_repo: Sports-Roster-Data/womens-volleyball": "roster_repo: nonsense",
           'roster_template: "vb_rosters_{season}.csv"': 'roster_template: "rosters.csv"',
           'player_season_template: "wvb_playerseason_div1_{year}.csv"': 'player_season_template: "ps.csv"'}
    for old, new in bad.items():
        path = tmp_path / "c.yaml"
        path.write_text(text.replace(old, new))
        with pytest.raises(ConfigError):
            load_config(path)
    path = tmp_path / "c.yaml"
    path.write_text(text + "  surprise: 1\n")
    with pytest.raises(ConfigError, match="unknown 'players'"):
        load_config(path)


def test_an_omitted_players_section_keeps_the_defaults(tmp_path):
    text = (Path(__file__).parents[1] / "config.yaml").read_text().split("\nplayers:")[0] + "\n"
    path = tmp_path / "c.yaml"
    path.write_text(text)
    assert load_config(path).players == PlayersConfig()


# --- a predictor that uses the feature --------------------------------------------------
@pytest.fixture(scope="module")
def predictor(tmp_path_factory, matches, returning):
    from vbpredict.config import Config, DataConfig, PathsConfig
    from vbpredict.predictor import Predictor
    from vbpredict.serving import next_season_label
    from vbpredict.train import Evaluation, save_artifacts, train_final_models
    from test_train import SMALL

    out = tmp_path_factory.mktemp("artifacts")
    table = build_features(matches, ON, returning)
    final = train_final_models(table.frame, table.model_columns, SMALL, table.fill_columns)
    cfg = Config(DataConfig("o/r", "main", "f", "{year}.csv", 2020, None), PathsConfig(out, out), SMALL, ON)
    nxt = next_season_label(matches["season"].max())
    serving = {"state": build_state(matches, ON, returning=returning), "h2h": build_h2h(matches), "season": nxt}
    save_artifacts(out, final, Evaluation([], {}, pd.DataFrame()), table.model_columns, cfg, {"commit_sha": "x"}, serving)
    return Predictor.load(out)


def test_the_predictor_reports_roster_turnover(predictor, matches, returning):
    teams = predictor.teams
    known = predictor.roster_turnover(teams[1])
    want = returning[(returning["season"] == "2025-2026") & (returning["team"] == teams[1])].iloc[0]
    assert known["returning_points"] == pytest.approx(want["ret_pts"])
    assert known["returning_sets"] == pytest.approx(want["ret_sets"])
    first = sorted(matches["team"].unique())[0]
    if first in teams:
        assert predictor.roster_turnover(first) == {"returning_points": None, "returning_sets": None}


def test_predictions_with_the_feature_are_still_complementary(predictor):
    a, b = predictor.teams[2], predictor.teams[8]
    p = predictor.predict(a, b, "Home", "logreg").win_probability
    q = predictor.predict(b, a, "Away", "logreg").win_probability
    assert p + q == pytest.approx(1.0, abs=1e-9)
    assert "ret_pts" in predictor.columns and predictor.feature_row(a, b, "Home")["ret_pts"].iloc[0] > 0
