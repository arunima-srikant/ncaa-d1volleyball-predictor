from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from vbpredict.config import Config, DataConfig, FeatureOptions, PathsConfig
from vbpredict.features import build_features
from vbpredict.predictor import Predictor, UnknownTeamError
from vbpredict.prepare import clean_matches, load_matches
from vbpredict.serving import build_h2h, build_state, next_season_label
from vbpredict.train import Evaluation, save_artifacts, train_final_models

from test_train import SMALL

FIXTURES = Path(__file__).parent / "fixtures"
FILES = ["wvb_teammatch_div1_2023.csv", "wvb_teammatch_div1_2024.csv"]
OPTIONS = FeatureOptions(drop_count_features=True, train_only_medians=True, elo_single_update=True, elo_k=64.0)


@pytest.fixture(scope="module")
def predictor(tmp_path_factory):
    out = tmp_path_factory.mktemp("artifacts")
    matches = clean_matches(load_matches(FIXTURES, FILES))
    table = build_features(matches, OPTIONS)
    final = train_final_models(table.frame, table.model_columns, SMALL, table.fill_columns)
    cfg = Config(DataConfig("o/r", "main", "f", "{year}.csv", 2020, None),
                 PathsConfig(out, out), SMALL, OPTIONS)
    serving = {"state": build_state(matches, OPTIONS), "h2h": build_h2h(matches),
               "season": next_season_label(matches["season"].max())}
    empty = Evaluation([], {}, pd.DataFrame())
    save_artifacts(out, final, empty, table.model_columns, cfg, {"commit_sha": "x"}, serving)
    return Predictor.load(out)


def test_teams_come_from_the_snapshot(predictor):
    assert len(predictor.teams) >= 10 and predictor.report["serving"]["teams"] == len(predictor.teams)


def test_feature_row_matches_the_trained_column_order_and_has_no_gaps(predictor):
    a, b = predictor.teams[:2]
    row = predictor.feature_row(a, b, "Home")
    assert list(row.columns) == predictor.report["features"]
    assert not row.isna().any(axis=None) and np.isfinite(row.to_numpy()).all()


@pytest.mark.parametrize("model", ["logreg", "xgboost"])
@pytest.mark.parametrize("location", ["Home", "Away", "Neutral"])
def test_swapping_the_teams_gives_the_complementary_probability(predictor, model, location):
    a, b = predictor.teams[0], predictor.teams[5]
    flip = {"Home": "Away", "Away": "Home", "Neutral": "Neutral"}[location]
    p = predictor.predict(a, b, location, model)
    q = predictor.predict(b, a, flip, model)
    assert 0 < p.win_probability < 1
    assert p.win_probability == pytest.approx(1 - q.win_probability, abs=1e-12)
    assert p.favorite == q.favorite


def test_higher_rated_team_is_favoured_on_neutral_ground(predictor):
    elo = predictor.state["team_elo"].sort_values()
    low, high = elo.index[0], elo.index[-1]
    assert predictor.predict(high, low, "Neutral", "logreg").win_probability > 0.5


def test_home_advantage_raises_the_probability(predictor):
    a, b = predictor.teams[1], predictor.teams[7]
    home = predictor.predict(a, b, "Home", "logreg").win_probability
    away = predictor.predict(a, b, "Away", "logreg").win_probability
    assert home > away


def test_unknown_team_suggests_close_names(predictor):
    real = predictor.teams[0]
    with pytest.raises(UnknownTeamError) as err:
        predictor.predict(real[:-1] + "x", predictor.teams[1])
    assert real in err.value.suggestions and "Did you mean" in str(err.value)


@pytest.mark.parametrize("kwargs", [{"model": "forest"}, {"location": "Mars"}])
def test_bad_arguments_are_rejected(predictor, kwargs):
    with pytest.raises(ValueError):
        predictor.predict(predictor.teams[0], predictor.teams[1], **kwargs)


def test_team_cannot_play_itself(predictor):
    with pytest.raises(ValueError):
        predictor.predict(predictor.teams[0], predictor.teams[0])


def test_missing_artifacts_give_a_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="vbpredict.train"):
        Predictor.load(tmp_path)


def test_to_dict_has_everything_the_api_will_need(predictor):
    d = predictor.predict(predictor.teams[0], predictor.teams[1]).to_dict()
    assert {"team", "opponent", "location", "model", "win_probability", "favorite"} <= set(d)


def test_head_to_head_counts_match_the_table(predictor):
    h2h = predictor.state.index  # any pair with history
    table = predictor._h2h
    (a, b), (wins, games) = next((k, v) for k, v in table.items()
                                 if k[0] in h2h and k[1] in h2h and v[1] >= 1)
    r = predictor.head_to_head(a, b)
    assert (r["games"], r["team_wins"], r["opponent_wins"]) == (games, wins, games - wins)
    back = predictor.head_to_head(b, a)  # same meetings seen from the other side
    assert (back["games"], back["team_wins"]) == (games, games - wins)
    assert r["since"] == predictor.report["final_models"]["train_seasons"][0]


def test_head_to_head_is_zero_for_teams_that_never_met(predictor):
    teams = predictor.teams
    never = next(((x, y) for x in teams for y in teams
                  if x != y and (x, y) not in predictor._h2h), None)
    if never:  # the small fixture may have every pair
        assert predictor.head_to_head(*never)["games"] == 0


def test_a_predictor_without_the_feature_reports_no_roster_turnover(predictor):
    assert predictor.roster_turnover(predictor.teams[0]) == {"returning_points": None, "returning_sets": None}
