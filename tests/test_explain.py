"""Tests for the prediction explanations."""

import numpy as np
import pytest

from vbpredict.explain import GROUPS, describe_feature, explain, log_odds_contributions
from vbpredict.predictor import _FLIP
from vbpredict.train import predict_win_probability

from test_predictor import predictor  # noqa: F401  (fixture)


def test_every_model_input_belongs_to_a_known_group(predictor):
    for name in predictor.columns:
        group, stat, owner = describe_feature(name)
        assert group in GROUPS and stat and owner in ("team", "opponent", "gap", "match")


def test_an_unknown_input_is_a_clear_error():
    with pytest.raises(KeyError, match="no explanation group"):
        describe_feature("brand_new_feature")


def test_logreg_contributions_add_up_to_the_models_own_log_odds(predictor):
    a, b = predictor.teams[0], predictor.teams[4]
    row = predictor.feature_row(a, b, "Home")
    model = predictor.models["logreg"]
    total = log_odds_contributions(model, row).sum() + model.named_steps["clf"].intercept_[0]
    p = predict_win_probability(model, row)[0]
    assert 1 / (1 + np.exp(-total)) == pytest.approx(p, abs=1e-9)


def test_xgboost_contributions_add_up_to_the_models_own_log_odds(predictor):
    import xgboost as xgb
    a, b = predictor.teams[0], predictor.teams[4]
    row = predictor.feature_row(a, b, "Home")
    model = predictor.models["xgboost"]
    contribs = log_odds_contributions(model, row)
    best = getattr(model, "best_iteration", None)
    rounds = (0, best + 1) if best is not None else (0, 0)
    bias = model.get_booster().predict(xgb.DMatrix(row, feature_names=list(row.columns)),
                                       pred_contribs=True, iteration_range=rounds)[0, -1]
    p = predict_win_probability(model, row)[0]
    assert 1 / (1 + np.exp(-(contribs.sum() + bias))) == pytest.approx(p, abs=1e-4)


@pytest.mark.parametrize("model", ["logreg", "xgboost"])
def test_group_pushes_add_up_to_the_move_from_fifty_percent(predictor, model):
    a, b = predictor.teams[1], predictor.teams[7]
    e = explain(predictor, a, b, "Home", model)
    assert sum(g.push for g in e.groups) == pytest.approx((e.win_probability - 0.5) * 100, abs=1e-6)
    assert [abs(g.push) for g in e.groups] == sorted((abs(g.push) for g in e.groups), reverse=True)
    assert sum(d.push for d in e.details) <= sum(abs(d.push) for d in e.details) + 1e-9


@pytest.mark.parametrize("model", ["logreg", "xgboost"])
@pytest.mark.parametrize("location", ["Home", "Away", "Neutral"])
def test_swapping_the_teams_flips_every_push(predictor, model, location):
    a, b = predictor.teams[2], predictor.teams[9]
    p = explain(predictor, a, b, location, model)
    q = explain(predictor, b, a, _FLIP[location], model)
    pushes = {g.key: g.push for g in p.groups}
    for g in q.groups:
        assert g.push == pytest.approx(-pushes[g.key], abs=1e-6)


def test_the_rating_line_carries_both_teams_numbers(predictor):
    elo = predictor.state["team_elo"].sort_values()
    a, b = elo.index[-1], elo.index[0]  # the biggest rating gap there is
    e = explain(predictor, a, b, "Neutral", "logreg")
    rating = next(d for d in e.details if d.label == "rating")
    assert rating.team_value == pytest.approx(elo[a]) and rating.opponent_value == pytest.approx(elo[b])
    assert rating.push > 0
