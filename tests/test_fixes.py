"""Tests for the three switchable fixes and the experiment runner."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from vbpredict.config import ConfigError, FeatureOptions, load_config
from vbpredict.experiments import THESIS, elo_k_sweep, variants
from vbpredict.features import (
    ALL_FEATURES, COUNT_FEATURES, NEW_FEATURES, add_elo, apply_fill_values, build_features,
    fit_fill_values, model_feature_names,
)
from vbpredict.prepare import clean_matches, load_matches
from vbpredict.train import _fill_split, evaluate_walk_forward

from test_train import COLUMNS, SEASONS, SMALL, frame  # noqa: F401  (fixture reuse)

FIXTURES = Path(__file__).parent / "fixtures"
FILES = ["wvb_teammatch_div1_2023.csv", "wvb_teammatch_div1_2024.csv"]


@pytest.fixture(scope="module")
def matches():
    return clean_matches(load_matches(FIXTURES, FILES))


# --- Elo ----------------------------------------------------------------------
def _elo(matches, **kw):
    return add_elo(matches.sort_values(["team", "date"]), **kw).set_index(["match_key", "team"])


def test_single_update_at_double_k_equals_the_thesis_double_update(matches):
    """The thesis applied each match's update twice, so it behaved like K=2*32.
    One update at K=64 must give identical ratings."""
    thesis = _elo(matches, k=32.0, single_update=False)
    fixed = _elo(matches, k=64.0, single_update=True).reindex(thesis.index)
    np.testing.assert_allclose(thesis["team_elo"], fixed["team_elo"], atol=1e-9)
    np.testing.assert_allclose(thesis["opp_elo"], fixed["opp_elo"], atol=1e-9)


def test_single_update_at_k32_moves_ratings_less(matches):
    double = _elo(matches, k=32.0, single_update=False)
    single = _elo(matches, k=32.0, single_update=True).reindex(double.index)
    assert (single["team_elo"] - 1500).abs().mean() < (double["team_elo"] - 1500).abs().mean()


def test_both_sides_of_a_match_see_the_same_ratings(matches):
    e = _elo(matches, k=32.0, single_update=True).reset_index()
    pairs = e.merge(e, left_on=["match_key", "opp_clean"], right_on=["match_key", "team"])
    np.testing.assert_allclose(pairs["team_elo_x"], pairs["opp_elo_y"])


# --- count features -------------------------------------------------------------
def test_count_features_are_dropped_but_rows_are_unchanged(matches):
    default = build_features(matches)
    dropped = build_features(matches, FeatureOptions(drop_count_features=True))
    assert len(COUNT_FEATURES) == 15 and set(COUNT_FEATURES) <= set(ALL_FEATURES)
    assert len(dropped.features) == len(ALL_FEATURES) - 15
    assert not set(COUNT_FEATURES) & set(dropped.model_columns)
    assert len(dropped.frame) == len(default.frame)  # same rows survive
    assert model_feature_names(FeatureOptions()) == ALL_FEATURES


# --- medians ---------------------------------------------------------------------
def test_train_only_medians_leaves_gaps_for_the_training_step(matches):
    table = build_features(matches, FeatureOptions(train_only_medians=True))
    assert table.fill_columns == NEW_FEATURES
    assert table.frame[NEW_FEATURES].isna().any().any()
    assert not table.frame[[c for c in ALL_FEATURES if c not in NEW_FEATURES]].isna().any().any()
    assert build_features(matches).fill_columns == []


def test_fit_fill_values_uses_only_the_rows_it_is_given():
    train = pd.DataFrame({"a": [1.0, 2.0, 3.0, np.nan], "b": [10.0, np.nan, 30.0, 50.0]})
    assert fit_fill_values(train, ["a", "b"]) == {"a": 2.0, "b": 30.0}
    with pytest.raises(ValueError):
        fit_fill_values(pd.DataFrame({"a": [np.nan, np.nan]}), ["a"])


def test_apply_fill_values_fills_gaps_and_infinities_without_mutating():
    df = pd.DataFrame({"a": [1.0, np.nan, np.inf], "b": [1.0, 2.0, 3.0]})
    out = apply_fill_values(df, {"a": 9.0})
    assert out["a"].tolist() == [1.0, 9.0, 9.0] and out["b"].tolist() == [1.0, 2.0, 3.0]
    assert np.isnan(df.loc[1, "a"])  # original untouched


def test_fill_values_never_depend_on_validation_or_test_rows():
    train = pd.DataFrame({"x": [1.0, 2.0, np.nan, 3.0]})
    val = pd.DataFrame({"x": [100.0, np.nan]})
    test = pd.DataFrame({"x": [1000.0, np.nan]})
    _, v, t, fill = _fill_split(train, val, test, ["x"])
    assert fill == {"x": 2.0}
    assert v["x"].tolist() == [100.0, 2.0] and t["x"].tolist() == [1000.0, 2.0]


def test_walk_forward_runs_with_gaps_filled_per_fold(frame):  # noqa: F811
    gappy = frame.copy()
    gappy.loc[gappy.index[::7], "x3"] = np.nan
    ev = evaluate_walk_forward(gappy, COLUMNS, SMALL, fill_columns=["x3"])
    assert np.isfinite(ev.predictions[["p_logreg", "p_xgboost"]].to_numpy()).all()
    assert len(ev.predictions) == 600


# --- config ------------------------------------------------------------------------
def _write(tmp_path, extra):
    f = tmp_path / "c.yaml"
    f.write_text("data: {source_repo: o/r, ref: main, folder: f, filename_template: '{year}.csv', "
                 "first_season: 2020, last_season: null}\npaths: {raw_dir: raw, artifacts_dir: art}\n" + extra)
    return f


def test_features_section_defaults_to_the_thesis(tmp_path):
    assert load_config(_write(tmp_path, "")).features == FeatureOptions()


def test_features_section_is_read(tmp_path):
    f = load_config(_write(tmp_path, "features: {train_only_medians: true, elo_k: 64}\n")).features
    assert f.train_only_medians and not f.drop_count_features and f.elo_k == 64.0


@pytest.mark.parametrize("bad", ["features: {elo_k: 0}", "features: {drop_count_features: 1}",
                                 "features: {typo_flag: true}", "features: 5"])
def test_bad_features_section_is_rejected(tmp_path, bad):
    with pytest.raises(ConfigError):
        load_config(_write(tmp_path, bad + "\n"))


def test_project_config_turns_the_fixes_on():
    f = load_config().features
    assert f.drop_count_features and f.train_only_medians and f.elo_single_update


# --- experiments --------------------------------------------------------------------
def test_variants_switch_fixes_on_cumulatively():
    steps = variants(FeatureOptions(elo_k=64.0))
    assert steps[0][1] == THESIS
    flags = [(o.drop_count_features, o.train_only_medians, o.elo_single_update) for _, o in steps]
    assert flags == [(False, False, False), (True, False, False), (True, True, False),
                     (True, True, True), (True, True, True)]
    assert steps[3][1].elo_k == 32.0 and steps[4][1].elo_k == 64.0


def test_elo_k_sweep_uses_only_the_first_two_seasons(matches):
    sweep = elo_k_sweep(matches, ks=(16, 64))
    assert sweep["seasons"] == sorted(matches["season"].unique())[:2]
    assert set(sweep["elo_log_loss"]) == {"16", "64"}
    assert all(0 < v < 1.5 for v in sweep["elo_log_loss"].values())
