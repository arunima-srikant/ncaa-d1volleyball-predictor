import json

import joblib
import numpy as np
import pandas as pd
import pytest
from xgboost import XGBClassifier

from vbpredict.config import Config, ModelConfig
from vbpredict.train import (
    MODEL_NAMES, evaluate_walk_forward, final_split, format_summary,
    predict_win_probability, save_artifacts, score, train_final_models, tune_threshold,
    walk_forward_splits,
)

SEASONS = ["2020-2021", "2021-2022", "2022-2023", "2023-2024", "2024-2025"]
COLUMNS = ["x1", "x2", "x3"]
# Small and fast: 30 trees max instead of 2000.
SMALL = ModelConfig(xgboost={
    "n_estimators": 30, "max_depth": 3, "learning_rate": 0.2, "subsample": 0.8,
    "colsample_bytree": 0.8, "min_child_weight": 1, "gamma": 0.0, "reg_alpha": 0.0,
    "reg_lambda": 1.0, "early_stopping_rounds": 5,
})


@pytest.fixture(scope="module")
def frame():
    rng = np.random.default_rng(0)
    parts = []
    for i, season in enumerate(SEASONS):
        n = 200
        x = rng.normal(size=(n, 3))
        win = (x[:, 0] + 0.5 * x[:, 1] + rng.normal(scale=0.7, size=n) > 0).astype(int)
        parts.append(pd.DataFrame({
            "match_key": [f"{season}-{j}" for j in range(n)], "team": "T",
            "season": season, "win": win, "x1": x[:, 0], "x2": x[:, 1], "x3": x[:, 2],
        }))
    return pd.concat(parts, ignore_index=True)


def test_walk_forward_splits_are_in_time_order_and_disjoint():
    splits = walk_forward_splits(SEASONS)
    assert [s.test for s in splits] == SEASONS[2:]
    for s in splits:
        assert s.validation not in s.train and s.test not in s.train and s.test != s.validation
        assert max(s.train) < s.validation < s.test
        assert s.validation == sorted(SEASONS)[sorted(SEASONS).index(s.test) - 1]


def test_walk_forward_needs_three_seasons():
    with pytest.raises(ValueError):
        walk_forward_splits(SEASONS[:2])


def test_final_split_validates_on_newest_season():
    s = final_split(SEASONS)
    assert s.validation == SEASONS[-1] and s.train == tuple(SEASONS[:-1]) and s.test is None


def test_tune_threshold_picks_best_accuracy_in_range():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.8])
    t = tune_threshold(p, y, ModelConfig())
    assert 0.30 <= t <= 0.60  # any cut between 0.3 and 0.6 separates perfectly
    assert ((p >= t).astype(int) == y).all()


def test_tune_threshold_stays_inside_configured_range():
    y = np.array([1, 1, 1, 1])
    p = np.array([0.9, 0.9, 0.9, 0.9])
    assert 0.30 <= tune_threshold(p, y, ModelConfig()) <= 0.70


def test_score_perfect_and_uninformative():
    y = np.array([0, 1, 0, 1])
    perfect = score(y, np.array([0.01, 0.99, 0.01, 0.99]), 0.5)
    assert perfect["roc_auc"] == 1.0 and perfect["accuracy"] == 1.0 and perfect["brier"] < 0.001
    coin = score(y, np.full(4, 0.5), 0.5)
    assert coin["log_loss"] == pytest.approx(np.log(2)) and coin["brier"] == pytest.approx(0.25)


def test_evaluation_covers_each_test_season_and_model(frame):
    ev = evaluate_walk_forward(frame, COLUMNS, SMALL)
    assert len(ev.folds) == 3 * len(MODEL_NAMES)
    assert set(ev.predictions["season"]) == set(SEASONS[2:])
    assert len(ev.predictions) == 600
    assert set(ev.pooled) == set(MODEL_NAMES)
    assert ev.predictions[["p_logreg", "p_xgboost"]].apply(lambda c: c.between(0, 1)).all().all()
    for fold in ev.folds:
        assert fold["roc_auc"] > 0.7  # the synthetic signal is learnable
    assert "ALL" in format_summary(ev)


def test_evaluation_is_reproducible(frame):
    a = evaluate_walk_forward(frame, COLUMNS, SMALL).predictions
    b = evaluate_walk_forward(frame, COLUMNS, SMALL).predictions
    pd.testing.assert_frame_equal(a, b)


def test_test_season_labels_never_influence_the_fit(frame):
    """Scrambling the test season's outcomes must not change its predictions."""
    base = evaluate_walk_forward(frame, COLUMNS, SMALL).predictions
    altered = frame.copy()
    last = altered["season"] == SEASONS[-1]
    altered.loc[last, "win"] = 1 - altered.loc[last, "win"]
    new = evaluate_walk_forward(altered, COLUMNS, SMALL).predictions
    for season in SEASONS[2:]:
        a = base[base["season"] == season]["p_logreg"].to_numpy()
        b = new[new["season"] == season]["p_logreg"].to_numpy()
        np.testing.assert_allclose(a, b)


def test_save_artifacts_roundtrip(frame, tmp_path):
    ev = evaluate_walk_forward(frame, COLUMNS, SMALL)
    final = train_final_models(frame, COLUMNS, SMALL)
    path = save_artifacts(tmp_path, final, ev, COLUMNS, _config(tmp_path), {"commit_sha": "abc"})

    report = json.loads(path.read_text())
    assert report["data"]["commit_sha"] == "abc"
    assert report["features"] == COLUMNS
    assert report["final_models"]["validation_season"] == SEASONS[-1]
    assert set(report["final_models"]["thresholds"]) == set(MODEL_NAMES)

    x = frame[COLUMNS].head(20)
    lr = joblib.load(tmp_path / "models" / "logreg.joblib")
    np.testing.assert_allclose(predict_win_probability(lr, x),
                               predict_win_probability(final["models"]["logreg"], x))
    xgb = XGBClassifier()
    xgb.load_model(tmp_path / "models" / "xgboost.json")
    np.testing.assert_allclose(predict_win_probability(xgb, x),
                               predict_win_probability(final["models"]["xgboost"], x), rtol=1e-6)
    assert (tmp_path / "oof_predictions.csv").is_file()


def _config(tmp_path):
    from vbpredict.config import DataConfig, PathsConfig

    return Config(
        data=DataConfig("o/r", "main", "f", "{year}.csv", 2020, None),
        paths=PathsConfig(raw_dir=tmp_path, artifacts_dir=tmp_path),
        model=SMALL,
    )
