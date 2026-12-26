"""Train and evaluate the two models: Logistic Regression and XGBoost.

Seasons are labelled like "2022-2023" in the data and sorted as text, which is
also chronological order.

Evaluation is walk-forward by season. For each test season the models see only
earlier seasons, split in time order:

    train      = every season before the validation season
    validation = the season right before the test season
    test       = the season being predicted (never touched while fitting)

The validation season is used for two things: XGBoost's early stopping (how
many trees to build) and the decision threshold (the cut-off for "predict
win"). Splitting by whole seasons keeps both sides of a match together and
never lets the future leak into training, which the thesis's random 15%
validation split did not guarantee.

With six seasons (2020-2025) this gives four test seasons (2022-2025). The
first season serves as training data only, so these numbers are not directly
comparable to the thesis, which also tested on 2021.

Run it:  python -m vbpredict.train
"""

from __future__ import annotations

import json
import platform
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from vbpredict.config import Config, ModelConfig
from vbpredict.features import apply_fill_values, fit_fill_values

MODEL_NAMES = ("logreg", "xgboost")


# --- splitting ----------------------------------------------------------------
@dataclass(frozen=True)
class Split:
    """Which seasons play which role. `test` is None for the final model, whose
    test season is the future."""

    train: tuple[str, ...]
    validation: str
    test: str | None


def walk_forward_splits(seasons: list[str]) -> list[Split]:
    """One split per test season, starting at the third season."""
    seasons = sorted(seasons)
    if len(seasons) < 3:
        raise ValueError("walk-forward needs at least 3 seasons (train, validation, test)")
    return [
        Split(train=tuple(seasons[: i - 1]), validation=seasons[i - 1], test=seasons[i])
        for i in range(2, len(seasons))
    ]


def final_split(seasons: list[str]) -> Split:
    """The split used for the model that goes into the app: the newest season
    validates, everything before it trains, and the test season is the future."""
    seasons = sorted(seasons)
    if len(seasons) < 2:
        raise ValueError("need at least 2 seasons (train, validation)")
    return Split(train=tuple(seasons[:-1]), validation=seasons[-1], test=None)


# --- models -------------------------------------------------------------------
def build_logreg(cfg: ModelConfig) -> Pipeline:
    """Scaling matters for Logistic Regression: features range from 0-1 rates
    to Elo values around 1500."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=cfg.logreg_max_iter)),
    ])


def build_xgboost(cfg: ModelConfig) -> XGBClassifier:
    return XGBClassifier(**cfg.xgboost, eval_metric="logloss", random_state=cfg.seed)


def fit_model(name: str, cfg: ModelConfig, x_train, y_train, x_val, y_val):
    """Fit one model. Only XGBoost uses the validation data (early stopping)."""
    if name == "logreg":
        model = build_logreg(cfg)
        model.fit(x_train, y_train)
    elif name == "xgboost":
        model = build_xgboost(cfg)
        model.fit(x_train, y_train, eval_set=[(x_val, y_val)], verbose=False)
    else:
        raise ValueError(f"unknown model {name!r}; expected one of {MODEL_NAMES}")
    return model


def predict_win_probability(model, x) -> np.ndarray:
    """Probability that the row's team wins."""
    return model.predict_proba(x)[:, 1]


# --- metrics ------------------------------------------------------------------
def tune_threshold(p_val: np.ndarray, y_val: np.ndarray, cfg: ModelConfig) -> float:
    """The cut-off in the configured range with the best accuracy on validation
    data. Ties go to the lowest threshold."""
    y_val = np.asarray(y_val)
    candidates = np.arange(cfg.threshold_low, cfg.threshold_high + 1e-9, cfg.threshold_step)
    best_t, best_acc = float(candidates[0]), -1.0
    for t in candidates:
        acc = float(((p_val >= t).astype(int) == y_val).mean())
        if acc > best_acc:
            best_t, best_acc = float(round(t, 4)), acc
    return best_t


def score(y_true, p, threshold: float) -> dict[str, float]:
    """Headline metrics. AUC ranks teams, accuracy uses the threshold, and log
    loss and Brier score judge the probabilities themselves (lower is better)."""
    y_true = np.asarray(y_true)
    p = np.asarray(p, dtype=float)
    return {
        "n": int(len(y_true)),
        "roc_auc": float(roc_auc_score(y_true, p)),
        "accuracy": float(((p >= threshold).astype(int) == y_true).mean()),
        "log_loss": float(log_loss(y_true, p, labels=[0, 1])),
        "brier": float(brier_score_loss(y_true, p)),
    }


def pooled_scores(predictions: pd.DataFrame, model: str, seasons=None) -> dict[str, float]:
    """Metrics over the out-of-fold predictions, optionally for some seasons only.
    Each fold's own threshold decides its own accuracy."""
    rows = predictions if seasons is None else predictions[predictions["season"].isin(list(seasons))]
    correct = (rows[f"p_{model}"] >= rows[f"threshold_{model}"]).astype(int) == rows["win"]
    metrics = score(rows["win"], rows[f"p_{model}"], 0.5)
    metrics["accuracy"] = float(correct.mean())
    return metrics


# --- walk-forward evaluation --------------------------------------------------
@dataclass
class Evaluation:
    folds: list[dict[str, Any]]  # per model, per test season
    pooled: dict[str, dict[str, float]]  # per model, all test seasons together
    predictions: pd.DataFrame  # out-of-fold probabilities, one row per test row


def _rows(frame: pd.DataFrame, seasons) -> pd.DataFrame:
    return frame[frame["season"].isin(list(seasons))]


def _fill_split(train, val, test, fill_columns):
    """Fill gaps in `fill_columns` using medians from the training rows only."""
    if not fill_columns:
        return train, val, test, {}
    fill_values = fit_fill_values(train, list(fill_columns))
    return (apply_fill_values(train, fill_values), apply_fill_values(val, fill_values),
            apply_fill_values(test, fill_values) if test is not None else None, fill_values)


def evaluate_walk_forward(
    frame: pd.DataFrame, columns: list[str], cfg: ModelConfig, fill_columns: list[str] = (),
) -> Evaluation:
    """Train on the past, predict the next season, repeat. `fill_columns` are
    columns with gaps that get filled per fold from the training seasons."""
    splits = walk_forward_splits(sorted(frame["season"].unique().tolist()))
    folds: list[dict[str, Any]] = []
    pieces: list[pd.DataFrame] = []

    for split in splits:
        train, val, test, _ = _fill_split(
            _rows(frame, split.train), _rows(frame, [split.validation]),
            _rows(frame, [split.test]), fill_columns,
        )
        out = test[["match_key", "team", "season", "win"]].copy()

        for name in MODEL_NAMES:
            model = fit_model(name, cfg, train[columns], train["win"], val[columns], val["win"])
            threshold = tune_threshold(
                predict_win_probability(model, val[columns]), val["win"].to_numpy(), cfg
            )
            p_test = predict_win_probability(model, test[columns])
            out[f"p_{name}"] = p_test
            out[f"threshold_{name}"] = threshold

            record: dict[str, Any] = {
                "model": name, "test_season": split.test,
                "validation_season": split.validation,
                "train_seasons": list(split.train),
                "threshold": threshold, **score(test["win"], p_test, threshold),
            }
            if name == "xgboost":
                record["trees"] = int(model.best_iteration) + 1
            folds.append(record)
        pieces.append(out)

    predictions = pd.concat(pieces, ignore_index=True)
    pooled = {name: pooled_scores(predictions, name) for name in MODEL_NAMES}
    return Evaluation(folds=folds, pooled=pooled, predictions=predictions)


# --- final model --------------------------------------------------------------
def train_final_models(
    frame: pd.DataFrame, columns: list[str], cfg: ModelConfig, fill_columns: list[str] = (),
) -> dict[str, Any]:
    """Fit both models the way the app will use them: all seasons but the newest
    train, the newest validates (early stopping and threshold)."""
    split = final_split(sorted(frame["season"].unique().tolist()))
    train, val, _, fill_values = _fill_split(
        _rows(frame, split.train), _rows(frame, [split.validation]), None, fill_columns
    )
    result: dict[str, Any] = {"split": split, "models": {}, "thresholds": {}, "fill_values": fill_values}
    for name in MODEL_NAMES:
        model = fit_model(name, cfg, train[columns], train["win"], val[columns], val["win"])
        result["models"][name] = model
        result["thresholds"][name] = tune_threshold(
            predict_win_probability(model, val[columns]), val["win"].to_numpy(), cfg
        )
    return result


# --- saving -------------------------------------------------------------------
def save_artifacts(
    out_dir: Path, final: dict[str, Any], evaluation: Evaluation, columns: list[str],
    cfg: Config, data_info: dict[str, Any], serving: dict[str, Any] | None = None,
) -> Path:
    """Write models, out-of-fold predictions and a metrics file that records
    exactly what produced them (data commit, settings, library versions)."""
    out_dir = Path(out_dir)
    (out_dir / "models").mkdir(parents=True, exist_ok=True)

    joblib.dump(final["models"]["logreg"], out_dir / "models" / "logreg.joblib")
    final["models"]["xgboost"].save_model(out_dir / "models" / "xgboost.json")
    evaluation.predictions.to_csv(out_dir / "oof_predictions.csv", index=False)
    # The app must fill gaps in new inputs with these same training-season medians.
    (out_dir / "fill_values.json").write_text(json.dumps(final["fill_values"], indent=2))

    serving_info = None
    if serving is not None:
        serving["state"].to_csv(out_dir / "team_state.csv", index_label="team")
        serving["h2h"].to_csv(out_dir / "h2h.csv", index=False)
        serving_info = {"state_season": serving["season"], "teams": int(len(serving["state"]))}

    split = final["split"]
    report = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data": data_info,
        "features": columns,
        "final_models": {
            "train_seasons": list(split.train),
            "validation_season": split.validation,
            "thresholds": final["thresholds"],
            "xgboost_trees": int(final["models"]["xgboost"].best_iteration) + 1,
        },
        "feature_options": asdict(cfg.features),
        "serving": serving_info,
        "walk_forward": {"folds": evaluation.folds, "pooled": evaluation.pooled},
        "settings": asdict(cfg.model),
        "versions": {
            "python": platform.python_version(), "pandas": pd.__version__,
            "numpy": np.__version__, "scikit-learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
        },
    }
    path = out_dir / "metrics.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return path


def format_summary(evaluation: Evaluation) -> str:
    lines = [f"{'model':8} {'test':>6} {'AUC':>7} {'acc':>7} {'logloss':>8} {'brier':>7}"]
    for f in evaluation.folds:
        lines.append(f"{f['model']:8} {f['test_season']:>6} {f['roc_auc']:7.4f} "
                     f"{f['accuracy']:7.4f} {f['log_loss']:8.4f} {f['brier']:7.4f}")
    for name, m in evaluation.pooled.items():
        lines.append(f"{name:8} {'ALL':>6} {m['roc_auc']:7.4f} {m['accuracy']:7.4f} "
                     f"{m['log_loss']:8.4f} {m['brier']:7.4f}")
    return "\n".join(lines)


def main() -> None:
    from vbpredict.config import load_config
    from vbpredict.data import read_manifest
    from vbpredict.features import build_features
    from vbpredict.prepare import clean_matches, load_matches
    from vbpredict.monitoring import build_monitoring, save_monitoring
    from vbpredict.serving import build_h2h, build_state, next_season_label

    cfg = load_config()
    manifest = read_manifest(cfg.paths.raw_dir)
    if not manifest:
        raise SystemExit("no data found: run  python -m vbpredict.data  first")

    names = [f["filename"] for f in manifest["files"]]
    matches = clean_matches(load_matches(cfg.paths.raw_dir, names))
    returning = None
    if cfg.features.returning_production:
        from vbpredict.player_data import load_returning
        returning = load_returning(cfg)
    table = build_features(matches, cfg.features, returning)
    columns = table.model_columns
    print(f"{len(table.frame):,} rows, {len(columns)} model columns, "
          f"seasons {sorted(table.frame['season'].unique().tolist())}")

    evaluation = evaluate_walk_forward(table.frame, columns, cfg.model, table.fill_columns)
    print(format_summary(evaluation))

    final = train_final_models(table.frame, columns, cfg.model, table.fill_columns)
    data_info = {
        "source_repo": manifest["source_repo"], "ref": manifest["ref"],
        "commit_sha": manifest["commit_sha"], "rows": int(len(table.frame)),
        "files": {f["filename"]: f["sha256"] for f in manifest["files"]},
    }
    if returning is not None:
        from vbpredict.player_data import read_player_manifest
        players = read_player_manifest(cfg)
        data_info["players"] = {
            "roster_repo": players["roster_repo"], "roster_commit_sha": players["roster_commit_sha"],
            "seasons": players["seasons"],
        }
    # What the app needs to predict matches that have not been played yet.
    state = build_state(matches, cfg.features, returning=returning)
    serving = {"state": state, "h2h": build_h2h(matches), "season": next_season_label(matches["season"].max())}
    path = save_artifacts(cfg.paths.artifacts_dir, final, evaluation, columns, cfg, data_info, serving)

    # Track record for the website, built from the held-out predictions.
    summary, replay_data = build_monitoring(evaluation.predictions, table.frame, data_info)
    save_monitoring(cfg.paths.artifacts_dir / "monitoring", summary, replay_data)

    # How uncertain team strengths are, measured on the held-out seasons (for the simulator).
    from vbpredict.simulate import estimate_spreads
    sim = estimate_spreads(evaluation.predictions, table.frame)
    (cfg.paths.artifacts_dir / "simulation.json").write_text(json.dumps(sim, indent=2), encoding="utf-8")
    print("team-strength spread (log-odds), preseason:", sim["strength_spread"],
          "late season:", sim["strength_spread_late"])
    print(f"saved models and metrics to {path.parent}")


if __name__ == "__main__":
    main()
