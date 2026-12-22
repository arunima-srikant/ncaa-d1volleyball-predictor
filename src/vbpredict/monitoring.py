"""Track-record numbers for the website, built from the held-out predictions.

Training saves one prediction per team per match (each match appears twice, once
from each side). The scoreboard shows ONE probability per match: the two views
averaged. This module rebuilds exactly that, so the track record scores what the
page actually shows.

Every prediction here was made by a model that had not seen that season: the
walk-forward evaluation predicts each season from earlier seasons only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

MODELS = ("logreg", "xgboost")
CALIBRATION_EDGES = np.round(np.arange(0.5, 1.0001, 0.05), 2)  # favorite's probability
GAME_BUCKETS = [(1, 3, "1-3"), (4, 6, "4-6"), (7, 10, "7-10"), (11, 15, "11-15"),
                (16, 20, "16-20"), (21, 999, "21+")]


def match_level(predictions: pd.DataFrame, frame: pd.DataFrame) -> pd.DataFrame:
    """One row per match, from the point of view of its "first" team: the home
    team, or the alphabetically first team at a neutral site."""
    cols = ["match_key", "team", "date", "opp_clean", "homeaway", "result", "game_num"]
    d = predictions.merge(frame[cols], on=["match_key", "team"], how="inner")

    out = []
    for key, g in d.groupby("match_key", sort=False):
        if len(g) != 2:
            continue  # both sides are needed to rebuild the displayed probability
        home = g[g["homeaway"] == "Home"]
        first = home.iloc[0] if len(home) == 1 else g.sort_values("team").iloc[0]
        second = g[g["team"] != first["team"]].iloc[0]
        row = {
            "match_key": key, "season": first["season"], "date": first["date"],
            "team": first["team"], "opponent": second["team"], "location": first["homeaway"],
            "first_won": int(first["win"]),
            "games_in": int(min(first["game_num"], second["game_num"])),
        }
        winner = first if first["win"] == 1 else second
        row["score"] = str(winner["result"]).split()[-1] if pd.notna(winner["result"]) else ""
        for m in MODELS:  # the two views, averaged (as the scoreboard does)
            row[f"p_{m}"] = 0.5 * (first[f"p_{m}"] + 1.0 - second[f"p_{m}"])
        out.append(row)
    if not out:
        return pd.DataFrame(columns=["match_key", "season", "date", "team", "opponent", "location",
                                     "first_won", "games_in", "score", *[f"p_{m}" for m in MODELS]])
    return pd.DataFrame(out).sort_values(["date", "team"]).reset_index(drop=True)


def _scores(y: pd.Series, p: pd.Series) -> dict[str, float]:
    return {
        "n": int(len(y)),
        "accuracy": float(((p >= 0.5).astype(int) == y).mean()),
        "roc_auc": float(roc_auc_score(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "brier": float(brier_score_loss(y, p)),
    }


def calibration(matches: pd.DataFrame, model: str) -> list[dict[str, float]]:
    """How often the favorite wins, by how confident the model was. Seen from the
    favorite's side, so every bin is 50% or higher."""
    p = matches[f"p_{model}"]
    fav_p = np.maximum(p, 1 - p)
    fav_won = np.where(p >= 0.5, matches["first_won"] == 1, matches["first_won"] == 0)
    bins = np.clip(np.digitize(fav_p, CALIBRATION_EDGES[1:-1]), 0, len(CALIBRATION_EDGES) - 2)
    rows = []
    for b in range(len(CALIBRATION_EDGES) - 1):
        mask = bins == b
        if mask.any():
            rows.append({"low": float(CALIBRATION_EDGES[b]), "high": float(CALIBRATION_EDGES[b + 1]),
                         "n": int(mask.sum()), "predicted": float(fav_p[mask].mean()),
                         "actual": float(fav_won[mask].mean())})
    return rows


def by_games_in(matches: pd.DataFrame, model: str) -> list[dict[str, Any]]:
    p, y = matches[f"p_{model}"], matches["first_won"]
    rows = []
    for low, high, label in GAME_BUCKETS:
        mask = matches["games_in"].between(low, high)
        if mask.any():
            rows.append({"label": label, "n": int(mask.sum()),
                         "accuracy": float(((p[mask] >= 0.5).astype(int) == y[mask]).mean())})
    return rows


def summarize(matches: pd.DataFrame) -> dict[str, Any]:
    models: dict[str, Any] = {}
    for m in MODELS:
        p, y = matches[f"p_{m}"], matches["first_won"]
        models[m] = {
            "pooled": _scores(y, p),
            "by_season": {s: _scores(g["first_won"], g[f"p_{m}"]) for s, g in matches.groupby("season")},
            "calibration": calibration(matches, m),
            "by_games_in": by_games_in(matches, m),
        }
    return {"seasons": sorted(matches["season"].unique().tolist()), "matches": int(len(matches)),
            "models": models}


def replay(matches: pd.DataFrame, season: str) -> dict[str, Any]:
    """Every match of one held-out season: the prediction made beforehand, and what happened.
    Rows are [date, team, opponent, team's location, P(team) logreg, P(team) xgboost, team won, score]."""
    s = matches[matches["season"] == season]
    rows = [[r.date.strftime("%Y-%m-%d"), r.team, r.opponent, r.location,
             round(r.p_logreg, 4), round(r.p_xgboost, 4), int(r.first_won), r.score]
            for r in s.itertuples()]
    return {"season": season, "columns": ["date", "team", "opponent", "location", "p_logreg",
                                           "p_xgboost", "team_won", "score"], "rows": rows}


def build_monitoring(predictions: pd.DataFrame, frame: pd.DataFrame,
                     data_info: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    matches = match_level(predictions, frame)
    summary = summarize(matches)
    summary["data"] = {k: data_info.get(k) for k in ("source_repo", "ref", "commit_sha")}
    return summary, replay(matches, summary["seasons"][-1])


def save_monitoring(out_dir: Path | str, summary: dict[str, Any], replay_data: dict[str, Any]) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / "summary.json", out / "replay.json"]
    paths[0].write_text(json.dumps(summary, indent=1), encoding="utf-8")
    paths[1].write_text(json.dumps(replay_data, separators=(",", ":")), encoding="utf-8")
    return paths
