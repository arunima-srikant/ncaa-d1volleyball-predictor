"""Explain a prediction: which inputs pushed it toward which team.

Both models are additive on the log-odds scale, so each input's share of a
prediction can be read off exactly:

  - logistic regression: coefficient x standardized value (the value's distance
    from the training average, in standard deviations);
  - XGBoost: SHAP values from the booster itself (`pred_contribs`).

Both are measured against the same reference, an average training match. Like
the prediction, the explanation is made from each team's point of view and
averaged: the second view's contributions are flipped so they point at the same
team. The 72 inputs are rolled up into a few plain-language groups, and the
pushes are scaled to percentage points so that they add up to the move from an
even 50% to the final probability.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import xgboost as xgb

from vbpredict.predictor import _FLIP, Predictor

# group key -> (label, one-line description)
GROUPS: dict[str, tuple[str, str]] = {
    "rating": ("Team rating", "Each team's Elo strength rating, built from every result since 2020."),
    "form": ("Recent form", "Win rate over the last few matches and the current streak."),
    "record": ("Season record", "Win rate and set margins this season and over the whole data."),
    "schedule": ("Schedule strength", "How strong the opponents each team has already played were."),
    "attack": ("Attacking", "Hitting percentage, kills, errors and assists per set."),
    "serve_defense": ("Serving and defense", "Aces and digs per set."),
    "venue": ("Home court", "Where the match is played and how each team does at home and away."),
    "h2h": ("Head-to-head", "How these two teams have done against each other."),
    "roster": ("Returning players", "How much of last season's scoring and playing time is back this year."),
}

# Base statistic -> (group, plain name). Prefixes "opp_" and suffix "_diff" are
# handled by the rules below.
_BASE = {
    "team_elo": ("rating", "rating"), "elo": ("rating", "rating"), "conf_avg_elo": ("rating", "conference rating"),
    "elo_vs_conf": ("rating", "rating vs. conference"),
    "last5_win_rate": ("form", "win rate, last 5"), "last3_win_rate": ("form", "win rate, last 3"),
    "last10_win_rate": ("form", "win rate, last 10"), "ewa_win_rate": ("form", "weighted recent win rate"),
    "streak": ("form", "streak"),
    "season_win_rate": ("record", "season win rate"), "cum_win_rate": ("record", "win rate since 2020"),
    "cum_set_win_rate": ("record", "set win rate"), "cum_avg_set_margin": ("record", "average set margin"),
    "set_margin_std": ("record", "consistency of set margins"), "game_num": ("record", "matches played this season"),
    "sos": ("schedule", "schedule strength"),
    "cum_hit_pct_prev": ("attack", "hitting percentage"), "adj_hit_pct": ("attack", "hitting vs. opponent's defense"),
    "rolling_hit_pct": ("attack", "recent hitting percentage"), "kills_per_set": ("attack", "kills per set"),
    "errors_per_set": ("attack", "errors per set"), "assists_per_set": ("attack", "assists per set"),
    "aces_per_set": ("serve_defense", "aces per set"), "digs_per_set": ("serve_defense", "digs per set"),
    "home_winrate": ("venue", "home win rate"), "away_winrate": ("venue", "away win rate"),
    "h2h_win_rate": ("h2h", "head-to-head win rate"),
    "ret_pts": ("roster", "returning scoring"), "ret_sets": ("roster", "returning playing time"),
}
# Difference features: name -> (group, plain name of the gap)
_DIFF = {
    "hit_pct_diff": ("attack", "hitting percentage"), "elo_diff": ("rating", "rating"),
    "form5_diff": ("form", "win rate, last 5"), "form3_diff": ("form", "win rate, last 3"),
    "form10_diff": ("form", "win rate, last 10"), "ewa_form_diff": ("form", "weighted recent win rate"),
    "streak_diff": ("form", "streak"), "sos_diff": ("schedule", "schedule strength"),
    "set_win_rate_diff": ("record", "set win rate"), "set_margin_diff": ("record", "average set margin"),
    "adj_hit_pct_diff": ("attack", "hitting vs. opponent's defense"),
    "h2h_win_rate_diff": ("h2h", "head-to-head win rate"),
    "ret_pts_diff": ("roster", "returning scoring"), "ret_sets_diff": ("roster", "returning playing time"),
    "season_win_rate_diff": ("record", "season win rate"), "consistency_diff": ("record", "consistency of set margins"),
    "cum_win_rate_diff": ("record", "win rate since 2020"), "kills_per_set_diff": ("attack", "kills per set"),
    "errors_per_set_diff": ("attack", "errors per set"), "aces_per_set_diff": ("serve_defense", "aces per set"),
    "assists_per_set_diff": ("attack", "assists per set"), "digs_per_set_diff": ("serve_defense", "digs per set"),
    "rolling_hit_pct_diff": ("attack", "recent hitting percentage"),
}
_SPECIAL = {
    "rest_diff": ("venue", "rest days gap"), "loc_Home": ("venue", "venue"),
    "loc_Neutral": ("venue", "venue"), "opp_h2h_win_rate": ("h2h", "head-to-head win rate"),
}
DETAIL_COUNT = 8


def describe_feature(name: str) -> tuple[str, str, str]:
    """(group key, plain statistic name, owner) for one input. Owner is 'team',
    'opponent', 'gap' or 'match'. The same statistic appears several times (each
    team's own number, and the gap), so the three are shown together."""
    if name in _SPECIAL:
        group, text = _SPECIAL[name]
        return group, text, "opponent" if name.startswith("opp_") else "match"
    if name in _DIFF:
        group, text = _DIFF[name]
        return group, text, "gap"
    if name.startswith("opp_"):
        base = name[4:]
        if base not in _BASE and "team_" + base in _BASE:
            base = "team_" + base
        if base in _BASE:
            group, text = _BASE[base]
            return group, text, "opponent"
    if name in _BASE:
        group, text = _BASE[name]
        return group, text, "team"
    if name.startswith("team_") and name[5:] in _BASE:
        group, text = _BASE[name[5:]]
        return group, text, "team"
    raise KeyError(f"no explanation group for input {name!r}")


def group_of(name: str) -> str:
    return describe_feature(name)[0]


def log_odds_contributions(model, row: pd.DataFrame) -> np.ndarray:
    """Each input's push on the log-odds that the row's team wins, relative to
    an average training match. One value per column of `row`."""
    if hasattr(model, "get_booster"):
        booster = model.get_booster()
        best = getattr(model, "best_iteration", None)  # predict_proba stops at the best round
        rounds = (0, best + 1) if best is not None else (0, 0)
        values = booster.predict(xgb.DMatrix(row, feature_names=list(row.columns)),
                                 pred_contribs=True, iteration_range=rounds)
        return np.asarray(values, dtype=float)[0, :-1]
    scaler, clf = model.named_steps["scaler"], model.named_steps["clf"]
    z = scaler.transform(row)
    return (z * clf.coef_[0])[0].astype(float)


@dataclass(frozen=True)
class Factor:
    key: str
    label: str
    description: str
    push: float  # percentage points of win probability for `team` (negative favors the opponent)


@dataclass(frozen=True)
class Detail:
    label: str  # the statistic, e.g. "rating"
    group: str
    team_value: float | None  # `team`'s own number, when the statistic has one
    opponent_value: float | None
    push: float  # net push of every input built from this statistic


@dataclass(frozen=True)
class Explanation:
    team: str
    opponent: str
    model: str
    win_probability: float
    groups: list[Factor]  # largest effect first
    details: list[Detail]  # the largest individual inputs


def explain(predictor: Predictor, team: str, opponent: str, location: str = "Home",
            model: str = "logreg", rest_diff: float = 0.0) -> Explanation:
    prediction = predictor.predict(team, opponent, location, model, rest_diff)
    m = predictor.models[model]
    row_a = predictor.feature_row(team, opponent, location, rest_diff)
    row_b = predictor.feature_row(opponent, team, _FLIP[location], -rest_diff)
    # Both views' pushes, pointing at `team`.
    log_odds = 0.5 * (log_odds_contributions(m, row_a) - log_odds_contributions(m, row_b))

    total = float(log_odds.sum())
    move = (prediction.win_probability - 0.5) * 100.0
    # Spread the move from 50% across the inputs in proportion to their log-odds
    # push. The two quantities have the same sign for any real prediction.
    scale = move / total if abs(total) > 1e-9 and move * total > 0 else 0.0
    points = pd.Series(log_odds * scale, index=row_a.columns)

    info = {c: describe_feature(c) for c in row_a.columns}
    grouped = points.groupby({c: info[c][0] for c in row_a.columns}).sum()
    groups = [Factor(k, *GROUPS[k], float(grouped.get(k, 0.0))) for k in GROUPS]
    groups.sort(key=lambda f: -abs(f.push))

    # One line per statistic: its own-team, opponent and gap inputs share a push.
    stats: dict[tuple[str, str], dict] = {}
    for c in row_a.columns:
        group, stat, owner = info[c]
        entry = stats.setdefault((group, stat), {"push": 0.0, "team": None, "opponent": None})
        entry["push"] += float(points[c])
        if owner in ("team", "opponent"):
            entry[owner] = float(row_a[c].iloc[0])
    top = sorted(stats.items(), key=lambda kv: -abs(kv[1]["push"]))[:DETAIL_COUNT]
    details = [Detail(stat, group, e["team"], e["opponent"], e["push"]) for (group, stat), e in top]
    return Explanation(team, opponent, model, prediction.win_probability, groups, details)
