"""How teams play, as opposed to how good they are.

    python -m vbpredict.styles

Every team gets a position on two plain-language scales, measured from last
season's box scores:

  - Rally length: how long points last. Teams with many attacks and many digs
    (saves of an opponent's attack) per set play long rallies; teams with few
    play short ones.
  - Serve aggression: how hard a team serves. Aggressive servers get more aces
    (serves the opponent cannot return) and also miss more serves.

Two scales with two ends each give four styles. The honest picture is a
spectrum, not four separate types (a clustering test found no clean groups, with
silhouette scores around 0.15), so the split is made at the middle of each scale
and a team close to the line is marked borderline. Each team also gets a profile
of five qualities as percentiles among all teams that season.

The matchup table then asks a question the main model cannot answer by itself:
when one style meets another, does the result differ from what the ratings
predicted? It uses the walk-forward predictions, so the expected result never
saw the match.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

MIN_MATCHES = 10  # a team-season with fewer matches is too thin to describe
BORDERLINE = 0.25  # closer than this to a scale's middle counts as borderline
FIRST_SEASON_WITH_RECEPTIONS = "2022-2023"

STYLES = {
    "LA": {"name": "Hard servers, long rallies", "rally": "long", "serve": "aggressive",
           "summary": ("Serves aggressively, so it earns more aces (serves the opponent cannot return) and also "
                       "misses more serves. Rallies last a long time, with plenty of attacks and plenty of digs.")},
    "LC": {"name": "Safe servers, long rallies", "rally": "long", "serve": "careful",
           "summary": ("Serves safely and rarely misses. Rallies last a long time, so the team wins many of its "
                       "points by keeping the ball alive with digs until the other side makes a mistake.")},
    "SA": {"name": "Hard servers, short rallies", "rally": "short", "serve": "aggressive",
           "summary": ("Serves aggressively, with more aces and more missed serves. Points end quickly, with "
                       "fewer attacks and digs per set than most teams.")},
    "SC": {"name": "Safe servers, short rallies", "rally": "short", "serve": "careful",
           "summary": ("Serves safely and rarely misses. Points end quickly, with fewer attacks and digs per set "
                       "than most teams.")},
}

# The five qualities shown on a team's profile, each as a percentile among that season's teams.
PROFILE = {
    "rally_length": "Rally length",
    "serve_aggression": "Serve aggression",
    "hitting_power": "Hitting power",
    "hitting_mistakes": "Hitting mistakes",
    "net_defense": "Blocking",
}

STAT_LABELS = {
    "attacks": "Attack attempts per set", "kill_rate": "Share of attacks that win the point",
    "error_rate": "Share of attacks that give the point away", "blocks": "Blocks per set",
    "digs": "Digs per set", "aces": "Aces per set", "serve_err": "Missed serves per set",
}

_COUNTS = ["S", "Kills", "Errors", "Total Attacks", "Aces", "SErr", "Digs", "RetAtt", "RErr",
           "Block Solos", "Block Assists"]


def team_season_stats(raw: pd.DataFrame, min_matches: int = MIN_MATCHES) -> pd.DataFrame:
    """One row per (season, team): per-set playing statistics from the box scores."""
    df = raw[raw["Result"].astype(str).str.match(r"^[WL]")].copy()
    for c in _COUNTS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    # A blank in these columns means none were recorded.
    df[["Aces", "SErr", "Block Solos", "Block Assists"]] = df[["Aces", "SErr", "Block Solos", "Block Assists"]].fillna(0)
    g = df.groupby(["Season", "Team"])[_COUNTS].sum(min_count=1)
    g["matches"] = df.groupby(["Season", "Team"]).size()
    g = g[(g["matches"] >= min_matches) & (g["S"] > 0) & (g["Total Attacks"] > 0)]
    return pd.DataFrame({
        "matches": g["matches"],
        "attacks": g["Total Attacks"] / g["S"],
        "kill_rate": g["Kills"] / g["Total Attacks"],
        "error_rate": g["Errors"] / g["Total Attacks"],
        "blocks": (g["Block Solos"] + 0.5 * g["Block Assists"]) / g["S"],
        "digs": g["Digs"] / g["S"],
        "aces": g["Aces"] / g["S"],
        "serve_err": g["SErr"] / g["S"],
    })


def _z(x: pd.Series) -> pd.Series:
    return (x - x.mean()) / x.std(ddof=0)


def style_scores(stats: pd.DataFrame) -> pd.DataFrame:
    """Position on each scale (0 is the middle of that season's teams) and the
    percentile profile. Everything is judged against the same season's teams, so
    a change in how the sport is played does not shift the groups."""
    s = stats.groupby(level=0, group_keys=False).transform(_z)
    out = pd.DataFrame(index=stats.index)
    out["rally"] = (s["attacks"] + s["digs"]) / 2
    out["serve"] = (s["aces"] + s["serve_err"]) / 2
    for col in ("rally", "serve"):  # scale to unit spread so the borderline margin means the same on both
        out[col] = out.groupby(level=0)[col].transform(_z)
    pct = lambda x: x.groupby(level=0).rank(pct=True) * 100  # noqa: E731
    out["rally_length"] = pct(out["rally"])
    out["serve_aggression"] = pct(out["serve"])
    out["hitting_power"] = pct(stats["kill_rate"])
    out["hitting_mistakes"] = pct(stats["error_rate"])
    out["net_defense"] = pct(stats["blocks"])
    return out


def classify(rally: float, serve: float) -> tuple[str, bool]:
    key = ("L" if rally >= 0 else "S") + ("A" if serve >= 0 else "C")
    return key, bool(abs(rally) < BORDERLINE or abs(serve) < BORDERLINE)


def _league_means(stats: pd.DataFrame) -> dict[str, Any]:
    """The typical team's numbers in the latest season, for comparison."""
    season = stats.index.get_level_values(0).max()
    latest = stats.loc[season]
    return {"season": season, **{k: round(float(latest[k].mean()), 4) for k in STAT_LABELS}}


def team_styles(stats: pd.DataFrame, scores: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Each team's style from its most recent season with enough matches."""
    out: dict[str, dict[str, Any]] = {}
    for team, g in stats.groupby(level=1):
        season = g.index.get_level_values(0).max()
        st, sc = stats.loc[(season, team)], scores.loc[(season, team)]
        key, borderline = classify(sc["rally"], sc["serve"])
        out[team] = {
            "style": key, "borderline": borderline, "season": season, "matches": int(st["matches"]),
            "rally": round(float(sc["rally"]), 3), "serve": round(float(sc["serve"]), 3),
            "profile": {k: round(float(sc[k]), 1) for k in PROFILE},
            "stats": {k: round(float(st[k]), 4) for k in STAT_LABELS},
        }
    return out


def style_table(stats: pd.DataFrame, scores: pd.DataFrame) -> pd.Series:
    """The style of every (season, team), for matching against results."""
    return pd.Series([classify(r, s)[0] for r, s in zip(scores["rally"], scores["serve"])], index=scores.index)


def previous_season_labels(labels: pd.Series) -> pd.Series:
    """Move each team's style one season forward: its style going into season S is
    the one measured in season S-1. Teams with no earlier season get no label."""
    seasons = sorted(labels.index.get_level_values(0).unique())
    following = dict(zip(seasons, seasons[1:]))
    moved = {(following[season], team): style for (season, team), style in labels.items() if season in following}
    return pd.Series(moved, dtype=object)


def matchups(matches: pd.DataFrame, labels: pd.Series) -> dict[str, Any]:
    """For each pair of styles: how often the first won, against what the ratings
    expected. `matches` has one row per match (monitoring.match_level)."""
    d = matches.copy()
    d["sa"] = [labels.get((s, t)) for s, t in zip(d["season"], d["team"])]
    d["sb"] = [labels.get((s, t)) for s, t in zip(d["season"], d["opponent"])]
    d = d.dropna(subset=["sa", "sb"])
    d["p"] = (d["p_logreg"] + d["p_xgboost"]) / 2
    cells = []
    for a in STYLES:
        for b in STYLES:
            fwd = d[(d["sa"] == a) & (d["sb"] == b)]
            rev = d[(d["sa"] == b) & (d["sb"] == a)]
            won = np.concatenate([fwd["first_won"].to_numpy(), 1 - rev["first_won"].to_numpy()])
            exp = np.concatenate([fwd["p"].to_numpy(), 1 - rev["p"].to_numpy()])
            if a == b or len(won) == 0:
                cells.append({"row": a, "col": b, "n": int(len(won) // (2 if a == b else 1)),
                              "actual": None, "expected": None, "gap": None, "se": None})
                continue
            se = float(np.sqrt((exp * (1 - exp)).sum()) / len(won))
            cells.append({"row": a, "col": b, "n": int(len(won)), "actual": float(won.mean()),
                          "expected": float(exp.mean()), "gap": float(won.mean() - exp.mean()), "se": se})
    return {"matches": int(len(d)), "cells": cells,
            "seasons": sorted({str(s) for s in d["season"].unique()})}


def style_summaries(teams: dict[str, dict[str, Any]], ratings: dict[str, float] | None = None) -> list[dict[str, Any]]:
    out = []
    for key, info in STYLES.items():
        members = [t for t, v in teams.items() if v["style"] == key]
        row = {"key": key, **info, "teams": len(members)}
        if ratings:
            rated = sorted((t for t in members if t in ratings), key=lambda t: -ratings[t])
            row["average_rating"] = float(np.mean([ratings[t] for t in rated])) if rated else None
            row["examples"] = rated[:3]
        out.append(row)
    return out


def build_report(raw: pd.DataFrame, match_rows: pd.DataFrame | None, ratings: dict[str, float] | None = None) -> dict[str, Any]:
    stats = team_season_stats(raw)
    # reception errors need attempts, which only exist from 2022-23; the scales here do not use them
    scores = style_scores(stats)
    teams = team_styles(stats, scores)
    report = {
        "min_matches": MIN_MATCHES, "borderline": BORDERLINE,
        "scales": {"rally": "Attacks and digs per set", "serve": "Aces and missed serves per set"},
        "profile": PROFILE, "stat_labels": STAT_LABELS,
        "league": _league_means(stats),
        "styles": style_summaries(teams, ratings), "teams": teams,
    }
    if match_rows is not None and len(match_rows):
        labels = style_table(stats, scores)
        # Honest version: a team's style going into the season, from the season before.
        report["matchups"] = matchups(match_rows, previous_season_labels(labels))
        # The trap: judging style from the same season's box scores already contains the results.
        report["matchups_same_season"] = matchups(match_rows, labels)
    return report


def main() -> None:
    from vbpredict.config import load_config
    from vbpredict.data import read_manifest
    from vbpredict.features import build_features
    from vbpredict.monitoring import match_level
    from vbpredict.prepare import clean_matches, load_matches

    cfg = load_config()
    manifest = read_manifest(cfg.paths.raw_dir)
    if not manifest:
        raise SystemExit("no data found: run  python -m vbpredict.data  first")
    raw = load_matches(cfg.paths.raw_dir, [f["filename"] for f in manifest["files"]])
    art = Path(cfg.paths.artifacts_dir)
    preds_file, state_file = art / "oof_predictions.csv", art / "team_state.csv"
    if not preds_file.is_file():
        raise SystemExit("run  python -m vbpredict.train  first")
    returning = None
    if cfg.features.returning_production:
        from vbpredict.player_data import load_returning
        returning = load_returning(cfg)
    table = build_features(clean_matches(raw), cfg.features, returning)
    rows = match_level(pd.read_csv(preds_file), table.frame)
    ratings = pd.read_csv(state_file).set_index("team")["team_elo"].to_dict() if state_file.is_file() else None
    report = build_report(raw, rows, ratings)
    out = art / "styles.json"
    out.write_text(json.dumps(report, separators=(",", ":")), encoding="utf-8")
    print(f"saved {out}: {len(report['teams'])} teams")
    for s in report["styles"]:
        print(f"  {s['name']:30} {s['teams']:3} teams  e.g. {', '.join(s.get('examples', []))}")


if __name__ == "__main__":
    main()
