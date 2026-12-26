"""Pre-match feature engineering.

Every feature describes what was known BEFORE a match started: it is computed
only from earlier matches, using shifted windows, so the outcome of the match
being predicted never leaks in. Features come in "team" and "opp" (opponent)
versions plus their difference.

The functions below are a faithful port of the thesis pipeline, one function
per feature group, applied in the same order. Order matters: several steps
sort the table, and later steps rely on that row order.

Two deliberate differences from the thesis script, neither changing a value:
- the Elo step sorts by date with a stable sort, so rows that share a date keep
  a fixed order on every machine (the thesis used numpy's default sort, whose
  order for ties varies by platform);
- opponent lookups are vectorized instead of looping row by row.

Three known weaknesses of the thesis code can be switched off with
FeatureOptions (config.yaml, section "features"); their measured effect is
reported by `python -m vbpredict.experiments`:
  - raw season-spanning totals that grow every year (drop_count_features),
  - median filling over all seasons including test (train_only_medians),
  - the Elo update applied twice per match (elo_single_update).
The defaults reproduce the thesis exactly.
"""

from __future__ import annotations

import warnings
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from vbpredict.config import FeatureOptions

# --- Elo settings -----------------------------------------------------------
K = 32  # default step size: how far one result moves a rating (see FeatureOptions.elo_k)
SEASON_DECAY = 0.75  # at each new season, ratings shrink 25% toward 1500
BASE_RATING = 1500

# --- Feature lists ----------------------------------------------------------
# Rows missing any CORE feature are dropped; missing NEW features are filled.
CORE_FEATURES = [
    "cum_hit_pct_prev", "cum_kills_prev", "cum_errors_prev",
    "cum_aces_prev", "cum_assists_prev", "cum_digs_prev",
    "opp_cum_hit_pct_prev", "opp_cum_kills_prev", "opp_cum_errors_prev",
    "opp_cum_aces_prev", "opp_cum_assists_prev", "opp_cum_digs_prev",
    "hit_pct_diff", "kills_diff", "errors_diff",
    "aces_diff", "assists_diff", "digs_diff",
    "team_elo", "opp_elo", "elo_diff",
    "form5_diff", "last5_win_rate", "opp_last5_win_rate",
    "rest_diff",
    "sos", "opp_sos", "sos_diff",
]

NEW_FEATURES = [
    # set dominance
    "cum_set_win_rate", "opp_cum_set_win_rate", "set_win_rate_diff",
    "cum_avg_set_margin", "opp_cum_avg_set_margin", "set_margin_diff",
    # home/away win rates
    "team_home_winrate", "team_away_winrate",
    "opp_home_winrate", "opp_away_winrate",
    # opponent-adjusted hitting
    "adj_hit_pct", "adj_hit_pct_diff",
    # exponentially weighted momentum
    "ewa_win_rate", "opp_ewa_win_rate", "ewa_form_diff",
    # head-to-head
    "h2h_win_rate", "opp_h2h_win_rate", "h2h_win_rate_diff",
    # season win rate
    "season_win_rate", "opp_season_win_rate", "season_win_rate_diff",
    # consistency
    "set_margin_std", "opp_set_margin_std", "consistency_diff",
    # cumulative win rate
    "cum_win_rate", "opp_cum_win_rate", "cum_win_rate_diff",
    # per-set stats
    "kills_per_set", "opp_kills_per_set", "kills_per_set_diff",
    "errors_per_set", "opp_errors_per_set", "errors_per_set_diff",
    "aces_per_set", "opp_aces_per_set", "aces_per_set_diff",
    "assists_per_set", "opp_assists_per_set", "assists_per_set_diff",
    "digs_per_set", "opp_digs_per_set", "digs_per_set_diff",
    # rolling hit percentage
    "rolling_hit_pct", "opp_rolling_hit_pct", "rolling_hit_pct_diff",
    # streak
    "streak", "opp_streak", "streak_diff",
    # additional rolling form
    "last3_win_rate", "opp_last3_win_rate", "form3_diff",
    "last10_win_rate", "opp_last10_win_rate", "form10_diff",
    # conference and game context
    "conf_avg_elo", "elo_vs_conf", "game_num",
]

ALL_FEATURES = CORE_FEATURES + NEW_FEATURES

# Raw season-spanning totals. They never reset, so they grow every year
# (median kills so far: 377 in 2020-21, 6,707 in 2025-26). A model trained on
# early seasons sees values far outside its training range, and the features
# partly encode "which year is it". The per-set rates cover the same ground.
COUNT_FEATURES = [
    f"{prefix}cum_{stat}_prev"
    for prefix in ("", "opp_")
    for stat in ("kills", "errors", "aces", "assists", "digs")
] + ["kills_diff", "errors_diff", "aces_diff", "assists_diff", "digs_diff"]


# Roster turnover: the share of last season's points (and sets played) scored by
# players who are on this season's preseason roster. Switched on with
# FeatureOptions.returning_production; built from player files, see players.py.
RETURNING_FEATURES = [
    "ret_pts", "ret_sets", "opp_ret_pts", "opp_ret_sets", "ret_pts_diff", "ret_sets_diff",
]
# A team with no figure (the first season in the data has no season before it, and a
# few teams are missing from the roster files) gets this typical share. It is a fixed
# number, not a fitted one, so a first training fold with no figures at all still works.
RETURNING_NEUTRAL = 0.6


def model_feature_names(options: FeatureOptions) -> list[str]:
    """The features a model trains on, given the options."""
    names = list(ALL_FEATURES)
    if options.drop_count_features:
        names = [f for f in names if f not in COUNT_FEATURES]
    if options.returning_production:
        names += RETURNING_FEATURES
    return names


@dataclass(frozen=True)
class FeatureTable:
    """Matches with their features. `model_columns` is what a model trains on."""

    frame: pd.DataFrame
    features: list[str]
    location_columns: list[str]
    # Columns left unfilled in `frame` because they must be filled per
    # training fold (see fit_fill_values); empty when already filled.
    fill_columns: list[str] = field(default_factory=list)

    @property
    def model_columns(self) -> list[str]:
        return self.features + self.location_columns


# --- helpers ----------------------------------------------------------------
def opponent_value(df: pd.DataFrame, col: str) -> np.ndarray:
    """For each row, the value of `col` on the opponent's row of the same match."""
    values = df.set_index(["match_key", "team"])[col]
    values = values[~values.index.duplicated(keep="last")]
    keys = pd.MultiIndex.from_arrays([df["match_key"], df["opp_clean"]])
    return values.reindex(keys).to_numpy(dtype=float)


def _add_opponent(df: pd.DataFrame, col: str, name: str | None = None) -> None:
    df[name or f"opp_{col}"] = opponent_value(df, col)


def add_returning_production(df: pd.DataFrame, returning: pd.DataFrame) -> pd.DataFrame:
    """Add each team's returning-production share, the opponent's, and the gap.

    `returning` has season, team, ret_pts, ret_sets (see players.returning_production).
    Gaps in a share become RETURNING_NEUTRAL; a gap between two teams is 0 unless
    both have a real figure. `ret_known` marks the real ones (used when serving)."""
    table = returning.drop_duplicates(["season", "team"]).set_index(["season", "team"])
    own = pd.MultiIndex.from_arrays([df["season"], df["team"]])
    opp = pd.MultiIndex.from_arrays([df["season"], df["opp_clean"]])
    for stat in ("ret_pts", "ret_sets"):
        mine = table[stat].reindex(own).to_numpy(dtype=float)
        theirs = table[stat].reindex(opp).to_numpy(dtype=float)
        df[f"{stat}_diff"] = np.where(np.isnan(mine) | np.isnan(theirs), 0.0, mine - theirs)
        df[stat] = np.where(np.isnan(mine), RETURNING_NEUTRAL, mine)
        df[f"opp_{stat}"] = np.where(np.isnan(theirs), RETURNING_NEUTRAL, theirs)
        if stat == "ret_pts":
            df["ret_known"] = (~np.isnan(mine)).astype(float)
    return df


# --- feature groups ---------------------------------------------------------
def add_cumulative_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Season-spanning totals of kills, errors, etc. before each match."""
    for col, cum_name in [
        ("kills", "cum_kills"), ("errors", "cum_errors"),
        ("attempts", "cum_attempts"), ("aces", "cum_aces"),
        ("assists", "cum_assists"), ("digs", "cum_digs"),
    ]:
        df[cum_name] = df.groupby("team")[col].transform(lambda x: x.expanding().sum())

    df["cum_hit_pct"] = (df["cum_kills"] - df["cum_errors"]) / df["cum_attempts"].replace(0, np.nan)

    # "prev" versions: shifted by one, so they exclude the current match.
    for col, prev_name in [
        ("cum_kills", "cum_kills_prev"), ("cum_errors", "cum_errors_prev"),
        ("cum_aces", "cum_aces_prev"), ("cum_assists", "cum_assists_prev"),
        ("cum_digs", "cum_digs_prev"),
    ]:
        df[prev_name] = df.groupby("team")[col].shift(1)

    cum_k = df.groupby("team")["kills"].transform(lambda x: x.shift().expanding().sum())
    cum_e = df.groupby("team")["errors"].transform(lambda x: x.shift().expanding().sum())
    cum_a = df.groupby("team")["attempts"].transform(lambda x: x.shift().expanding().sum())
    df["cum_hit_pct_prev"] = (cum_k - cum_e) / cum_a.replace(0, np.nan)

    for col in ["cum_hit_pct_prev", "cum_kills_prev", "cum_errors_prev",
                "cum_aces_prev", "cum_assists_prev", "cum_digs_prev"]:
        _add_opponent(df, col)

    df["hit_pct_diff"] = df["cum_hit_pct_prev"] - df["opp_cum_hit_pct_prev"]
    df["kills_diff"] = df["cum_kills_prev"] - df["opp_cum_kills_prev"]
    df["errors_diff"] = df["cum_errors_prev"] - df["opp_cum_errors_prev"]
    df["aces_diff"] = df["cum_aces_prev"] - df["opp_cum_aces_prev"]
    df["assists_diff"] = df["cum_assists_prev"] - df["opp_cum_assists_prev"]
    df["digs_diff"] = df["cum_digs_prev"] - df["opp_cum_digs_prev"]
    return df


def get_location(opponent: object) -> str:
    """'@ Team' is an away match, 'Team @City' a neutral site, else home."""
    opponent = str(opponent)
    if opponent.startswith("@"):
        return "Away"
    if "@" in opponent:
        return "Neutral"
    return "Home"


def add_location(df: pd.DataFrame) -> pd.DataFrame:
    df["homeaway"] = df["opponent"].apply(get_location)
    return df


def add_set_dominance(df: pd.DataFrame) -> pd.DataFrame:
    """Share of sets won and average set margin in earlier matches."""
    df["cum_set_win_rate"] = df.groupby("team")["sets_won"].transform(
        lambda x: x.shift().expanding().sum()
    ) / df.groupby("team")["sets_played"].transform(lambda x: x.shift().expanding().sum())
    df["cum_avg_set_margin"] = df.groupby("team")["set_margin"].transform(
        lambda x: x.shift().expanding().mean()
    )
    for col in ["cum_set_win_rate", "cum_avg_set_margin"]:
        _add_opponent(df, col)
    df["set_win_rate_diff"] = df["cum_set_win_rate"] - df["opp_cum_set_win_rate"]
    df["set_margin_diff"] = df["cum_avg_set_margin"] - df["opp_cum_avg_set_margin"]
    return df


def add_home_away_winrates(df: pd.DataFrame) -> pd.DataFrame:
    """Win rate in earlier home matches and in earlier away matches."""
    for name, place in [("team_home_winrate", "Home"), ("team_away_winrate", "Away")]:
        df[name] = (
            df.groupby("team")
            .apply(
                lambda g, place=place: g["win"]
                .where(g["homeaway"] == place)
                .shift()
                .expanding()
                .mean(),
                include_groups=False,
            )
            .reset_index(level=0, drop=True)
        )
    for col in ["team_home_winrate", "team_away_winrate"]:
        df["opp_" + col.replace("team_", "")] = opponent_value(df, col)
    return df


def add_recent_form(df: pd.DataFrame) -> pd.DataFrame:
    """Win rate over the last 3, 5 and 10 matches, plus an exponentially
    weighted win rate that favors the most recent matches."""
    for w in [3, 5, 10]:
        col = f"last{w}_win_rate"
        df[col] = df.groupby("team")["win"].transform(
            lambda x, w=w: x.shift().rolling(w, min_periods=1).mean()
        )
        _add_opponent(df, col)
        df[f"form{w}_diff"] = df[col] - df[f"opp_{col}"]

    df["ewa_win_rate"] = df.groupby("team")["win"].transform(
        lambda x: x.shift().ewm(span=5, adjust=False).mean()
    )
    _add_opponent(df, "ewa_win_rate")
    df["ewa_form_diff"] = df["ewa_win_rate"] - df["opp_ewa_win_rate"]
    return df


def add_rest(df: pd.DataFrame) -> pd.DataFrame:
    """Days since the team's previous match, and the difference to the opponent's."""
    df = df.sort_values(["team", "date"])
    df["days_since_last"] = df.groupby("team")["date"].diff().dt.days
    _add_opponent(df, "days_since_last")
    df["rest_diff"] = df["days_since_last"] - df["opp_days_since_last"]
    return df


def add_elo(df: pd.DataFrame, k: float = K, single_update: bool = False) -> pd.DataFrame:
    """Elo ratings: season-decayed, margin-scaled, and read as a snapshot at the
    start of each date, so every match on a date sees the same pre-match ratings.

    Every match is in the table twice (once per team). The thesis code applied
    the rating update on both rows, so each match moved both teams twice and the
    real step size was 2*K. With single_update=True a match updates once."""
    elo: dict[str, float] = defaultdict(lambda: BASE_RATING)
    team_elo_list = [0.0] * len(df)
    opp_elo_list = [0.0] * len(df)

    df = df.sort_values("date", kind="stable").reset_index(drop=True)

    prev_season = None
    for _, group in df.groupby("date"):
        cur_season = group["season"].iloc[0]
        if prev_season is not None and cur_season != prev_season:
            for t in list(elo.keys()):
                elo[t] = BASE_RATING + SEASON_DECAY * (elo[t] - BASE_RATING)
        prev_season = cur_season

        elo_snapshot = dict(elo)
        for idx, row in group.iterrows():
            team = row["team"]
            opp = row["opp_clean"]
            t_rating = elo_snapshot.get(team, BASE_RATING)
            o_rating = elo_snapshot.get(opp, BASE_RATING)
            team_elo_list[idx] = t_rating
            opp_elo_list[idx] = o_rating

            expected = 1 / (1 + 10 ** ((o_rating - t_rating) / 400))
            result = row["sets_won"] / (row["sets_won"] + row["sets_lost"])
            margin_factor = 1 + abs(row["set_margin"]) / (row["sets_played"] + 1e-6)
            if single_update and team > opp:
                continue  # the other team's row of this match does the update
            elo[team] += k * margin_factor * (result - expected)
            elo[opp] += k * margin_factor * ((1 - result) - (1 - expected))

    df["team_elo"] = team_elo_list
    df["opp_elo"] = opp_elo_list
    df["elo_diff"] = df["team_elo"] - df["opp_elo"]
    return df


def add_strength_of_schedule(df: pd.DataFrame) -> pd.DataFrame:
    """Average rating of the opponents a team has already faced."""
    df["sos"] = df.groupby("team")["opp_elo"].transform(lambda x: x.shift().expanding().mean())
    _add_opponent(df, "sos")
    df["sos_diff"] = df["sos"] - df["opp_sos"]
    return df


def add_opponent_adjusted_hitting(df: pd.DataFrame) -> pd.DataFrame:
    df["opp_def_pressure"] = df["opp_cum_errors_prev"] / (
        df["opp_cum_kills_prev"] + df["opp_cum_errors_prev"] + 1e-6
    )
    df["adj_hit_pct"] = df["cum_hit_pct_prev"] - df["opp_def_pressure"]
    df["adj_hit_pct_diff"] = df["adj_hit_pct"] - df["opp_cum_hit_pct_prev"]
    return df


def add_head_to_head(df: pd.DataFrame) -> pd.DataFrame:
    """Win rate against this specific opponent in earlier matches."""
    df = df.sort_values(["team", "date"]).reset_index(drop=True)
    df["h2h_wins"] = df.groupby(["team", "opp_clean"])["win"].transform(
        lambda x: x.shift().expanding().sum()
    )
    df["h2h_games"] = df.groupby(["team", "opp_clean"])["win"].transform(
        lambda x: x.shift().expanding().count()
    )
    df["h2h_win_rate"] = df["h2h_wins"] / (df["h2h_games"] + 1e-6)
    _add_opponent(df, "h2h_win_rate")
    df["h2h_win_rate_diff"] = df["h2h_win_rate"] - df["opp_h2h_win_rate"]
    return df


def add_season_win_rate(df: pd.DataFrame) -> pd.DataFrame:
    """Win rate so far in the current season."""
    df = df.sort_values(["team", "season", "date"]).reset_index(drop=True)
    df["season_wins_so_far"] = df.groupby(["team", "season"])["win"].transform(
        lambda x: x.shift().expanding().sum()
    )
    df["season_games_so_far"] = df.groupby(["team", "season"])["win"].transform(
        lambda x: x.shift().expanding().count()
    )
    df["season_win_rate"] = df["season_wins_so_far"] / (df["season_games_so_far"] + 1e-6)
    _add_opponent(df, "season_win_rate")
    df["season_win_rate_diff"] = df["season_win_rate"] - df["opp_season_win_rate"]
    return df


def add_consistency(df: pd.DataFrame) -> pd.DataFrame:
    """Spread of set margins over the last 10 matches (how erratic a team is)."""
    df["set_margin_std"] = df.groupby("team")["set_margin"].transform(
        lambda x: x.shift().rolling(10, min_periods=3).std()
    )
    _add_opponent(df, "set_margin_std")
    df["consistency_diff"] = df["set_margin_std"] - df["opp_set_margin_std"]
    return df


def add_cumulative_win_rate(df: pd.DataFrame) -> pd.DataFrame:
    df["cum_win_rate"] = df.groupby("team")["win"].transform(lambda x: x.shift().expanding().mean())
    _add_opponent(df, "cum_win_rate")
    df["cum_win_rate_diff"] = df["cum_win_rate"] - df["opp_cum_win_rate"]
    return df


def add_per_set_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Kills, errors, aces, assists and digs per set played, before each match."""
    df = df.sort_values(["team", "date"]).reset_index(drop=True)
    for stat in ["kills", "errors", "aces", "assists", "digs"]:
        cum_stat = df.groupby("team")[stat].transform(lambda x: x.shift().expanding().sum())
        cum_sets = df.groupby("team")["s"].transform(lambda x: x.shift().expanding().sum())
        df[f"{stat}_per_set"] = cum_stat / cum_sets.replace(0, np.nan)
        _add_opponent(df, f"{stat}_per_set")
        df[f"{stat}_per_set_diff"] = df[f"{stat}_per_set"] - df[f"opp_{stat}_per_set"]
    return df


def add_rolling_hit_pct(df: pd.DataFrame) -> pd.DataFrame:
    """Hitting percentage over the last 5 matches."""
    kills = df.groupby("team")["kills"].transform(lambda x: x.shift().rolling(5, min_periods=2).sum())
    errors = df.groupby("team")["errors"].transform(lambda x: x.shift().rolling(5, min_periods=2).sum())
    attempts = df.groupby("team")["attempts"].transform(
        lambda x: x.shift().rolling(5, min_periods=2).sum()
    )
    df["rolling_hit_pct"] = (kills - errors) / attempts.replace(0, np.nan)
    _add_opponent(df, "rolling_hit_pct")
    df["rolling_hit_pct_diff"] = df["rolling_hit_pct"] - df["opp_rolling_hit_pct"]
    return df


def calc_streak(wins) -> list[int]:
    """Running streak before each match: +n after n straight wins, -n after n losses."""
    streak, current = [], 0
    for w in wins:
        streak.append(current)
        if w == 1:
            current = current + 1 if current >= 0 else 1
        else:
            current = current - 1 if current <= 0 else -1
    return streak


def add_streak(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["team", "date"]).reset_index(drop=True)
    df["streak"] = df.groupby("team")["win"].transform(calc_streak)
    _add_opponent(df, "streak")
    df["streak_diff"] = df["streak"] - df["opp_streak"]
    return df


def add_conference_elo(df: pd.DataFrame) -> pd.DataFrame:
    """Average rating of the conference's teams playing that day, and how far
    the team sits above or below it."""
    df["conf_avg_elo"] = df.groupby(["date", "conference"])["team_elo"].transform("mean")
    df["elo_vs_conf"] = df["team_elo"] - df["conf_avg_elo"]
    return df


def add_game_number(df: pd.DataFrame) -> pd.DataFrame:
    df["game_num"] = df.groupby(["team", "season"]).cumcount() + 1
    return df


def add_location_dummies(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    loc = pd.get_dummies(df["homeaway"], prefix="loc", drop_first=True, dtype=int)
    df = pd.concat([df, loc], axis=1)
    return df, [c for c in df.columns if c.startswith("loc_")]


# --- assembling -------------------------------------------------------------
def build_raw_features(
    matches: pd.DataFrame, options: FeatureOptions = FeatureOptions(),
    returning: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """All feature groups, applied in the thesis order. Returns the table and the
    location column names. Nothing is dropped or filled yet.

    `returning` (season, team, ret_pts, ret_sets) is required when
    options.returning_production is on."""
    if options.returning_production and returning is None:
        raise ValueError("returning_production is on but no returning-production table was given")
    df = matches.copy()
    with warnings.catch_warnings():
        # Many columns are added one at a time; the slowdown is irrelevant here.
        warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
        df = add_cumulative_stats(df)
        df = add_location(df)
        df = add_set_dominance(df)
        df = add_home_away_winrates(df)
        df = add_recent_form(df)
        df = add_rest(df)
        df = add_elo(df, k=options.elo_k, single_update=options.elo_single_update)
        df = add_strength_of_schedule(df)
        df = add_opponent_adjusted_hitting(df)
        df = add_head_to_head(df)
        df = add_season_win_rate(df)
        df = add_consistency(df)
        df = add_cumulative_win_rate(df)
        df = add_per_set_stats(df)
        df = add_rolling_hit_pct(df)
        df = add_streak(df)
        df = add_conference_elo(df)
        df = add_game_number(df)
        if options.returning_production:
            df = add_returning_production(df, returning)
        df, location_columns = add_location_dummies(df)
    return df, location_columns


def finalize_features(df: pd.DataFrame, fill_medians: bool = True) -> pd.DataFrame:
    """Drop rows missing a core feature; optionally fill the other gaps with the
    column median over ALL seasons.

    Filling over all seasons is the thesis behavior and leaks: a test season's
    values influence what fills earlier rows. With fill_medians=False the gaps
    stay, to be filled per training fold with fit_fill_values/apply_fill_values."""
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=CORE_FEATURES + ["win"])
    if fill_medians:
        for col in NEW_FEATURES:
            df[col] = df[col].fillna(df[col].median())
    return df


def fit_fill_values(train: pd.DataFrame, columns: list[str]) -> dict[str, float]:
    """Medians of `columns` over the training rows only."""
    medians = train[columns].replace([np.inf, -np.inf], np.nan).median()
    empty = [c for c in columns if pd.isna(medians[c])]
    if empty:
        raise ValueError(f"no training values to compute a median for: {empty}")
    return {c: float(medians[c]) for c in columns}


def apply_fill_values(frame: pd.DataFrame, fill_values: dict[str, float]) -> pd.DataFrame:
    """A copy of `frame` with gaps (and infinities) in the given columns filled."""
    out = frame.copy()
    for col, value in fill_values.items():
        out[col] = out[col].replace([np.inf, -np.inf], np.nan).fillna(value)
    return out


def build_features(
    matches: pd.DataFrame, options: FeatureOptions = FeatureOptions(),
    returning: pd.DataFrame | None = None,
) -> FeatureTable:
    """Clean matches -> feature table ready for modelling."""
    raw, location_columns = build_raw_features(matches, options, returning)
    finalized = finalize_features(raw, fill_medians=not options.train_only_medians)
    fill_columns = list(NEW_FEATURES) if options.train_only_medians else []
    return FeatureTable(finalized, model_feature_names(options), location_columns, fill_columns)


def main() -> None:
    """Build features from the downloaded data and print a summary."""
    from vbpredict.config import load_config
    from vbpredict.data import read_manifest
    from vbpredict.prepare import clean_matches, load_matches

    config = load_config()
    manifest = read_manifest(config.paths.raw_dir)
    if not manifest:
        raise SystemExit("no data found: run  python -m vbpredict.data  first")
    names = [f["filename"] for f in manifest["files"]]
    returning = None
    if config.features.returning_production:
        from vbpredict.player_data import load_returning
        returning = load_returning(config)
    table = build_features(clean_matches(load_matches(config.paths.raw_dir, names)), config.features, returning)
    print(f"{len(table.frame):,} rows, {len(table.model_columns)} model columns")


if __name__ == "__main__":
    main()
