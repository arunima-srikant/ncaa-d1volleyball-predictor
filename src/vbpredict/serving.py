"""Features for a matchup that has not been played yet.

Training computes every feature from a team's *earlier* matches. To predict a
future match we need the same numbers, so we ask the training code itself: one
placeholder "next match" row is appended for every active team and the normal
feature functions run over history + placeholders. Each placeholder's own-team
features are, by construction, what that team's features would be at its next
match. Nothing is re-implemented, so training and serving cannot drift apart.

Two things depend on the pair, not on one team, and are handled here:
  - differences (team minus opponent) and the opponent's columns, which are
    just lookups in the other team's snapshot;
  - head-to-head history, kept in a small table of (team, opponent) records.

Known approximations, by design:
  - rest_diff is 0 (equal rest) unless the caller supplies it;
  - conf_avg_elo is the average over the conference's active teams. In training
    it is the average over the conference's teams that played that day.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from vbpredict.config import FeatureOptions
from vbpredict.features import ALL_FEATURES, build_raw_features

PLACEHOLDER_OPPONENT = "__next__"
BASE_ELO = 1500.0

# Features that are a single team's own number (read from its snapshot).
OWN_COLUMNS = [
    "cum_hit_pct_prev", "cum_kills_prev", "cum_errors_prev", "cum_aces_prev",
    "cum_assists_prev", "cum_digs_prev", "team_elo", "last5_win_rate", "sos",
    "cum_set_win_rate", "cum_avg_set_margin", "team_home_winrate", "team_away_winrate",
    "ewa_win_rate", "season_win_rate", "set_margin_std", "cum_win_rate",
    "kills_per_set", "errors_per_set", "aces_per_set", "assists_per_set", "digs_per_set",
    "rolling_hit_pct", "streak", "last3_win_rate", "last10_win_rate",
    "conf_avg_elo", "elo_vs_conf", "game_num",
]
STATE_COLUMNS = ["conference", *OWN_COLUMNS]
RETURNING_STATE_COLUMNS = ["ret_pts", "ret_sets", "ret_known"]  # only when returning_production is on

# "opp_x" features are the opponent's own number; most are named opp_ + base.
_OPP_BASE_EXCEPTIONS = {
    "opp_elo": "team_elo",
    "opp_home_winrate": "team_home_winrate",
    "opp_away_winrate": "team_away_winrate",
}
_PAIR_SPECIAL = {"adj_hit_pct", "adj_hit_pct_diff", "h2h_win_rate", "opp_h2h_win_rate",
                 "h2h_win_rate_diff", "rest_diff"}
OPP_FEATURES = {
    name: _OPP_BASE_EXCEPTIONS.get(name, name[len("opp_"):])
    for name in ALL_FEATURES
    if name.startswith("opp_") and name not in _PAIR_SPECIAL
}
# "x_diff" features are the team's number minus the opponent's.
DIFF_FEATURES = {
    "hit_pct_diff": "cum_hit_pct_prev", "elo_diff": "team_elo", "form5_diff": "last5_win_rate",
    "sos_diff": "sos", "set_win_rate_diff": "cum_set_win_rate",
    "set_margin_diff": "cum_avg_set_margin", "ewa_form_diff": "ewa_win_rate",
    "season_win_rate_diff": "season_win_rate", "consistency_diff": "set_margin_std",
    "cum_win_rate_diff": "cum_win_rate", "kills_per_set_diff": "kills_per_set",
    "errors_per_set_diff": "errors_per_set", "aces_per_set_diff": "aces_per_set",
    "assists_per_set_diff": "assists_per_set", "digs_per_set_diff": "digs_per_set",
    "rolling_hit_pct_diff": "rolling_hit_pct", "streak_diff": "streak",
    "form3_diff": "last3_win_rate", "form10_diff": "last10_win_rate",
    "kills_diff": "cum_kills_prev", "errors_diff": "cum_errors_prev",
    "aces_diff": "cum_aces_prev", "assists_diff": "cum_assists_prev",
    "digs_diff": "cum_digs_prev",
}
LOCATIONS = ("Home", "Away", "Neutral")


def uncovered_features() -> list[str]:
    """Features the assembler cannot produce. Must be empty (a test checks it)."""
    covered = set(OWN_COLUMNS) | set(OPP_FEATURES) | set(DIFF_FEATURES) | _PAIR_SPECIAL
    return [f for f in ALL_FEATURES if f not in covered]


def next_season_label(season: str) -> str:
    """'2025-2026' -> '2026-2027'."""
    start, end = season.split("-")
    return f"{int(start) + 1}-{int(end) + 1}"


# --- building the snapshot -----------------------------------------------------
def build_state(
    matches: pd.DataFrame, options: FeatureOptions = FeatureOptions(),
    season: str | None = None, date: pd.Timestamp | str | None = None,
    returning: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Each active team's features at its next match, one row per team.

    `season` defaults to the season after the latest one in the data (so the
    offseason Elo decay applies) and `date` to the day after the last match.
    A team is active if it played in the latest season. `returning` is needed when
    options.returning_production is on; it should hold a row for the season served."""
    latest = matches["season"].max()
    season = season or next_season_label(latest)
    date = pd.Timestamp(date) if date is not None else matches["date"].max() + pd.Timedelta(days=1)

    last = matches.sort_values("date", kind="stable").groupby("team").tail(1)
    placeholders = last[last["season"] == latest].copy()
    for col in placeholders.columns:
        if col not in ("team", "conference"):
            placeholders[col] = np.nan
    placeholders["season"] = season
    placeholders["date"] = date
    placeholders["date_raw"] = str(date.date())
    placeholders["opponent"] = "home"  # read by the location feature only
    placeholders["opp_clean"] = PLACEHOLDER_OPPONENT
    placeholders["match_key"] = PLACEHOLDER_OPPONENT + "|" + placeholders["team"]

    combined = pd.concat([matches, placeholders], ignore_index=True)
    raw, _ = build_raw_features(combined, options, returning)
    state = raw[raw["match_key"].str.startswith(PLACEHOLDER_OPPONENT)]
    columns = STATE_COLUMNS + (RETURNING_STATE_COLUMNS if options.returning_production else [])
    return state.set_index("team")[columns].sort_index()


def build_h2h(matches: pd.DataFrame) -> pd.DataFrame:
    """Wins and games of each team against each opponent, over all history."""
    grouped = matches.groupby(["team", "opp_clean"])["win"].agg(["sum", "count"])
    out = grouped.rename(columns={"sum": "wins", "count": "games"}).reset_index()
    out = out.rename(columns={"opp_clean": "opponent"})
    out["wins"] = out["wins"].astype(int)
    return out


# --- assembling a matchup --------------------------------------------------------
def _h2h_rate(h2h: dict[tuple[str, str], tuple[int, int]], team: str, opponent: str) -> float:
    wins, games = h2h.get((team, opponent), (0, 0))
    return wins / (games + 1e-6) if games > 0 else np.nan


def assemble_features(
    team: pd.Series, opponent: pd.Series, team_name: str, opponent_name: str,
    h2h: dict[tuple[str, str], tuple[int, int]], location: str,
    location_columns: list[str], rest_diff: float = 0.0,
) -> dict[str, float]:
    """The full feature row for `team` playing `opponent`, from their snapshots."""
    if location not in LOCATIONS:
        raise ValueError(f"location must be one of {LOCATIONS}, got {location!r}")
    f: dict[str, float] = {}
    for name in ALL_FEATURES:
        if name in OWN_COLUMNS:
            f[name] = float(team[name])
        elif name in OPP_FEATURES:
            f[name] = float(opponent[OPP_FEATURES[name]])
        elif name in DIFF_FEATURES:
            base = DIFF_FEATURES[name]
            f[name] = float(team[base]) - float(opponent[base])

    if "ret_pts" in team.index:  # roster turnover, when the model uses it
        both = bool(team["ret_known"]) and bool(opponent["ret_known"])
        for stat in ("ret_pts", "ret_sets"):
            f[stat] = float(team[stat])
            f[f"opp_{stat}"] = float(opponent[stat])
            f[f"{stat}_diff"] = float(team[stat]) - float(opponent[stat]) if both else 0.0

    pressure = opponent["cum_errors_prev"] / (
        opponent["cum_kills_prev"] + opponent["cum_errors_prev"] + 1e-6
    )
    f["adj_hit_pct"] = float(team["cum_hit_pct_prev"] - pressure)
    f["adj_hit_pct_diff"] = f["adj_hit_pct"] - float(opponent["cum_hit_pct_prev"])
    f["h2h_win_rate"] = _h2h_rate(h2h, team_name, opponent_name)
    f["opp_h2h_win_rate"] = _h2h_rate(h2h, opponent_name, team_name)
    f["h2h_win_rate_diff"] = f["h2h_win_rate"] - f["opp_h2h_win_rate"]
    f["rest_diff"] = float(rest_diff)

    for col in location_columns:  # loc_Home, loc_Neutral ("Away" is the baseline)
        f[col] = 1.0 if col == f"loc_{location}" else 0.0
    return f


def h2h_lookup(h2h: pd.DataFrame) -> dict[tuple[str, str], tuple[int, int]]:
    return {(r.team, r.opponent): (int(r.wins), int(r.games)) for r in h2h.itertuples()}


def assemble_many(
    state: pd.DataFrame, teams: list[str], opponents: list[str],
    h2h: dict[tuple[str, str], tuple[int, int]], location: str,
    location_columns: list[str], rest_diff: float = 0.0,
) -> pd.DataFrame:
    """`assemble_features` for many matchups at once: row k is teams[k] playing
    opponents[k]. The same formulas on whole columns instead of one row at a
    time, so a 64-team field (about 4,000 pairings) takes milliseconds. A test
    checks that every row equals what `assemble_features` gives."""
    if location not in LOCATIONS:
        raise ValueError(f"location must be one of {LOCATIONS}, got {location!r}")
    a = state.loc[teams].reset_index(drop=True)
    b = state.loc[opponents].reset_index(drop=True)
    f: dict[str, pd.Series | np.ndarray] = {}
    for name in ALL_FEATURES:
        if name in OWN_COLUMNS:
            f[name] = a[name].astype(float)
        elif name in OPP_FEATURES:
            f[name] = b[OPP_FEATURES[name]].astype(float)
        elif name in DIFF_FEATURES:
            base = DIFF_FEATURES[name]
            f[name] = a[base].astype(float) - b[base].astype(float)

    if "ret_pts" in a.columns:  # roster turnover, when the model uses it
        both = a["ret_known"].astype(bool) & b["ret_known"].astype(bool)
        for stat in ("ret_pts", "ret_sets"):
            f[stat] = a[stat].astype(float)
            f[f"opp_{stat}"] = b[stat].astype(float)
            f[f"{stat}_diff"] = (a[stat].astype(float) - b[stat].astype(float)).where(both, 0.0)

    errors, kills = b["cum_errors_prev"].astype(float), b["cum_kills_prev"].astype(float)
    pressure = errors / (kills + errors + 1e-6)
    f["adj_hit_pct"] = a["cum_hit_pct_prev"].astype(float) - pressure
    f["adj_hit_pct_diff"] = f["adj_hit_pct"] - b["cum_hit_pct_prev"].astype(float)
    mine = np.array([_h2h_rate(h2h, t, o) for t, o in zip(teams, opponents)], dtype=float)
    theirs = np.array([_h2h_rate(h2h, o, t) for t, o in zip(teams, opponents)], dtype=float)
    f["h2h_win_rate"], f["opp_h2h_win_rate"] = mine, theirs
    f["h2h_win_rate_diff"] = mine - theirs
    f["rest_diff"] = np.full(len(teams), float(rest_diff))
    for col in location_columns:
        f[col] = np.full(len(teams), 1.0 if col == f"loc_{location}" else 0.0)
    return pd.DataFrame(f)
