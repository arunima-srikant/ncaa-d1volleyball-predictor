"""Roster turnover: how much of last season's production is back this season.

Two source files feed this:

- player-season statistics (one row per player per season, with points and sets
  played), from the same match-data repository, and
- preseason rosters (one row per player per season, with the team's stable NCAA
  id), from the Sports-Roster-Data project.

A team's "returning production" for season S is the share of its season S-1
points (and sets played) scored by players whose name is on its season S roster.
It is known before the first match of S, so it can be used as a feature without
looking ahead.

Players have no shared id across the two sources, so they are matched by name.
Team names are matched through their players: the roster team that contains the
most of a team's player names is that team. In a check against known facts the
matching behaves as it should: 78% of last year's freshmen are on this year's
roster, against 16% of last year's seniors.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

MIN_TEAM_OVERLAP = 0.5  # share of a team's players that must be found on the matched roster
PLAYER_SEASON_COLUMNS = ("Season", "Team", "Player", "S", "PTS")
ROSTER_COLUMNS = ("season", "ncaa_id", "name_key")


def name_key(name: object) -> str:
    """Lowercase letters only, accents removed: the key players are matched on."""
    text = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z]", "", text)


def roster_label(match_season: str) -> str:
    """'2025-2026' (match files) -> '2025-26' (roster files)."""
    start, end = match_season.split("-")
    return f"{start}-{end[-2:]}"


def match_label(roster_season: str) -> str:
    """'2025-26' -> '2025-2026'."""
    start, end = roster_season.split("-")
    return f"{start}-{start[:2]}{end}"


def load_player_seasons(directory: Path, filenames: list[str]) -> pd.DataFrame:
    """Player-season rows with a roster-style season label, a name key and numeric production."""
    frames = []
    for name in filenames:
        frame = pd.read_csv(directory / name)
        missing = [c for c in PLAYER_SEASON_COLUMNS if c not in frame.columns]
        if missing:
            raise ValueError(f"{name} is missing columns: {missing}")
        frames.append(frame[list(PLAYER_SEASON_COLUMNS)])
    out = pd.concat(frames, ignore_index=True)
    out["season"] = out["Season"].map(roster_label)
    out["nk"] = out["Player"].map(name_key)
    for col in ("PTS", "S"):
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)
    return out.rename(columns={"Team": "team"})[["season", "team", "nk", "PTS", "S"]]


def load_rosters(directory: Path, filenames: list[str]) -> pd.DataFrame:
    """Roster rows: season label, NCAA team id (text) and player name key."""
    frames = []
    for name in filenames:
        frame = pd.read_csv(directory / name, usecols=list(ROSTER_COLUMNS), dtype=str)
        frames.append(frame)
    out = pd.concat(frames, ignore_index=True).dropna(subset=["ncaa_id", "name_key"])
    out["nk"] = out["name_key"].map(name_key)
    return out[out["nk"] != ""][["season", "ncaa_id", "nk"]]


def map_teams(player_seasons: pd.DataFrame, rosters: pd.DataFrame,
              min_share: float = MIN_TEAM_OVERLAP) -> pd.DataFrame:
    """Which roster team (NCAA id) each (season, team) of the player file is.

    The roster team of the same season that shares the most player names wins.
    Teams where fewer than `min_share` of the players are found are left out
    rather than guessed."""
    rows = []
    for season, season_rosters in rosters.groupby("season"):
        owners: dict[str, set[str]] = {}
        for ncaa_id, nk in zip(season_rosters["ncaa_id"], season_rosters["nk"]):
            owners.setdefault(nk, set()).add(ncaa_id)
        for team, group in player_seasons[player_seasons["season"] == season].groupby("team"):
            counts: dict[str, int] = {}
            for nk in group["nk"]:
                for ncaa_id in owners.get(nk, ()):
                    counts[ncaa_id] = counts.get(ncaa_id, 0) + 1
            if not counts:
                continue
            best = max(counts, key=lambda k: (counts[k], k))
            if counts[best] / len(group) >= min_share:
                rows.append((season, team, best))
    return pd.DataFrame(rows, columns=["season", "team", "ncaa_id"])


def returning_production(player_seasons: pd.DataFrame, rosters: pd.DataFrame) -> pd.DataFrame:
    """For every season with a roster and a previous season of player stats:
    the share of last season's points and sets played that is back, per team.

    Returns season (match-file label such as '2026-2027'), team, ret_pts,
    ret_sets, ret_players. A team missing from the roster file gets no row."""
    teams = map_teams(player_seasons, rosters)
    seasons = sorted(rosters["season"].unique())
    rows = []
    for previous, current in zip(seasons, seasons[1:]):
        stats = player_seasons[player_seasons["season"] == previous]
        if stats.empty:
            continue
        mapped = stats.merge(teams[teams["season"] == previous][["team", "ncaa_id"]], on="team")
        on_roster = {
            ncaa_id: set(group["nk"])
            for ncaa_id, group in rosters[rosters["season"] == current].groupby("ncaa_id")
        }
        for (ncaa_id, team), group in mapped.groupby(["ncaa_id", "team"]):
            roster = on_roster.get(ncaa_id)
            total_pts, total_sets = group["PTS"].sum(), group["S"].sum()
            if roster is None or total_pts <= 0 or total_sets <= 0:
                continue
            back = group[group["nk"].isin(roster)]
            rows.append((match_label(current), team, back["PTS"].sum() / total_pts,
                         back["S"].sum() / total_sets, len(back) / len(group)))
    return pd.DataFrame(rows, columns=["season", "team", "ret_pts", "ret_sets", "ret_players"])
