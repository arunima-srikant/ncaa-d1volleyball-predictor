"""Turn the raw season CSVs into a clean table of matches.

Each match appears twice in the cleaned table, once from each team's side
("team" and "opponent" swap). Cleaning does four things:

1. combine the season files and standardize column names,
2. keep only played matches (a win or a loss),
3. resolve opponent names (strip "@", rankings, tournament suffixes) and keep
   only opponents that are themselves teams in the data,
4. keep only matches where both teams' rows survived, so every match is a
   symmetric pair.

This is a faithful port of the thesis pipeline's cleaning steps.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# Source columns renamed to the names the rest of the code uses.
RENAMES = {
    "Total Attacks": "attempts", "Hit Pct": "hit_pct",
    "Date": "date_raw", "Team": "team", "Opponent": "opponent",
    "Kills": "kills", "Errors": "errors",
}
# Columns present in only some seasons; not used by the models.
DROPPED_COLUMNS = ("MS", "TB", "TeamID")


def load_matches(raw_dir: Path, filenames: list[str]) -> pd.DataFrame:
    """Read and combine the season CSVs, in the order given."""
    frames = [pd.read_csv(Path(raw_dir) / name) for name in filenames]
    return pd.concat(frames, ignore_index=True)


def clean_opponent(name: object) -> str:
    """Strip away-game prefixes, rankings, and tournament/location suffixes."""
    s = str(name)
    s = re.sub(r"^@\s*", "", s)                   # '@ Nebraska' -> 'Nebraska'
    s = re.sub(r"^#\d+\s+", "", s)                # '#1 Nebraska' -> 'Nebraska'
    s = re.sub(r"\s+@.*$", "", s)                 # 'Nebraska @Lincoln, NE (...)' -> 'Nebraska'
    s = re.sub(r"\s+\d{4} D1\s*WVB.*$", "", s)    # 'Nebraska 2025 D1WVB ...' -> 'Nebraska'
    s = re.sub(r"\s+NCAA Division.*$", "", s)     # 'Nebraska NCAA Division ...' -> 'Nebraska'
    return s.strip()


def parse_sets(result: object) -> tuple[float, float]:
    """'W 3-1' -> (3, 1). Returns (nan, nan) if the result can't be read."""
    try:
        score = str(result).strip().split()[1]
        won, lost = score.split("-")
        return int(won), int(lost)
    except Exception:
        return np.nan, np.nan


def clean_matches(raw: pd.DataFrame) -> pd.DataFrame:
    """Raw season rows -> clean, symmetric table of played matches."""
    df = raw.rename(columns=RENAMES)
    df = df.drop(columns=[c for c in DROPPED_COLUMNS if c in df.columns])

    # Played matches only; 'win' is 1 for a win, 0 for a loss.
    df = df[df["Result"].str.match(r"^[WL]", na=False)].copy()
    df["win"] = df["Result"].str.startswith("W").astype(int)

    # Keep only rows whose opponent is itself a team in the data.
    df["opp_clean"] = df["opponent"].apply(clean_opponent)
    known_teams = set(df["team"].unique())
    before = len(df)
    df = df[df["opp_clean"].isin(known_teams)].copy()
    log.info("Dropped %d unresolvable opponent rows. Remaining: %d", before - len(df), len(df))

    # Keep only matches where both teams' rows exist (exactly two rows per key).
    df["match_key"] = (
        df[["team", "opp_clean"]].apply(lambda x: "_".join(sorted(x)), axis=1)
        + "_" + df["date_raw"].astype(str)
    )
    key_counts = df["match_key"].value_counts()
    paired_keys = key_counts[key_counts == 2].index
    before = len(df)
    df = df[df["match_key"].isin(paired_keys)].copy()
    log.info("Dropped %d unpaired rows. Remaining: %d", before - len(df), len(df))

    # Dates (some carry a '(1)' / '(2)' doubleheader suffix), then order rows.
    df["date"] = pd.to_datetime(
        df["date_raw"].str.replace(r"\(\d+\)$", "", regex=True).str.strip(),
        format="mixed",
    )
    df = df.sort_values(["team", "date"]).reset_index(drop=True)
    df.columns = df.columns.str.lower()

    # Set scores.
    df[["sets_won", "sets_lost"]] = df["result"].apply(lambda r: pd.Series(parse_sets(r)))
    df["set_margin"] = df["sets_won"] - df["sets_lost"]
    df["sets_played"] = df["sets_won"] + df["sets_lost"]
    return df
