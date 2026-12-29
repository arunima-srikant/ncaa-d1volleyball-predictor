"""Touch-by-touch detail for the replayed tournament matches, so the Tracker page can show the court.

    python -m vbpredict.plays

Every rally of a match is a short list of touches: who served, who received, who set, who
attacked, who dug or blocked, and how the point ended. The data records WHO touched the ball
and WHAT they did, but not where on the court they stood, so the page draws typical spots.

Inputs: docs/data/replays.json (written by `python -m vbpredict.replays`) and
data/pbp_tournament_events.csv.gz (a committed extract of the tournament matches' events).
Output: docs/data/plays_<season>.json, one file per season, loaded when a season is opened.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import pandas as pd
import requests

from vbpredict.config import load_config
from vbpredict.pbp import PBP_FOLDER, rallies_from_rows
from vbpredict.data import MEDIA_ROOT
from vbpredict.replays import tournament_table

# What each touch is. Codes below are shared with docs/court.js.
CODES = {"Serve": 0, "Reception": 1, "Set": 2, "Attack": 3, "Dig": 4, "Block": 5}
KILL, ACE, SERVE_ERROR, ATTACK_ERROR, SET_ERROR, BLOCK_ERROR, HANDLING_ERROR, DIG_ERROR, RECEPTION_ERROR = 6, 7, 8, 9, 10, 11, 12, 13, 14
BLOCK_POINT, OTHER_POINT = 15, 16
POINT_EVENTS = {"Kill": KILL, "First ball kill": KILL, "Ace": ACE, "Service error": SERVE_ERROR, "Attack error": ATTACK_ERROR,
                "Set error": SET_ERROR, "Block error": BLOCK_ERROR, "Ball handling error": HANDLING_ERROR,
                "Dig error": DIG_ERROR, "Reception error": RECEPTION_ERROR}
ERRORS = {SERVE_ERROR, ATTACK_ERROR, SET_ERROR, BLOCK_ERROR, HANDLING_ERROR, DIG_ERROR, RECEPTION_ERROR}
EVENT_COLUMNS = ["contestid", "date", "set", "away", "home", "a", "h", "server_home", "point_home", "events"]


def extract_events(years, cfg, tournaments: dict) -> pd.DataFrame:
    """Stream the play-by-play files and keep every rally (with its touches) of tournament matches."""
    t = tournament_table(tournaments)
    keys = set(zip(t["pbp_date"], t["pair"]))
    keep = lambda date, away, home: (date, frozenset((away, home))) in keys  # noqa: E731
    rows = []
    session = requests.Session()
    for year in years:
        url = f"{MEDIA_ROOT}/{cfg.data.source_repo}/{cfg.data.ref}/{PBP_FOLDER}/wvb_pbp_div1_{year}.csv"
        print(f"streaming {year} ...")
        with session.get(url, stream=True, timeout=(10, 120)) as resp:
            resp.raise_for_status()
            reader = csv.reader(line.decode("utf-8", "replace") for line in resp.iter_lines())
            for r in rallies_from_rows(reader, keep=keep, with_events=True):
                rows.append(r[:-1] + [json.dumps(r[-1], separators=(",", ":"))])
    frame = pd.DataFrame(rows, columns=EVENT_COLUMNS)
    frame["contestid"] = frame["contestid"].astype(str)
    frame["tot"] = frame["a"] + frame["h"]
    frame = frame.drop_duplicates(["contestid", "date", "away", "home", "set", "a", "h"])
    return frame.sort_values(["contestid", "date", "away", "home", "set", "tot"], kind="stable").drop(columns="tot").reset_index(drop=True)


def rally_touches(events: list, side_of: dict, scorer_side: int, player_index) -> list[list[int]]:
    """Turn one rally's raw rows into [side, code, player] touches. side 0 is team A, 1 is team B."""
    out: list[list[int]] = []
    for team, event, player in events:
        if team not in side_of:
            continue  # a timeout, a challenge and similar
        side = side_of[team]
        if event in CODES:
            touch = [side, CODES[event], player_index(player)]
            if event == "Block" and out and out[-1][:2] == [side, CODES["Block"]]:
                out[-1] = touch  # one block is logged once per blocker, then once for the pair: keep the last
            else:
                out.append(touch)
        elif event in POINT_EVENTS:
            code = POINT_EVENTS[event]
            actor = 1 - side if code in ERRORS else side  # on an error the listed team is the one that scored
            out.append([actor, code, player_index(player)])
    if not out or out[-1][1] < KILL:  # the point has no recorded ending: close it with the real scorer
        if out and out[-1][1] == CODES["Block"] and out[-1][0] == scorer_side:
            out[-1][1] = BLOCK_POINT
        else:
            out.append([scorer_side, OTHER_POINT, -1])
    return out


def build_plays(extract: pd.DataFrame, replays: list[dict]) -> dict[str, dict]:
    """Per season: {match id: {"players": [...], "rallies": [[touch, ...], ...]}}. Matches whose
    rallies do not line up exactly with the replay are left out rather than shown wrongly."""
    by_match = {}
    for (cid, date, away, home), g in extract.groupby(["contestid", "date", "away", "home"], sort=False):
        by_match[(date, frozenset((away, home)))] = g
    out: dict[str, dict] = {}
    for m in replays:
        date = pd.to_datetime(m["date"]).strftime("%m/%d/%Y")
        g = by_match.get((date, frozenset((m["a"], m["b"]))))
        if g is None or len(g) != len(m["rallies"]["a"]):
            continue
        side_of = {m["a"]: 0, m["b"]: 1}
        players: list[str] = []
        lookup: dict[str, int] = {}

        def player_index(name):
            name = (name or "").strip()
            if not name:
                return -1
            if name not in lookup:
                lookup[name] = len(players)
                players.append(name)
            return lookup[name]

        rallies = []
        for k, row in enumerate(g.itertuples()):
            a_won = bool(m["rallies"]["a_won"][k])
            rallies.append(rally_touches(json.loads(row.events), side_of, 0 if a_won else 1, player_index))
        out.setdefault(m["season"], {})[m["id"]] = {"players": players, "rallies": rallies}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--replays", default="docs/data/replays.json")
    ap.add_argument("--extract", default="data/pbp_tournament_events.csv.gz")
    ap.add_argument("--out-dir", default="docs/data")
    ap.add_argument("--rebuild-extract", action="store_true", help="stream the play-by-play files again (about 3 GB)")
    ap.add_argument("--tournaments", default="artifacts/tournaments.json")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--years", nargs="*", type=int, default=[2022, 2023, 2024, 2025])
    args = ap.parse_args()
    if args.rebuild_extract:
        cfg = load_config(args.config)
        frame = extract_events(args.years, cfg, json.loads(Path(args.tournaments).read_text()))
        Path(args.extract).parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(args.extract, index=False)
        print(f"wrote {args.extract}: {len(frame):,} rallies")
    extract = pd.read_csv(args.extract, dtype={"contestid": str})
    replays = json.loads(Path(args.replays).read_text())["matches"]
    seasons = build_plays(extract, replays)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for season, matches in seasons.items():
        path = out_dir / f"plays_{season}.json"
        path.write_text(json.dumps(matches, separators=(",", ":")))
        print(f"wrote {path}: {len(matches)} matches")
    print(f"{sum(len(v) for v in seasons.values())} of {len(replays)} replays have touch-by-touch detail")


if __name__ == "__main__":
    main()
