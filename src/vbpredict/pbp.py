"""Turn the play-by-play files into one row per rally.

Each season file lists every action of every match (serve, pass, set, attack, dig ...)
with the running score. A rally starts at a "Serve" row. The score on that row is the score
before the rally; the score on the next serve (or the last row of the set) shows who won it.

The files are large (300 to 800 MB each), so they are streamed, never loaded whole.
"""
from __future__ import annotations

import csv
from collections.abc import Iterable, Iterator
from pathlib import Path

import pandas as pd
import requests

from vbpredict.config import Config
from vbpredict.data import MEDIA_ROOT

PBP_FOLDER = "data-csv"
FIRST_YEAR = 2021  # 2020 uses different event names and is skipped
RALLY_COLUMNS = ["contestid", "date", "set", "away", "home", "a", "h", "server_home", "point_home"]


def _score(text: str):
    try:
        away, home = text.split("-")
        return int(away), int(home)
    except ValueError:
        return None


def rallies_from_rows(rows: Iterable[list[str]], keep=None, with_events: bool = False) -> Iterator[list]:
    """Yield [contest, date, set, away, home, away pts, home pts, server_home, point_home] per rally.

    rows: CSV rows, header first. Older seasons have no contest id, so the date and the two
    team names identify the match.
    keep: optional function (date, away, home) -> bool; other matches are skipped quickly.
    with_events: also add, as a last item, the rows of the rally as (team, event, player) triples."""
    rows = iter(rows)
    header = next(rows)
    ix = {c: i for i, c in enumerate(header)}
    cid = ix.get("contestid")
    st, sc, tm, ev = ix["set"], ix["score"], ix["team"], ix["event"]
    di, ai, hi = ix["date"], ix["away_team"], ix["home_team"]
    key, pending, last = None, None, None
    events: list = []
    pi = ix.get("player")

    def close(score):
        if pending is None or score is None:
            return None
        k, date, away, home, (a, h), server = pending
        da, dh = score[0] - a, score[1] - h
        if (da, dh) in ((1, 0), (0, 1)):  # exactly one point was scored
            row = [k[0], date, k[1], away, home, a, h, int(server == home), int(dh == 1)]
            return row + [list(events)] if with_events else row
        return None

    for r in rows:
        if len(r) < len(header):
            continue
        if keep is not None and not keep(r[di], r[ai], r[hi]):
            continue
        match = r[cid] if cid is not None else f"{r[di]}|{r[ai]}|{r[hi]}"
        k = (match, r[st])
        s = _score(r[sc])
        if k != key:
            out = close(last)
            pending, events = None, []
            if out:
                yield out
            key, last = k, None
        if s is None:
            continue
        if r[ev] == "Serve":
            out = close(s)
            if out:
                yield out
            pending = (k, r[di], r[ai], r[hi], s, r[tm])
            events = []
        if with_events and pending is not None:
            events.append((r[tm], r[ev], r[pi] if pi is not None else ""))
        last = s
    out = close(last)
    if out:
        yield out


def clean_rallies(frame: pd.DataFrame, year: int) -> pd.DataFrame:
    """Sort, drop matches that appear twice, and add the helper columns the analysis uses."""
    frame = frame.copy()
    frame["year"] = year
    frame["contestid"] = frame["contestid"].astype(str)
    frame["set"] = frame["set"].astype(int)
    frame["tot"] = frame["a"] + frame["h"]
    frame = frame.drop_duplicates(["contestid", "date", "away", "home", "set", "a", "h"])
    return frame.sort_values(["contestid", "date", "away", "home", "set", "tot"], kind="stable").reset_index(drop=True)


def stream_year(year: int, cfg: Config, session: requests.Session | None = None) -> pd.DataFrame:
    """Download one season's play-by-play file as a stream and return its rallies."""
    url = f"{MEDIA_ROOT}/{cfg.data.source_repo}/{cfg.data.ref}/{PBP_FOLDER}/wvb_pbp_div1_{year}.csv"
    session = session or requests.Session()
    with session.get(url, stream=True, timeout=(10, 120)) as resp:
        resp.raise_for_status()
        lines = (line.decode("utf-8", "replace") for line in resp.iter_lines())
        rows = csv.reader(lines)
        data = list(rallies_from_rows(rows))
    return clean_rallies(pd.DataFrame(data, columns=RALLY_COLUMNS), year)


def load_rallies(years: Iterable[int], cfg: Config, cache: Path) -> pd.DataFrame:
    """Rallies for the given seasons, each downloaded once and kept as a small CSV in `cache`."""
    cache.mkdir(parents=True, exist_ok=True)
    frames = []
    for year in years:
        path = cache / f"rallies_{year}.csv.gz"
        if path.is_file():
            frame = pd.read_csv(path, dtype={"contestid": str})
        else:
            print(f"downloading play-by-play {year} (a large file, one time only)")
            frame = stream_year(year, cfg)
            frame.to_csv(path, index=False)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)
