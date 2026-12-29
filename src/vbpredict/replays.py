"""Point-by-point replays of NCAA tournament matches, with the win probability at every rally.

    python -m vbpredict.replays

Inputs: the pre-tournament predictions (artifacts/tournaments.json, written by
`python -m vbpredict.tournament`), the learned rally rules (docs/data/rally.json, written by
`python -m vbpredict.rally_eval`) and the rallies of the tournament matches
(data/pbp_tournament.csv.gz, a small extract that is committed to the repo).
Output: docs/data/replays.json, read by the Tracker page.

The probabilities in a replay use only what was known at that moment: the pre-tournament
odds and the rallies played so far.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from vbpredict.rally import Engine, Rules, posterior, rally_loglik
from vbpredict.rally_eval import match_states

ROUND_NAMES = {1: "First round", 2: "Second round", 3: "Regional semifinal (Sweet 16)", 4: "Regional final (Elite Eight)",
               5: "National semifinal", 6: "National final"}
EXTRACT_COLUMNS = ["contestid", "date", "set", "away", "home", "a", "h", "server_home", "point_home"]


def tournament_table(tournaments: dict) -> pd.DataFrame:
    rows = []
    for s in tournaments["seasons"]:
        for m in s["matches"]:
            if m.get("estimated"):
                continue  # one of the teams was missing from the data; its odds are a guess
            rows.append({"season": s["season"], "round": m["round"], "date": m["date"], "winner": m["winner"],
                         "loser": m["loser"], "score": m["score"], "p_winner": m["p"]["blend"], "location": m["location"]})
    t = pd.DataFrame(rows)
    t["pbp_date"] = pd.to_datetime(t["date"]).dt.strftime("%m/%d/%Y")
    t["pair"] = [frozenset(p) for p in zip(t["winner"], t["loser"])]
    return t


def extract_matches(rallies: pd.DataFrame, tournaments: dict) -> pd.DataFrame:
    """Keep only the rallies of tournament matches (a few tens of thousands of rows)."""
    t = tournament_table(tournaments)
    keys = set(zip(t["pbp_date"], t["pair"]))
    pair = [frozenset(p) for p in zip(rallies["away"], rallies["home"])]
    keep = [(d, p) in keys for d, p in zip(rallies["date"], pair)]
    return rallies.loc[keep, EXTRACT_COLUMNS].reset_index(drop=True)


def build_replays(extract: pd.DataFrame, tournaments: dict, rules: Rules, moments: int = 5) -> list[dict]:
    eng = Engine(rules)
    grid = eng.grid
    t = tournament_table(tournaments)
    extract = extract.assign(tot=extract["a"] + extract["h"]).sort_values(
        ["contestid", "date", "away", "home", "set", "tot"], kind="stable")
    by_match = {}
    for (cid, date, away, home), g in extract.groupby(["contestid", "date", "away", "home"], sort=False):
        by_match[(date, frozenset((away, home)))] = g
    out = []
    for row in t.itertuples():
        g = by_match.get((row.pbp_date, row.pair))
        if g is None:
            continue
        home, away = g["home"].iloc[0], g["away"].iloc[0]
        # Team A is whichever team the pre-tournament model favored.
        a_is_winner = row.p_winner >= 0.5
        a_name = row.winner if a_is_winner else row.loser
        b_name = row.loser if a_is_winner else row.winner
        p0 = row.p_winner if a_is_winner else 1 - row.p_winner
        a_home = home == a_name  # the data's "home" team is not always the better seed
        s = match_states(g)
        # match_states treats the data's home team as A: flip everything if the favorite is the visitor.
        won, srv = s["won"].copy(), s["srv"].copy()
        sa, sb, pa, pb, first = s["sa"], s["sb"], s["a"], s["b"], s["first"]
        if not a_home:
            won, srv, first = ~won, 1 - srv, 1 - first
            sa, sb, pa, pb = sb, sa, pb, pa
        th0 = eng.dial_for(p0)
        ll = rally_loglik(grid, won, srv.astype(bool), rules)
        before = np.cumsum(ll, axis=1) - ll
        w = posterior(grid, th0, rules.spread, before)
        p_before = (w * eng.match_win(sa, sb, pa, pb, srv, first)).sum(axis=0)
        last = g.groupby("set").tail(1)
        sets_home = last["point_home"].to_numpy()
        a_sets = int((sets_home == (1 if a_home else 0)).sum())
        b_sets = len(sets_home) - a_sets
        if max(a_sets, b_sets) != 3:
            continue  # the record stops early; skip rather than show a made-up ending
        a_won = a_sets > b_sets
        trace = np.append(p_before, 1.0 if a_won else 0.0)
        # scores after each rally
        ax = pa + won.astype(int)
        bx = pb + (~won).astype(int)
        order = np.argsort(-np.abs(np.diff(trace)))[:moments]
        key = []
        for i in sorted(order):
            key.append({"index": int(i), "set": int(s["set"][i]), "a": int(ax[i]), "b": int(bx[i]),
                        "a_scored": bool(won[i]), "before": round(float(trace[i]), 4), "after": round(float(trace[i + 1]), 4)})
        set_scores = []
        for st in sorted(set(s["set"])):
            idx = np.where(s["set"] == st)[0]
            set_scores.append({"set": int(st), "a": int(ax[idx[-1]]), "b": int(bx[idx[-1]]), "a_served_first": bool(srv[idx[0]])})
        out.append({
            "id": f"{row.pbp_date}|{a_name}|{b_name}", "season": row.season, "round": int(row.round), "round_name": ROUND_NAMES.get(int(row.round), f"Round {row.round}"),
            "date": row.date, "a": a_name, "b": b_name, "p0": round(float(p0), 4), "winner": a_name if a_won else b_name,
            "sets": f"{max(a_sets, b_sets)}-{min(a_sets, b_sets)}", "a_location": row.location if a_is_winner else {"Home": "Away", "Away": "Home"}.get(row.location, row.location),
            "set_scores": set_scores, "key_moments": key,
            "rallies": {"set": [int(x) for x in s["set"]], "a": [int(x) for x in ax], "b": [int(x) for x in bx],
                        "a_served": [int(x) for x in srv], "a_won": [int(x) for x in won]},
            "p": [round(float(x), 4) for x in trace],
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tournaments", default="artifacts/tournaments.json")
    ap.add_argument("--rules", default="docs/data/rally.json")
    ap.add_argument("--extract", default="data/pbp_tournament.csv.gz")
    ap.add_argument("--out", default="docs/data/replays.json")
    ap.add_argument("--rebuild-extract", metavar="CACHE_DIR", help="cut a new extract from the cached rallies (needs rally_eval run first)")
    args = ap.parse_args()
    tournaments = json.loads(Path(args.tournaments).read_text())
    if args.rebuild_extract:
        frames = [pd.read_csv(p, dtype={"contestid": str}) for p in sorted(Path(args.rebuild_extract).glob("rallies_*.csv.gz"))]
        ex = extract_matches(pd.concat(frames, ignore_index=True), tournaments)
        Path(args.extract).parent.mkdir(parents=True, exist_ok=True)
        ex.to_csv(args.extract, index=False)
        print(f"wrote {args.extract}: {len(ex):,} rallies")
    extract = pd.read_csv(args.extract, dtype={"contestid": str})
    rules = Rules.from_dict(json.loads(Path(args.rules).read_text())["rules"])
    replays = build_replays(extract, tournaments, rules)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"rules": rules.to_dict(), "matches": replays}, separators=(",", ":")))
    print(f"wrote {args.out}: {len(replays)} matches")


if __name__ == "__main__":
    main()
