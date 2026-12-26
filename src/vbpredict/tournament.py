"""Replay past NCAA tournaments with the models, without peeking.

    python -m vbpredict.tournament

For each tournament since 2022-23 this rebuilds the real 64-team bracket from the
matches in the data, then asks: what would the models have said on the eve of
the first match?

No peeking is the whole point, so each tournament gets its own setup:
  - the models are trained only on seasons before that one (the same split the
    walk-forward evaluation uses for that season);
  - team ratings and form are a snapshot taken before the first tournament
    match, from matches played earlier (`build_state` with a cut-off date).

Two things come out. (1) How well the models predicted each real tournament
match, scored like the rest of the project. (2) The odds of every team reaching
every round, simulated from the real bracket, next to what really happened.
One tournament is an anecdote, so the summary pools all of them.

The postseason is in the data but tagged inside the opponent's name, e.g.
"#4 Loyola Chicago NCAA Division I Volleyball Championship", which the regular
cleaning step does not resolve. This module has its own parser for those rows.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from vbpredict.features import get_location
from vbpredict.simulate import DEFAULT_SPREAD, MODEL_KEYS, round_names, request_seed, simulate_bracket

_TOURNAMENT = re.compile(r"NCAA|Division I (?:Women's )?Volleyball Championship")
_NOT_NCAA = re.compile(r"Invitational|NIVC")
_FLIP = {"Home": "Away", "Away": "Home", "Neutral": "Neutral"}
FIELD = 64
CALIBRATION_EDGES = [0.0, 0.05, 0.15, 0.3, 0.5, 0.7, 0.9, 1.0]
MIN_TRAIN_SEASONS = 2  # a model needs earlier seasons to train and validate on


# --- reading the tournament out of the raw rows ---------------------------------------
def clean_tournament_opponent(name: object) -> str:
    """'@#2 Wisconsin 2024 NCAA Division I ...' or '#2 UCLA @Lexington, KY (NCAA ...)' -> team."""
    s = str(name)
    s = re.sub(r"^@\s*", "", s)
    s = re.sub(r"^#\d+\s+", "", s)
    s = re.sub(r"\s+@.*$", "", s)
    s = re.sub(r"\s+(?:\d{4}|\d{2}-\d{2})?\s*(?:NCAA|Division I).*$", "", s)
    return s.strip()


def tournament_matches(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per NCAA tournament match: season, date, winner, loser, score (the
    winner's sets first) and winner_location (Home, Away or Neutral).

    A match is built from whichever side's row exists; a team's location comes
    from its own opponent string, like the regular features."""
    df = raw[raw["Result"].astype(str).str.match(r"^[WL]") & raw["Opponent"].astype(str).str.contains(_TOURNAMENT)
             & ~raw["Opponent"].astype(str).str.contains(_NOT_NCAA)].copy()
    df["opp"] = df["Opponent"].map(clean_tournament_opponent)
    df["date"] = pd.to_datetime(df["Date"].astype(str).str.replace(r"\(\d+\)$", "", regex=True).str.strip(),
                                format="mixed")
    df["won"] = df["Result"].str.startswith("W")
    df["loc"] = df["Opponent"].map(get_location)
    rows: dict[tuple, dict[str, Any]] = {}
    for r in df.itertuples():
        winner, loser = (r.Team, r.opp) if r.won else (r.opp, r.Team)
        loc_of_winner = r.loc if r.won else _FLIP[r.loc]
        key = (r.Season, r.date, frozenset((winner, loser)))
        score = str(r.Result).split()[1] if r.won else "-".join(str(r.Result).split()[1].split("-")[::-1])
        cur = rows.get(key)
        if cur is None:
            rows[key] = {"season": r.Season, "date": r.date, "winner": winner, "loser": loser,
                         "score": score, "winner_location": loc_of_winner}
        elif "Neutral" in (cur["winner_location"], loc_of_winner):
            cur["winner_location"] = "Neutral"
    out = pd.DataFrame(list(rows.values()))
    if out.empty:
        return pd.DataFrame(columns=["season", "date", "winner", "loser", "score", "winner_location"])
    return out.sort_values(["season", "date", "winner"]).reset_index(drop=True)


# --- rebuilding the bracket ----------------------------------------------------------------
@dataclass
class Bracket:
    season: str
    slots: list[str]  # the 64 teams in bracket order: neighbours meet in round one
    pod_hosts: list[str | None]  # for each group of four slots, the host team
    rounds_won: dict[str, int]  # 0 (lost the first match) .. 6 (champion)
    matches: pd.DataFrame  # the 63 matches with a `round` column


def build_bracket(m: pd.DataFrame) -> Bracket:
    """Work backwards from the final: each team's previous match is a branch."""
    m = m.sort_values("date", kind="stable").reset_index(drop=True)
    if len(m) != FIELD - 1:
        raise ValueError(f"need {FIELD - 1} matches for a {FIELD}-team bracket, found {len(m)}")
    history: dict[str, list[int]] = {}
    for i, r in m.iterrows():
        for t in (r["winner"], r["loser"]):
            history.setdefault(t, []).append(i)
    if len(history) != FIELD:
        raise ValueError(f"expected {FIELD} teams, found {len(history)}")

    rounds = np.zeros(len(m), dtype=int)

    def walk(i: int) -> tuple[list[str], int]:
        r = m.loc[i]
        leaves: list[str] = []
        height = 0
        for team in sorted((r["winner"], r["loser"])):
            earlier = [j for j in history[team] if j < i]
            if earlier:
                sub, h = walk(earlier[-1])
            else:
                sub, h = [team], 0
            leaves += sub
            height = max(height, h)
        rounds[i] = height + 1
        return leaves, height + 1

    final = len(m) - 1
    leaves, depth = walk(final)
    if depth != 6 or len(leaves) != FIELD or len(set(leaves)) != FIELD:
        raise ValueError("the matches do not form a complete 64-team bracket")
    m["round"] = rounds
    if sorted(m["round"].value_counts().to_dict().items()) != [(1, 32), (2, 16), (3, 8), (4, 4), (5, 2), (6, 1)]:
        raise ValueError("the rounds of the bracket do not add up")

    hosts: list[str | None] = []
    for p in range(FIELD // 4):
        pod = set(leaves[4 * p: 4 * p + 4])
        homes = [r["winner"] if r["winner_location"] == "Home" else r["loser"]
                 for _, r in m[m["round"] <= 2].iterrows()
                 if {r["winner"], r["loser"]} <= pod and r["winner_location"] in ("Home", "Away")]
        hosts.append(max(set(homes), key=homes.count) if homes else None)

    won = m.groupby("winner").size().to_dict()
    return Bracket(season=str(m["season"].iloc[0]), slots=leaves, pod_hosts=hosts,
                   rounds_won={t: int(won.get(t, 0)) for t in history}, matches=m)


# --- the replay ---------------------------------------------------------------------------
def fold_predictor(table, matches: pd.DataFrame, season: str, cutoff: pd.Timestamp, cfg, returning=None):
    """A predictor that knows only what was known before `cutoff` in `season`."""
    from vbpredict.predictor import Predictor
    from vbpredict.serving import build_h2h, build_state
    from vbpredict.train import train_final_models

    seasons = sorted(table.frame["season"].unique())
    earlier = [s for s in seasons if s < season]
    if len(earlier) < MIN_TRAIN_SEASONS:
        raise ValueError(f"need at least {MIN_TRAIN_SEASONS} earlier seasons to replay {season}")
    final = train_final_models(table.frame[table.frame["season"].isin(earlier)], table.model_columns,
                               cfg.model, table.fill_columns)
    seen = matches[(matches["season"] <= season) & (matches["date"] < cutoff)]
    state = build_state(seen, cfg.features, season=season, date=cutoff, returning=returning)
    return Predictor(
        models=final["models"], columns=table.model_columns, fill_values=final["fill_values"],
        state=state, h2h=build_h2h(seen),
        report={"final_models": {"train_seasons": list(final["split"].train)}},
    )


MAX_ESTIMATED_TEAMS = 4  # more than this and the replay would be mostly guesswork


def with_estimated_teams(state: pd.DataFrame, slots: list[str], missing: list[str]) -> pd.DataFrame:
    """Rows for tournament teams that are missing from the data (upstream files can
    have gaps). Each gets the middle of the field's 16 lowest-rated teams, which
    is what the small-conference champions they usually are tend to look like.
    These teams are marked estimated everywhere and left out of the scores."""
    rated = [t for t in slots if t in state.index]
    low = state.loc[rated].nsmallest(16, "team_elo")
    row = low.median(numeric_only=True)
    extra = pd.DataFrame([row] * len(missing), index=pd.Index(missing, name=state.index.name))
    extra["conference"] = "Not in the data"
    if "ret_known" in extra:
        extra["ret_known"], extra["ret_pts"], extra["ret_sets"] = 0.0, 0.6, 0.6
    return pd.concat([state, extra[state.columns]])


def _blend(p: dict[str, float]) -> float:
    return 0.5 * (p["logreg"] + p["xgboost"])


def match_odds(predictor, bracket: Bracket, estimated: frozenset[str] = frozenset()) -> pd.DataFrame:
    """The models' chance, before the tournament, for the team that actually won."""
    rows = []
    for r in bracket.matches.itertuples():
        probs = {m: predictor.predict(r.winner, r.loser, r.winner_location, m).win_probability
                 for m in ("logreg", "xgboost")}
        probs["blend"] = _blend(probs)
        rows.append({"round": int(r.round), "date": r.date.strftime("%Y-%m-%d"), "winner": r.winner,
                     "loser": r.loser, "score": r.score, "location": r.winner_location,
                     "p": {k: round(v, 4) for k, v in probs.items()},
                     "estimated": bool({r.winner, r.loser} & estimated),
                     "rating_edge": float(predictor.state.at[r.winner, "team_elo"]
                                          - predictor.state.at[r.loser, "team_elo"])})
    return pd.DataFrame(rows)


def simulate_tournament(predictor, bracket: Bracket, spreads: dict[str, float]) -> dict[str, Any]:
    """Play the real bracket thousands of times. Host teams play the first two
    rounds at home; every other match is on a neutral court."""
    teams = bracket.slots
    index = {t: i for i, t in enumerate(teams)}
    neutral = predictor.pair_matrices(teams, "Neutral")
    home = predictor.pair_matrices(teams, "Home")
    hosts = np.array([index[h] if h else -1 for h in bracket.pod_hosts])
    out: dict[str, Any] = {}
    seed = request_seed("tournament", teams)
    for key in MODEL_KEYS:
        n = sum(neutral.values()) / len(neutral) if key == "blend" else neutral[key]
        h = sum(home.values()) / len(home) if key == "blend" else home[key]
        res = simulate_bracket(n, list(range(len(teams))), float(spreads.get(key, DEFAULT_SPREAD)),
                               np.random.default_rng(seed), slots=np.arange(len(teams)), hosts=hosts,
                               home_win=h)
        out[key] = {teams[r["index"]]: r["reach"] for r in res["teams"]}
    return out


def calibration_of_advancement(events: list[tuple[float, int]]) -> list[dict[str, float]]:
    """Predicted chance of getting through a round vs how often teams did."""
    p = np.array([e[0] for e in events])
    y = np.array([e[1] for e in events])
    bins = np.clip(np.digitize(p, CALIBRATION_EDGES[1:-1]), 0, len(CALIBRATION_EDGES) - 2)
    rows = []
    for b in range(len(CALIBRATION_EDGES) - 1):
        mask = bins == b
        if mask.any():
            rows.append({"low": CALIBRATION_EDGES[b], "high": CALIBRATION_EDGES[b + 1], "n": int(mask.sum()),
                         "predicted": float(p[mask].mean()), "actual": float(y[mask].mean())})
    return rows


def _scores(p: np.ndarray) -> dict[str, float]:
    """The team that won had probability p; so y is always 1 for it."""
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {"accuracy": float((p >= 0.5).mean()), "log_loss": float(-np.log(p).mean()),
            "brier": float(((1 - p) ** 2).mean())}


def summarize(seasons: list[dict[str, Any]]) -> dict[str, Any]:
    """Pool every replayed tournament."""
    odds = pd.concat([pd.DataFrame(s["matches"]).assign(season=s["season"]) for s in seasons], ignore_index=True)
    odds = odds[~odds["estimated"]]  # matches with a team whose ratings had to be estimated
    models = {k: _scores(odds["p"].map(lambda d: d[k]).to_numpy()) for k in MODEL_KEYS}
    blend = odds["p"].map(lambda d: d["blend"]).to_numpy()
    favorite_calibration = {"predicted": float(np.maximum(blend, 1 - blend).mean()),
                            "actual": float((blend >= 0.5).mean())}
    by_round = []
    for rnd, g in odds.groupby("round"):
        by_round.append({"round": int(rnd), "n": int(len(g)),
                         "accuracy": float((g["p"].map(lambda d: d["blend"]) >= 0.5).mean())})
    events = []
    champions = []
    for s in seasons:
        sim = s["simulation"]["blend"]
        for team, reach in sim.items():
            if team in s["estimated_teams"]:
                continue
            won = s["rounds_won"][team]
            events += [(reach[k]["p"], int(won >= k + 1)) for k in range(len(reach))]
        order = sorted(sim, key=lambda t: -sim[t][-1]["p"])
        champ = s["champion"]
        champions.append({"season": s["season"], "champion": champ,
                          "chance": sim[champ][-1]["p"], "rank": order.index(champ) + 1,
                          "favorite": order[0], "favorite_chance": sim[order[0]][-1]["p"]})
    return {
        "tournaments": len(seasons), "matches": int(len(odds)), "models": models,
        "favorite_by_rating": float((odds["rating_edge"] > 0).mean()),
        "favorite_calibration": favorite_calibration,
        "by_round": by_round, "advancement": calibration_of_advancement(events), "champions": champions,
    }


def replay_all(raw: pd.DataFrame, matches: pd.DataFrame, table, cfg, returning=None,
               spreads: dict[str, float] | None = None, log=print) -> dict[str, Any]:
    """Replay every complete tournament that has enough earlier seasons to train on."""
    spreads = spreads or {}
    played = tournament_matches(raw)
    seasons_out = []
    for season, group in played.groupby("season"):
        try:
            bracket = build_bracket(group)
            predictor = fold_predictor(table, matches, season, bracket.matches["date"].min(), cfg, returning)
        except ValueError as err:
            log(f"skipping {season}: {err}")
            continue
        missing = [t for t in bracket.slots if t not in predictor.state.index]
        if len(missing) > MAX_ESTIMATED_TEAMS:
            log(f"skipping {season}: no ratings for {missing}")
            continue
        if missing:
            log(f"{season}: {missing} are not in the data; estimating their ratings")
            predictor.state = with_estimated_teams(predictor.state, bracket.slots, missing)
        log(f"replaying {season} ({len(bracket.matches)} matches)")
        odds = match_odds(predictor, bracket, frozenset(missing))
        sim = simulate_tournament(predictor, bracket, spreads)
        champion = bracket.matches.iloc[-1]["winner"]
        seasons_out.append({
            "season": season, "champion": champion, "runner_up": bracket.matches.iloc[-1]["loser"],
            "first_match": bracket.matches["date"].min().strftime("%Y-%m-%d"),
            "rounds": round_names(FIELD), "slots": bracket.slots, "pod_hosts": bracket.pod_hosts,
            "rounds_won": bracket.rounds_won, "estimated_teams": missing,
            "teams": [{"team": t, "conference": str(predictor.state.at[t, "conference"]),
                       "rating": float(predictor.state.at[t, "team_elo"])} for t in bracket.slots],
            "trained_on": predictor.report["final_models"]["train_seasons"],
            "matches": odds.to_dict("records"), "simulation": sim,
        })
    if not seasons_out:
        raise ValueError("no complete tournament could be replayed")
    return {"seasons": seasons_out, "summary": summarize(seasons_out)}


def round_label(k: int) -> str:
    return ["First round", "Second round", "Sweet 16", "Regional final", "National semifinal", "National final"][k - 1]


def main() -> None:
    from vbpredict.config import load_config
    from vbpredict.data import read_manifest
    from vbpredict.features import build_features
    from vbpredict.prepare import clean_matches, load_matches

    cfg = load_config()
    manifest = read_manifest(cfg.paths.raw_dir)
    if not manifest:
        raise SystemExit("no data found: run  python -m vbpredict.data  first")
    raw = load_matches(cfg.paths.raw_dir, [f["filename"] for f in manifest["files"]])
    matches = clean_matches(raw)
    returning = None
    if cfg.features.returning_production:
        from vbpredict.player_data import load_returning
        returning = load_returning(cfg)
    table = build_features(matches, cfg.features, returning)

    sim_file = cfg.paths.artifacts_dir / "simulation.json"
    sim = json.loads(sim_file.read_text()) if sim_file.is_file() else {}
    # By the eve of the tournament ratings have caught up, so use the late-season spread.
    spreads = sim.get("strength_spread_late") or sim.get("strength_spread", {})
    report = replay_all(raw, matches, table, cfg, returning, spreads)
    report["spread"] = {"values": spreads, "basis": sim.get("basis_late") or sim.get("basis")}
    report["data"] = {k: manifest.get(k) for k in ("source_repo", "ref", "commit_sha")}
    out = Path(cfg.paths.artifacts_dir) / "tournaments.json"
    out.write_text(json.dumps(report, separators=(",", ":")), encoding="utf-8")
    s = report["summary"]
    print(f"saved {out} ({out.stat().st_size / 1e3:.0f} KB): {s['tournaments']} tournaments, {s['matches']} matches")
    for k, v in s["models"].items():
        print(f"  {k:8} accuracy {v['accuracy']:.3f}  log loss {v['log_loss']:.3f}  brier {v['brier']:.3f}")


if __name__ == "__main__":
    main()
