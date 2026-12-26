"""Monte Carlo simulation of a season or a tournament.

The predictor says how likely each team is to win one match. This module plays
many matches in a row, thousands of times, and counts what happens: how often a
team finishes first, how far it gets in a bracket.

Two formats:
  - round robin: every team hosts every other team once (a double round robin,
    like a conference season). The actual schedule of an unplayed season is not
    in the data, so this is a hypothetical full schedule, not the real one.
  - single elimination: a seeded bracket on neutral courts. If the field is not
    a power of two, the best seeds get byes.

Honest uncertainty. A model that is 77% right per match can still be off by a
lot about a whole season, because one mistake about a team repeats in all of
its games. So each simulated "world" first nudges every team's strength by a
small random amount, then plays the whole format. The size of the nudge is
measured, not guessed (`estimate_strength_spread`): how far each team's real
results strayed from the model's expectations in seasons the model had not
seen. Repeating this over many worlds gives each number a 90% range.

Assumptions the page states plainly: matches are independent given their
probabilities, ratings stay fixed (no injuries, no momentum, no learning during
the season), and ties in the standings are broken at random.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np
import pandas as pd

MODEL_KEYS = ("blend", "logreg", "xgboost")  # "blend" = the two models averaged
REPLICATES = 200  # worlds with different team strengths
SIMS_PER_REPLICATE = 250  # seasons or brackets played in each world
DEFAULT_SPREAD = 0.40  # used only when a model bundle carries no measured value
INTERVAL = 0.90
MAX_ROUND_ROBIN_TEAMS = 24
MAX_BRACKET_TEAMS = 64


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


# --- how much a team's strength is uncertain -------------------------------------
def estimate_strength_spread(predictions: pd.DataFrame, frame: pd.DataFrame,
                             max_game: int = 10, min_matches: int = 5,
                             min_game: int = 1) -> dict[str, Any]:
    """The typical size of a team's hidden strength error, in log-odds.

    For one team in one season, the model's win probabilities p and the real
    results y give  r = sum(y - p)  and  v = sum(p (1 - p)). With no strength
    error, r*r is about v. A team that is really stronger or weaker by d (in
    log-odds) gets r*r about v + d*d*v*v. So over all team-seasons
        spread^2 = sum(r*r - v) / sum(v*v).
    Only matches number `min_game` to `max_game` of each team's season count. The
    first ten are when the model is still working from last season's picture,
    which is the situation of a simulation that fixes ratings before the season
    starts. Later in the season the ratings have caught up and the error shrinks.
    """
    d = predictions.merge(frame[["match_key", "team", "game_num"]], on=["match_key", "team"])
    d = d[(d["game_num"] >= min_game) & (d["game_num"] <= max_game)]
    out: dict[str, Any] = {}
    n_units = 0
    for key in MODEL_KEYS:
        p = (d["p_logreg"] + d["p_xgboost"]) / 2 if key == "blend" else d[f"p_{key}"]
        g = pd.DataFrame({"team": d["team"], "season": d["season"],
                          "r": d["win"] - p, "v": p * (1 - p), "one": 1})
        by = g.groupby(["team", "season"]).agg(r=("r", "sum"), v=("v", "sum"), n=("one", "sum"))
        by = by[by["n"] >= min_matches]
        n_units = int(len(by))
        s2 = float(((by["r"] ** 2 - by["v"]).sum()) / ((by["v"] ** 2).sum())) if n_units else 0.0
        out[key] = round(float(np.sqrt(max(s2, 0.0))), 4)
    where = f"first {max_game} matches" if min_game == 1 else f"matches {min_game} onward"
    return {"strength_spread": out, "team_seasons": n_units,
            "basis": f"{where} of each team in the held-out seasons"}


LATE_GAME = 21  # by now a team has played about two thirds of its season


def estimate_spreads(predictions: pd.DataFrame, frame: pd.DataFrame) -> dict[str, Any]:
    """The preseason spread (used by the simulator) and the late-season one
    (used to replay a tournament from the ratings of its eve)."""
    early = estimate_strength_spread(predictions, frame)
    late = estimate_strength_spread(predictions, frame, max_game=999, min_game=LATE_GAME)
    return {**early, "strength_spread_late": late["strength_spread"],
            "team_seasons_late": late["team_seasons"], "basis_late": late["basis"]}


# --- bracket layout ----------------------------------------------------------------
def bracket_layout(size: int) -> list[int]:
    """Seeds (1-based) in bracket order for a field of `size` (a power of two).
    Neighbours meet in round one; 1 and 2 can only meet in the final."""
    seeds = [1]
    while len(seeds) < size:
        total = len(seeds) * 2
        seeds = [x for s in seeds for x in (s, total + 1 - s)]
    return seeds


def round_names(size: int) -> list[str]:
    """Label for "got through round k", k = 1..log2(size)."""
    names = []
    rounds = size.bit_length() - 1
    for k in range(1, rounds + 1):
        left = size >> k
        names.append({1: "Champion", 2: "Reaches the final", 4: "Reaches the semifinals",
                      8: "Reaches the quarterfinals"}.get(left, f"Reaches the round of {left}"))
    return names


# --- turning many noisy runs into a number with a range ----------------------------
def with_range(est: np.ndarray, sims: int, level: float = INTERVAL):
    """`est` holds one estimate per world (axis 0), each from `sims` simulations.

    The estimates differ for two reasons: worlds really differ (what we want a
    range for) and each estimate is a finite count (noise). The count noise is
    known, p(1-p)/(sims-1), so it is removed before taking the range.
    Returns (average, low, high)."""
    mean = est.mean(axis=0)
    var_obs = est.var(axis=0, ddof=1)
    noise = (est * (1 - est)).mean(axis=0) / (sims - 1)
    var_true = np.maximum(var_obs - noise, 0.0)
    scale = np.sqrt(np.divide(var_true, var_obs, out=np.zeros_like(var_obs), where=var_obs > 0))
    adjusted = mean + (est - mean) * scale
    tail = 100 * (1 - level) / 2
    low, high = np.percentile(adjusted, [tail, 100 - tail], axis=0)
    # A skewed spread (a long shot) can leave the average just outside the range; keep it inside.
    return mean, np.clip(np.minimum(low, mean), 0, 1), np.clip(np.maximum(high, mean), 0, 1)


def _range_dict(mean, low, high) -> dict[str, float]:
    return {"p": float(mean), "low": float(low), "high": float(high)}


# --- round robin -----------------------------------------------------------------
def simulate_round_robin(home_win: np.ndarray, spread: float, rng: np.random.Generator,
                         replicates: int = REPLICATES, sims: int = SIMS_PER_REPLICATE,
                         top_k: int | None = None) -> dict[str, Any]:
    """`home_win[i, j]`: chance that team i beats team j at i's home. Every team
    hosts every other team once."""
    n = len(home_win)
    top_k = top_k or max(1, n // 2)
    hi, aw = np.where(~np.eye(n, dtype=bool))
    games = 2 * (n - 1)
    m = len(hi)
    base = logit(home_win[hi, aw])
    home_one = np.zeros((m, n), dtype=np.float32)
    away_one = np.zeros((m, n), dtype=np.float32)
    home_one[np.arange(m), hi] = 1.0
    away_one[np.arange(m), aw] = 1.0

    places = np.zeros((replicates, n, n))  # share of seasons in which team finished in place
    wins_hist = np.zeros((n, games + 1))
    place_hist = np.zeros((n, n))
    teams_idx = np.arange(n)
    for r in range(replicates):
        delta = rng.normal(0.0, spread, n) if spread > 0 else np.zeros(n)
        p = sigmoid(base + delta[hi] - delta[aw])
        home_took = rng.random((sims, m)) < p
        wins = home_took.astype(np.float32) @ home_one + (~home_took).astype(np.float32) @ away_one
        wins = np.rint(wins).astype(int)
        order = np.argsort(-(wins + rng.random((sims, n)) * 0.5), axis=1)  # random tie-break
        place = np.empty_like(order)
        np.put_along_axis(place, order, np.broadcast_to(teams_idx, (sims, n)), axis=1)
        counts = np.bincount((teams_idx[None, :] * n + place).ravel(), minlength=n * n).reshape(n, n)
        places[r] = counts / sims
        wins_hist += np.bincount((teams_idx[None, :] * (games + 1) + wins).ravel(),
                                 minlength=n * (games + 1)).reshape(n, games + 1)
        place_hist += counts

    first = with_range(places[:, :, 0], sims)
    top = with_range(places[:, :, :top_k].sum(axis=2), sims)
    wins_p = wins_hist / wins_hist.sum(axis=1, keepdims=True)
    place_p = place_hist / place_hist.sum(axis=1, keepdims=True)

    def span(dist: np.ndarray, i: int) -> tuple[int, int]:
        cdf = np.cumsum(dist[i])
        tail = (1 - INTERVAL) / 2
        return int(np.searchsorted(cdf, tail)), int(np.searchsorted(cdf, 1 - tail))

    rows = []
    for i in range(n):
        w_lo, w_hi = span(wins_p, i)
        p_lo, p_hi = span(place_p, i)
        rows.append({
            "index": i,
            "expected_wins": float((wins_p[i] * np.arange(games + 1)).sum()),
            "wins_low": w_lo, "wins_high": w_hi,
            "expected_place": float((place_p[i] * np.arange(1, n + 1)).sum()),
            "place_low": p_lo + 1, "place_high": p_hi + 1,
            "first": _range_dict(first[0][i], first[1][i], first[2][i]),
            "top": _range_dict(top[0][i], top[1][i], top[2][i]),
            "place_probs": [float(x) for x in place_p[i]],
        })
    return {"games_each": games, "top_k": top_k, "teams": rows}


# --- single elimination ------------------------------------------------------------
def simulate_bracket(neutral_win: np.ndarray, order: list[int], spread: float,
                     rng: np.random.Generator, replicates: int = REPLICATES,
                     sims: int = SIMS_PER_REPLICATE, slots: np.ndarray | None = None,
                     hosts: np.ndarray | None = None,
                     home_win: np.ndarray | None = None) -> dict[str, Any]:
    """`neutral_win[i, j]`: chance that team i beats team j on a neutral court.
    `order` lists team indices from the best seed to the worst; the standard
    seeded layout follows from it. To play a bracket that already exists, pass
    `slots` (team indices in bracket order, neighbours meet in round one) instead.

    Early rounds of the NCAA tournament are played on campus. For that, pass
    `hosts` (for each group of four neighbouring slots, the host team's index or
    -1) and `home_win` (`home_win[i, j]`: chance that i beats j at i's home). In
    the first two rounds a host plays its matches at home."""
    n = len(order)
    if slots is None:
        size = 1 << (n - 1).bit_length()
        layout = bracket_layout(size)
        slots = np.array([order[s - 1] if s <= n else -1 for s in layout])
    else:
        slots = np.asarray(slots)
        size = len(slots)
        if size & (size - 1):
            raise ValueError("a bracket needs a power-of-two number of slots")
    rounds = size.bit_length() - 1
    base = logit(neutral_win)
    base_home = logit(home_win) if home_win is not None else None
    if hosts is not None:
        hosts = np.asarray(hosts)
        if base_home is None or len(hosts) != size // 4:
            raise ValueError("hosts needs home_win and one host per four slots")

    reach = np.zeros((replicates, n, rounds))
    for r in range(replicates):
        delta = rng.normal(0.0, spread, n) if spread > 0 else np.zeros(n)
        gap = delta[:, None] - delta[None, :]
        p_all = sigmoid(base + gap)
        p_home = sigmoid(base_home + gap) if hosts is not None else None
        cur = np.broadcast_to(slots, (sims, size))
        for k in range(rounds):
            a, b = cur[:, 0::2], cur[:, 1::2]
            a_bye, b_bye = a < 0, b < 0
            ia, ib = np.where(a_bye, 0, a), np.where(b_bye, 0, b)
            p = p_all[ia, ib]
            if hosts is not None and k < 2:
                host = hosts[np.arange(a.shape[1]) >> (1 - k)]  # this match's pod host
                p = np.where(a == host, p_home[ia, ib], np.where(b == host, 1.0 - p_home[ib, ia], p))
            a_takes = ((rng.random(a.shape) < p) | b_bye) & ~a_bye
            cur = np.where(a_takes, a, b)
            reach[r, :, k] = np.bincount(cur.ravel(), minlength=n) / sims

    mean, low, high = with_range(reach, sims)
    seed_of = {team: s + 1 for s, team in enumerate(order)}
    rows = [{"index": i, "seed": seed_of[i],
             "reach": [_range_dict(mean[i, k], low[i, k], high[i, k]) for k in range(rounds)]}
            for i in range(n)]
    return {"rounds": round_names(size), "field_size": size, "teams": rows}


# --- putting it together ---------------------------------------------------------
def request_seed(kind: str, teams: list[str]) -> int:
    """The same request always gives the same numbers."""
    digest = hashlib.sha256(json.dumps([kind, teams]).encode()).digest()
    return int.from_bytes(digest[:8], "big")


def check_field(kind: str, teams: list[str]) -> None:
    if len(set(teams)) != len(teams):
        raise ValueError("a team can only appear once")
    if kind == "round_robin" and not 3 <= len(teams) <= MAX_ROUND_ROBIN_TEAMS:
        raise ValueError(f"a season needs 3 to {MAX_ROUND_ROBIN_TEAMS} teams")
    if kind == "bracket" and not 2 <= len(teams) <= MAX_BRACKET_TEAMS:
        raise ValueError(f"a bracket needs 2 to {MAX_BRACKET_TEAMS} teams")
    if kind not in ("round_robin", "bracket"):
        raise ValueError("format must be 'round_robin' or 'bracket'")


def simulate(predictor, kind: str, teams: list[str]) -> dict[str, Any]:
    """Run a format for the given teams (for a bracket, in seed order, best first).
    Returns results for the blend of both models and for each model alone."""
    check_field(kind, teams)
    location = "Home" if kind == "round_robin" else "Neutral"
    matrices = predictor.pair_matrices(teams, location)
    matrices = {"blend": sum(matrices.values()) / len(matrices), **matrices}
    spreads = (predictor.simulation or {}).get("strength_spread", {})
    seed = request_seed(kind, teams)
    results = {}
    for key in MODEL_KEYS:
        if key not in matrices:
            continue
        spread = float(spreads.get(key, DEFAULT_SPREAD))
        rng = np.random.default_rng(seed)  # the same dice for every model
        if kind == "round_robin":
            res = simulate_round_robin(matrices[key], spread, rng)
        else:
            res = simulate_bracket(matrices[key], list(range(len(teams))), spread, rng)
        res["strength_spread"] = spread
        results[key] = res
    return {
        "format": kind, "teams": teams, "worlds": REPLICATES,
        "runs_per_world": SIMS_PER_REPLICATE, "interval": INTERVAL,
        "spread_basis": (predictor.simulation or {}).get("basis"),
        "models": results,
    }
