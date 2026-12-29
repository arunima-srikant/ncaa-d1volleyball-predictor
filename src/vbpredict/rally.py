"""Rally-by-rally win probability: how likely is each team to win the set and the match
from any score, given who is serving.

The model has two layers.

1. One league-wide rule, learned from about four million real rallies: serving is a small
   disadvantage (the receiving team wins most rallies). I also tested whether a team that is
   behind wins rallies more often than its strength suggests; it looked real at first, but it
   disappeared once the test was done properly, so the model leaves it out.
2. One "strength dial" per match. It shifts every rally in favor of one team. Before the
   first serve it is set so the match win chance equals the pre-match prediction. As the
   match unfolds, the dial is updated from what has happened (a team that is running away
   with the set was probably stronger than the odds said).

Everything here is plain numpy so the browser version (docs/rally.js) can mirror it.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

GRID = np.round(np.arange(-3.0, 3.0001, 0.1), 3)  # possible strength dials (log-odds)
TARGETS = {25: "sets one to four", 15: "the deciding fifth set"}
EXTRA = 30  # how far past the target score a long set is followed


@dataclass(frozen=True)
class Rules:
    serve_effect: float = -0.30  # log-odds change for a team that is serving (negative: serving is harder)
    spread: float = 0.10  # how far a match's true strength can sit from the pre-match odds (log-odds)

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Rules":
        return Rules(float(d["serve_effect"]), float(d["spread"]))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def rally_logit(theta, serving, rules: Rules):
    """Log-odds that team A wins the next rally."""
    return theta + rules.serve_effect * np.where(serving, 1.0, -1.0)


def set_values(thetas: np.ndarray, target: int, rules: Rules) -> np.ndarray:
    """V[i, a, b, s]: chance team A wins the set from score a-b, with A serving when s = 1."""
    m = target + EXTRA
    n = len(thetas)
    v = np.full((n, m + 1, m + 1, 2), 0.5)
    aa, bb = np.meshgrid(np.arange(m + 1), np.arange(m + 1), indexing="ij")
    a_done = (aa >= target) & (aa - bb >= 2)
    b_done = (bb >= target) & (bb - aa >= 2)
    v[:, a_done, :] = 1.0
    v[:, b_done, :] = 0.0
    done = a_done | b_done
    th = thetas[:, None]
    for t in range(2 * m - 1, -1, -1):
        a = np.arange(max(0, t - m), min(m, t) + 1)
        b = t - a
        keep = (a < m) & (b < m) & ~done[a, b]
        a, b = a[keep], b[keep]
        if len(a) == 0:
            continue
        p_srv = sigmoid(rally_logit(th, True, rules))
        p_rec = sigmoid(rally_logit(th, False, rules))
        win_next = v[:, a + 1, b, 1]  # A scored: A serves next
        lose_next = v[:, a, b + 1, 0]  # B scored: B serves next
        v[:, a, b, 1] = p_srv * win_next + (1 - p_srv) * lose_next
        v[:, a, b, 0] = p_rec * win_next + (1 - p_rec) * lose_next
    return v


class Engine:
    """Win probabilities for every score, for every strength dial on the grid."""

    def __init__(self, rules: Rules, grid: np.ndarray = GRID):
        self.rules, self.grid = rules, grid
        self.v = {t: set_values(grid, t, rules) for t in TARGETS}
        n = len(grid)
        s25 = self.v[25][:, 0, 0, :]  # (n, 2): first server B (0) or A (1)
        s15 = self.v[15][:, 0, 0, :].mean(axis=1)  # the deciding set starts with a coin toss
        w = np.zeros((n, 4, 4, 2))  # w[i, sets A, sets B, who serves first in the next set]
        for sa in (3, 2, 1, 0):
            for sb in (3, 2, 1, 0):
                if sa == 3 or sb == 3:
                    w[:, sa, sb, :] = 1.0 if sa == 3 else 0.0
                    continue
                k = sa + sb + 1
                for first in (0, 1):
                    p = s15 if k == 5 else s25[:, first]
                    w[:, sa, sb, first] = p * w[:, sa + 1, sb, 1 - first] + (1 - p) * w[:, sa, sb + 1, 1 - first]
        self.w = w
        self.prematch = w[:, 0, 0, :].mean(axis=1)  # increasing in the dial

    def dial_for(self, p: float) -> float:
        """The strength dial that makes the match win chance equal p (before the first serve)."""
        p = float(np.clip(p, self.prematch[0] + 1e-6, self.prematch[-1] - 1e-6))
        return float(np.interp(p, self.prematch, self.grid))

    def match_win(self, sa, sb, a, b, serving, first):
        """P(A wins the match) for each dial: shape (len(grid), len(states)).

        sa, sb: sets won; a, b: points in the current set; serving: 1 if A serves now;
        first: 1 if A served first in this set (it decides who serves first in later sets)."""
        sa, sb, a, b, serving, first = (np.atleast_1d(np.asarray(x)) for x in (sa, sb, a, b, serving, first))
        k = sa + sb + 1
        pw = np.where(k[None, :] == 5, self.v[15][:, a, b, serving], self.v[25][:, a, b, serving])
        nxt = 1 - first
        sa1, sb1 = np.minimum(sa + 1, 3), np.minimum(sb + 1, 3)
        return pw * self.w[:, sa1, sb, nxt] + (1 - pw) * self.w[:, sa, sb1, nxt]

    def set_win(self, sa, sb, a, b, serving):
        sa, sb, a, b, serving = (np.atleast_1d(np.asarray(x)) for x in (sa, sb, a, b, serving))
        k = sa + sb + 1
        return np.where(k[None, :] == 5, self.v[15][:, a, b, serving], self.v[25][:, a, b, serving])


def rally_loglik(grid, won, serving, rules: Rules) -> np.ndarray:
    """log P(rally results | dial) for each dial: shape (len(grid), n rallies). won = A won the rally."""
    p = sigmoid(rally_logit(grid[:, None], serving[None, :], rules))
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.where(won[None, :], np.log(p), np.log1p(-p))


def posterior(grid, theta0: float, spread: float, loglik_sum: np.ndarray) -> np.ndarray:
    """Weights on the dial grid after seeing some rallies. loglik_sum: (len(grid), n states)."""
    if spread <= 0:
        w = np.zeros(len(grid)); w[np.argmin(np.abs(grid - theta0))] = 1.0
        return np.repeat(w[:, None], loglik_sum.shape[1], axis=1)
    logp = -0.5 * ((grid - theta0) / spread) ** 2
    z = logp[:, None] + loglik_sum
    z -= z.max(axis=0, keepdims=True)
    w = np.exp(z)
    return w / w.sum(axis=0, keepdims=True)


# ---------- learning the league-wide rules ----------

def fit_rules(rallies, iterations: int = 25) -> Rules:
    """Learn how much serving costs, from real rallies.

    rallies needs columns: mid (match id), server_home (0/1), point_home (0/1).
    Every match gets its own strength dial while the one shared number is fitted."""
    mid = rallies["mid"].to_numpy()
    n = int(mid.max()) + 1
    y = rallies["point_home"].to_numpy(float)
    sign = np.where(rallies["server_home"].to_numpy() == 1, 1.0, -1.0)
    s, th = -0.3, np.zeros(n)
    for _ in range(iterations):
        for _ in range(2):
            p = sigmoid(th[mid] + s * sign)
            th = np.clip(th + np.clip(np.bincount(mid, y - p, n) / (np.bincount(mid, p * (1 - p), n) + 1e-9), -2, 2), -4, 4)
        p = sigmoid(th[mid] + s * sign)
        s += float(((y - p) * sign).sum() / (p * (1 - p)).sum())
    return Rules(serve_effect=s)


def save_rules(rules: Rules, extra: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**rules.to_dict(), **extra}, indent=1))


def load_rules(path: Path) -> Rules:
    return Rules.from_dict(json.loads(Path(path).read_text()))
