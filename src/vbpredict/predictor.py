"""Load the trained artifacts and predict a hypothetical match.

    python -m vbpredict.predictor Nebraska Wisconsin --location Home

The prediction is made from both teams' points of view and averaged: the model
is asked "does Nebraska win at home?" and "does Wisconsin win away?", and the
answers are combined. This keeps results consistent when the teams are swapped
(P(A beats B) always equals 1 - P(B beats A)).
"""

from __future__ import annotations

import argparse
import difflib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import pandas as pd
from xgboost import XGBClassifier

from vbpredict.serving import LOCATIONS, assemble_features, h2h_lookup
from vbpredict.train import MODEL_NAMES, predict_win_probability

_FLIP = {"Home": "Away", "Away": "Home", "Neutral": "Neutral"}


class UnknownTeamError(KeyError):
    """The team is not in the snapshot. `suggestions` holds close matches."""

    def __init__(self, name: str, suggestions: list[str]):
        super().__init__(name)
        self.name = name
        self.suggestions = suggestions

    def __str__(self) -> str:
        hint = f" Did you mean: {', '.join(self.suggestions)}?" if self.suggestions else ""
        return f"unknown team {self.name!r}.{hint}"


@dataclass(frozen=True)
class Prediction:
    team: str
    opponent: str
    location: str  # the team's location: Home, Away or Neutral
    model: str
    win_probability: float  # chance that `team` wins (both views averaged)
    team_view: float  # the model's answer asked about `team`
    opponent_view: float  # the model's answer asked about `opponent`, flipped to `team`

    @property
    def favorite(self) -> str:
        return self.team if self.win_probability >= 0.5 else self.opponent

    def to_dict(self) -> dict:
        return {**asdict(self), "favorite": self.favorite}


class Predictor:
    def __init__(self, models, columns, fill_values, state, h2h, report, source_dir=None):
        self.source_dir = source_dir  # where the artifacts were loaded from
        self.models = models
        self.columns = columns
        self.location_columns = [c for c in columns if c.startswith("loc_")]
        self.fill_values = fill_values
        self.state = state
        self._h2h = h2h_lookup(h2h)
        self.report = report

    @classmethod
    def load(cls, artifacts_dir: Path | str) -> "Predictor":
        art = Path(artifacts_dir)
        needed = ["metrics.json", "team_state.csv", "h2h.csv", "fill_values.json",
                  "models/logreg.joblib", "models/xgboost.json"]
        missing = [n for n in needed if not (art / n).is_file()]
        if missing:
            raise FileNotFoundError(
                f"missing {missing} in {art}; run  python -m vbpredict.train  first")
        report = json.loads((art / "metrics.json").read_text())
        xgb = XGBClassifier()
        xgb.load_model(art / "models" / "xgboost.json")
        return cls(
            models={"logreg": joblib.load(art / "models" / "logreg.joblib"), "xgboost": xgb},
            columns=report["features"],
            fill_values=json.loads((art / "fill_values.json").read_text()),
            state=pd.read_csv(art / "team_state.csv", index_col="team"),
            h2h=pd.read_csv(art / "h2h.csv"),
            report=report,
            source_dir=art,
        )

    @property
    def teams(self) -> list[str]:
        return sorted(self.state.index)

    def _check_team(self, name: str) -> None:
        if name not in self.state.index:
            raise UnknownTeamError(name, difflib.get_close_matches(name, self.teams, n=3, cutoff=0.5))

    def feature_row(self, team: str, opponent: str, location: str, rest_diff: float = 0.0) -> pd.DataFrame:
        """The model's input for `team` playing `opponent`, gaps filled with the
        training-season medians."""
        feats = assemble_features(
            self.state.loc[team], self.state.loc[opponent], team, opponent,
            self._h2h, location, self.location_columns, rest_diff,
        )
        row = pd.DataFrame([feats])[self.columns]
        row = row.fillna(self.fill_values)
        if row.isna().any(axis=None):
            raise ValueError(f"features without a value: {list(row.columns[row.isna().any()])}")
        return row

    def roster_turnover(self, team: str) -> dict:
        """Share of last season's points and sets played that is back this season,
        or None for each when the model does not use it or the team has no figure."""
        self._check_team(team)
        row = self.state.loc[team]
        known = "ret_known" in row.index and bool(row["ret_known"])
        return {"returning_points": float(row["ret_pts"]) if known else None,
                "returning_sets": float(row["ret_sets"]) if known else None}

    def head_to_head(self, team: str, opponent: str) -> dict:
        """How often the two teams have met in the data, and who won."""
        self._check_team(team)
        self._check_team(opponent)
        wins, games = self._h2h.get((team, opponent), (0, 0))
        return {"games": games, "team_wins": wins, "opponent_wins": games - wins,
                "since": self.report["final_models"]["train_seasons"][0]}

    def predict(self, team: str, opponent: str, location: str = "Home",
                model: str = "logreg", rest_diff: float = 0.0) -> Prediction:
        if model not in self.models:
            raise ValueError(f"model must be one of {MODEL_NAMES}, got {model!r}")
        if location not in LOCATIONS:
            raise ValueError(f"location must be one of {LOCATIONS}, got {location!r}")
        self._check_team(team)
        self._check_team(opponent)
        if team == opponent:
            raise ValueError("a team cannot play itself")

        m = self.models[model]
        p_team = float(predict_win_probability(m, self.feature_row(team, opponent, location, rest_diff))[0])
        p_opp = float(predict_win_probability(
            m, self.feature_row(opponent, team, _FLIP[location], -rest_diff))[0])
        opponent_view = 1.0 - p_opp
        return Prediction(team, opponent, location, model, (p_team + opponent_view) / 2,
                          p_team, opponent_view)


def main() -> None:
    from vbpredict.config import load_config

    parser = argparse.ArgumentParser(description="Predict a hypothetical NCAA D1 volleyball match.")
    parser.add_argument("team", nargs="?")
    parser.add_argument("opponent", nargs="?")
    parser.add_argument("--location", default="Home", choices=LOCATIONS,
                        help="where the first team plays")
    parser.add_argument("--list-teams", action="store_true")
    args = parser.parse_args()

    predictor = Predictor.load(load_config().paths.artifacts_dir)
    if args.list_teams or not (args.team and args.opponent):
        print("\n".join(predictor.teams))
        return
    try:
        for model in MODEL_NAMES:
            r = predictor.predict(args.team, args.opponent, args.location, model)
            print(f"{model:8} {r.team} {r.win_probability:6.1%}  vs  {r.opponent} "
                  f"{1 - r.win_probability:6.1%}   ({r.location})")
    except (UnknownTeamError, ValueError) as err:
        raise SystemExit(str(err))


if __name__ == "__main__":
    main()
