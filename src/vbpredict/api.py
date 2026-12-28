"""The prediction API.

Run locally (after training and exporting):
    uvicorn vbpredict.api:create_app --factory --reload

Settings come from environment variables, so the same code runs on a laptop and
in a container:
    VBPREDICT_MODEL_DIR       folder with the exported model bundle (default: ./model)
    VBPREDICT_CORS_ORIGINS    comma-separated sites allowed to call the API from a browser
"""

from __future__ import annotations

import os
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

from vbpredict.explain import explain
from vbpredict.predictor import Predictor, UnknownTeamError
from vbpredict.simulate import MAX_BRACKET_TEAMS, simulate
from vbpredict.train import MODEL_NAMES

DEFAULT_CORS_ORIGINS = (
    "https://arunima-srikant.github.io",  # the GitHub Pages front end
    "http://localhost:8000", "http://127.0.0.1:8000",  # local development
    "http://localhost:5500", "http://127.0.0.1:5500",  # VS Code Live Server
)


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    team: str = Field(min_length=1, max_length=80, examples=["Nebraska"])
    opponent: str = Field(min_length=1, max_length=80, examples=["Wisconsin"])
    location: Literal["Home", "Away", "Neutral"] = Field(
        "Home", description="Where `team` plays. 'Home' means `team` is at home.")


class FactorResult(BaseModel):
    key: str
    label: str
    description: str
    push: float = Field(description="Percentage points of win probability for `team` "
                                    "(negative favors the opponent)")


class DetailResult(BaseModel):
    label: str = Field(description="The statistic, e.g. 'rating'")
    group: str
    team_value: float | None = Field(description="`team`'s own number, if the statistic has one")
    opponent_value: float | None
    push: float


class Explanation(BaseModel):
    baseline: float = Field(0.5, description="Reference point: an even match")
    groups: list[FactorResult] = Field(description="Plain-language groups, largest effect first")
    details: list[DetailResult] = Field(description="The individual statistics with the largest effect")


class ModelResult(BaseModel):
    win_probability: float = Field(description="Chance that `team` wins, both views averaged")
    favorite: str
    team_view: float
    opponent_view: float
    explanation: Explanation


class HeadToHead(BaseModel):
    games: int = Field(description="Matches between the two teams in the data")
    team_wins: int
    opponent_wins: int
    since: str = Field(description="First season in the data, e.g. 2020-2021")


class RosterTurnover(BaseModel):
    returning_points: float | None = Field(description="Share of last season's points scored by players who are back")
    returning_sets: float | None = Field(description="Share of last season's sets played by players who are back")


class StyleTag(BaseModel):
    key: str = Field(description="LA, LC, SA or SC: long or short rallies, aggressive or careful serving")
    name: str
    borderline: bool = Field(description="True when the team is close to the line between two styles")


class PredictResponse(BaseModel):
    team: str
    opponent: str
    location: str
    season_context: str = Field(description="The season the ratings are set up for")
    head_to_head: HeadToHead
    roster: dict[str, RosterTurnover] = Field(description="Roster turnover for `team` and `opponent`")
    styles: dict[str, StyleTag | None] = Field(description="Playing style of `team` and `opponent`, when known")
    models: dict[str, ModelResult]


class TeamInfo(BaseModel):
    team: str
    conference: str = Field(description="Conference in the latest season of the data")
    rating: float = Field(description="Elo rating going into the next season")
    style: StyleTag | None = Field(default=None, description="Playing style, when known")


class SimulateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    format: Literal["round_robin", "bracket"] = Field(
        description="'round_robin': every team hosts every other team once. "
                    "'bracket': single elimination, neutral courts.")
    teams: list[str] = Field(min_length=2, max_length=MAX_BRACKET_TEAMS,
                             description="The field. For a bracket, in seed order (best first).")


class Range(BaseModel):
    p: float = Field(description="Chance, averaged over plausible team strengths")
    low: float = Field(description="Lower end of the 90% range")
    high: float = Field(description="Upper end of the 90% range")


class SeasonTeam(BaseModel):
    team: str
    conference: str
    rating: float
    expected_wins: float
    wins_low: int = Field(description="Wins: 5% of simulated seasons end below this")
    wins_high: int = Field(description="Wins: 5% of simulated seasons end above this")
    expected_place: float
    place_low: int
    place_high: int
    first: Range = Field(description="Chance to finish first")
    top: Range = Field(description="Chance to finish in the top half")
    place_probs: list[float] = Field(description="Chance of each finishing place, 1st first")


class SeasonResult(BaseModel):
    games_each: int
    top_k: int
    strength_spread: float
    teams: list[SeasonTeam]


class BracketTeam(BaseModel):
    team: str
    conference: str
    rating: float
    seed: int
    reach: list[Range] = Field(description="Chance of getting through round 1, 2, ... the last is the title")


class BracketResult(BaseModel):
    rounds: list[str]
    field_size: int
    strength_spread: float
    teams: list[BracketTeam]


class SimulateResponse(BaseModel):
    format: str
    season_context: str
    worlds: int = Field(description="Different sets of team strengths tried")
    runs_per_world: int
    interval: float
    spread_basis: str | None
    models: dict[str, SeasonResult | BracketResult] = Field(
        description="'blend' (both models averaged), 'logreg' and 'xgboost'")


def _origins() -> list[str]:
    raw = os.environ.get("VBPREDICT_CORS_ORIGINS")
    if raw is None:
        return list(DEFAULT_CORS_ORIGINS)
    return [o.strip() for o in raw.split(",") if o.strip()]


def _explanation(predictor: Predictor, result) -> Explanation:
    e = explain(predictor, result.team, result.opponent, result.location, result.model)
    return Explanation(
        groups=[FactorResult(key=g.key, label=g.label, description=g.description, push=g.push)
                for g in e.groups],
        details=[DetailResult(label=d.label, group=d.group, team_value=d.team_value,
                              opponent_value=d.opponent_value, push=d.push) for d in e.details],
    )


def create_app(predictor: Predictor | None = None) -> FastAPI:
    """Build the app. Tests pass a ready Predictor; otherwise the bundle is
    loaded once at startup from VBPREDICT_MODEL_DIR."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.predictor = predictor or Predictor.load(
            Path(os.environ.get("VBPREDICT_MODEL_DIR", "model")))
        yield

    app = FastAPI(
        title="NCAA D1 volleyball match predictor",
        description="Win probabilities for hypothetical Division I women's volleyball matches.",
        version="0.1.0", lifespan=lifespan,
    )
    app.add_middleware(CORSMiddleware, allow_origins=_origins(),
                       allow_methods=["GET", "POST"], allow_headers=["Content-Type"])

    @app.get("/health")
    def health():
        p: Predictor = app.state.predictor
        return {"status": "ok", "teams": len(p.teams)}

    @app.get("/teams")
    def teams() -> dict[str, list[str]]:
        return {"teams": app.state.predictor.teams}

    @app.get("/team-info")
    def team_info() -> dict:
        """Teams with conference and rating, best first, plus the conferences."""
        info = app.state.predictor.team_info()
        conferences: dict[str, list[str]] = {}
        for r in info:
            conferences.setdefault(r["conference"], []).append(r["team"])
        return {"teams": [TeamInfo(**r) for r in info],
                "conferences": dict(sorted(conferences.items()))}

    @app.get("/model-info")
    def model_info():
        r = app.state.predictor.report
        return {
            "trained_at": r["trained_at"],
            "data": {k: r["data"].get(k) for k in ("source_repo", "ref", "commit_sha")},
            "season_context": (r.get("serving") or {}).get("state_season"),
            "trained_on_seasons": r["final_models"]["train_seasons"],
            "validation_season": r["final_models"]["validation_season"],
            "n_features": len(r["features"]),
            "walk_forward": r["walk_forward"]["pooled"],
            "feature_options": r["feature_options"],
        }

    @app.post("/predict", response_model=PredictResponse)
    def predict(request: PredictRequest):
        p: Predictor = app.state.predictor
        try:
            results = {m: p.predict(request.team, request.opponent, request.location, m)
                       for m in MODEL_NAMES}
        except UnknownTeamError as err:
            raise HTTPException(404, detail={"message": str(err), "suggestions": err.suggestions})
        except ValueError as err:  # e.g. a team playing itself
            raise HTTPException(422, detail={"message": str(err)})
        return PredictResponse(
            team=request.team, opponent=request.opponent, location=request.location,
            season_context=(p.report.get("serving") or {}).get("state_season", ""),
            head_to_head=HeadToHead(**p.head_to_head(request.team, request.opponent)),
            roster={"team": RosterTurnover(**p.roster_turnover(request.team)),
                    "opponent": RosterTurnover(**p.roster_turnover(request.opponent))},
            styles={"team": p.style_of(request.team), "opponent": p.style_of(request.opponent)},
            models={m: ModelResult(win_probability=r.win_probability, favorite=r.favorite,
                                   team_view=r.team_view, opponent_view=r.opponent_view,
                                   explanation=_explanation(p, r))
                    for m, r in results.items()},
        )

    cache: OrderedDict[tuple, dict] = OrderedDict()  # repeat requests are free
    app.state.simulation_cache = cache

    @app.post("/simulate", response_model=SimulateResponse)
    def run_simulation(request: SimulateRequest):
        p: Predictor = app.state.predictor
        key = (request.format, tuple(request.teams))
        try:
            if key not in cache:
                for t in request.teams:
                    p._check_team(t)
                cache[key] = simulate(p, request.format, request.teams)
                while len(cache) > 128:
                    cache.popitem(last=False)
        except UnknownTeamError as err:
            raise HTTPException(404, detail={"message": str(err), "suggestions": err.suggestions})
        except ValueError as err:
            raise HTTPException(422, detail={"message": str(err)})
        cache.move_to_end(key)
        raw = cache[key]
        lookup = {r["team"]: r for r in p.team_info()}
        names = raw["teams"]

        def label(row: dict) -> dict:
            team = names[row["index"]]
            return {**{k: v for k, v in row.items() if k != "index"}, "team": team,
                    "conference": lookup[team]["conference"], "rating": lookup[team]["rating"]}

        models = {}
        for name, res in raw["models"].items():
            models[name] = {**res, "teams": [label(r) for r in res["teams"]]}
            if raw["format"] == "round_robin":  # best first
                models[name]["teams"].sort(key=lambda r: (-r["expected_wins"], r["team"]))
            else:
                models[name]["teams"].sort(key=lambda r: r["seed"])
        return {
            "format": raw["format"],
            "season_context": (p.report.get("serving") or {}).get("state_season", ""),
            "worlds": raw["worlds"], "runs_per_world": raw["runs_per_world"],
            "interval": raw["interval"], "spread_basis": raw["spread_basis"], "models": models,
        }

    return app
