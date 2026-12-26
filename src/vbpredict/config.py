"""Load and validate the project configuration.

All tunable settings live in config.yaml. This module reads that file, checks
it, and returns typed, read-only objects. The rest of the code never touches
raw dictionaries or hard-coded paths, and a bad setting fails immediately with
a clear message instead of causing a confusing error later.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


class ConfigError(ValueError):
    """Raised when config.yaml is missing, malformed, or has a bad value."""


@dataclass(frozen=True)
class DataConfig:
    source_repo: str  # "owner/name" on GitHub
    ref: str  # branch, tag or commit to download from
    folder: str  # folder inside the source repo that holds the CSVs
    filename_template: str  # contains {year}
    first_season: int  # start year of the first season to use
    last_season: int | None  # None = discover the newest available file

    def filename(self, year: int) -> str:
        """File name for the season that starts in `year`."""
        return self.filename_template.format(year=year)


@dataclass(frozen=True)
class PathsConfig:
    raw_dir: Path
    artifacts_dir: Path
    model_dir: Path | None = None  # committed bundle that the API serves
    site_data_dir: Path | None = None  # track-record files read by the website

    @property
    def players_dir(self) -> Path:
        """Where the roster and player-season files are kept."""
        return self.raw_dir / "players"


def _default_xgboost_params() -> dict[str, Any]:
    # The thesis settings. Early stopping picks the number of trees (<= n_estimators).
    return {
        "n_estimators": 2000, "max_depth": 6, "learning_rate": 0.01, "subsample": 0.8,
        "colsample_bytree": 0.6, "min_child_weight": 5, "gamma": 1.0,
        "reg_alpha": 0.1, "reg_lambda": 1.0, "early_stopping_rounds": 50,
    }


@dataclass(frozen=True)
class ModelConfig:
    seed: int = 42
    threshold_low: float = 0.30  # decision threshold is searched in [low, high]
    threshold_high: float = 0.70
    threshold_step: float = 0.01
    logreg_max_iter: int = 1000
    xgboost: dict[str, Any] = field(default_factory=_default_xgboost_params)


@dataclass(frozen=True)
class FeatureOptions:
    """Switches for the fixes to the thesis feature code. The dataclass defaults
    reproduce the thesis exactly; config.yaml turns the fixes on."""

    drop_count_features: bool = False  # leave out season-spanning raw totals (kills, digs...)
    train_only_medians: bool = False  # fill gaps with medians from training seasons only
    elo_single_update: bool = False  # update each match's Elo once, not once per row
    elo_k: float = 32.0  # Elo step size
    returning_production: bool = False  # add the share of last season's points that is back (needs player data)


@dataclass(frozen=True)
class PlayersConfig:
    """Where the roster files come from. Player-season statistics come from the
    match-data repository (`data` section) and need no setting of their own."""

    roster_repo: str = "Sports-Roster-Data/womens-volleyball"
    roster_ref: str = "main"
    roster_folder: str = "data/clean"
    roster_template: str = "vb_rosters_{season}.csv"  # season looks like 2025-26
    player_season_template: str = "wvb_playerseason_div1_{year}.csv"


@dataclass(frozen=True)
class Config:
    data: DataConfig
    paths: PathsConfig
    model: ModelConfig = field(default_factory=ModelConfig)
    features: FeatureOptions = field(default_factory=FeatureOptions)
    players: PlayersConfig = field(default_factory=PlayersConfig)


def _section(raw: dict[str, Any], name: str) -> dict[str, Any]:
    value = raw.get(name)
    if not isinstance(value, dict):
        raise ConfigError(f"config is missing the '{name}' section")
    return value


def _get(section: dict[str, Any], section_name: str, key: str, kind: type) -> Any:
    if key not in section:
        raise ConfigError(f"config is missing '{section_name}.{key}'")
    value = section[key]
    # bool is a subclass of int in Python, so reject it explicitly for ints.
    if not isinstance(value, kind) or (kind is int and isinstance(value, bool)):
        raise ConfigError(
            f"'{section_name}.{key}' must be {kind.__name__}, "
            f"got {type(value).__name__}: {value!r}"
        )
    return value


def load_config(path: Path | str = DEFAULT_CONFIG_PATH) -> Config:
    """Read and validate a config file. Relative paths resolve against the
    folder that contains the config file."""
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")

    with path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ConfigError(f"config file is empty or not a mapping: {path}")

    data = _section(raw, "data")
    last_season = data.get("last_season")
    if last_season is not None:
        last_season = _get(data, "data", "last_season", int)

    data_cfg = DataConfig(
        source_repo=_get(data, "data", "source_repo", str),
        ref=_get(data, "data", "ref", str),
        folder=_get(data, "data", "folder", str),
        filename_template=_get(data, "data", "filename_template", str),
        first_season=_get(data, "data", "first_season", int),
        last_season=last_season,
    )

    if "{year}" not in data_cfg.filename_template:
        raise ConfigError("'data.filename_template' must contain '{year}'")
    if data_cfg.source_repo.count("/") != 1:
        raise ConfigError("'data.source_repo' must look like 'owner/name'")
    if data_cfg.last_season is not None and data_cfg.last_season < data_cfg.first_season:
        raise ConfigError("'data.last_season' cannot be before 'data.first_season'")

    paths = _section(raw, "paths")
    root = path.resolve().parent
    paths_cfg = PathsConfig(
        raw_dir=root / _get(paths, "paths", "raw_dir", str),
        artifacts_dir=root / _get(paths, "paths", "artifacts_dir", str),
        model_dir=root / (_get(paths, "paths", "model_dir", str) if "model_dir" in paths else "model"),
        site_data_dir=root / (_get(paths, "paths", "site_data_dir", str) if "site_data_dir" in paths else "docs/data"),
    )

    return Config(data=data_cfg, paths=paths_cfg, model=_load_model(raw.get("model")),
                  features=_load_features(raw.get("features")),
                  players=_load_players(raw.get("players")))


def _load_model(section: Any) -> ModelConfig:
    """The 'model' section is optional; anything missing keeps its default."""
    if section is None:
        return ModelConfig()
    if not isinstance(section, dict):
        raise ConfigError("'model' must be a mapping")
    defaults = ModelConfig()
    values: dict[str, Any] = {}
    for key, kind in [("seed", int), ("logreg_max_iter", int)]:
        if key in section:
            values[key] = _get(section, "model", key, kind)
    for key in ("threshold_low", "threshold_high", "threshold_step"):
        if key in section:
            value = section[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ConfigError(f"'model.{key}' must be a number, got {value!r}")
            values[key] = float(value)
    if "xgboost" in section:
        xgb = section["xgboost"]
        if not isinstance(xgb, dict):
            raise ConfigError("'model.xgboost' must be a mapping of parameter names to values")
        values["xgboost"] = {**defaults.xgboost, **xgb}
    cfg = ModelConfig(**values)
    if not 0 < cfg.threshold_low < cfg.threshold_high < 1:
        raise ConfigError("'model' thresholds must satisfy 0 < threshold_low < threshold_high < 1")
    if cfg.threshold_step <= 0:
        raise ConfigError("'model.threshold_step' must be positive")
    return cfg


def _load_features(section: Any) -> FeatureOptions:
    """The 'features' section is optional; anything missing keeps its default."""
    if section is None:
        return FeatureOptions()
    if not isinstance(section, dict):
        raise ConfigError("'features' must be a mapping")
    values: dict[str, Any] = {}
    for key in ("drop_count_features", "train_only_medians", "elo_single_update", "returning_production"):
        if key in section:
            values[key] = _get(section, "features", key, bool)
    if "elo_k" in section:
        k = section["elo_k"]
        if isinstance(k, bool) or not isinstance(k, (int, float)) or k <= 0:
            raise ConfigError(f"'features.elo_k' must be a positive number, got {k!r}")
        values["elo_k"] = float(k)
    unknown = set(section) - {"drop_count_features", "train_only_medians", "elo_single_update", "elo_k",
                                "returning_production"}
    if unknown:
        raise ConfigError(f"unknown 'features' setting(s): {sorted(unknown)}")
    return FeatureOptions(**values)


def _load_players(section: Any) -> PlayersConfig:
    """The 'players' section is optional; anything missing keeps its default."""
    if section is None:
        return PlayersConfig()
    if not isinstance(section, dict):
        raise ConfigError("'players' must be a mapping")
    known = {"roster_repo", "roster_ref", "roster_folder", "roster_template", "player_season_template"}
    unknown = set(section) - known
    if unknown:
        raise ConfigError(f"unknown 'players' setting(s): {sorted(unknown)}")
    values = {key: _get(section, "players", key, str) for key in known if key in section}
    cfg = PlayersConfig(**values)
    if cfg.roster_repo.count("/") != 1:
        raise ConfigError("'players.roster_repo' must look like 'owner/name'")
    if "{season}" not in cfg.roster_template:
        raise ConfigError("'players.roster_template' must contain '{season}'")
    if "{year}" not in cfg.player_season_template:
        raise ConfigError("'players.player_season_template' must contain '{year}'")
    return cfg
