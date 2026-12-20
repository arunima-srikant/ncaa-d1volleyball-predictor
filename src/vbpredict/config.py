"""Load and validate the project configuration.

All tunable settings live in config.yaml. This module reads that file, checks
it, and returns typed, read-only objects. The rest of the code never touches
raw dictionaries or hard-coded paths, and a bad setting fails immediately with
a clear message instead of causing a confusing error later.
"""

from __future__ import annotations

from dataclasses import dataclass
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


@dataclass(frozen=True)
class Config:
    data: DataConfig
    paths: PathsConfig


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
    )

    return Config(data=data_cfg, paths=paths_cfg)
