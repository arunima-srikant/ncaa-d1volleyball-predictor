"""Tests for configuration loading and validation."""

from pathlib import Path

import pytest
import yaml

from vbpredict.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, ConfigError, load_config

VALID = {
    "data": {
        "source_repo": "owner/name",
        "ref": "main",
        "folder": "data-csv",
        "filename_template": "wvb_{year}.csv",
        "first_season": 2020,
        "last_season": None,
    },
    "paths": {"raw_dir": "data/raw", "artifacts_dir": "artifacts"},
}


def write_config(tmp_path: Path, mutate=None) -> Path:
    """Write a config file, optionally changed by `mutate(dict)` first."""
    raw = yaml.safe_load(yaml.safe_dump(VALID))  # deep copy
    if mutate:
        mutate(raw)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def test_project_config_loads():
    cfg = load_config(DEFAULT_CONFIG_PATH)
    assert cfg.data.source_repo == "JeffreyRStevens/ncaavolleyballr"
    assert cfg.data.first_season == 2020
    assert cfg.data.last_season is None  # discover newest automatically
    assert cfg.paths.raw_dir == PROJECT_ROOT / "data" / "raw"


def test_filename_uses_season_start_year(tmp_path):
    cfg = load_config(write_config(tmp_path))
    assert cfg.data.filename(2025) == "wvb_2025.csv"


def test_paths_resolve_next_to_config_file(tmp_path):
    cfg = load_config(write_config(tmp_path))
    assert cfg.paths.raw_dir == tmp_path.resolve() / "data" / "raw"


def test_missing_key_is_named_in_error(tmp_path):
    path = write_config(tmp_path, lambda r: r["data"].pop("ref"))
    with pytest.raises(ConfigError, match="data.ref"):
        load_config(path)


def test_missing_section_is_rejected(tmp_path):
    path = write_config(tmp_path, lambda r: r.pop("paths"))
    with pytest.raises(ConfigError, match="paths"):
        load_config(path)


def test_wrong_type_is_rejected(tmp_path):
    path = write_config(tmp_path, lambda r: r["data"].update(first_season="2020"))
    with pytest.raises(ConfigError, match="first_season"):
        load_config(path)


def test_boolean_is_not_accepted_as_a_year(tmp_path):
    path = write_config(tmp_path, lambda r: r["data"].update(first_season=True))
    with pytest.raises(ConfigError, match="first_season"):
        load_config(path)


def test_filename_template_needs_year_placeholder(tmp_path):
    path = write_config(tmp_path, lambda r: r["data"].update(filename_template="x.csv"))
    with pytest.raises(ConfigError, match="year"):
        load_config(path)


def test_last_season_cannot_precede_first(tmp_path):
    path = write_config(tmp_path, lambda r: r["data"].update(last_season=2019))
    with pytest.raises(ConfigError, match="last_season"):
        load_config(path)


def test_source_repo_must_be_owner_slash_name(tmp_path):
    path = write_config(tmp_path, lambda r: r["data"].update(source_repo="justaname"))
    with pytest.raises(ConfigError, match="owner/name"):
        load_config(path)


def test_missing_file_is_a_clear_error(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.yaml")
