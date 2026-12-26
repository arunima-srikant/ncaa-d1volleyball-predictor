"""Tests for downloading the player files. No test touches the real network."""

import json

import pytest

from conftest import SHA, OTHER_SHA, FakeResponse, FakeSession, listing, make_csv
from vbpredict.config import Config, PlayersConfig
from vbpredict.data import DataError
from vbpredict.player_data import (
    list_roster_files, load_returning, read_player_manifest, season_label, sync_players, validate_columns,
)
from vbpredict.players import PLAYER_SEASON_COLUMNS, ROSTER_COLUMNS

ROSTER_SHA = "c" * 40
PS = make_csv(2, PLAYER_SEASON_COLUMNS)
ROSTER = make_csv(2, ROSTER_COLUMNS)


@pytest.fixture
def cfg(config, tmp_path):
    """A config whose match data is already 'downloaded' for seasons 2020 and 2021."""
    config.paths.raw_dir.mkdir(parents=True)
    manifest = {"source_repo": "owner/repo", "ref": "main", "commit_sha": SHA,
                "files": [{"year": 2020, "filename": "wvb_2020.csv"}, {"year": 2021, "filename": "wvb_2021.csv"}]}
    (config.paths.raw_dir / "manifest.json").write_text(json.dumps(manifest))
    return Config(config.data, config.paths, players=PlayersConfig(
        roster_repo="roster/repo", player_season_template="ps_{year}.csv"))


def routes(rosters=("2020-21", "2021-22", "2022-23"), roster_sha=ROSTER_SHA):
    r = [
        ("/repos/roster/repo/commits/", FakeResponse(payload={"sha": roster_sha})),
        ("/repos/roster/repo/contents/data/clean", FakeResponse(payload=listing(
            *[f"vb_rosters_{s}.csv" for s in rosters], "README.md"))),
    ]
    for y in (2020, 2021):
        r.append((f"/{SHA}/data-csv/ps_{y}.csv", FakeResponse(content=PS)))
    for s in rosters:
        r.append((f"/{roster_sha}/data/clean/vb_rosters_{s}.csv", FakeResponse(content=ROSTER)))
    return r


def test_season_label():
    assert season_label(2025) == "2025-26" and season_label(2099) == "2099-00"


def test_roster_files_are_listed_by_season(cfg):
    session = FakeSession(routes())
    found = list_roster_files(cfg.players, ROSTER_SHA, session)
    assert found == {"2020-21": "vb_rosters_2020-21.csv", "2021-22": "vb_rosters_2021-22.csv",
                     "2022-23": "vb_rosters_2022-23.csv"}


def test_sync_downloads_player_seasons_at_the_match_commit_and_rosters_at_theirs(cfg):
    session = FakeSession(routes())
    manifest = sync_players(cfg, session)
    directory = cfg.paths.players_dir
    assert (directory / "ps_2020.csv").is_file() and (directory / "vb_rosters_2022-23.csv").is_file()
    assert manifest["match_commit_sha"] == SHA and manifest["roster_commit_sha"] == ROSTER_SHA
    # the roster for the season after the last match season is picked up when it exists
    assert manifest["seasons"] == ["2020-21", "2021-22", "2022-23"]
    assert read_player_manifest(cfg) == manifest


def test_sync_skips_the_download_when_nothing_changed(cfg):
    sync_players(cfg, FakeSession(routes()))
    second = FakeSession(routes())
    sync_players(cfg, second)
    assert not [u for u, _ in second.calls if "githubusercontent" in u]


def test_sync_downloads_again_when_the_roster_repo_moved(cfg):
    sync_players(cfg, FakeSession(routes()))
    moved = FakeSession(routes(roster_sha="d" * 40))
    manifest = sync_players(cfg, moved)
    assert manifest["roster_commit_sha"] == "d" * 40
    assert [u for u, _ in moved.calls if "githubusercontent" in u]


def test_a_missing_roster_season_is_a_clear_error(cfg):
    with pytest.raises(DataError, match="2021-22"):
        sync_players(cfg, FakeSession(routes(rosters=("2020-21",))))


def test_match_data_must_be_downloaded_first(config):
    with pytest.raises(DataError, match="run  python -m vbpredict.data"):
        sync_players(config, FakeSession([]))


def test_lfs_pointers_and_bad_files_are_rejected(tmp_path):
    pointer = tmp_path / "p.csv"
    pointer.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 5\n")
    with pytest.raises(DataError, match="LFS pointer"):
        validate_columns(pointer, PLAYER_SEASON_COLUMNS)
    missing = tmp_path / "m.csv"
    missing.write_bytes(make_csv(2, ("Season", "Team")))
    with pytest.raises(DataError, match="missing required columns"):
        validate_columns(missing, PLAYER_SEASON_COLUMNS)
    empty = tmp_path / "e.csv"
    empty.write_bytes(make_csv(0, ROSTER_COLUMNS))
    with pytest.raises(DataError, match="no data rows"):
        validate_columns(empty, ROSTER_COLUMNS)


def test_load_returning_needs_the_download(cfg):
    with pytest.raises(SystemExit, match="player_data"):
        load_returning(cfg)
