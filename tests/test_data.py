"""Tests for the data download module. No test touches the real network."""

import json

import pytest

from conftest import (OTHER_SHA, SHA, FakeResponse, FakeSession, listing,
                      make_csv, standard_routes)
from vbpredict import data
from vbpredict.data import DataError, REQUIRED_COLUMNS


# --- resolving the commit ---------------------------------------------------

def test_resolve_commit_returns_the_sha(config):
    session = FakeSession([("/commits/main", FakeResponse(payload={"sha": SHA}))])
    assert data.resolve_commit(config.data, session) == SHA


def test_resolve_commit_rejects_a_malformed_sha(config):
    session = FakeSession([("/commits/main", FakeResponse(payload={"sha": "abc"}))])
    with pytest.raises(DataError, match="commit SHA"):
        data.resolve_commit(config.data, session)


def test_unknown_ref_is_a_clear_error(config):
    session = FakeSession([("/commits/main", FakeResponse(status_code=404))])
    with pytest.raises(DataError, match="not found"):
        data.resolve_commit(config.data, session)


def test_rate_limit_error_mentions_token(config):
    limited = FakeResponse(status_code=403, headers={"X-RateLimit-Remaining": "0"})
    session = FakeSession([("/commits/main", limited)])
    with pytest.raises(DataError, match="GITHUB_TOKEN"):
        data.resolve_commit(config.data, session)


def test_token_goes_to_the_api_but_never_to_the_media_host(config, monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "secret-token")
    session = FakeSession(standard_routes())
    data.sync_data(config, session)
    for url, headers in session.calls:
        if "api.github.com" in url:
            assert headers["Authorization"] == "Bearer secret-token"
        else:
            assert not headers or "Authorization" not in headers


# --- listing season files ---------------------------------------------------

def test_listing_keeps_only_matching_season_files(config):
    names = ["wvb_2021.csv", "wvb_2020.csv", "README.md", "wvb_2020.rds", "mvb_2020.csv"]
    session = FakeSession([("/contents/", FakeResponse(payload=listing(*names)))])
    found = data.list_season_files(config.data, SHA, session)
    assert found == {2020: "wvb_2020.csv", 2021: "wvb_2021.csv"}


def test_listing_respects_first_and_last_season(config):
    from dataclasses import replace
    names = [f"wvb_{y}.csv" for y in range(2018, 2027)]
    session = FakeSession([("/contents/", FakeResponse(payload=listing(*names)))])
    cfg = replace(config.data, first_season=2020, last_season=2022)
    assert list(data.list_season_files(cfg, SHA, session)) == [2020, 2021, 2022]


def test_listing_with_no_matches_is_an_error(config):
    session = FakeSession([("/contents/", FakeResponse(payload=listing("README.md")))])
    with pytest.raises(DataError, match="no files matching"):
        data.list_season_files(config.data, SHA, session)


def test_media_url_uses_the_commit_and_lfs_host(config):
    url = data.media_url(config.data, SHA, "wvb_2025.csv")
    assert url == (f"https://media.githubusercontent.com/media/owner/repo/"
                   f"{SHA}/data-csv/wvb_2025.csv")


# --- validating files -------------------------------------------------------

def write(tmp_path, content, name="f.csv"):
    path = tmp_path / name
    path.write_bytes(content)
    return path


def test_valid_file_returns_row_count(tmp_path):
    assert data.validate_csv(write(tmp_path, make_csv(rows=5))) == 5


def test_extra_columns_are_allowed(tmp_path):
    path = write(tmp_path, make_csv(rows=2, extra=("MS", "TB", "RetAtt")))
    assert data.validate_csv(path) == 2


def test_git_lfs_pointer_is_detected(tmp_path):
    pointer = b"version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 12\n"
    with pytest.raises(DataError, match="LFS pointer"):
        data.validate_csv(write(tmp_path, pointer))


def test_missing_required_column_is_named(tmp_path):
    columns = [c for c in REQUIRED_COLUMNS if c != "Kills"]
    with pytest.raises(DataError, match="Kills"):
        data.validate_csv(write(tmp_path, make_csv(columns=columns)))


def test_empty_and_header_only_files_are_rejected(tmp_path):
    with pytest.raises(DataError, match="empty"):
        data.validate_csv(write(tmp_path, b""))
    with pytest.raises(DataError, match="no data rows"):
        data.validate_csv(write(tmp_path, make_csv(rows=0), name="h.csv"))


def test_a_quoted_newline_does_not_count_as_two_rows(tmp_path):
    header = ",".join(f'"{c}"' for c in REQUIRED_COLUMNS)
    values = ['"line one\nline two"'] + ['"x"'] * (len(REQUIRED_COLUMNS) - 1)
    path = write(tmp_path, (header + "\n" + ",".join(values) + "\n").encode())
    assert data.validate_csv(path) == 1


# --- syncing ----------------------------------------------------------------

def test_sync_downloads_validates_and_writes_a_manifest(config):
    session = FakeSession(standard_routes(years=(2020, 2021)))
    manifest = data.sync_data(config, session)

    assert manifest["commit_sha"] == SHA
    assert [f["year"] for f in manifest["files"]] == [2020, 2021]
    assert all(f["rows"] == 3 for f in manifest["files"])
    assert (config.paths.raw_dir / "wvb_2020.csv").is_file()
    saved = json.loads((config.paths.raw_dir / "manifest.json").read_text())
    assert saved["commit_sha"] == SHA


def test_second_sync_downloads_nothing(config):
    data.sync_data(config, FakeSession(standard_routes()))
    second = FakeSession(standard_routes())
    data.sync_data(config, second)
    assert second.media_calls() == []


def test_new_commit_triggers_a_fresh_download(config):
    data.sync_data(config, FakeSession(standard_routes(sha=SHA)))
    second = FakeSession(standard_routes(sha=OTHER_SHA))
    manifest = data.sync_data(config, second)
    assert manifest["commit_sha"] == OTHER_SHA
    assert len(second.media_calls()) == 2


def test_a_new_season_file_triggers_a_download(config):
    data.sync_data(config, FakeSession(standard_routes(years=(2020, 2021))))
    second = FakeSession(standard_routes(years=(2020, 2021, 2022)))
    manifest = data.sync_data(config, second)
    assert [f["year"] for f in manifest["files"]] == [2020, 2021, 2022]


def test_force_downloads_even_when_up_to_date(config):
    data.sync_data(config, FakeSession(standard_routes()))
    second = FakeSession(standard_routes())
    data.sync_data(config, second, force=True)
    assert len(second.media_calls()) == 2


def test_a_corrupted_local_file_is_replaced(config):
    data.sync_data(config, FakeSession(standard_routes()))
    (config.paths.raw_dir / "wvb_2020.csv").write_bytes(b"damaged")
    second = FakeSession(standard_routes())
    data.sync_data(config, second)
    assert len(second.media_calls()) == 2
    assert data.validate_csv(config.paths.raw_dir / "wvb_2020.csv") == 3


def test_failed_download_leaves_no_partial_file(config):
    routes = standard_routes(years=(2020,))
    routes[-1] = (routes[-1][0], FakeResponse(status_code=500))
    with pytest.raises(DataError, match="download failed"):
        data.sync_data(config, FakeSession(routes))
    assert list(config.paths.raw_dir.glob("wvb_2020*")) == []


def test_lfs_pointer_from_the_server_is_rejected(config):
    pointer = b"version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 12\n"
    session = FakeSession(standard_routes(years=(2020,), csv=pointer))
    with pytest.raises(DataError, match="LFS pointer"):
        data.sync_data(config, session)
