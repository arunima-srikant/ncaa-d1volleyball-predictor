"""Tests for the new-season check. No test touches the real network."""

import json
from dataclasses import replace

import pytest

from conftest import SHA, FakeResponse, FakeSession, listing
from vbpredict import check_data
from vbpredict.data import DataError


@pytest.fixture
def config(config, tmp_path):
    return replace(config, paths=replace(config.paths, model_dir=tmp_path / "model"))


def _bundle(config, files):
    config.paths.model_dir.mkdir(parents=True, exist_ok=True)
    (config.paths.model_dir / "metrics.json").write_text(
        json.dumps({"data": {"files": {name: "x" for name in files}}}))


def _upstream(*names):
    return FakeSession([
        ("/commits/main", FakeResponse(payload={"sha": SHA})),
        ("/contents/", FakeResponse(payload=listing(*names))),
    ])


def test_a_new_season_file_is_reported(config):
    _bundle(config, ["wvb_2020.csv", "wvb_2021.csv"])
    new, sha = check_data.find_new_files(config, _upstream("wvb_2020.csv", "wvb_2021.csv", "wvb_2022.csv"))
    assert new == ["wvb_2022.csv"] and sha == SHA


def test_nothing_is_reported_when_the_files_match(config):
    _bundle(config, ["wvb_2020.csv", "wvb_2021.csv"])
    new, _ = check_data.find_new_files(config, _upstream("wvb_2020.csv", "wvb_2021.csv"))
    assert new == []


def test_a_missing_bundle_is_a_clear_error(config):
    with pytest.raises(DataError, match="export"):
        check_data.find_new_files(config, _upstream("wvb_2020.csv"))


def test_a_bundle_without_data_files_is_a_clear_error(config):
    config.paths.model_dir.mkdir(parents=True, exist_ok=True)
    (config.paths.model_dir / "metrics.json").write_text(json.dumps({"data": {}}))
    with pytest.raises(DataError, match="trained on"):
        check_data.find_new_files(config, _upstream("wvb_2020.csv"))


def test_outputs_are_written_for_github_actions(tmp_path):
    out = tmp_path / "out.txt"
    check_data.write_outputs(["wvb_2022.csv"], SHA, str(out))
    assert out.read_text().splitlines() == ["new_data=true", "new_files=wvb_2022.csv", f"commit={SHA}"]
    out.write_text("")
    check_data.write_outputs([], SHA, str(out))
    assert out.read_text().startswith("new_data=false")


def test_outputs_are_skipped_outside_actions():
    check_data.write_outputs(["wvb_2022.csv"], SHA, None)  # must not raise
