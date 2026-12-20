"""Optional checks against the real GitHub source. Skipped unless you opt in:

    RUN_NETWORK_TESTS=1 pytest tests/test_data_live.py

Run these when you change the download code, or if the source repo changes.
"""

import os

import pytest

from vbpredict import data
from vbpredict.config import load_config

pytestmark = pytest.mark.skipif(
    not os.environ.get("RUN_NETWORK_TESTS"), reason="set RUN_NETWORK_TESTS=1 to run"
)


def test_real_source_resolves_lists_and_downloads(tmp_path):
    cfg = load_config()
    session = data.make_session()

    sha = data.resolve_commit(cfg.data, session)
    assert len(sha) == 40

    files = data.list_season_files(cfg.data, sha, session)
    assert {2020, 2021, 2022, 2023, 2024, 2025} <= set(files)

    dest = tmp_path / files[2024]
    data._download(data.media_url(cfg.data, sha, files[2024]), dest, session)
    assert data.validate_csv(dest) > 1000
