"""Shared test helpers: a fake network session and sample data builders."""

import json

import pytest

from vbpredict.config import Config, DataConfig, PathsConfig
from vbpredict.data import REQUIRED_COLUMNS

SHA = "a" * 40
OTHER_SHA = "b" * 40


class FakeResponse:
    def __init__(self, status_code=200, payload=None, content=b"", headers=None):
        self.status_code = status_code
        self._payload = payload
        self.content = content
        self.headers = headers or {}

    def json(self):
        return self._payload


class FakeSession:
    """Stands in for requests.Session. Routes are matched by URL substring, in
    the order given, and every call is recorded so tests can inspect it."""

    def __init__(self, routes):
        self.routes = routes  # list of (url_substring, FakeResponse)
        self.calls = []  # list of (url, headers)

    def get(self, url, headers=None, timeout=None):
        self.calls.append((url, headers))
        for fragment, response in self.routes:
            if fragment in url:
                return response
        return FakeResponse(404)

    def media_calls(self):
        return [url for url, _ in self.calls if "media.githubusercontent.com" in url]


def make_csv(rows=3, columns=REQUIRED_COLUMNS, extra=()):
    """CSV text with the given columns and number of data rows."""
    header = list(columns) + list(extra)
    lines = [",".join(f'"{c}"' for c in header)]
    for i in range(rows):
        lines.append(",".join(f'"v{i}"' for _ in header))
    return ("\n".join(lines) + "\n").encode("utf-8")


def listing(*names):
    return [{"name": n, "type": "file"} for n in names]


@pytest.fixture
def config(tmp_path):
    return Config(
        data=DataConfig(
            source_repo="owner/repo",
            ref="main",
            folder="data-csv",
            filename_template="wvb_{year}.csv",
            first_season=2020,
            last_season=None,
        ),
        paths=PathsConfig(raw_dir=tmp_path / "raw", artifacts_dir=tmp_path / "art"),
    )


def standard_routes(sha=SHA, years=(2020, 2021), csv=None):
    """A believable GitHub: one commit, a folder listing, and the season files."""
    csv = csv if csv is not None else make_csv()
    routes = [
        ("/commits/main", FakeResponse(payload={"sha": sha})),
        ("/contents/data-csv", FakeResponse(payload=listing(
            *[f"wvb_{y}.csv" for y in years], "README.md", "wvb_2020.rds"))),
    ]
    for y in years:
        routes.append((f"/{sha}/data-csv/wvb_{y}.csv", FakeResponse(content=csv)))
    return routes
