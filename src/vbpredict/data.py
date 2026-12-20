"""Download and validate the source match data.

The data comes from the ncaavolleyballr project on GitHub, where each season is
one CSV file stored with Git LFS. This module:

1. resolves the configured ref (e.g. "main") to an exact commit,
2. lists which season files exist at that commit,
3. downloads them,
4. validates every file, and
5. writes a manifest recording exactly which data was used.

Network access goes through a `requests.Session` that is passed in, so tests
can supply a fake one and never touch the real network.

Run it with:  python -m vbpredict.data
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from vbpredict.config import Config, DataConfig, load_config

API_ROOT = "https://api.github.com"
MEDIA_ROOT = "https://media.githubusercontent.com/media"
MANIFEST_NAME = "manifest.json"
TIMEOUT = (10, 60)  # seconds: connect, read

# The columns the modelling code depends on. Every season file has these.
# Other columns (MS, TB, RetAtt, TeamID, ...) come and go between seasons, so
# extra columns are allowed and ignored.
REQUIRED_COLUMNS = (
    "Season", "Date", "Team", "Conference", "Opponent", "Result",
    "Kills", "Errors", "Total Attacks", "Hit Pct", "Assists", "Aces", "Digs",
)


class DataError(RuntimeError):
    """Raised when data cannot be found, downloaded, or validated."""


@dataclass(frozen=True)
class SeasonFile:
    year: int  # the season's START year (2025 = 2025-26)
    filename: str
    bytes: int
    rows: int
    sha256: str


def make_session() -> requests.Session:
    """A session that retries transient failures (rate limits, 5xx errors)."""
    session = requests.Session()
    retry = Retry(
        total=3,
        backoff_factor=1.0,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.headers["User-Agent"] = "ncaa-d1volleyball-predictor"
    return session


def _api_get(session, url: str):
    """GET from the GitHub API. Sends GITHUB_TOKEN if set (higher rate limit).
    The token is only ever sent to api.github.com, never to the media host."""
    headers = {"Accept": "application/vnd.github+json"}
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    response = session.get(url, headers=headers, timeout=TIMEOUT)
    if response.status_code == 403 and response.headers.get("X-RateLimit-Remaining") == "0":
        raise DataError(
            "GitHub API rate limit reached. Wait an hour, or set a GITHUB_TOKEN "
            "environment variable to raise the limit."
        )
    if response.status_code == 404:
        raise DataError(f"not found on GitHub: {url}")
    if response.status_code != 200:
        raise DataError(f"GitHub API returned {response.status_code} for {url}")
    return response.json()


def resolve_commit(cfg: DataConfig, session) -> str:
    """Turn the configured ref (branch, tag or commit) into an exact commit SHA."""
    url = f"{API_ROOT}/repos/{cfg.source_repo}/commits/{cfg.ref}"
    sha = _api_get(session, url).get("sha")
    if not isinstance(sha, str) or len(sha) != 40:
        raise DataError(f"could not read a commit SHA for ref {cfg.ref!r}")
    return sha


def _filename_pattern(template: str) -> re.Pattern:
    """Regex that matches file names built from the template and captures the year."""
    escaped = re.escape(template).replace(re.escape("{year}"), r"(\d{4})")
    return re.compile(f"^{escaped}$")


def list_season_files(cfg: DataConfig, sha: str, session) -> dict[int, str]:
    """Season files that exist in the source folder at this commit: {year: filename},
    limited to the seasons the config asks for."""
    url = f"{API_ROOT}/repos/{cfg.source_repo}/contents/{cfg.folder}?ref={sha}"
    listing = _api_get(session, url)
    if not isinstance(listing, list):
        raise DataError(f"expected a folder listing at {cfg.folder!r}")

    pattern = _filename_pattern(cfg.filename_template)
    found: dict[int, str] = {}
    for item in listing:
        match = pattern.match(item.get("name", ""))
        if not match:
            continue
        year = int(match.group(1))
        if year < cfg.first_season:
            continue
        if cfg.last_season is not None and year > cfg.last_season:
            continue
        found[year] = item["name"]

    if not found:
        raise DataError(
            f"no files matching {cfg.filename_template!r} found in "
            f"{cfg.source_repo}/{cfg.folder} at {sha[:7]}"
        )
    return dict(sorted(found.items()))


def media_url(cfg: DataConfig, sha: str, filename: str) -> str:
    """URL that serves the real file content. Files here use Git LFS, so a normal
    raw.githubusercontent.com URL would return a tiny pointer file instead."""
    return f"{MEDIA_ROOT}/{cfg.source_repo}/{sha}/{cfg.folder}/{filename}"


def validate_csv(path: Path) -> int:
    """Check a downloaded season file and return its number of data rows.

    Raises DataError for an unreplaced Git LFS pointer, a missing required
    column, or a file with no data rows."""
    with path.open("rb") as handle:
        if handle.read(40).startswith(b"version https://git-lfs"):
            raise DataError(f"{path.name} is a Git LFS pointer, not real data")

    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header is None:
            raise DataError(f"{path.name} is empty")
        missing = [c for c in REQUIRED_COLUMNS if c not in header]
        if missing:
            raise DataError(f"{path.name} is missing required columns: {missing}")
        rows = sum(1 for _ in reader)

    if rows == 0:
        raise DataError(f"{path.name} has a header but no data rows")
    return rows


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, dest: Path, session) -> None:
    """Download to a temporary file, then rename, so a failed download never
    leaves a half-written file behind."""
    response = session.get(url, timeout=TIMEOUT)
    if response.status_code != 200:
        raise DataError(f"download failed ({response.status_code}): {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(response.content)
    tmp.replace(dest)


def _read_manifest(raw_dir: Path) -> dict | None:
    path = raw_dir / MANIFEST_NAME
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def _is_up_to_date(manifest: dict | None, sha: str, years: list[int], raw_dir: Path) -> bool:
    """True if the files on disk are exactly the ones this commit would give us."""
    if not manifest or manifest.get("commit_sha") != sha:
        return False
    recorded = {f["year"]: f for f in manifest.get("files", [])}
    if sorted(recorded) != sorted(years):
        return False
    for entry in recorded.values():
        path = raw_dir / entry["filename"]
        if not path.is_file() or _sha256(path) != entry["sha256"]:
            return False
    return True


def sync_data(config: Config, session=None, force: bool = False) -> dict:
    """Make data/raw match the configured source. Returns the manifest.

    Skips downloading when the files on disk already match the resolved commit,
    unless force is True."""
    session = session or make_session()
    cfg = config.data
    raw_dir = config.paths.raw_dir
    raw_dir.mkdir(parents=True, exist_ok=True)

    sha = resolve_commit(cfg, session)
    season_files = list_season_files(cfg, sha, session)

    if not force and _is_up_to_date(_read_manifest(raw_dir), sha, list(season_files), raw_dir):
        print(f"Data already up to date at commit {sha[:7]}.")
        return _read_manifest(raw_dir)

    files: list[SeasonFile] = []
    for year, filename in season_files.items():
        dest = raw_dir / filename
        _download(media_url(cfg, sha, filename), dest, session)
        rows = validate_csv(dest)
        files.append(SeasonFile(year, filename, dest.stat().st_size, rows, _sha256(dest)))
        print(f"  {filename}: {rows:,} rows")

    manifest = {
        "source_repo": cfg.source_repo,
        "ref": cfg.ref,
        "commit_sha": sha,
        "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": [f.__dict__ for f in files],
    }
    (raw_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Downloaded {len(files)} season files at commit {sha[:7]}.")
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Download the source match data.")
    parser.add_argument("--force", action="store_true", help="download even if up to date")
    args = parser.parse_args(argv)
    try:
        sync_data(load_config(), force=args.force)
    except DataError as error:
        raise SystemExit(f"error: {error}")


if __name__ == "__main__":
    main()
