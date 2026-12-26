"""Download the player-level files behind the returning-production feature.

Two sources, both pinned to an exact commit and recorded in a manifest:

- player-season statistics, one file per season, from the same repository and
  commit as the match files (so the two always agree);
- preseason rosters, one file per season, from the Sports-Roster-Data project.

Run it with:  python -m vbpredict.player_data
(`python -m vbpredict.train` expects these files to be there.)
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from vbpredict.config import Config, DataConfig, PlayersConfig, load_config
from vbpredict.data import (
    DataError, _download, _sha256, make_session, media_url, read_manifest, resolve_commit, _api_get, API_ROOT,
)
from vbpredict.players import PLAYER_SEASON_COLUMNS, ROSTER_COLUMNS

RAW_ROOT = "https://raw.githubusercontent.com"
MANIFEST_NAME = "manifest.json"


def season_label(start_year: int) -> str:
    """2025 -> '2025-26', the form roster files use."""
    return f"{start_year}-{(start_year + 1) % 100:02d}"


def _roster_source(cfg: PlayersConfig) -> DataConfig:
    """The roster repository described the way DataConfig describes the match repository."""
    return DataConfig(source_repo=cfg.roster_repo, ref=cfg.roster_ref, folder=cfg.roster_folder,
                      filename_template="unused_{year}", first_season=0, last_season=None)


def list_roster_files(cfg: PlayersConfig, sha: str, session) -> dict[str, str]:
    """{season label: file name} for the roster files that exist at this commit."""
    url = f"{API_ROOT}/repos/{cfg.roster_repo}/contents/{cfg.roster_folder}?ref={sha}"
    listing = _api_get(session, url)
    if not isinstance(listing, list):
        raise DataError(f"expected a folder listing at {cfg.roster_folder!r}")
    prefix, suffix = cfg.roster_template.split("{season}")
    found = {}
    for item in listing:
        name = item.get("name", "")
        if name.startswith(prefix) and name.endswith(suffix):
            found[name[len(prefix): len(name) - len(suffix)]] = name
    return found


def validate_columns(path: Path, required: tuple[str, ...]) -> int:
    """Check a downloaded file has the columns the code reads; return its row count."""
    if path.read_bytes()[:40].startswith(b"version https://git-lfs"):
        raise DataError(f"{path.name} is a Git LFS pointer, not real data")
    frame = pd.read_csv(path, usecols=lambda c: c in required, dtype=str)
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise DataError(f"{path.name} is missing required columns: {missing}")
    if frame.empty:
        raise DataError(f"{path.name} has no data rows")
    return len(frame)


def _is_up_to_date(manifest: dict | None, match_sha: str, roster_sha: str, directory: Path) -> bool:
    if not manifest or manifest.get("match_commit_sha") != match_sha or manifest.get("roster_commit_sha") != roster_sha:
        return False
    return all(
        (directory / f["filename"]).is_file() and _sha256(directory / f["filename"]) == f["sha256"]
        for f in manifest["player_season_files"] + manifest["roster_files"]
    )


def sync_players(config: Config, session=None, force: bool = False) -> dict:
    """Make data/raw/players match the match data's commit and the roster repo's latest.

    Needs the match data downloaded first (its manifest says which seasons and
    which commit)."""
    match_manifest = read_manifest(config.paths.raw_dir)
    if not match_manifest:
        raise DataError("no match data found: run  python -m vbpredict.data  first")
    session = session or make_session()
    directory = config.paths.players_dir
    directory.mkdir(parents=True, exist_ok=True)
    cfg = config.players
    years = sorted(f["year"] for f in match_manifest["files"])
    match_sha = match_manifest["commit_sha"]

    roster_sha = resolve_commit(_roster_source(cfg), session)
    available = list_roster_files(cfg, roster_sha, session)
    needed = [season_label(y) for y in years]
    missing = [s for s in needed if s not in available]
    if missing:
        raise DataError(f"roster files not found for seasons {missing} in {cfg.roster_repo} at {roster_sha[:7]}")
    seasons = needed + ([season_label(years[-1] + 1)] if season_label(years[-1] + 1) in available else [])

    previous = _manifest(directory)
    if not force and _is_up_to_date(previous, match_sha, roster_sha, directory) \
            and previous.get("seasons") == seasons:
        print(f"Player data already up to date (rosters at {roster_sha[:7]}).")
        return previous

    match_cfg = config.data
    player_files = []
    for year in years:
        name = cfg.player_season_template.format(year=year)
        dest = directory / name
        _download(media_url(match_cfg, match_sha, name), dest, session)
        rows = validate_columns(dest, PLAYER_SEASON_COLUMNS)
        player_files.append({"year": year, "filename": name, "rows": rows, "sha256": _sha256(dest)})
        print(f"  {name}: {rows:,} players")

    roster_files = []
    for season in seasons:
        name = available[season]
        dest = directory / name
        _download(f"{RAW_ROOT}/{cfg.roster_repo}/{roster_sha}/{cfg.roster_folder}/{name}", dest, session)
        rows = validate_columns(dest, ROSTER_COLUMNS)
        roster_files.append({"season": season, "filename": name, "rows": rows, "sha256": _sha256(dest)})
        print(f"  {name}: {rows:,} roster entries")

    manifest = {
        "match_repo": match_cfg.source_repo, "match_commit_sha": match_sha,
        "roster_repo": cfg.roster_repo, "roster_ref": cfg.roster_ref, "roster_commit_sha": roster_sha,
        "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seasons": seasons, "player_season_files": player_files, "roster_files": roster_files,
    }
    (directory / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Downloaded player data (rosters at commit {roster_sha[:7]}).")
    return manifest


def _manifest(directory: Path) -> dict | None:
    path = directory / MANIFEST_NAME
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def read_player_manifest(config: Config) -> dict | None:
    return _manifest(config.paths.players_dir)


def load_returning(config: Config) -> pd.DataFrame:
    """The returning-production table (season, team, ret_pts, ret_sets, ret_players),
    computed from the downloaded player files."""
    from vbpredict.players import load_player_seasons, load_rosters, returning_production

    manifest = read_player_manifest(config)
    if not manifest:
        raise SystemExit("no player data found: run  python -m vbpredict.player_data  first")
    directory = config.paths.players_dir
    stats = load_player_seasons(directory, [f["filename"] for f in manifest["player_season_files"]])
    rosters = load_rosters(directory, [f["filename"] for f in manifest["roster_files"]])
    return returning_production(stats, rosters)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Download the roster and player-season files.")
    parser.add_argument("--force", action="store_true", help="download even if up to date")
    args = parser.parse_args(argv)
    try:
        sync_players(load_config(), force=args.force)
    except DataError as error:
        raise SystemExit(f"error: {error}")


if __name__ == "__main__":
    main()
