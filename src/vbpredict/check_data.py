"""Check whether the source repo has a season file the deployed model has not seen.

    python -m vbpredict.check_data

The committed model bundle (model/metrics.json) records which season files it was
trained on. This compares that list with what exists upstream right now. Only a
brand-new season file counts as new data: the current season's file grows as
matches are played, but retraining every time it changes would be noisy, and a
manual run of the retrain workflow covers that case.

When run inside GitHub Actions it also writes `new_data=true|false`, `new_files`
and `commit` to the step's outputs so later steps can decide what to do.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from vbpredict.config import Config, load_config
from vbpredict.data import DataError, list_season_files, make_session, resolve_commit


def trained_files(model_dir: Path | str) -> set[str]:
    """Season files the committed model bundle was trained on."""
    path = Path(model_dir) / "metrics.json"
    if not path.is_file():
        raise DataError(f"no model bundle at {path}; run  python -m vbpredict.export  first")
    files = json.loads(path.read_text(encoding="utf-8")).get("data", {}).get("files")
    if not isinstance(files, dict) or not files:
        raise DataError(f"{path} does not list the data files it was trained on")
    return set(files)


def find_new_files(config: Config, session=None) -> tuple[list[str], str]:
    """New season file names upstream (sorted), and the commit they were found at."""
    session = session or make_session()
    sha = resolve_commit(config.data, session)
    upstream = set(list_season_files(config.data, sha, session).values())
    return sorted(upstream - trained_files(config.paths.model_dir)), sha


def write_outputs(new_files: list[str], sha: str, path: str | None) -> None:
    """Append step outputs for GitHub Actions (no-op outside Actions)."""
    if not path:
        return
    with open(path, "a", encoding="utf-8") as out:
        out.write(f"new_data={'true' if new_files else 'false'}\n")
        out.write(f"new_files={','.join(new_files)}\n")
        out.write(f"commit={sha}\n")


def main() -> None:
    try:
        new_files, sha = find_new_files(load_config())
    except DataError as error:
        raise SystemExit(f"error: {error}")
    if new_files:
        print(f"New season data upstream at {sha[:7]}: {', '.join(new_files)}")
    else:
        print(f"No new season files upstream (checked commit {sha[:7]}).")
    write_outputs(new_files, sha, os.environ.get("GITHUB_OUTPUT"))


if __name__ == "__main__":
    main()
