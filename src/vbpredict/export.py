"""Copy the files the API needs from artifacts/ into the committed model/ folder.

    python -m vbpredict.export

Training writes everything to artifacts/ (git-ignored, and it includes large
analysis files the API never reads). Exporting is a separate, deliberate step:
only what you export and commit changes the deployed model. It also copies the
track-record files for the website into docs/data/.
"""

from __future__ import annotations

import shutil
from pathlib import Path

# Exactly what Predictor.load reads.
BUNDLE_FILES = (
    "metrics.json", "team_state.csv", "h2h.csv", "fill_values.json",
    "models/logreg.joblib", "models/xgboost.json",
)


def export_bundle(artifacts_dir: Path | str, model_dir: Path | str) -> list[Path]:
    """Replace `model_dir` with the serving files from `artifacts_dir`."""
    src, dst = Path(artifacts_dir), Path(model_dir)
    missing = [name for name in BUNDLE_FILES if not (src / name).is_file()]
    if missing:
        raise FileNotFoundError(f"missing {missing} in {src}; run  python -m vbpredict.train  first")

    if dst.exists():
        shutil.rmtree(dst)  # never leave stale files from an older export behind
    written = []
    for name in BUNDLE_FILES:
        target = dst / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / name, target)
        written.append(target)
    for name in OPTIONAL_BUNDLE_FILES:
        if (src / name).is_file():
            shutil.copyfile(src / name, dst / name)
            written.append(dst / name)
    return written


# Copied when present (older training runs did not write it); the simulator
# falls back to a default spread without it.
OPTIONAL_BUNDLE_FILES = ("simulation.json", "styles.json")

SITE_FILES = ("summary.json", "replay.json")
OPTIONAL_SITE_FILES = ("tournaments.json", "styles.json")  # python -m vbpredict.tournament / .styles


def export_site_data(artifacts_dir: Path | str, site_data_dir: Path | str) -> list[Path]:
    """Copy the track-record files the website reads into docs/data/."""
    art = Path(artifacts_dir)
    src, dst = art / "monitoring", Path(site_data_dir)
    missing = [n for n in SITE_FILES if not (src / n).is_file()]
    if missing:
        raise FileNotFoundError(f"missing {missing} in {src}; run  python -m vbpredict.train  first")
    dst.mkdir(parents=True, exist_ok=True)
    written = []
    for name in SITE_FILES:
        shutil.copyfile(src / name, dst / name)
        written.append(dst / name)
    for name in OPTIONAL_SITE_FILES:
        if (art / name).is_file():
            shutil.copyfile(art / name, dst / name)
            written.append(dst / name)
    return written


def main() -> None:
    from vbpredict.config import load_config

    cfg = load_config()
    written = export_bundle(cfg.paths.artifacts_dir, cfg.paths.model_dir)
    total = sum(p.stat().st_size for p in written)
    print(f"exported {len(written)} files ({total / 1e6:.1f} MB) to {cfg.paths.model_dir}")
    site = export_site_data(cfg.paths.artifacts_dir, cfg.paths.site_data_dir)
    print(f"exported {len(site)} website files ({sum(p.stat().st_size for p in site) / 1e3:.0f} KB) to {cfg.paths.site_data_dir}")


if __name__ == "__main__":
    main()
