"""Copy the files the API needs from artifacts/ into the committed model/ folder.

    python -m vbpredict.export

Training writes everything to artifacts/ (git-ignored, and it includes large
analysis files the API never reads). Exporting is a separate, deliberate step:
only what you export and commit changes the deployed model.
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
    return written


def main() -> None:
    from vbpredict.config import load_config

    cfg = load_config()
    written = export_bundle(cfg.paths.artifacts_dir, cfg.paths.model_dir)
    total = sum(p.stat().st_size for p in written)
    print(f"exported {len(written)} files ({total / 1e6:.1f} MB) to {cfg.paths.model_dir}")


if __name__ == "__main__":
    main()
