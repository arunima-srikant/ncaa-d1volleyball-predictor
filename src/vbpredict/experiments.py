"""Measure what each fix to the thesis code does, one at a time.

Starting from the thesis behavior, the three fixes are switched on cumulatively
(count features, then medians, then Elo). Every variant is evaluated with the
same walk-forward procedure, so the differences come from the fix alone.

Run it:  python -m vbpredict.experiments      (a few minutes)
"""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd

from vbpredict.config import FeatureOptions
from sklearn.metrics import log_loss

from vbpredict.features import add_elo, build_features
from vbpredict.train import MODEL_NAMES, evaluate_walk_forward, pooled_scores

THESIS = FeatureOptions(
    drop_count_features=False, train_only_medians=False, elo_single_update=False, elo_k=32.0
)

# (label, what changes relative to the previous row)
STEPS: list[tuple[str, dict]] = [
    ("1. thesis behavior", {}),
    ("2. + drop raw count features", {"drop_count_features": True}),
    ("3. + train-only medians", {"train_only_medians": True}),
    ("4. + single Elo update (K=32)", {"elo_single_update": True, "elo_k": 32.0}),
    ("5. + Elo K chosen on early seasons", {"elo_k": None}),  # None: use the configured K
    ("6. + returning production (players)", {"returning_production": True}),
]
SWEEP_KS = (8, 16, 24, 32, 48, 64, 96, 128)


def variants(final: FeatureOptions | None = None) -> list[tuple[str, FeatureOptions]]:
    """Cumulative options for each step. The last step uses the K from the
    configuration (`final`), so the table ends at what is actually served."""
    options = THESIS
    out = []
    for label, change in STEPS:
        if change.get("returning_production") and not (final and final.returning_production):
            continue  # needs the player files, so only when the configuration uses it
        change = dict(change)
        if change.get("elo_k", 0) is None:
            change["elo_k"] = final.elo_k if final is not None else 64.0
        options = replace(options, **change)
        out.append((label, options))
    return out


def elo_k_sweep(matches: pd.DataFrame, ks=SWEEP_KS) -> dict[str, object]:
    """How well Elo alone predicts, for different step sizes K.

    Only the two seasons before the first test season are used, so choosing K
    here never looks at any season that is later predicted."""
    seasons = sorted(matches["season"].unique())[:2]
    early = matches[matches["season"].isin(seasons)]
    losses = {}
    for k in ks:
        rated = add_elo(early.sort_values(["team", "date"]), k=float(k), single_update=True)
        p = 1 / (1 + 10 ** (-(rated["team_elo"] - rated["opp_elo"]) / 400))
        losses[str(k)] = float(log_loss(rated["win"], p))
    return {"seasons": seasons, "elo_log_loss": losses}


def run_variant(matches: pd.DataFrame, options: FeatureOptions, model_cfg, returning=None) -> dict:
    table = build_features(matches, options, returning if options.returning_production else None)
    ev = evaluate_walk_forward(table.frame, table.model_columns, model_cfg, table.fill_columns)
    first = sorted(ev.predictions["season"].unique())[0]
    result = {"options": asdict(options), "rows": int(len(table.frame)),
              "n_features": len(table.model_columns), "models": {}}
    for name in MODEL_NAMES:
        result["models"][name] = {
            "pooled": pooled_scores(ev.predictions, name),
            "first_fold": pooled_scores(ev.predictions, name, [first]),
            "first_fold_season": first,
        }
    return result


def format_table(results: dict[str, dict]) -> str:
    lines = []
    for model in MODEL_NAMES:
        lines.append(f"\n{model}   (pooled over all test seasons; first fold shown separately)")
        lines.append(f"{'step':34} {'rows':>7} {'feat':>5} {'AUC':>7} {'acc':>7} "
                     f"{'logloss':>8} {'brier':>7} | {'1st-fold AUC':>12} {'1st-fold LL':>11}")
        for label, r in results.items():
            m, f = r["models"][model]["pooled"], r["models"][model]["first_fold"]
            lines.append(f"{label:34} {r['rows']:>7,} {r['n_features']:>5} {m['roc_auc']:7.4f} "
                         f"{m['accuracy']:7.4f} {m['log_loss']:8.4f} {m['brier']:7.4f} | "
                         f"{f['roc_auc']:12.4f} {f['log_loss']:11.4f}")
    return "\n".join(lines)


def main() -> None:
    from vbpredict.config import load_config
    from vbpredict.data import read_manifest
    from vbpredict.prepare import clean_matches, load_matches

    cfg = load_config()
    manifest = read_manifest(cfg.paths.raw_dir)
    if not manifest:
        raise SystemExit("no data found: run  python -m vbpredict.data  first")
    names = [f["filename"] for f in manifest["files"]]
    matches = clean_matches(load_matches(cfg.paths.raw_dir, names))

    returning = None
    if cfg.features.returning_production:
        from vbpredict.player_data import load_returning
        returning = load_returning(cfg)

    results = {}
    for label, options in variants(cfg.features):
        print(f"running {label} ...", flush=True)
        results[label] = run_variant(matches, options, cfg.model, returning)

    print(format_table(results))
    sweep = elo_k_sweep(matches)
    print(f"\nElo-only log loss by K on {sweep['seasons']} (lower is better):")
    for k, loss in sweep["elo_log_loss"].items():
        print(f"  K={k:>4}  {loss:.4f}")
    out = Path(cfg.paths.artifacts_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "fix_impact.json").write_text(json.dumps(
        {"data_commit_sha": manifest["commit_sha"], "steps": results, "elo_k_sweep": sweep}, indent=2))
    print(f"\nsaved {out / 'fix_impact.json'}")


if __name__ == "__main__":
    main()
