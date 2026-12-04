"""Leave-one-storm-out evaluation across the four required models.

Trains model x held-out-storm combinations by calling train.py as a subprocess
(one clean process per run, so no state leaks between folds), then aggregates
every result_*.json into the tables the report needs:

  results/loso_runs.csv      - one row per (model, held-out storm)
  results/loso_by_model.csv  - pooled and per-model means over storms
  results/ablations.csv      - the decisive comparisons from proposal 4.7

Run:  python evaluate.py                       (all eligible storms, all models)
      python evaluate.py --storms ian florence --models C0 C1
      python evaluate.py --min-units 40 --min-pos 10
"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys

import pandas as pd

import config as C
import datasets as D


def eligible(unit_length: float, min_units: int, min_pos: int, min_neg: int):
    """A storm may be held out only if it has enough usable, imaged units."""
    man = D.load_manifest(unit_length)
    rows = []
    for require_pre in (False, True):
        u = D.usable_units(man, require_pre=require_pre)
        for storm, sub in u.groupby("storm"):
            rows.append({"storm": storm, "group": C.group_of(storm),
                         "require_pre": require_pre,
                         "units": len(sub), "pos": int(sub.label.sum()),
                         "neg": int((sub.label == 0).sum())})
    tab = pd.DataFrame(rows)
    tab["eligible"] = ((tab.units >= min_units) & (tab.pos >= min_pos)
                       & (tab.neg >= min_neg))
    return tab


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="*", default=C.MODELS)
    ap.add_argument("--storms", nargs="*", default=None)
    ap.add_argument("--unit-length", type=float, default=C.UNIT_LENGTH_M)
    ap.add_argument("--epochs", type=int, default=C.EPOCHS)
    ap.add_argument("--min-units", type=int, default=30)
    ap.add_argument("--min-pos", type=int, default=8)
    ap.add_argument("--min-neg", type=int, default=8)
    ap.add_argument("--extra", default="",
                    help='extra flags passed straight through to train.py, '
                         'as one quoted string e.g. --extra "--backbone resnet18"')
    args = ap.parse_args()

    C.ensure_dirs()
    tab = eligible(args.unit_length, args.min_units, args.min_pos, args.min_neg)
    tab.to_csv(C.RESULTS_DIR / "storm_eligibility.csv", index=False)
    print(tab.to_string(index=False))

    storms = args.storms or sorted(
        tab[tab.eligible & tab.require_pre].storm.unique().tolist())
    if not storms:
        storms = sorted(tab[tab.eligible].storm.unique().tolist())
    if not storms:
        raise SystemExit("no storm passes the eligibility gate - see "
                         "results/storm_eligibility.csv")
    print(f"held-out storms: {storms}")

    for model in args.models:
        for storm in storms:
            cmd = [sys.executable, "train.py", "--model", model,
                   "--test-storm", storm, "--epochs", str(args.epochs),
                   "--unit-length", str(args.unit_length), *shlex.split(args.extra)]
            print(f"\n=== {model} | held out {storm} ===")
            rc = subprocess.run(cmd, cwd=str(C.ROOT / "model")).returncode
            if rc != 0:
                print(f"  run failed (exit {rc}) - continuing")

    rows = [json.loads(p.read_text()) for p in sorted(C.RUNS_DIR.glob("result_*.json"))]
    if not rows:
        raise SystemExit("no results produced")
    runs = pd.DataFrame(rows)
    runs.to_csv(C.RESULTS_DIR / "loso_runs.csv", index=False)

    cols = ["f1", "precision", "recall", "pr_auc", "brier", "ece",
            "lw_precision", "lw_recall", "iou_1d", "fp_length_km", "fn_length_km"]
    cols = [c for c in cols if c in runs.columns]
    by_model = runs.groupby("model")[cols].agg(["mean", "std"]).round(4)
    by_model.to_csv(C.RESULTS_DIR / "loso_by_model.csv")
    print("\n" + by_model.to_string())

    # the decisive comparisons the proposal asks for, per held-out storm
    wide = runs.pivot_table(index="test_storm", columns="model", values="f1")
    abl = pd.DataFrame(index=wide.index)
    for a, b, name in (("C0", "C1", "pre_post_gain_C1_minus_C0"),
                       ("C1", "F0", "foundation_gain_F0_minus_C1"),
                       ("F0", "F1", "mil_gain_F1_minus_F0")):
        if a in wide.columns and b in wide.columns:
            abl[name] = wide[b] - wide[a]
    abl.to_csv(C.RESULTS_DIR / "ablations.csv")
    if not abl.empty:
        print("\nF1-score differences by held-out storm:\n" + abl.round(4).to_string())
    print(f"\nwrote {C.RESULTS_DIR}")


if __name__ == "__main__":
    main()
