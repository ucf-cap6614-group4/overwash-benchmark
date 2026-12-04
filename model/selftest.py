"""End-to-end check of the modelling code on synthetic data.

Builds a small fake benchmark (3 storms, planted overwash signal), then trains
all four models with a held-out storm and checks that each one learns the
planted signal. Nothing touches the real USGS or NOAA data, so this is the right
thing to run after installing packages, after editing models.py, and on any new
machine before the first real training run.

Run:  python selftest.py
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

PX = 64
STORMS = ["alpha", "bravo", "charlie"]
UNITS_PER_STORM = 48


def make_crop(rng, positive: bool, post: bool) -> np.ndarray:
    """Beach-ish background; a bright wedge appears only on positive post views."""
    img = rng.integers(60, 110, size=(PX, PX, 3), dtype=np.uint8)
    img[:, : PX // 3] = rng.integers(70, 100, size=(PX, PX // 3, 3))      # water
    if positive and post:
        y0, x0 = rng.integers(8, PX - 28, size=2)
        img[y0:y0 + 20, x0:x0 + 20] = rng.integers(200, 255, size=(20, 20, 3))
    return img


def build(bench: Path) -> None:
    rng = np.random.default_rng(0)
    crops, rows = bench / "crops", []
    for si, storm in enumerate(STORMS):
        d = crops / storm
        d.mkdir(parents=True, exist_ok=True)
        for u in range(UNITS_PER_STORM):
            positive = u % 2 == 0
            uid = f"{storm}_r000_u{u:05d}"
            for role in ("pre", "post"):
                for v in range(2):
                    arr = make_crop(rng, positive, role == "post")
                    name = f"{uid}__{role}__view{v}.npy"
                    np.save(d / name, arr)
                    rows.append({
                        "unit_id": uid, "storm": storm, "role": role,
                        "crop_path": str((d / name).relative_to(bench)),
                        "valid_frac": 1.0, "source": f"view{v}", "source_url": "",
                        "dataset_id": "synthetic", "date_start": "2020-01-01",
                        "date_end": "2020-01-01", "time_status": "synthetic",
                        "source_sha256": "", "label": int(positive),
                        "r_i": 0.8 if positive else 0.0,
                        "label_state": "positive" if positive else "negative",
                        "block_id": f"{storm}_r000_b{u // 8:04d}",
                        "reach_id": f"{storm}_r000", "crop_px": PX,
                        "freeze_hash": "selftest",
                    })
    (bench / "units").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(bench / "units" / "bags_200m.csv", index=False)
    # Unit midpoints for the 1.2 km train/validation buffer in datasets.split_blocks:
    # units 200 m apart along a line, storms 1000 km apart.
    units = [{"unit_id": f"{s}_r000_u{u:05d}", "easting": si * 1e6 + u * 200.0,
              "northing": 0.0}
             for si, s in enumerate(STORMS) for u in range(UNITS_PER_STORM)]
    pd.DataFrame(units).to_csv(bench / "units" / "units_200m.csv", index=False)


def main() -> int:
    bench = Path(tempfile.mkdtemp(prefix="overwash_selftest_"))
    env = {**os.environ, "OVERWASH_BENCH": str(bench)}
    here = Path(__file__).resolve().parent
    print(f"synthetic benchmark: {bench}")
    build(bench)

    ok = True
    for variant in ("C0", "C1", "F0", "F1"):
        cmd = [sys.executable, "train.py", "--model", variant,
               "--test-storm", "charlie", "--backbone", "resnet18",
               "--no-pretrained", "--epochs", "6", "--batch", "8"]
        print(f"\n=== {variant} ===")
        r = subprocess.run(cmd, cwd=here, env=env, capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout[-2000:], r.stderr[-3000:])
            ok = False
            continue
        res = json.loads(sorted((bench / "runs").glob(f"result_{variant}_*.json"))[-1].read_text())
        passed = res["pr_auc"] >= 0.70
        ok &= passed
        print(f"  units train/val/test = {res['n_train_units']}/"
              f"{res['n_val_units']}/{res['n_test_units']}  "
              f"trainable={res['trainable_parameters']:,}")
        print(f"  held-out PR-AUC={res['pr_auc']:.3f} F1={res['f1']:.3f} "
              f"1D-IoU={res['iou_1d']:.3f}  -> {'PASS' if passed else 'FAIL'}")

    shutil.rmtree(bench, ignore_errors=True)
    print("\nSELFTEST", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
