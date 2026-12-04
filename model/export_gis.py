"""Turn held-out-storm predictions back into GIS alongshore overwash extents.

Adjacent predicted-positive units are merged for display only. Every metric in
results/ is computed on the frozen units, never on the merged geometry, so no
post-hoc smoothing can flatter the numbers.

Outputs (benchmark/gis/):
  predicted_<run>.gpkg   layer "units"    every scored unit with prob/pred/label
                         layer "segments" merged predicted overwash extents
                         layer "errors"   false-positive / false-negative units

Run:  python export_gis.py                       (every predictions file)
      python export_gis.py --run C1_resnet18_ian_200m
"""
from __future__ import annotations

import argparse

import geopandas as gpd
import pandas as pd
from shapely.ops import linemerge, unary_union

import config as C


def export(pred_csv, units: gpd.GeoDataFrame) -> None:
    p = pd.read_csv(pred_csv)
    run = pred_csv.stem.replace("preds_", "")
    g = units.merge(p, on="unit_id", suffixes=("", "_pred"))
    if g.empty:
        print(f"  {run}: no matching units, skipped")
        return
    g["error_type"] = "true_negative"
    g.loc[(g.pred == 1) & (g.y == 1), "error_type"] = "true_positive"
    g.loc[(g.pred == 1) & (g.y == 0), "error_type"] = "false_positive"
    g.loc[(g.pred == 0) & (g.y == 1), "error_type"] = "false_negative"

    out = C.GIS_DIR / f"predicted_{run}.gpkg"
    keep = ["unit_id", "storm", "reach_id", "block_id", "start_m", "end_m",
            "length_m", "r_i", "label_state", "prob", "pred", "y",
            "threshold", "model", "backbone", "error_type", "geometry"]
    g[[c for c in keep if c in g.columns]].to_file(out, layer="units", driver="GPKG")

    pos = g[g.pred == 1]
    if not pos.empty:
        merged = linemerge(unary_union(pos.geometry.values))
        geoms = list(merged.geoms) if merged.geom_type == "MultiLineString" else [merged]
        seg = gpd.GeoDataFrame(
            {"run": run, "storm": pos.storm.iloc[0], "model": pos.model.iloc[0],
             "segment_id": range(len(geoms))}, geometry=geoms, crs=g.crs)
        seg.to_file(out, layer="segments", driver="GPKG", mode="a")
    err = g[g.error_type.isin(["false_positive", "false_negative"])]
    if not err.empty:
        err[[c for c in keep if c in err.columns]].to_file(
            out, layer="errors", driver="GPKG", mode="a")
    print(f"  wrote {out}  (units={len(g)}, predicted positive={int(g.pred.sum())}, "
          f"FP={int((g.error_type=='false_positive').sum())}, "
          f"FN={int((g.error_type=='false_negative').sum())})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", default=None, help="a single run tag")
    ap.add_argument("--unit-length", type=float, default=C.UNIT_LENGTH_M)
    args = ap.parse_args()

    C.ensure_dirs()
    units_path = C.UNITS_DIR / f"units_{int(args.unit_length)}m.gpkg"
    units = gpd.read_file(units_path, layer="units")
    files = ([C.RUNS_DIR / f"preds_{args.run}.csv"] if args.run
             else sorted(C.RUNS_DIR.glob("preds_*.csv")))
    if not files:
        raise SystemExit("no predictions found - run train.py or evaluate.py first")
    for f in files:
        export(f, units)


if __name__ == "__main__":
    main()
