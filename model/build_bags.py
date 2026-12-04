"""Stage 2 - cut standardised pre/post image crops and write the bag manifest.

For every analysis unit this stage collects the downloaded corridor crops whose
valid-pixel footprint overlaps the unit, cuts one fixed-size window per crop and
stores it as a small uint8 array. A unit therefore becomes two unordered bags

    B_pre,i  = {I_pre,i1,  I_pre,i2,  ...}
    B_post,i = {I_post,i1, I_post,i2, ...}

exactly as in proposal 4.2. No pixel-to-pixel registration is attempted or
required: views differ in flight line, viewpoint and time of day, and the model
is expected to cope with that.

Outputs (benchmark/crops/):
  <storm>/<unit_id>__<role>__<source>.npy   - CROP_PX x CROP_PX x 3 uint8
  ../units/bags_<L>m.csv                    - one row per image instance

Run:  python build_bags.py
      python build_bags.py --storms ian --unit-length 200
"""
from __future__ import annotations

import argparse
import io
import os
import shutil
import tempfile
import time

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds
from shapely.geometry import shape

import config as C
from build_units import landfall_dates

MIN_INSTANCE_VALID = 0.30      # discard a view that is mostly fill/black


def crop_records(storm: str, landfall: str) -> list[dict]:
    """Provenance records of every downloaded corridor crop for one storm."""
    out = []
    sdir = C.COVERAGE / storm
    if not sdir.exists():
        return out
    for jf in sorted(sdir.rglob("*_corridor.json")):
        try:
            meta = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            continue
        tif = jf.with_name(jf.name.replace("_corridor.json", "_corridor.tif"))
        geom = meta.get("approx_valid_geometry")
        if not tif.exists() or not geom:
            continue
        end = str(meta.get("date_end") or meta.get("date_start") or "")[:10]
        out.append({
            "tif": tif,
            "footprint": shape(geom),                     # EPSG:4326
            "role": "pre" if end and end < landfall else "post",
            "source": tif.stem.replace("_corridor", ""),
            "source_url": meta.get("url", ""),
            "dataset_id": meta.get("dataset_id", ""),
            "date_start": str(meta.get("date_start", ""))[:10],
            "date_end": end,
            "time_status": meta.get("time_status", ""),
            "sha256": meta.get("sha256", ""),
        })
    return out


def cut(tif: Path, bounds_wgs84, px: int) -> tuple[np.ndarray, float] | None:
    """Read one window, resampled to px x px RGB, plus its valid fraction."""
    with rasterio.open(tif) as ds:
        b = (transform_bounds("EPSG:4326", ds.crs, *bounds_wgs84)
             if ds.crs and ds.crs.to_string() != "EPSG:4326" else bounds_wgs84)
        try:
            win = from_bounds(*b, transform=ds.transform)
        except Exception:
            return None
        if win.width < 2 or win.height < 2:
            return None
        bands = min(3, ds.count)
        arr = ds.read(
            list(range(1, bands + 1)), window=win, boundless=True, fill_value=0,
            out_shape=(bands, px, px), resampling=Resampling.bilinear,
        )
    if arr.dtype != np.uint8:                      # normalise unusual dtypes
        a = arr.astype(np.float32)
        hi = np.percentile(a, 99.5) or 1.0
        arr = np.clip(a / hi * 255.0, 0, 255).astype(np.uint8)
    if arr.shape[0] == 1:
        arr = np.repeat(arr, 3, axis=0)
    img = np.transpose(arr, (1, 2, 0))
    valid = float((img.sum(axis=2) > 0).mean())
    return img, valid


def save_crop(path: Path, img: np.ndarray) -> None:
    """Publish a complete crop; retry transient filesystem write failures."""
    buffer = io.BytesIO()
    np.save(buffer, img, allow_pickle=False)
    payload = buffer.getvalue()
    for attempt in range(3):
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False
            ) as stream:
                temporary = Path(stream.name)
                if stream.write(payload) != len(payload):
                    raise OSError("Incomplete crop write")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
            return
        except OSError as exc:
            if attempt == 2:
                try:
                    free = f"{shutil.disk_usage(path.parent).free / 2**30:.2f} GiB"
                except OSError:
                    free = "unknown"
                raise OSError(
                    f"Cannot save crop {path} ({len(payload):,} bytes; "
                    f"available disk space: {free}). Check disk space, "
                    f"storage quota, and OneDrive sync status. Original error: {exc}"
                ) from exc
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass
        time.sleep(0.5 * (attempt + 1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--unit-length", type=float, default=C.UNIT_LENGTH_M)
    ap.add_argument("--storms", nargs="*", default=C.STORMS)
    ap.add_argument("--max-views", type=int, default=C.MAX_VIEWS_PER_BAG)
    ap.add_argument("--crop-px", type=int, default=C.CROP_PX)
    args = ap.parse_args()

    C.ensure_dirs()
    tag = f"{int(args.unit_length)}m"
    units_path = C.UNITS_DIR / f"units_{tag}.gpkg"
    if not units_path.exists():
        raise SystemExit(f"{units_path} missing - run build_units.py first")

    units = gpd.read_file(units_path, layer="units")
    land = landfall_dates()
    rows: list[dict] = []

    for storm in args.storms:
        u = units[units.storm == storm]
        if u.empty:
            continue
        recs = crop_records(storm, land.get(storm, "9999-12-31"))
        if not recs:
            print(f"  {storm:9s} no downloaded crops - skipped")
            continue
        foot_gdf = gpd.GeoDataFrame(
            {"i": range(len(recs))},
            geometry=[r["footprint"] for r in recs], crs="EPSG:4326")

        um = u.to_crs(u.estimate_utm_crs())
        pad = C.MATCH_BUFFER_M + C.CROP_PAD_M
        boxes = (gpd.GeoSeries(um.geometry.buffer(pad).envelope, crs=um.crs)
                 .to_crs("EPSG:4326"))

        outdir = C.CROPS_DIR / storm
        outdir.mkdir(parents=True, exist_ok=True)
        kept = 0
        for (_, unit), box in zip(u.iterrows(), boxes):
            hits = foot_gdf[foot_gdf.intersects(box)]
            staged: dict[str, list[dict]] = {"pre": [], "post": []}
            for i in hits.i:
                rec = recs[i]
                res = cut(rec["tif"], box.bounds, args.crop_px)
                if res is None:
                    continue
                img, valid = res
                if valid < MIN_INSTANCE_VALID:
                    continue
                staged[rec["role"]].append({"rec": rec, "img": img, "valid": valid})
            for role, items in staged.items():
                # cap views per bag, keeping the least-occluded ones (design choice)
                items.sort(key=lambda d: -d["valid"])
                for item in items[:args.max_views]:
                    rec = item["rec"]
                    name = f"{unit.unit_id}__{role}__{rec['source']}.npy"
                    save_crop(outdir / name, item["img"])
                    rows.append({
                        "unit_id": unit.unit_id, "storm": storm, "role": role,
                        "crop_path": str((outdir / name).relative_to(C.BENCH)),
                        "valid_frac": round(item["valid"], 4),
                        "source": rec["source"], "source_url": rec["source_url"],
                        "dataset_id": rec["dataset_id"],
                        "date_start": rec["date_start"], "date_end": rec["date_end"],
                        "time_status": rec["time_status"], "source_sha256": rec["sha256"],
                        "label": int(unit.label), "r_i": float(unit.r_i),
                        "label_state": unit.label_state, "block_id": unit.block_id,
                        "reach_id": unit.reach_id,
                        "crop_px": args.crop_px, "freeze_hash": C.freeze_hash(),
                    })
                    kept += 1
        print(f"  {storm:9s} instances={kept}")

    if not rows:
        raise SystemExit("no image instances produced - check relevant_coverage/")

    man = pd.DataFrame(rows)
    out = C.UNITS_DIR / f"bags_{tag}.csv"
    man.to_csv(out, index=False)

    piv = man.pivot_table(index=["storm", "label_state"], columns="role",
                          values="unit_id", aggfunc="nunique", fill_value=0)
    print(piv.to_string())
    print(f"wrote {out} ({len(man)} instances, "
          f"{man.unit_id.nunique()} units with imagery)")


if __name__ == "__main__":
    main()
