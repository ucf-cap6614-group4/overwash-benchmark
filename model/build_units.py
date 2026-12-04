"""Stage 1 - build coastal analysis units and weak labels from the USGS release.

The USGS product is a set of QA/QC'd polylines marking where analysts *observed*
overwash. It carries no negatives and no pixel masks. This stage turns it into a
unit-level weak-label table:

  1. read the positive overwash polylines for a storm (projected CRS, metres);
  2. chain them into continuous alongshore *reaches*, so that the stretches
     BETWEEN mapped overwash lines are represented too - those stretches are the
     only defensible source of negatives inside the assessed corridor;
  3. cut each reach into fixed-length analysis units (config.UNIT_LENGTH_M);
  4. for unit i compute r_i = L_overwash,i / L_segment,i and assign
     positive / negative / uncertain following config thresholds;
  5. score each unit's pre- and post-storm imagery coverage from the provenance
     JSON written beside every downloaded corridor crop;
  6. assign a spatial block id used for leakage-free grouped validation.

Outputs (benchmark/units/):
  units_<L>m.gpkg   - layer "units", GIS-ready, WGS84
  units_<L>m.csv    - immutable manifest row per unit
  units_<L>m_summary.csv - per-storm label and coverage counts

Run:  python build_units.py              (primary 200 m scale)
      python build_units.py --unit-length 100 400     (sensitivity scales)
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import LineString, MultiLineString, Point, shape
from shapely.ops import linemerge, substring, unary_union

import config as C

warnings.filterwarnings("ignore", message=".*Shapely 2.*")


# --------------------------------------------------------------- loading
def storm_vector_path(storm: str) -> Path | None:
    """Locate a storm's USGS release, wherever it is filed under Dataset/.

    The zips started out loose in Dataset/ and may since have been moved into a
    subfolder such as Dataset/Label/, so this searches the tree rather than one
    fixed location. An extracted folder is preferred over the zip, and the
    shallowest copy wins so a stray duplicate cannot shadow the real one.
    """
    name = f"{storm.capitalize()}_Overwash_Extent"
    for cand in (C.DATASET / name, C.DATASET / f"{name}.zip"):
        if cand.exists():
            return cand
    hits = sorted(C.DATASET.rglob(f"{name}*"),
                  key=lambda p: (p.suffix == ".zip",
                                 len(p.relative_to(C.DATASET).parts)))
    hits = [p for p in hits if p.is_dir() or p.suffix == ".zip"]
    return hits[0] if hits else None


def load_overwash(storm: str) -> gpd.GeoDataFrame:
    """Positive overwash polylines for one storm, in a metric CRS."""
    src = storm_vector_path(storm)
    if src is None:
        raise FileNotFoundError(f"no USGS overwash vectors found for {storm}")
    uri = f"zip://{src.as_posix()}" if src.suffix == ".zip" else src.as_posix()
    g = gpd.read_file(uri)
    g = g[~g.geometry.isna() & ~g.geometry.is_empty].copy()
    if g.crs is None:
        raise ValueError(f"{storm}: vectors carry no CRS")
    if not g.crs.is_projected:
        g = g.to_crs(g.estimate_utm_crs())
    # explode multiparts so chaining sees simple polylines only
    g = g.explode(index_parts=False).reset_index(drop=True)
    g = g[g.geom_type == "LineString"].reset_index(drop=True)
    g["usgs_fid"] = g.index
    return g


def landfall_dates() -> dict[str, str]:
    with open(C.STORM_DATES, encoding="utf-8") as f:
        raw = json.load(f)
    return {k: v["landfall_date"] for k, v in raw.items()}


# ------------------------------------------------------- reach chaining
def _endpoints(line: LineString) -> tuple[Point, Point]:
    c = list(line.coords)
    return Point(c[0]), Point(c[-1])


def chain_reaches(lines: list[LineString], gap_m: float) -> list[LineString]:
    """Greedy nearest-endpoint chaining into continuous alongshore reaches.

    Gaps shorter than `gap_m` are bridged with a straight connector, so the
    resulting reference line spans both overwash and non-overwash coast. A gap
    longer than `gap_m` starts a new reach - the two stretches are treated as
    separate pieces of coast rather than joined across open water.
    """
    pool = [l for l in lines if l.length > 0]
    if not pool:
        return []
    reaches: list[LineString] = []
    while pool:
        # start each reach from the most peripheral remaining endpoint
        pts = np.array([[p.x, p.y] for l in pool for p in _endpoints(l)])
        centre = pts.mean(axis=0)
        far = int(np.argmax(((pts - centre) ** 2).sum(axis=1)))
        idx, which = divmod(far, 2)
        cur = pool.pop(idx)
        coords = list(cur.coords)
        if which == 1:                      # chain away from the far endpoint
            coords.reverse()
        while pool:
            tail = Point(coords[-1])
            best, best_d, best_rev = None, np.inf, False
            for j, cand in enumerate(pool):
                a, b = _endpoints(cand)
                for rev, p in ((False, a), (True, b)):
                    d = tail.distance(p)
                    if d < best_d:
                        best, best_d, best_rev = j, d, rev
            if best is None or best_d > gap_m:
                break
            nxt = pool.pop(best)
            nc = list(nxt.coords)
            if best_rev:
                nc.reverse()
            coords.extend(nc)               # straight connector bridges the gap
        reaches.append(LineString(coords))
    return reaches


def flown_swath(storm: str, crs):
    """Union of candidate post-storm tile footprints = the coast NOAA flew."""
    plan = C.AUDIT / "download_plan.gpkg"
    if not plan.exists():
        return None
    try:
        g = gpd.read_file(plan, layer="post_candidates")
    except Exception:
        return None
    g = g[(g.event == storm)
          & g.time_status.isin(["post_storm_within_60d",
                                "same_landfall_day_verify_time"])]
    if g.empty:
        return None
    return unary_union(g.to_crs(crs).geometry.values)


def assessed_reaches(storm: str, own_reaches: list[LineString], crs) -> list[LineString]:
    """Reference line from every storm's mapped coast, clipped to what was flown.

    Falls back to this storm's own reaches when the flight plan is unavailable,
    so the function is safe to call before the download plan has been built.
    """
    swath = flown_swath(storm, crs)
    if swath is None or swath.is_empty:
        return own_reaches
    geoms = []
    for other in C.STORMS:
        try:
            g = load_overwash(other)
        except FileNotFoundError:
            continue
        geoms.append(unary_union(g.to_crs(crs).geometry.values))
    pool = unary_union(geoms)
    merged = linemerge(pool)
    parts = list(merged.geoms) if isinstance(merged, MultiLineString) else [merged]
    near = unary_union(own_reaches).buffer(C.ASSESSED_NEIGHBOURHOOD_M)
    out: list[LineString] = []
    for reach in chain_reaches(parts, C.REACH_GAP_M):
        clipped = reach.intersection(swath).intersection(near)
        if clipped.is_empty:
            continue
        pieces = (list(clipped.geoms) if clipped.geom_type == "MultiLineString"
                  else [clipped])
        out.extend(p for p in pieces if p.geom_type == "LineString" and p.length > 0)
    return out or own_reaches


def extend_reach(line: LineString, extend_m: float) -> LineString:
    """Extrapolate both ends along the terminal bearing (0 disables)."""
    if extend_m <= 0:
        return line
    c = np.asarray(line.coords, dtype=float)

    def ray(p0, p1):
        v = p1 - p0
        n = np.linalg.norm(v)
        return p1 + v / n * extend_m if n > 0 else p1

    head = ray(c[min(5, len(c) - 1)], c[0])
    tail = ray(c[max(-6, -len(c))], c[-1])
    return LineString([head, *c, tail])


# ------------------------------------------------------ imagery coverage
def coverage_polygons(storm: str, landfall: str, crs) -> dict[str, object]:
    """Union of valid-pixel footprints of downloaded crops, split pre / post.

    Footprints come from `approx_valid_geometry` in the provenance JSON that the
    downloader writes beside every crop. Bounds are not usable pixels: the
    downloader already masks fill, but cloud and haze are NOT classified.
    """
    out = {"pre": [], "post": []}
    sdir = C.COVERAGE / storm
    if not sdir.exists():
        return {k: None for k in out}
    for jf in sorted(sdir.rglob("*_corridor.json")):
        try:
            meta = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            continue
        geom = meta.get("approx_valid_geometry")
        if not geom:
            continue
        end = str(meta.get("date_end") or meta.get("date_start") or "")[:10]
        role = "pre" if end and end < landfall else "post"
        try:
            out[role].append(shape(geom))
        except Exception:
            continue
    res = {}
    for role, geoms in out.items():
        if not geoms:
            res[role] = None
            continue
        gs = gpd.GeoSeries(geoms, crs="EPSG:4326").to_crs(crs)
        res[role] = unary_union(gs.values)
    return res


# ------------------------------------------------------------ unit build
def build_storm(storm: str, unit_len: float, landfall: str) -> gpd.GeoDataFrame:
    pos = load_overwash(storm)
    crs = pos.crs
    pos_union = unary_union(pos.geometry.values)
    pos_corridor = pos_union.buffer(C.MATCH_BUFFER_M)

    merged = linemerge(pos_union) if not isinstance(pos_union, LineString) else pos_union
    parts = list(merged.geoms) if isinstance(merged, MultiLineString) else [merged]
    reaches = chain_reaches(parts, C.REACH_GAP_M)
    if C.ASSESSED_REFERENCE:
        reaches = assessed_reaches(storm, reaches, crs)
    reaches = [extend_reach(r, C.EXTEND_REACH_M) for r in reaches]

    cov = coverage_polygons(storm, landfall, crs)
    build_storm.last_reaches = gpd.GeoDataFrame(
        [{"storm": storm, "reach_id": f"{storm}_r{i:03d}", "length_m": r.length,
          "geometry": r} for i, r in enumerate(reaches)], crs=crs)
    rows = []
    for ri, reach in enumerate(reaches):
        total = reach.length
        n = max(1, int(round(total / unit_len)))
        edges = np.linspace(0.0, total, n + 1)
        for ui in range(n):
            s, e = float(edges[ui]), float(edges[ui + 1])
            seg = substring(reach, s, e)
            if seg.is_empty or seg.length <= 0:
                continue
            foot = seg.buffer(C.MATCH_BUFFER_M)

            # r_i : share of the unit's alongshore length carrying mapped overwash
            inter = seg.intersection(pos_corridor)
            r_i = float(inter.length / seg.length) if not inter.is_empty else 0.0
            r_i = min(1.0, max(0.0, r_i))
            dist_pos = float(seg.distance(pos_union))

            if r_i >= C.POS_THRESHOLD:
                label, state = 1, "positive"
            elif r_i == 0.0 and dist_pos >= C.EXCLUSION_M:
                label, state = 0, "negative"
            else:
                label, state = -1, "uncertain"

            fr = {}
            for role in ("pre", "post"):
                g = cov[role]
                fr[role] = (
                    float(foot.intersection(g).area / foot.area)
                    if g is not None and not g.is_empty else 0.0
                )

            rows.append({
                "unit_id": f"{storm}_r{ri:03d}_u{ui:05d}",
                "storm": storm,
                "reach_id": f"{storm}_r{ri:03d}",
                "block_id": f"{storm}_r{ri:03d}_b{int(s // C.BLOCK_LENGTH_M):04d}",
                "start_m": s,
                "end_m": e,
                "length_m": float(seg.length),
                "r_i": r_i,
                "label": label,
                "label_state": state,
                "dist_to_overwash_m": dist_pos,
                "cover_frac_pre": fr["pre"],
                "cover_frac_post": fr["post"],
                "has_post_imagery": fr["post"] >= C.MIN_COVER_FRAC,
                "has_pre_imagery": fr["pre"] >= C.MIN_COVER_FRAC,
                "unit_length_m_design": unit_len,
                "freeze_hash": C.freeze_hash(),
                "geometry": seg,
            })
    return gpd.GeoDataFrame(rows, crs=crs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--unit-length", type=float, nargs="*", default=[C.UNIT_LENGTH_M])
    ap.add_argument("--storms", nargs="*", default=C.STORMS)
    args = ap.parse_args()

    C.ensure_dirs()
    land = landfall_dates()

    for unit_len in args.unit_length:
        frames, reach_frames = [], []
        for storm in args.storms:
            try:
                g = build_storm(storm, unit_len, land.get(storm, "9999-12-31"))
            except FileNotFoundError as ex:
                print(f"  skip {storm}: {ex}")
                continue
            frames.append(g.to_crs("EPSG:4326"))
            reach_frames.append(build_storm.last_reaches.to_crs("EPSG:4326"))
            vc = g.label_state.value_counts().to_dict()
            print(f"  {storm:9s} units={len(g):5d} "
                  f"pos={vc.get('positive',0):4d} neg={vc.get('negative',0):4d} "
                  f"unc={vc.get('uncertain',0):4d} "
                  f"post_img={int(g.has_post_imagery.sum()):4d} "
                  f"pre_img={int(g.has_pre_imagery.sum()):4d}")
        if not frames:
            raise SystemExit("no storms built")

        allg = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs="EPSG:4326")
        tag = f"{int(unit_len)}m"
        gpkg = C.UNITS_DIR / f"units_{tag}.gpkg"
        allg.to_file(gpkg, layer="units", driver="GPKG")
        flat = allg.drop(columns="geometry").copy()
        flat["wkt"] = allg.geometry.to_wkt()
        flat.to_csv(C.UNITS_DIR / f"units_{tag}.csv", index=False)

        summ = (allg.assign(n=1)
                .groupby(["storm", "label_state"], as_index=False)
                .agg(units=("n", "sum"), km=("length_m", lambda s: s.sum() / 1000)))
        summ.to_csv(C.UNITS_DIR / f"units_{tag}_summary.csv", index=False)

        # Reach reference lines. Feed these to the downloader as the assessed
        # corridor so that negative units get imagery too (see README, step 1b).
        reaches = gpd.GeoDataFrame(pd.concat(reach_frames, ignore_index=True),
                                   crs="EPSG:4326")
        reaches.to_file(C.UNITS_DIR / f"reaches_{tag}.gpkg", layer="reaches",
                        driver="GPKG")

        lab = allg.label_state.value_counts()
        pos, neg = int(lab.get("positive", 0)), int(lab.get("negative", 0))
        prior = pos / max(1, pos + neg)
        print(f"wrote {gpkg} ({len(allg)} units, freeze {C.freeze_hash()})")
        print(f"  label prior among usable units: {prior:.2%} positive "
              f"({pos} pos / {neg} neg) - a prior far from the real assessed "
              f"coast means the negative corridor is still too narrow")


if __name__ == "__main__":
    main()
