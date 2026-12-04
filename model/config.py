"""Frozen design constants for the cross-storm overwash benchmark.

Every number here is a *design choice*, not a property of the USGS release.
Change values only before the held-out-storm evaluation is run, and record the
change in `model/CHANGELOG.md`. `freeze_hash()` is written into every manifest
and result file so a result can always be traced back to the configuration
that produced it.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent          # Dataset/ (contains model/ and the input data)
DATASET = ROOT
IMAGERY = DATASET / "NOAA_Overwash_Imagery"
COVERAGE = IMAGERY / "relevant_coverage"               # downloaded corridor crops
AUDIT = IMAGERY / "audit"
STORM_DATES = DATASET / "storm_dates.json"

# OVERWASH_BENCH redirects every generated artefact elsewhere (used by selftest.py)
BENCH = Path(os.environ.get("OVERWASH_BENCH", ROOT / "benchmark"))
UNITS_DIR = BENCH / "units"
CROPS_DIR = BENCH / "crops"
FEATS_DIR = BENCH / "features"
RUNS_DIR = BENCH / "runs"
RESULTS_DIR = BENCH / "results"
GIS_DIR = BENCH / "gis"

STORMS = [
    "matthew", "irma", "florence", "michael",
    "laura", "sally", "delta", "zeta", "isaias", "ian",
]

# Storms that struck the SAME coast are not independent folds. Measured as the
# share of one storm's mapped overwash lying within 2 km of another's:
#   laura <-> delta     93% / 80%   (SW Louisiana, 6 weeks apart)
#   isaias <-> florence 82% / 41%   (NC Outer Banks)
#   isaias <-> matthew  59%         (Atlantic)
#   ian <-> irma        42% / 48%   (SW Florida)
#   sally <-> michael   27%         (FL panhandle / AL)
# Holding out one member while training on another leaks the test coastline, so
# a fold holds out the whole group. Five independent folds remain.
STORM_GROUPS = {
    "matthew": "atlantic_nc_fl", "florence": "atlantic_nc_fl", "isaias": "atlantic_nc_fl",
    "irma": "sw_florida", "ian": "sw_florida",
    "michael": "panhandle_al", "sally": "panhandle_al",
    "laura": "sw_louisiana", "delta": "sw_louisiana",
    "zeta": "se_louisiana",
}


def group_of(storm: str) -> str:
    return STORM_GROUPS.get(storm, storm)

# ------------------------------------------------- analysis unit geometry
UNIT_LENGTH_M = 200.0        # primary alongshore analysis-unit length (proposal 4.1)
UNIT_LENGTH_SENSITIVITY = [100.0, 400.0]   # one shorter, one longer (proposal 4.7)

REACH_GAP_M = 2000.0         # alongshore gap above which a new coastal reach starts
MATCH_BUFFER_M = 75.0        # cross-shore tolerance when testing unit-vs-polyline overlap
EXCLUSION_M = 200.0          # a negative unit must be at least this far from any
                             # mapped overwash line (proposal 4.1, boundary ambiguity)
BLOCK_LENGTH_M = 5000.0      # spatial block for grouped validation (no leakage)
EXTEND_REACH_M = 0.0         # optional extrapolation past the terminal positive line

# Assessed-coast reference. Anchoring the reference on a storm's OWN mapped
# overwash makes negatives come only from gaps between mapped lines, and for
# storms that overwashed almost their whole reach there are nearly none (Laura:
# 14 negative units against 542 positive). With this enabled the reference is
# built from EVERY storm's mapped coast, then clipped to this storm's flown
# post-storm swath and to a neighbourhood of its own reach. Coast that another
# hurricane overwashed and this one did not is assessed coast with r_i = 0.
# It needs no dataset beyond the USGS release and the NOAA download plan.
ASSESSED_REFERENCE = True
ASSESSED_NEIGHBOURHOOD_M = 10000.0   # how far from a storm's own reach to extend

# ------------------------------------------------------------ weak labels
POS_THRESHOLD = 0.30         # r_i >= this  -> positive
POS_THRESHOLD_SENSITIVITY = [0.15, 0.50]

# ------------------------------------------------------- imagery / bagging
MIN_COVER_FRAC = 0.50        # fraction of the unit footprint that must carry valid pixels
CROP_PX = 224                # standardised model input size
MAX_VIEWS_PER_BAG = 6        # cap on images per pre/post bag
MAX_VIEWS_SENSITIVITY = [2, 10]
CROP_PAD_M = 40.0            # cross-shore padding around the unit footprint when cutting

# ---------------------------------------------------------------- training
SEED = 1337
BATCH_UNITS = 8              # bags per optimisation step
LR = 3e-4
WEIGHT_DECAY = 1e-4
EPOCHS = 30
PATIENCE = 6                 # early stopping on validation PR-AUC
VAL_FRACTION = 0.25          # share of training-storm spatial blocks held for validation
NUM_WORKERS = 0              # Windows-safe default

MODELS = ["C0", "C1", "F0", "F1"]


def as_dict() -> dict:
    return {
        k: v for k, v in globals().items()
        if k.isupper() and isinstance(v, (int, float, str, list))
    }


def freeze_hash() -> str:
    """Short stable hash of the frozen design constants."""
    blob = json.dumps(as_dict(), sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def ensure_dirs() -> None:
    for d in (BENCH, UNITS_DIR, CROPS_DIR, FEATS_DIR, RUNS_DIR, RESULTS_DIR, GIS_DIR):
        d.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    ensure_dirs()
    print(json.dumps({"freeze_hash": freeze_hash(), **as_dict()}, indent=2, default=str))
