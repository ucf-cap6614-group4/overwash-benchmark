"""Bag dataset and leakage-free splitting.

A sample is one coastal analysis unit: a pre bag and a post bag of unregistered
views. Units labelled "uncertain" are never used for training or scoring. All
crops of a unit stay together by construction, and splits are made on spatial
blocks (config.BLOCK_LENGTH_M) so neighbouring units never straddle a split.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

import config as C

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_manifest(unit_length: float = C.UNIT_LENGTH_M) -> pd.DataFrame:
    tag = f"{int(unit_length)}m"
    path = C.UNITS_DIR / f"bags_{tag}.csv"
    if not path.exists():
        raise SystemExit(f"{path} missing - run build_bags.py first")
    man = pd.read_csv(path)
    return man[man.label_state.isin(["positive", "negative"])].reset_index(drop=True)


def usable_units(man: pd.DataFrame, require_pre: bool) -> pd.DataFrame:
    """One row per unit, keeping only units whose bags satisfy the model's needs."""
    g = man.groupby("unit_id")
    info = g.agg(storm=("storm", "first"), label=("label", "first"),
                 r_i=("r_i", "first"), block_id=("block_id", "first"),
                 reach_id=("reach_id", "first")).reset_index()
    counts = g.role.value_counts().unstack(fill_value=0)
    for role in ("pre", "post"):
        info[f"n_{role}"] = info.unit_id.map(counts.get(role, pd.Series(dtype=int))).fillna(0).astype(int)
    info = info[info.n_post > 0]
    if require_pre:
        info = info[info.n_pre > 0]
    return info.reset_index(drop=True)


def split_blocks(units: pd.DataFrame, test_storm: str, seed: int = C.SEED,
                 val_fraction: float = C.VAL_FRACTION, group_holdout: bool = True):
    """Leave-one-storm-out outer split; grouped block split inside training.

    With `group_holdout` (the default) every storm that struck the same coast as
    the held-out storm is dropped from training too - see config.STORM_GROUPS.
    Setting it False trains on a sibling storm's coastline and the result is not
    cross-storm generalisation.
    """
    test = units[units.storm == test_storm]
    if group_holdout:
        g = C.group_of(test_storm)
        pool = units[units.storm.map(C.group_of) != g]
    else:
        pool = units[units.storm != test_storm]
    rng = np.random.default_rng(seed)
    val_blocks: list[str] = []
    for storm, sub in pool.groupby("storm"):
        blocks = np.array(sorted(sub.block_id.unique()))
        if len(blocks) < 2:
            continue
        k = max(1, int(round(len(blocks) * val_fraction)))
        val_blocks.extend(rng.choice(blocks, size=k, replace=False).tolist())
    val = pool[pool.block_id.isin(val_blocks)]
    train = pool[~pool.block_id.isin(val_blocks)]
    # Remove training units within 1.2 km of validation-unit midpoints.
    from scipy.spatial import cKDTree
    meta = pd.read_csv(C.UNITS_DIR / "units_200m.csv").set_index("unit_id")
    if len(val) and len(train):
        xy_val = meta.loc[val.unit_id, ["easting", "northing"]].values
        xy_train = meta.loc[train.unit_id, ["easting", "northing"]].values
        distance, _ = cKDTree(xy_val).query(xy_train)
        train = train[distance >= 1200].copy()
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


class BagDataset(Dataset):
    def __init__(self, units: pd.DataFrame, manifest: pd.DataFrame,
                 augment: bool = False, max_views: int = C.MAX_VIEWS_PER_BAG,
                 load_images: bool = True):
        self.units = units.reset_index(drop=True)
        self.by_unit = {uid: sub for uid, sub in manifest.groupby("unit_id")}
        self.augment = augment
        self.max_views = max_views
        self.load_images = load_images      # False for frozen, pre-extracted features
        self.rng = np.random.default_rng(C.SEED)

    def __len__(self) -> int:
        return len(self.units)

    def _bag(self, sub: pd.DataFrame, role: str) -> tuple[torch.Tensor, list[str]]:
        rows = sub[sub.role == role]
        if rows.empty:
            return torch.zeros(0, 3, C.CROP_PX, C.CROP_PX), []
        if len(rows) > self.max_views:
            rows = rows.sort_values("valid_frac", ascending=False).head(self.max_views)
        if not self.load_images:
            return torch.zeros(0, 3, C.CROP_PX, C.CROP_PX), list(rows.crop_path)
        imgs, paths = [], []
        for _, r in rows.iterrows():
            a = np.load(C.BENCH / r.crop_path).astype(np.float32) / 255.0
            if self.augment:
                if self.rng.random() < 0.5:
                    a = a[:, ::-1]
                if self.rng.random() < 0.5:
                    a = a[::-1]
                a = np.clip(a * self.rng.uniform(0.9, 1.1), 0, 1)
            a = (a - MEAN) / STD
            imgs.append(torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1))))
            paths.append(r.crop_path)
        return torch.stack(imgs), paths

    def __getitem__(self, i: int) -> dict:
        u = self.units.iloc[i]
        sub = self.by_unit[u.unit_id]
        pre, pre_paths = self._bag(sub, "pre")
        post, post_paths = self._bag(sub, "post")
        return {"unit_id": u.unit_id, "storm": u.storm,
                "y": torch.tensor(float(u.label)), "r_i": float(u.r_i),
                "pre": pre, "post": post,
                "pre_paths": pre_paths, "post_paths": post_paths}


def collate(batch: list[dict]) -> list[dict]:
    """Bags have different sizes; keep the batch as a list and loop in the model."""
    return batch
