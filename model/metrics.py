"""Unit-level and alongshore metrics (proposal 4.6).

Alongshore quantities are computed from the frozen analysis units, never from
post-hoc smoothed geometry. For unit i with length L_i and overwash fraction
r_i, the mapped overwash length inside the unit is r_i * L_i, so

    LW precision = sum_{pred=1} r_i L_i / sum_{pred=1} L_i
    LW recall    = sum_{pred=1} r_i L_i / sum_i r_i L_i
    1D IoU       = sum_{pred=1} r_i L_i
                   / (sum_{pred=1} L_i + sum_i r_i L_i - sum_{pred=1} r_i L_i)

False-positive length counts the non-overwash share of predicted-positive units;
false-negative length counts mapped overwash inside predicted-negative units.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if not m.any():
            continue
        ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def unit_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    pred = (p >= threshold).astype(int)
    tp = float(((pred == 1) & (y == 1)).sum())
    fp = float(((pred == 1) & (y == 0)).sum())
    fn = float(((pred == 0) & (y == 1)).sum())
    tn = float(((pred == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    both = len(np.unique(y)) > 1
    return {
        "n_units": int(len(y)), "n_pos": int(y.sum()), "threshold": float(threshold),
        "precision": prec, "recall": rec, "f1": f1,
        "pr_auc": float(average_precision_score(y, p)) if both else float("nan"),
        "roc_auc": float(roc_auc_score(y, p)) if both else float("nan"),
        "brier": float(brier_score_loss(y, p)) if both else float(np.mean((p - y) ** 2)),
        "ece": expected_calibration_error(y, p),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def alongshore_metrics(length_m: np.ndarray, r_i: np.ndarray, p: np.ndarray,
                       threshold: float) -> dict:
    L = np.asarray(length_m, dtype=float)
    r = np.clip(np.asarray(r_i, dtype=float), 0.0, 1.0)
    pred = (np.asarray(p, dtype=float) >= threshold)
    ow = r * L                                   # mapped overwash length per unit
    pred_len = L[pred].sum()
    hit_len = ow[pred].sum()
    total_ow = ow.sum()
    union = pred_len + total_ow - hit_len
    return {
        "lw_precision": float(hit_len / pred_len) if pred_len else 0.0,
        "lw_recall": float(hit_len / total_ow) if total_ow else float("nan"),
        "iou_1d": float(hit_len / union) if union else float("nan"),
        "fp_length_km": float((L[pred] - ow[pred]).sum() / 1000),
        "fn_length_km": float(ow[~pred].sum() / 1000),
        "pred_length_km": float(pred_len / 1000),
        "mapped_overwash_km": float(total_ow / 1000),
    }


def pick_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Threshold maximising F1 on development data only (never on the test storm)."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    if len(np.unique(y)) < 2:
        return 0.5
    cands = np.unique(np.concatenate([p, np.linspace(0.05, 0.95, 19)]))
    best, best_f1 = 0.5, -1.0
    for t in cands:
        m = unit_metrics(y, p, float(t))
        if m["f1"] > best_f1:
            best, best_f1 = float(t), m["f1"]
    return best
