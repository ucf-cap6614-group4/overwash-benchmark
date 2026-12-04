"""Train one model for one held-out storm and write calibrated predictions.

The held-out storm is touched exactly once, at the end, for scoring. Every
decision that could be tuned - epochs, early stopping, probability threshold,
calibration - is made on spatially grouped validation blocks drawn from the
TRAINING storms only.

Run:  python train.py --model C1 --test-storm ian
      python train.py --model F1 --test-storm ian --backbone dinov2_vits14
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader

import config as C
import datasets as D
import metrics as M
from models import OverwashModel


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ------------------------------------------------- frozen-feature caching
@torch.no_grad()
def feature_cache(model: OverwashModel, manifest: pd.DataFrame, device,
                  backbone: str, batch: int = 8) -> dict[str, torch.Tensor]:
    """Encode every crop once with the frozen backbone and keep it in memory."""
    paths = sorted(manifest.crop_path.unique())
    cache_file = C.FEATS_DIR / f"{backbone}_{C.freeze_hash()}.npz"
    if cache_file.exists():
        z = np.load(cache_file)
        if set(z.files) >= set(paths):
            return {p: torch.from_numpy(z[p]).to(device) for p in paths}
    model.encoder.to(device).eval()
    out: dict[str, np.ndarray] = {}
    for i in range(0, len(paths), batch):
        chunk = paths[i:i + batch]
        arr = np.stack([
            ((np.load(C.BENCH / p).astype(np.float32) / 255.0 - D.MEAN) / D.STD)
            .transpose(2, 0, 1) for p in chunk])
        f = model.encode(torch.from_numpy(arr).to(device)).cpu().numpy()
        out.update(dict(zip(chunk, f)))
    C.FEATS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_file, **out)
    return {p: torch.from_numpy(v).to(device) for p, v in out.items()}


def bag_feats(b: dict, cache: dict, device) -> dict:
    def stack(paths):
        return (torch.stack([cache[p] for p in paths]) if paths
                else torch.zeros(0, next(iter(cache.values())).shape[-1], device=device))
    return {"pre": stack(b["pre_paths"]), "post": stack(b["post_paths"])}


# -------------------------------------------------------------- one pass
def run_epoch(model, loader, device, cache, opt=None, pos_weight=None):
    train = opt is not None
    model.train(train)
    if model.frozen:
        model.encoder.eval()
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    logits, ys, uids, storms = [], [], [], []
    total = 0.0
    for batch in loader:
        out = []
        for b in batch:
            feats = bag_feats(b, cache, device) if cache is not None else None
            logit, _ = model.forward_bag(
                b["pre"].to(device), b["post"].to(device), feats=feats)
            out.append(logit)
        z = torch.stack(out).reshape(-1) if out else torch.zeros(0, device=device)
        y = torch.stack([b["y"] for b in batch]).reshape(-1).to(device)
        loss = lossf(z, y)
        if train:
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 5.0)
            opt.step()
        total += float(loss) * len(batch)
        logits.append(z.detach().cpu().numpy())
        ys.append(y.detach().cpu().numpy())
        uids.extend([b["unit_id"] for b in batch])
        storms.extend([b["storm"] for b in batch])
    n = max(1, len(loader.dataset))
    return (total / n, np.concatenate(logits) if logits else np.zeros(0),
            np.concatenate(ys) if ys else np.zeros(0), uids, storms)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, choices=C.MODELS)
    ap.add_argument("--test-storm", required=True)
    ap.add_argument("--backbone", default=None,
                    help="default: resnet18 for C0/C1, dinov2_vits14 for F0/F1")
    ap.add_argument("--unit-length", type=float, default=C.UNIT_LENGTH_M)
    ap.add_argument("--epochs", type=int, default=C.EPOCHS)
    ap.add_argument("--lr", type=float, default=C.LR)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--max-views", type=int, default=C.MAX_VIEWS_PER_BAG)
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--no-difference", action="store_true",
                    help="ablation: concatenation only, no explicit pre/post difference")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--allow-missing-pre", action="store_true",
                    help="run C1/F0/F1 with empty pre bags while pre-storm "
                         "imagery is still downloading - a diagnostic only, "
                         "NOT a valid pre/post result")
    ap.add_argument("--no-group-holdout", action="store_true",
                    help="train on storms that hit the same coast as the held-out "
                         "storm - leaks the test coastline, diagnostic only")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    C.ensure_dirs()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = args.backbone or ("resnet18" if args.model in ("C0", "C1")
                                 else "dinov2_vits14")

    man = D.load_manifest(args.unit_length)
    require_pre = args.model != "C0" and not args.allow_missing_pre
    units = D.usable_units(man, require_pre=require_pre)
    if not require_pre and args.model != "C0":
        print("WARNING: --allow-missing-pre is set; units without pre-storm "
              "imagery use an empty pre bag. Diagnostic only.")
    if units.empty:
        raise SystemExit("no usable units - check bags_*.csv and imagery coverage")
    train_u, val_u, test_u = D.split_blocks(
        units, args.test_storm, args.seed, group_holdout=not args.no_group_holdout)
    if any(part.label.nunique() < 2 for part in (train_u, val_u, test_u)):
        raise SystemExit("Both classes required in every split; see split_counts.csv")
    if test_u.empty:
        raise SystemExit(f"held-out storm '{args.test_storm}' has no usable units")
    if train_u.empty:
        raise SystemExit("no training units left after the storm split")

    model = OverwashModel(args.model, backbone, not args.no_pretrained,
                          use_difference=not args.no_difference).to(device)
    load_images = not model.frozen
    mk = lambda u, aug: DataLoader(
        D.BagDataset(u, man, augment=aug, max_views=args.max_views,
                     load_images=load_images),
        batch_size=args.batch, shuffle=aug, collate_fn=D.collate,
        num_workers=C.NUM_WORKERS)
    dl_tr, dl_va, dl_te = mk(train_u, True), mk(val_u, False), mk(test_u, False)

    used_ids = set(train_u.unit_id) | set(val_u.unit_id) | set(test_u.unit_id)
    cache = feature_cache(model, man[man.unit_id.isin(used_ids)], device, backbone) if model.frozen else None
    pos = float(train_u.label.sum())
    pw = torch.tensor([(len(train_u) - pos) / max(pos, 1.0)], device=device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=C.WEIGHT_DECAY)

    run = f"{args.model}_{backbone}_{args.test_storm}_{int(args.unit_length)}m{args.tag}"
    best = {"pr_auc": -1.0, "epoch": -1}
    best_state, bad, t0 = None, 0, time.time()

    for ep in range(1, args.epochs + 1):
        tr_loss, *_ = run_epoch(model, dl_tr, device, cache, opt, pw)
        va_loss, va_z, va_y, *_ = run_epoch(model, dl_va, device, cache)
        va_p = 1 / (1 + np.exp(-va_z))
        pr = (M.unit_metrics(va_y, va_p, 0.5)["pr_auc"]
              if len(np.unique(va_y)) > 1 else float("nan"))
        score = -va_loss if np.isnan(pr) else pr
        print(f"  ep{ep:03d} train_loss={tr_loss:.4f} val_loss={va_loss:.4f} "
              f"val_pr_auc={pr:.4f}")
        if score > best["pr_auc"]:
            best = {"pr_auc": float(score), "epoch": ep}
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= C.PATIENCE:
                print(f"  early stop at epoch {ep}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    # calibration and threshold: validation only
    _, va_z, va_y, *_ = run_epoch(model, dl_va, device, cache)
    if len(np.unique(va_y)) > 1:
        cal = LogisticRegression(C=1e6, solver="lbfgs").fit(va_z.reshape(-1, 1), va_y)
        to_prob = lambda z: cal.predict_proba(z.reshape(-1, 1))[:, 1]
    else:
        to_prob = lambda z: 1 / (1 + np.exp(-z))
    from sklearn.metrics import balanced_accuracy_score
    validation_probability = to_prob(va_z)
    candidates = np.linspace(0.01, 0.99, 99)
    thr = float(max(candidates, key=lambda t: (balanced_accuracy_score(va_y, validation_probability >= t), -abs(t - 0.5))))

    # the single evaluation of the held-out storm
    _, te_z, te_y, te_ids, te_storm = run_epoch(model, dl_te, device, cache)
    te_p = to_prob(te_z)
    meta = test_u.set_index("unit_id")
    preds = pd.DataFrame({
        "unit_id": te_ids, "storm": te_storm, "y": te_y, "prob": te_p,
        "pred": (te_p >= thr).astype(int),
        "r_i": [float(meta.loc[u, "r_i"]) for u in te_ids],
        "length_m": [args.unit_length] * len(te_ids),
        "model": args.model, "backbone": backbone, "test_storm": args.test_storm,
        "threshold": thr, "freeze_hash": C.freeze_hash(),
    })
    pred_path = C.RUNS_DIR / f"preds_{run}.csv"
    preds.to_csv(pred_path, index=False)

    res = {
        "run": run, "model": args.model, "backbone": backbone,
        "test_storm": args.test_storm, "test_group": C.group_of(args.test_storm),
        "group_holdout": not args.no_group_holdout,
        "unit_length_m": args.unit_length,
        "use_difference": not args.no_difference, "max_views": args.max_views,
        "seed": args.seed, "device": str(device),
        "trainable_parameters": model.trainable_parameters(),
        "best_epoch": best["epoch"], "val_selection_score": best["pr_auc"],
        "threshold": thr, "calibration": "platt_on_validation",
        "n_train_units": len(train_u), "n_val_units": len(val_u),
        "n_test_units": len(test_u),
        "train_storms": sorted(train_u.storm.unique().tolist()),
        "minutes": round((time.time() - t0) / 60, 2),
        "freeze_hash": C.freeze_hash(),
        **M.unit_metrics(te_y, te_p, thr),
        **M.alongshore_metrics(preds.length_m.values, preds.r_i.values, te_p, thr),
    }
    (C.RUNS_DIR / f"result_{run}.json").write_text(json.dumps(res, indent=2))
    torch.save({"state_dict": model.state_dict(), "config": res},
               C.RUNS_DIR / f"ckpt_{run}.pt")
    print(json.dumps(res, indent=2))
    print(f"wrote {pred_path}")


if __name__ == "__main__":
    main()
