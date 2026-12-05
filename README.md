# Cross-Storm Detection of Hurricane-Induced Coastal Overwash from Pre/Post Aerial Imagery

CAP6614 Group 4, University of Central Florida
Bassam Nasir, Yama Jiang, Veronica Meyer, Abdulkadir Erol

This repository contains the code, configuration, data manifests, and saved results for our
final project. We turn the USGS *Storm-Induced Overwash Extent* archive into a weakly
supervised benchmark of 200 m coastal units, each with a bag of pre-storm and a bag of
post-storm NOAA aerial image crops, and compare four models with whole hurricanes held out:

| Model | Input | Backbone | Pooling |
|---|---|---|---|
| **C0** | post-storm crops only | ResNet-50 (ImageNet, fine-tuned) | mean |
| **C1** | pre + post, `[post, pre, post − pre]` | ResNet-50 (ImageNet, fine-tuned, shared weights) | mean |
| **F0** | pre + post, `[post, pre, post − pre]` | DINOv2 ViT-S/14 (frozen) | mean |
| **F1** | pre + post | DINOv2 ViT-S/14 (frozen) | gated attention over post views (each post view paired with the pre mean) |

Report: [report/final_report.pdf](report/final_report.pdf)

---

## Repository structure

```
model/                   all source code (see "Pipeline" below)
  config.py              frozen design constants, storm coast groups, seed; freeze_hash()
  build_units.py         stage 1: USGS polylines -> 200 m units + weak labels
  build_bags.py          stage 2: NOAA imagery -> 224x224 PRE/POST crops + bag manifest
  datasets.py            bag dataset; leave-one-storm-out + spatial-block splitting
  models.py              C0, C1, F0, F1
  train.py               train one model for one held-out storm; calibrate; predict
  evaluate.py            run several (model, storm) combinations and aggregate results
  metrics.py             unit-level and alongshore metrics
  export_gis.py          predictions -> GeoPackage for GIS viewing
  selftest.py            end-to-end check on synthetic data
notebooks/
  C0_C1_rerun_colab.ipynb   Google Colab rerun of C0/C1 on Florence, Ian, Laura
  F0_F1_rerun_colab.ipynb   Google Colab rerun of F0/F1, plus threshold and calibration plots
benchmark/
  units/units_200m.csv      one row per unit (storm, r_i, label, block, coordinates)
  units/units_200m.gpkg     same units as GIS geometry
  units/bags_200m.csv       one row per image crop (unit, PRE/POST role, source, crop_path)
  crops/                    NOT included (13,288 .npy crops, 2.0 GB) - see "Data"
results/                    saved run: splits, per-unit predictions, metrics, and figures
  C_rerun_colab/            C0/C1 Colab rerun (results, predictions, logs, C_results.csv)
  F_rerun/                  F0/F1 rerun (results, predictions, log, summary CSVs, plots)
analysis_manifest.csv       fold and split membership of every crop
environment_versions.txt    package versions used for the saved runs
scripts/run_main_experiments.sh   commands that reproduce the reported runs
```

---

## Installation

Python 3.10+ is recommended.

```bash
git clone https://github.com/ucf-cap6614-group4/overwash-benchmark.git
cd overwash-benchmark
pip install -r requirements.txt
```

Install a PyTorch build that matches your machine (CUDA or CPU) from
https://pytorch.org/get-started/locally/ if the default wheel does not fit.
The saved runs used the versions in `environment_versions.txt`.

Check the installation on synthetic data (no real data needed):

```bash
python model/selftest.py
```

---

## Data

Two public sources are used; no other data is required.

| Source | What it provides | Link |
|---|---|---|
| USGS Storm-Induced Overwash Extent, v4.0 (CC0) | overwash polylines for ten hurricanes, 2016-2022 | https://doi.org/10.5066/P9BW6CG6 |
| NOAA NGS Emergency Response Imagery | post-storm aerial imagery | https://storms.ngs.noaa.gov/ |

Pre-storm views come from earlier public aerial mosaics referenced in `bags_200m.csv`
(`source`, `source_url` columns).

**What is included.** The unit table, the bag manifest (every crop's unit, role, source
image, and date), all split files, and all saved predictions and metrics. These are enough
to verify every number in the report without retraining.

**What is not included.** The 13,288 image crops (`benchmark/crops/*.npy`, 2.0 GB) are too
large for GitHub. To retrain:

1. Get the crops: they are not included because of their size (1.1 GB zipped). They
   are produced by `model/build_bags.py` from the public NOAA and pre-storm imagery
   listed in `benchmark/units/bags_200m.csv`, and the team can share the zip on request.
2. Unzip so the files sit at `benchmark/crops/000000.npy` ... (paths must match the
   `crop_path` column of `benchmark/units/bags_200m.csv`).
3. Leave the environment variable `OVERWASH_BENCH` unset.

**Rebuilding the units and crops from scratch** (`build_units.py`, `build_bags.py`)
additionally needs the raw USGS vectors, the downloaded NOAA corridor imagery, and
`storm_dates.json` under the paths in `model/config.py` (`NOAA_Overwash_Imagery/...`).
These raw downloads (about 112 GB) are not part of this repository. The provided
`benchmark/units/` tables are the reference dataset for all reported results; retraining
needs only those tables and the crops above.

**Dataset summary** (from `benchmark/units/bags_200m.csv`)

| Storm | Weak positives | Weak negatives |
|---|---:|---:|
| Florence | 1,146 | 109 |
| Ian | 94 | 5 |
| Laura | 774 | 11 |
| Delta, Irma, Isaias, Michael, Sally, Zeta | 1,707 | 0 |
| **Total (9 storms)** | **3,721** | **125** |

Matthew is in the USGS release but has no usable units in this cohort. Each unit has 1-6
PRE views (mean 1.87) and 1-6 POST views (mean 1.59): 7,185 PRE and 6,103 POST crops.

---

## Pipeline

1. **Units and weak labels** (`build_units.py`). Overwash polylines are chained into
   alongshore reaches and cut into 200 m units. For each unit, `r_i` = fraction of its
   length covered by mapped overwash. `r_i >= 0.30` -> positive; `r_i = 0` and at least
   200 m from any mapped line, inside imaged coast -> negative; otherwise excluded.
2. **Bags** (`build_bags.py`). Every image whose valid footprint covers at least 50% of a
   unit contributes one 224x224 crop (40 m cross-shore padding) to that unit's PRE or POST
   bag, at most 6 views per bag (highest valid-pixel fraction first).
3. **Splits** (`datasets.py`). Leave-one-storm-out: the test storm *and every storm on the
   same coast* (see `STORM_GROUPS` in `config.py`) are removed from training. The remaining
   storms are split into training and validation by 5 km spatial blocks (25% validation),
   and training units within 1.2 km of a validation unit are dropped.
4. **Training** (`train.py`). AdamW (lr 3e-4, weight decay 1e-4), BCE with
   `pos_weight = n_neg / n_pos` from the training split, gradient clipping at 5, flips and
   brightness jitter for C0/C1. Early stopping (patience 6) on validation PR-AUC.
5. **Calibration and threshold** (`train.py`). Platt scaling fitted on validation logits;
   decision threshold = the value in 0.01...0.99 that maximises validation balanced
   accuracy (ties closest to 0.5). The held-out storm is scored once, at the end.
6. **Metrics and GIS** (`metrics.py`, `export_gis.py`). Unit-level precision, recall, F1,
   balanced accuracy, ROC-AUC, PR-AUC, Brier, ECE; alongshore length-weighted metrics and
   1-D IoU. Predictions can be exported as GeoPackage layers.

---

## Training and evaluation

Run from the repository root. These are the settings of the reported runs
(also in `scripts/run_main_experiments.sh`):

```bash
# C0 / C1: ResNet-50, held-out Florence, Ian, Laura
python model/train.py --model C0 --test-storm laura --backbone resnet50 --epochs 10 --batch 2
python model/train.py --model C1 --test-storm laura --backbone resnet50 --epochs 10 --batch 2

# F0 / F1: frozen DINOv2 ViT-S/14
python model/train.py --model F0 --test-storm laura --backbone dinov2_vits14 --epochs 10 --batch 2
python model/train.py --model F1 --test-storm laura --backbone dinov2_vits14 --epochs 10 --batch 2

# Ablations (Laura): concatenation only, and F1 bag size
python model/train.py --model C1 --test-storm laura --backbone resnet50 --epochs 10 --batch 2 --no-difference --tag _no_difference
python model/train.py --model F1 --test-storm laura --backbone dinov2_vits14 --epochs 10 --batch 2 --max-views 2 --tag _bag2
```

Always pass `--backbone resnet50` for C0/C1; the script's default is ResNet-18.

**Google Colab.** `notebooks/C0_C1_rerun_colab.ipynb` reruns C0 and C1 on all three storms.
Zip this repository together with `benchmark/crops/`, upload the zip to Google Drive, set
`ZIP_PATH` in step 2, and choose Runtime -> Run all. It checks that all 13,288 crops are
present and that the configuration hash is `92c1ff3af2d3`, then writes results to Drive
after each run. Its outputs are in `results/C_rerun_colab/`.

`notebooks/F0_F1_rerun_colab.ipynb` reruns F0 and F1 on all three storms (Colab, NVIDIA
A100, torch 2.14). It expects the data folder at `/content/drive/MyDrive/CAP6614/Model_Data`
(edit the paths in the first cells if yours differs), and it raises the frozen-feature
caching batch in `model/train.py` from 8 to 128 to save time; this affects only speed.
After training it summarizes the six runs and plots balanced accuracy against the
decision threshold and reliability diagrams for each storm. Its outputs are in
`results/F_rerun/`.

**Outputs** of each run (in `benchmark/runs/`):

- `result_<run>.json`: configuration, training storms, split sizes, best epoch, threshold,
  and all test metrics
- `preds_<run>.csv`: one row per held-out unit with label, calibrated probability,
  prediction, and `r_i`
- `ckpt_<run>.pt`: model weights (not included in this repository)

Each run takes roughly 10-20 minutes on an NVIDIA A100 for C0/C1.

**Inference / GIS export.**

```bash
python model/export_gis.py --run C1_resnet50_laura_200m_final
```

writes `benchmark/gis/predicted_<run>.gpkg` with predicted units, merged predicted
segments, and false-positive / false-negative units.

---

## Configuration and random seeds

All design constants are in `model/config.py`; `config.freeze_hash()` returns `92c1ff3af2d3`
for the reported configuration and is written into every result file. Key values:

| Setting | Value |
|---|---|
| Unit length | 200 m |
| Positive threshold on `r_i` | 0.30 |
| Negative exclusion distance | 200 m |
| Crop size | 224 x 224 px, 40 m padding |
| Max views per bag | 6 |
| Spatial block / validation share | 5 km / 25% |
| Train-validation buffer | 1.2 km |
| Optimizer | AdamW, lr 3e-4, weight decay 1e-4 |
| Epochs / batch / patience | 10 / 2 units / 6 |
| Seed | 1337 |
| Head | Linear(in, 256) - ReLU - Dropout(0.3) - Linear(256, 1) |

The seed fixes NumPy and PyTorch random state, but cuDNN kernels are not forced to be
deterministic, and results differ across hardware and library versions (see below).

---

## Expected results

Saved metrics for every run are in `results/all_run_metrics.csv`; per-storm comparisons are
in `results/cross_storm_ablations.csv`. Balanced accuracy on the held-out storms
(the all-positive baseline scores 0.500):

| Held-out storm | C0 | C1 | F0 | F1 | Test negatives |
|---|---:|---:|---:|---:|---:|
| Florence | 0.500 | 0.500 | 0.500 | 0.500 | 109 |
| Ian | 0.489 | 0.511 | 0.630 | 0.582 | 5 |
| Laura | 0.594 | 0.456 | 0.531 | 0.538 | 11 |

On Florence every model predicts every unit positive. No model reliably separates overwash
from non-overwash units on unseen storms, and **rerunning the same code with the same seed
on different hardware changes results by more than the differences between models**
(for example, C0 on Ian: 0.489 in the saved run, 0.170 in the Colab rerun). Treat
single-run differences between models as inconclusive.

**Reruns.** The same code and splits were rerun to measure reproducibility; the report
compares these runs directly.

| Held-out storm | C0 / C1 saved | C0 / C1 Colab rerun | F0 / F1 saved | F0 / F1 rerun |
|---|---:|---:|---:|---:|
| Florence | 0.500 / 0.500 | 0.500 / 0.500 | 0.500 / 0.500 | 0.500 / 0.500 |
| Ian | 0.489 / 0.511 | 0.170 / 0.504 | 0.630 / 0.582 | 0.630 / 0.582 |
| Laura | 0.594 / 0.456 | 0.599 / 0.501 | 0.531 / 0.538 | 0.596 / 0.539 |

Sources: `results/all_run_metrics.csv` (saved), `results/C_rerun_colab/C_results.csv`,
and `results/F_rerun/F_results.csv`. `results/F_rerun/threshold_*.png` show that, on Laura, some thresholds
would have reached about 0.72 balanced accuracy, compared with 0.54-0.60 at the
threshold chosen on validation. This was checked after the fact on the test storm and was
not used to select any model.

---

## Credits and licenses

- **ResNet-50**: He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016.
  ImageNet weights via torchvision (BSD-3-Clause), https://github.com/pytorch/vision
- **DINOv2**: Oquab et al., *DINOv2: Learning Robust Visual Features without Supervision*,
  TMLR 2024. Loaded with `torch.hub` from https://github.com/facebookresearch/dinov2
  (Apache-2.0).
- **Gated attention MIL**: Ilse et al., *Attention-based Deep Multiple Instance Learning*,
  ICML 2018 (reimplemented in `model/models.py`).
- **Siamese change detection**: Daudt et al., ICIP 2018 (design inspiration for C1).
- **Data**: USGS Storm-Induced Overwash Extent (CC0); NOAA NGS Emergency Response Imagery.

All code in `model/` and `notebooks/` was written by the team; pretrained backbones are
used unmodified.

**Changes after the reported runs** (neither affects the configuration hash or any saved
result):

- `model/models.py` previously fell back silently to an *untrained* ResNet if the ImageNet
  weights failed to download. It now raises an error instead, so a failed download cannot
  produce misleading numbers.
- `model/selftest.py` now also writes the synthetic `units_200m.csv` that the 1.2 km
  train/validation buffer in `datasets.py` reads; before this, the self-test crashed.
  All four models pass the self-test.
