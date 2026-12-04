#!/usr/bin/env bash
# Reproduces the reported runs. Run from the repository root with benchmark/crops/ in place.
set -euo pipefail
COMMON="--epochs 10 --batch 2"

for storm in florence ian laura; do
  python model/train.py --model C0 --test-storm "$storm" --backbone resnet50      $COMMON
  python model/train.py --model C1 --test-storm "$storm" --backbone resnet50      $COMMON
  python model/train.py --model F0 --test-storm "$storm" --backbone dinov2_vits14 $COMMON
  python model/train.py --model F1 --test-storm "$storm" --backbone dinov2_vits14 $COMMON
done

# Ablations on Laura
python model/train.py --model C1 --test-storm laura --backbone resnet50      $COMMON --no-difference --tag _no_difference
python model/train.py --model F0 --test-storm laura --backbone dinov2_vits14 $COMMON --no-difference --tag _no_difference
python model/train.py --model F1 --test-storm laura --backbone dinov2_vits14 $COMMON --no-difference --tag _no_difference
python model/train.py --model F1 --test-storm laura --backbone dinov2_vits14 $COMMON --max-views 2  --tag _bag2
python model/train.py --model F1 --test-storm laura --backbone dinov2_vits14 $COMMON --max-views 10 --tag _bag10
