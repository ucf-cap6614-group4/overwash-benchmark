This is the original weak-label training cohort used in the completed model comparison. Extract the whole ZIP before opening or training.

benchmark/crops contains 13288 original 224x224 RGB NumPy image arrays. benchmark/units/bags_200m.csv links every PRE/POST view to its unit and label via a relative crop_path. analysis_manifest.csv lists fold and split membership, so a crop can occur in several folds. results contains the saved split lists, metrics and per-unit predictions. Read results/all_run_metrics.csv for the corrected geographic metrics.

Veronica: C0/C1 ResNet-50. Abdulkadir: F0/F1 pretrained DINOv2. Results analysis requires no retraining. For training, use Python with numpy, pandas, scipy, scikit-learn, torch and torchvision; install a compatible PyTorch build for your machine. The pretrained backbones require network access or a local cache. With the working directory set to the extracted Model_Data folder and OVERWASH_BENCH unset, examples:
python model/train.py --model C0 --test-storm laura --backbone resnet50 --epochs 10 --batch 2
python model/train.py --model F0 --test-storm laura --backbone dinov2_vits14 --epochs 10 --batch 2
Compare against provided split files. Model checkpoints and pretrained weight caches are excluded. The newer shoreline review imagery has a different unit geometry and remains separate.
