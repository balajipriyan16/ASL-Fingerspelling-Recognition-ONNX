# WSL2 Training & ONNX Export Guide

## 1. Set Up WSL2 Environment
From WSL2 Ubuntu inside the project root:

```bash
bash scripts/setup_wsl.sh
```

This creates `.venv-train`, verifies `nvidia-smi` / PyTorch CUDA availability (with automatic CPU fallback), and installs `requirements-training.txt`.

## 2. Prepared Datasets
Processed datasets are stored under:
- `dataset/processed/static_landmarks/` (`train.npz`, `val.npz`, `test.npz`, `controlled_eval.npz`, `metadata.json`)
- `dataset/processed/dynamic_sequences/` (`train.npz`, `val.npz`, `test.npz`, `metadata.json`)
- `dataset/metadata/dataset_manifest.json`

## 3. Train Models (Do Not Tune Thresholds on Held-Out Test)
```bash
bash scripts/train_static.sh
bash scripts/train_dynamic.sh
```

Checkpoints and training curves are saved under:
- `training/checkpoints/static/best_static_mlp.pt`
- `training/checkpoints/dynamic/best_dynamic_gru.pt`

## 4. Evaluate on Validation & Held-Out Splits
```bash
bash scripts/evaluate_models.sh
```

Generates precision/recall/F1 metrics and confusion matrices under `training/evaluation/reports/`.

## 5. Export to ONNX & Verify Numerical Parity
```bash
bash scripts/export_models.sh
```

This exports:
- `models/static_classifier.onnx`
- `models/dynamic_classifier.onnx`
- `models/model_manifest.json`, `models/model_config.json`, `models/feature_config.json`, `models/labels.json`

Previous production `.onnx` files are backed up under `models/rollback_backup/` before replacement.
