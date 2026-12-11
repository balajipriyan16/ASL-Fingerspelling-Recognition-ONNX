# Models Directory

Place exported deployment artifacts here after training and validation in WSL2:

- `static_classifier.onnx` — Exported PyTorch MLP (24 static letters: A–I, K–Y)
- `dynamic_classifier.onnx` — Exported PyTorch GRU (2 dynamic letters: J, Z)
- `hand_landmarker.task` — Official MediaPipe Hand Landmarker Tasks asset
- `labels.json` — Label mapping matching the exported models
- `model_config.json` — Architecture & threshold metadata
- `feature_config.json` — Feature pipeline schema matching training
- `model_manifest.json` — Version, checksums, metrics, and runtime compatibility manifest

The runtime checks `model_manifest.json` and `feature_config.json` at startup and refuses to run with mismatched feature versions or missing required assets.
