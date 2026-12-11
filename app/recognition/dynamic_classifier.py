"""ONNX Runtime CPU classifier for dynamic ASL letters (J, Z, and optional NONE rejection)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from app.recognition.static_classifier import ClassificationResult, softmax


class DynamicONNXClassifier:
    """CPU-only ONNX Runtime wrapper for dynamic_classifier.onnx (GRU)."""

    def __init__(
        self,
        onnx_path: Path | str,
        labels: list[str],
        sequence_length: int = 25,
        feature_dim: int = 90,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.is_file():
            raise FileNotFoundError(f"Dynamic ONNX model not found: {self.onnx_path}")
        if not {"J", "Z"}.issubset(set(labels)):
            raise ValueError(f"Expected dynamic labels containing ['J', 'Z'], got {labels}.")
        self.labels = list(labels)
        self.sequence_length = int(sequence_length)
        self.feature_dim = int(feature_dim)

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 2
        self._session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_name = self._session.get_inputs()[0].name
        self._output_name = self._session.get_outputs()[0].name

    def predict(self, sequence_features: np.ndarray) -> ClassificationResult:
        arr = np.asarray(sequence_features, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr.reshape(1, arr.shape[0], arr.shape[1])
        expected = (1, self.sequence_length, self.feature_dim)
        if arr.shape != expected:
            raise ValueError(f"DynamicONNXClassifier expected shape {expected}, got {arr.shape}.")
        if not np.all(np.isfinite(arr)):
            raise ValueError("DynamicONNXClassifier received non-finite sequence values.")

        t0 = time.perf_counter()
        logits = self._session.run([self._output_name], {self._input_name: arr})[0][0]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        probs = softmax(logits)
        best_idx = int(np.argmax(probs))
        return ClassificationResult(
            label=self.labels[best_idx],
            confidence=float(probs[best_idx]),
            probabilities={lbl: float(p) for lbl, p in zip(self.labels, probs, strict=True)},
            inference_ms=elapsed_ms,
            source="dynamic",
        )
