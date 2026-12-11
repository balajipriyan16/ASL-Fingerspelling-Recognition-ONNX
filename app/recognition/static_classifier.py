"""ONNX Runtime CPU classifier for the 24 static ASL letters (A-I, K-Y)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return (exps / np.sum(exps)).astype(np.float32)


@dataclass(frozen=True)
class ClassificationResult:
    """Inference prediction with calibrated probabilities and latency."""

    label: str
    confidence: float
    probabilities: dict[str, float]
    inference_ms: float
    source: str  # 'static' or 'dynamic'


class StaticONNXClassifier:
    """CPU-only ONNX Runtime wrapper for static_classifier.onnx."""

    def __init__(self, onnx_path: Path | str, labels: list[str]) -> None:
        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.is_file():
            raise FileNotFoundError(f"Static ONNX model not found: {self.onnx_path}")
        if len(labels) != 24:
            raise ValueError(f"Expected 24 static labels, got {len(labels)}.")
        self.labels = list(labels)

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 2
        self._session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_name = self._session.get_inputs()[0].name
        self._output_name = self._session.get_outputs()[0].name
        expected_shape = self._session.get_inputs()[0].shape
        self.expected_dim = int(expected_shape[1]) if len(expected_shape) >= 2 and isinstance(expected_shape[1], int) else 97

    def predict(self, features: np.ndarray) -> ClassificationResult:
        arr = np.asarray(features, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2 or arr.shape != (1, self.expected_dim):
            raise ValueError(
                f"StaticONNXClassifier expected shape (1, {self.expected_dim}), got {arr.shape}."
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("StaticONNXClassifier received non-finite feature values.")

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
            source="static",
        )
