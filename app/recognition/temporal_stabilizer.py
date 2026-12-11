"""Temporal label stabilization and pose-transition distance utilities."""

from __future__ import annotations

from collections import Counter, deque

import numpy as np


def normalized_feature_distance(feat_a: np.ndarray, feat_b: np.ndarray) -> float:
    """Compute cosine distance in [0, 2] between two feature vectors."""
    a = np.asarray(feat_a, dtype=np.float32)
    b = np.asarray(feat_b, dtype=np.float32)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-6 or nb < 1e-6:
        return 1.0
    cos_sim = float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))
    return 1.0 - cos_sim


class ProbabilitySmoother:
    """Smooths per-class probability distributions across consecutive frames."""

    def __init__(self, alpha: float = 0.55) -> None:
        self.alpha = float(alpha)
        self._ema: dict[str, float] | None = None

    def reset(self) -> None:
        self._ema = None

    def update(self, probs: dict[str, float]) -> tuple[str, float, dict[str, float]]:
        if self._ema is None or set(self._ema.keys()) != set(probs.keys()):
            self._ema = dict(probs)
        else:
            a = self.alpha
            self._ema = {k: a * probs[k] + (1.0 - a) * self._ema[k] for k in probs}
        best_lbl = max(self._ema, key=self._ema.__getitem__)
        return best_lbl, float(self._ema[best_lbl]), dict(self._ema)


class TemporalStabilizer:
    """Tracks recent candidate labels over a configurable stability window."""

    def __init__(self, window_frames: int = 12, min_agreement_ratio: float = 0.65) -> None:
        self.window_frames = max(1, int(window_frames))
        self.min_agreement_ratio = float(min_agreement_ratio)
        self._labels: deque[str | None] = deque(maxlen=self.window_frames)

    def reset(self) -> None:
        self._labels.clear()

    def push(self, label: str | None) -> tuple[str | None, float]:
        """Add current frame label (or None if uncertain) and return stable majority label + ratio."""
        self._labels.append(label)
        valid = [lbl for lbl in self._labels if lbl is not None]
        if not valid:
            return None, 0.0
        top_lbl, top_cnt = Counter(valid).most_common(1)[0]
        ratio = top_cnt / len(self._labels)
        if ratio >= self.min_agreement_ratio and len(self._labels) >= min(4, self.window_frames):
            return top_lbl, ratio
        return None, ratio
