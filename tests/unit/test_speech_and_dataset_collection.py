"""Unit tests for async SpeechWorker and dataset collection/review/export modules."""

from __future__ import annotations

import time
import zipfile
from pathlib import Path

import numpy as np
import pytest

from app.dataset_collection.dataset_exporter import export_custom_dataset
from app.dataset_collection.dynamic_recorder import DynamicSequenceRecorder
from app.dataset_collection.sample_review import SampleReviewStore
from app.dataset_collection.static_recorder import StaticSampleRecorder
from app.speech.speech_worker import SpeechWorker
from app.speech.tts_engine import OfflineTTSEngine, VoiceInfo


class _FakeTTSEngine(OfflineTTSEngine):
    def __init__(self, delay: float = 0.05, fail: bool = False) -> None:
        super().__init__()
        self.delay = delay
        self.fail = fail
        self.spoken: list[str] = []

    def list_voices(self) -> list[VoiceInfo]:
        return [VoiceInfo(voice_id="v1", name="MockVoice", languages=("en-US",))]

    def speak_blocking(self, text: str, voice_id: str = "", rate_wpm: int = 175, volume: float = 1.0):
        time.sleep(self.delay)
        if self.fail:
            return False, "Mock TTS failure"
        self.spoken.append(text)
        return True, None


def _sample_hand(shift: float = 0.0) -> np.ndarray:
    pts = np.zeros((21, 3), dtype=np.float32)
    pts[5] = [-0.05, -0.15, 0.0]
    pts[9] = [0.0, -0.2, 0.0]
    pts[17] = [0.06, -0.15, 0.0]
    for i in range(1, 21):
        if i not in {5, 9, 17}:
            pts[i] = [0.01 * i + shift, -0.02 * i, 0.0]
    pts += 0.5
    pts[0] = [0.5, 0.5, 0.0]
    return pts


def test_speech_worker_async_non_blocking_and_error_handling() -> None:
    engine = _FakeTTSEngine(delay=0.15, fail=False)
    worker = SpeechWorker(engine=engine)
    try:
        t0 = time.perf_counter()
        ok, _ = worker.speak_async("HELLO WORLD")
        elapsed = time.perf_counter() - t0
        assert ok is True
        assert elapsed < 0.05  # strictly non-blocking

        time.sleep(0.05)
        # Overlapping request while speaking should be skipped cleanly
        ok2, _ = worker.speak_async("SECOND")
        assert ok2 is False

        time.sleep(0.2)
        assert engine.spoken == ["HELLO WORLD"]
    finally:
        worker.stop()

    # Engine failure handled gracefully without crashing
    fail_worker = SpeechWorker(engine=_FakeTTSEngine(delay=0.01, fail=True))
    try:
        fail_worker.speak_async("TEST")
        time.sleep(0.08)
        st = fail_worker.status()
        assert st.last_error == "Mock TTS failure"
    finally:
        fail_worker.stop()


def test_static_dynamic_recorders_review_and_export(tmp_path: Path) -> None:
    ds_root = tmp_path / "custom_ds"
    static_rec = StaticSampleRecorder(dataset_root=ds_root)
    hand1 = _sample_hand(shift=0.0)
    saved_s = static_rec.capture_sample("A", hand1, "Right", session_id="sess1")
    assert saved_s.file_path.is_file()

    # Duplicate nearly identical frame rejected when enforce_novelty=True
    with pytest.raises(ValueError, match="nearly identical"):
        static_rec.capture_sample("A", hand1, "Right", session_id="sess1")

    # Different pose succeeds
    hand2 = _sample_hand(shift=0.03)
    saved_s2 = static_rec.capture_sample("A", hand2, "Right", session_id="sess1")

    # Dynamic recorder rejects short/incomplete sequences
    dyn_rec = DynamicSequenceRecorder(dataset_root=ds_root, min_valid_frames=8, max_missing_ratio=0.35)
    dyn_rec.start("J", "Right", "sess1")
    for k in range(4):
        dyn_rec.push_frame(_sample_hand(shift=0.005 * k), k * 40.0)
    with pytest.raises(ValueError, match="Incomplete dynamic sequence"):
        dyn_rec.stop_and_save()

    # Dynamic recorder rejects excessive tracking loss
    dyn_rec.start("J", "Right", "sess1")
    for k in range(10):
        dyn_rec.push_frame(_sample_hand(shift=0.005 * k), k * 40.0)
    for k in range(10, 20):
        dyn_rec.push_frame(None, k * 40.0)
    with pytest.raises(ValueError, match="tracking loss"):
        dyn_rec.stop_and_save()

    # Valid dynamic sequence succeeds
    dyn_rec.start("Z", "Right", "sess1")
    for k in range(14):
        dyn_rec.push_frame(_sample_hand(shift=0.004 * k), k * 40.0)
    saved_d = dyn_rec.stop_and_save()
    assert saved_d.file_path.is_file()

    # Review & Export
    store = SampleReviewStore(dataset_root=ds_root)
    assert store.class_counts() == {"A": 2, "Z": 1}
    assert store.set_status(saved_s.sample_id, "accepted") is True
    assert store.set_status(saved_s2.sample_id, "rejected") is True
    assert store.set_status(saved_d.sample_id, "accepted") is True
    assert store.class_counts(include_rejected=False) == {"A": 1, "Z": 1}

    exp = export_custom_dataset(dataset_root=ds_root, include_pending=False)
    assert exp.static_count == 1
    assert exp.dynamic_count == 1
    assert exp.zip_path.is_file()
    with zipfile.ZipFile(exp.zip_path, "r") as zf:
        names = set(zf.namelist())
        assert {"custom_manifest.json", "custom_static.npz", "custom_dynamic.npz", "recording_sessions.csv"} <= names
