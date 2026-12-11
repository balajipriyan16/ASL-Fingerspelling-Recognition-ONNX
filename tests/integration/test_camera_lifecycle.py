"""Integration tests for CameraManager singleton lifecycle and worker resource cleanup (mocked camera)."""

from __future__ import annotations

import time

import numpy as np

from app.camera.camera_manager import CameraManager, get_camera_manager


class _MockVideoCapture:
    """Deterministic fake cv2.VideoCapture for testing thread lifecycle without webcam hardware."""

    def __init__(self, device_index: int) -> None:
        self.device_index = device_index
        self.opened = True
        self.released = False
        self.frame_calls = 0

    def isOpened(self) -> bool:
        return self.opened and not self.released

    def set(self, prop: int, value: float) -> bool:
        return True

    def read(self) -> tuple[bool, np.ndarray]:
        self.frame_calls += 1
        time.sleep(0.01)
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        return True, frame

    def release(self) -> None:
        self.released = True
        self.opened = False


def test_singleton_manager_returns_same_instance() -> None:
    m1 = get_camera_manager()
    m2 = get_camera_manager()
    assert m1 is m2


def test_mocked_camera_worker_start_stop_and_release() -> None:
    manager = CameraManager()
    assert manager.assets is not None

    created_caps: list[_MockVideoCapture] = []

    def _factory(idx: int) -> _MockVideoCapture:
        cap = _MockVideoCapture(idx)
        created_caps.append(cap)
        return cap

    ok, _ = manager.start_camera(recognition_enabled=True, capture_factory=_factory)
    assert ok is True
    assert manager.is_running() is True

    # Calling start_camera again (simulating Streamlit rerun) must NOT create a second camera handle
    ok2, _ = manager.start_camera(recognition_enabled=True, capture_factory=_factory)
    assert ok2 is True

    # Wait briefly for worker initialization, MediaPipe load, and first frame capture
    deadline = time.time() + 6.0
    snap = manager.get_snapshot()
    while snap.worker_status != "RUNNING" and time.time() < deadline:
        time.sleep(0.05)
        snap = manager.get_snapshot()

    assert snap.worker_status == "RUNNING"
    assert len(created_caps) == 1
    assert snap.frame_rgb is not None
    assert created_caps[0].frame_calls >= 1

    # Loopback MJPEG preview server streams JPEG frames without Streamlit DOM reruns
    stream_url = manager.preview_stream_url
    assert stream_url is not None and stream_url.endswith("/stream.mjpg")
    import urllib.request

    frame_url = stream_url.replace("/stream.mjpg", "/frame.jpg")
    with urllib.request.urlopen(frame_url, timeout=3.0) as resp:
        assert resp.status == 200
        jpg_data = resp.read()
        assert jpg_data.startswith(b"\xff\xd8")

    with urllib.request.urlopen(stream_url, timeout=3.0) as mjpg_resp:
        assert mjpg_resp.status == 200
        chunk = mjpg_resp.read(256)
        assert b"--frame" in chunk and b"image/jpeg" in chunk

    import json

    state_url = stream_url.replace("/stream.mjpg", "/state.json")
    with urllib.request.urlopen(state_url, timeout=3.0) as state_resp:
        assert state_resp.status == 200
        st_payload = json.loads(state_resp.read().decode("utf-8"))
        assert st_payload["worker_status"] == "RUNNING"

    manager.text_manager.append_letter("H", 1)
    action_url = stream_url.replace("/stream.mjpg", "/action")
    req = urllib.request.Request(
        action_url,
        data=json.dumps({"action": "space"}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=3.0) as act_resp:
        assert act_resp.status == 200
        act_payload = json.loads(act_resp.read().decode("utf-8"))
        assert act_payload["raw_text"] == "H "

    # Shutdown releases OpenCV capture handle and preview HTTP server cleanly
    manager.stop_camera()
    assert manager.is_running() is False
    assert manager.preview_stream_url is None
    assert created_caps[0].released is True
    assert manager.get_snapshot().worker_status == "STOPPED"
