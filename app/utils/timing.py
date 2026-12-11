"""Cross-platform timing helpers for low-jitter real-time video loops."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from contextlib import contextmanager


@contextmanager
def high_resolution_timer(period_ms: int = 1) -> Iterator[None]:
    """Request 1 ms multimedia timer granularity on Windows so waitKey/sleep avoid 15.6 ms stalls."""
    winmm = None
    active = False
    if sys.platform == "win32":
        try:
            import ctypes

            winmm = ctypes.WinDLL("winmm")
            if winmm.timeBeginPeriod(int(period_ms)) == 0:
                active = True
        except Exception:
            winmm = None
            active = False
    try:
        yield
    finally:
        if active and winmm is not None:
            try:
                winmm.timeEndPeriod(int(period_ms))
            except Exception:
                pass
