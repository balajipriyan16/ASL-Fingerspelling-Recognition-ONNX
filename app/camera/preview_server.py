"""Lightweight localhost MJPEG + JSON state/action HTTP server for lag-free browser UI."""

from __future__ import annotations

import json
import socket
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from app.camera.frame_buffer import RecognitionSnapshot


class _QuietThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class PreviewStreamServer:
    """Serves live camera JPEGs and lightweight state/action endpoints over loopback HTTP.

    By serving video via MJPEG and live HUD metrics/actions over tiny JSON calls,
    the Streamlit ScriptRunner executes zero background fragment reruns while signing.
    """

    def __init__(
        self,
        snapshot_provider: Callable[[], RecognitionSnapshot],
        state_provider: Callable[[], dict] | None = None,
        action_handler: Callable[[str, dict], dict] | None = None,
    ) -> None:
        self._snapshot_provider = snapshot_provider
        self._state_provider = state_provider
        self._action_handler = action_handler
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._server: _QuietThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._port: int | None = None

    @property
    def base_url(self) -> str | None:
        with self._lock:
            return f"http://127.0.0.1:{self._port}" if self._port else None

    @property
    def stream_url(self) -> str | None:
        with self._lock:
            return f"http://127.0.0.1:{self._port}/stream.mjpg" if self._port else None

    @property
    def frame_url(self) -> str | None:
        with self._lock:
            return f"http://127.0.0.1:{self._port}/frame.jpg" if self._port else None

    def start(self) -> str:
        with self._lock:
            if self._server is not None and self._port is not None:
                return f"http://127.0.0.1:{self._port}/stream.mjpg"

            self._stop_event.clear()
            parent = self

            class _Handler(BaseHTTPRequestHandler):
                protocol_version = "HTTP/1.1"

                def setup(self) -> None:
                    super().setup()
                    try:
                        # Prevent Nagle + Delayed-ACK 40-200 ms stalls on Windows loopback
                        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                        self.connection.settimeout(3.0)
                    except OSError:
                        pass

                def log_message(self, format: str, *args) -> None:  # noqa: A002
                    return

                def _send_cors_headers(self) -> None:
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                    self.send_header("Access-Control-Allow-Headers", "Content-Type")

                def _send_bytes(
                    self,
                    status: int,
                    content_type: str,
                    body: bytes,
                    *,
                    close: bool = True,
                ) -> None:
                    self.send_response(status)
                    self._send_cors_headers()
                    self.send_header("Content-Type", content_type)
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                    if close:
                        self.send_header("Connection", "close")
                    self.end_headers()
                    if body:
                        self.wfile.write(body)
                    self.wfile.flush()

                def do_OPTIONS(self) -> None:  # noqa: N802
                    self._send_bytes(204, "text/plain", b"")

                def do_GET(self) -> None:  # noqa: N802
                    path = self.path.split("?", 1)[0]
                    if path == "/health":
                        self._send_bytes(200, "text/plain", b"ok")
                        return

                    if path == "/state.json":
                        payload = (
                            parent._state_provider()
                            if parent._state_provider is not None
                            else {"worker_status": parent._snapshot_provider().worker_status}
                        )
                        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
                        self._send_bytes(200, "application/json", body)
                        return

                    if path == "/frame.jpg":
                        snap = parent._snapshot_provider()
                        jpg = snap.preview_jpeg
                        if not jpg:
                            self._send_bytes(204, "image/jpeg", b"")
                            return
                        self._send_bytes(200, "image/jpeg", jpg)
                        return

                    if path == "/stream.mjpg":
                        self.send_response(200)
                        self._send_cors_headers()
                        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                        self.send_header("Pragma", "no-cache")
                        self.send_header("Connection", "close")
                        self.end_headers()

                        last_ts = -1.0
                        try:
                            while not parent._stop_event.is_set():
                                snap = parent._snapshot_provider()
                                if snap.worker_status in {"STOPPED", "ERROR"}:
                                    break
                                jpg = snap.preview_jpeg
                                if jpg is not None and snap.timestamp_ms != last_ts:
                                    last_ts = snap.timestamp_ms
                                    frame_blob = (
                                        b"--frame\r\n"
                                        b"Content-Type: image/jpeg\r\n"
                                        + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                                        + jpg
                                        + b"\r\n"
                                    )
                                    self.wfile.write(frame_blob)
                                    self.wfile.flush()
                                    time.sleep(0.010)
                                else:
                                    time.sleep(0.015)
                        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                            return
                        return

                    self._send_bytes(404, "text/plain", b"not found")

                def do_POST(self) -> None:  # noqa: N802
                    path = self.path.split("?", 1)[0]
                    if path != "/action" or parent._action_handler is None:
                        self._send_bytes(404, "text/plain", b"not found")
                        return
                    try:
                        length = int(self.headers.get("Content-Length", "0") or "0")
                    except ValueError:
                        length = 0
                    raw = self.rfile.read(min(max(length, 0), 16_384)) if length > 0 else b"{}"
                    try:
                        data = json.loads(raw.decode("utf-8")) if raw else {}
                    except Exception:
                        data = {}
                    action = str(data.get("action", "")).strip()
                    result = parent._action_handler(action, data)
                    body = json.dumps(result, separators=(",", ":")).encode("utf-8")
                    self._send_bytes(200, "application/json", body)

            srv = _QuietThreadingHTTPServer(("127.0.0.1", 0), _Handler)
            self._server = srv
            self._port = int(srv.server_address[1])
            self._thread = threading.Thread(
                target=srv.serve_forever,
                kwargs={"poll_interval": 0.2},
                name="asl-preview-http",
                daemon=True,
            )
            self._thread.start()
            return f"http://127.0.0.1:{self._port}/stream.mjpg"

    def stop(self) -> None:
        self._stop_event.set()
        with self._lock:
            srv = self._server
            thr = self._thread
            self._server = None
            self._thread = None
            self._port = None
        if srv is not None:
            try:
                srv.shutdown()
            except Exception:
                pass
            try:
                srv.server_close()
            except Exception:
                pass
        if thr is not None and thr.is_alive():
            thr.join(timeout=1.0)
