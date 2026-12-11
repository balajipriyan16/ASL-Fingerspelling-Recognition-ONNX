"""Process-wide singleton lifecycle manager preventing duplicate camera workers across Streamlit reruns."""

from __future__ import annotations

import atexit
import threading
from collections.abc import Callable

import cv2

from app.camera.camera_worker import CameraRecognitionWorker
from app.camera.frame_buffer import RecognitionSnapshot, empty_snapshot
from app.camera.preview_server import PreviewStreamServer
from app.services.config_manager import AppConfig, load_app_config, resolve_app_path
from app.services.logging_manager import get_logger
from app.services.model_manager import ModelAssets, validate_and_load_model_assets
from app.speech.speech_worker import get_speech_worker
from app.text_builder.nlp_aligner import OfflineNLPAligner
from app.text_builder.text_manager import TextManager

logger = get_logger("camera_manager")


class CameraManager:
    """Singleton coordinator owning at most one CameraRecognitionWorker instance."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._worker: CameraRecognitionWorker | None = None
        self._preview_server: PreviewStreamServer | None = None
        self._config, self._config_warnings = load_app_config()
        self._assets: ModelAssets | None = None
        self._model_error: str | None = None
        self._nlp_generation = 0

        # Start UI immediately without blocking 2+ sec on SymSpell dictionary parse
        self.text_manager = TextManager(nlp_aligner=None)
        self.reload_models()
        self._start_async_nlp_init(self._config, generation=0)

    def _start_async_nlp_init(self, cfg: AppConfig, generation: int) -> None:
        if not cfg.nlp_alignment.enabled or cfg.nlp_alignment.mode == "off":
            return

        def _worker() -> None:
            nlp = self._build_nlp(cfg)
            with self._lock:
                if self._nlp_generation == generation:
                    self.text_manager.set_nlp_aligner(nlp)

        threading.Thread(target=_worker, name="asl-mgr-nlp-init", daemon=True).start()

    @staticmethod
    def _build_nlp(cfg: AppConfig) -> OfflineNLPAligner | None:
        if not cfg.nlp_alignment.enabled or cfg.nlp_alignment.mode == "off":
            return None
        return OfflineNLPAligner(
            mode=cfg.nlp_alignment.mode,
            max_edit_distance=cfg.nlp_alignment.max_edit_distance,
            asl_confusion_aware=cfg.nlp_alignment.asl_confusion_aware,
            preserve_proper_nouns=cfg.nlp_alignment.preserve_proper_nouns,
            use_online_nlp=cfg.nlp_alignment.use_online_nlp,
        )

    @property
    def config(self) -> AppConfig:
        with self._lock:
            return self._config

    @property
    def config_warnings(self) -> list[str]:
        with self._lock:
            return list(self._config_warnings)

    @property
    def assets(self) -> ModelAssets | None:
        with self._lock:
            return self._assets

    @property
    def model_error(self) -> str | None:
        with self._lock:
            return self._model_error

    def reload_models(self) -> bool:
        with self._lock:
            models_dir = resolve_app_path(self._config.paths.models_dir)
            try:
                self._assets = validate_and_load_model_assets(models_dir)
                self._model_error = None
                logger.info(
                    "Loaded ONNX models v%s (feature_pipeline=%s).",
                    self._assets.model_version,
                    self._assets.feature_pipeline_version,
                )
                return True
            except Exception as exc:
                self._assets = None
                self._model_error = str(exc)
                logger.error("Model validation failed: %s", exc)
                return False

    def apply_config(self, new_config: AppConfig) -> None:
        with self._lock:
            restart_needed = (
                self._worker is not None
                and self._worker.is_running()
                and new_config.camera.device_index != self._config.camera.device_index
            )
            self._config = new_config
            self._nlp_generation += 1
            gen = self._nlp_generation
            if not new_config.nlp_alignment.enabled or new_config.nlp_alignment.mode == "off":
                self.text_manager.set_nlp_aligner(None)
            else:
                self._start_async_nlp_init(new_config, generation=gen)
            if self._worker is not None:
                self._worker.update_config(new_config)
            if restart_needed:
                self.stop_camera()
                self.start_camera()

    def start_camera(
        self,
        recognition_enabled: bool = True,
        capture_factory: Callable[[int], cv2.VideoCapture] | None = None,
    ) -> tuple[bool, str]:
        with self._lock:
            if self._assets is None and not self.reload_models():
                return False, self._model_error or "Models not loaded."

            if self._worker is not None and self._worker.is_running():
                self._worker.set_recognition_enabled(recognition_enabled)
                return True, "Camera worker already running."

            assert self._assets is not None
            self._worker = CameraRecognitionWorker(
                config=self._config,
                assets=self._assets,
                text_manager=self.text_manager,
                capture_factory=capture_factory,
            )
            self._worker.set_recognition_enabled(recognition_enabled)
            self._worker.start()
            if self._preview_server is None:
                self._preview_server = PreviewStreamServer(
                    self.get_snapshot,
                    state_provider=self._build_live_state_payload,
                    action_handler=self._handle_live_action,
                )
            self._preview_server.start()
            return True, "Camera started."

    def _build_live_state_payload(self) -> dict:
        snap = self.get_snapshot()
        tsnap = self.text_manager.snapshot()
        cfg = self.config
        last = tsnap.last_word_alignment
        speech_status = get_speech_worker().status()
        return {
            "worker_status": snap.worker_status,
            "worker_error": snap.worker_error,
            "tracking_status": snap.tracking_status,
            "signing_hand": cfg.hand_tracking.signing_hand,
            "candidate_label": snap.candidate_label,
            "confidence": round(float(snap.confidence), 3),
            "num_hands_detected": int(snap.num_hands_detected),
            "commitment_state": snap.commitment_state,
            "dwell_progress": round(float(snap.dwell_progress), 3),
            "status_message": snap.status_message,
            "fps": round(float(snap.fps), 1),
            "landmark_ms": round(float(snap.landmark_ms), 1),
            "feature_ms": round(float(snap.feature_ms), 2),
            "inference_ms": round(float(snap.inference_ms), 2),
            "e2e_ms": round(float(snap.e2e_ms), 1),
            "raw_text": tsnap.raw_text,
            "display_text": tsnap.display_text,
            "nlp_mode": cfg.nlp_alignment.mode if cfg.nlp_alignment.enabled else "off",
            "nlp_status": last.status if last else "empty",
            "nlp_word": last.raw_word if last else "",
            "nlp_suggestions": list(last.suggestions) if last else [],
            "is_speaking": bool(speech_status.is_speaking),
            "speech_error": speech_status.last_error or "",
        }

    def _handle_live_action(self, action: str, data: dict) -> dict:
        if action == "space":
            self.text_manager.insert_space()
        elif action == "backspace":
            self.text_manager.backspace()
        elif action == "finish_word":
            self.text_manager.finish_word()
        elif action == "undo":
            self.text_manager.undo()
        elif action == "clear":
            self.text_manager.clear()
        elif action == "speak":
            txt = self.text_manager.snapshot().display_text.strip()
            if txt:
                scfg = self.config.speech
                get_speech_worker().speak_async(
                    txt,
                    voice_id=scfg.voice_id,
                    rate_wpm=scfg.rate_wpm,
                    volume=scfg.volume,
                )
        elif action == "use_suggestion":
            rep = str(data.get("word", "")).strip()
            if rep:
                self.text_manager.apply_suggestion_to_last_word(rep)
        elif action == "keep_name":
            word = str(data.get("word", "")).strip()
            existing_nlp = self.text_manager._nlp
            if word:
                if existing_nlp is None:
                    existing_nlp = self._build_nlp(self.config)
                if existing_nlp is not None:
                    existing_nlp.add_custom_word(word)
                    self.text_manager.set_nlp_aligner(existing_nlp)
        return self._build_live_state_payload()

    @property
    def preview_stream_url(self) -> str | None:
        with self._lock:
            if self._preview_server is None or not self.is_running():
                return None
            return self._preview_server.stream_url

    def set_recognition_enabled(self, enabled: bool) -> None:
        with self._lock:
            if self._worker is not None:
                self._worker.set_recognition_enabled(enabled)

    def stop_camera(self) -> None:
        with self._lock:
            if self._preview_server is not None:
                self._preview_server.stop()
                self._preview_server = None
            if self._worker is not None:
                self._worker.stop()
                self._worker = None

    def is_running(self) -> bool:
        with self._lock:
            return self._worker is not None and self._worker.is_running()

    def get_snapshot(self) -> RecognitionSnapshot:
        with self._lock:
            if self._worker is None:
                return empty_snapshot(worker_status="STOPPED")
            return self._worker.buffer.get_latest()


_MANAGER_LOCK = threading.Lock()
_SINGLETON_MANAGER: CameraManager | None = None


def get_camera_manager() -> CameraManager:
    global _SINGLETON_MANAGER
    with _MANAGER_LOCK:
        if _SINGLETON_MANAGER is None:
            _SINGLETON_MANAGER = CameraManager()
            atexit.register(_SINGLETON_MANAGER.stop_camera)
        return _SINGLETON_MANAGER
