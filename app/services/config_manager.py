"""Configuration loading, validation, and writable user-data path resolution."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "default_config.json"


class CameraConfig(BaseModel):
    device_index: int = Field(default=0, ge=0)
    frame_width: int = Field(default=640, ge=160, le=3840)
    frame_height: int = Field(default=480, ge=120, le=2160)
    target_fps: int = Field(default=30, ge=5, le=120)
    mirror_preview: bool = True


class HandTrackingConfig(BaseModel):
    signing_hand: Literal["Left", "Right", "Auto"] = "Right"
    max_num_hands: int = Field(default=2, ge=1, le=2)
    min_hand_detection_confidence: float = Field(default=0.50, ge=0.1, le=0.99)
    min_hand_presence_confidence: float = Field(default=0.50, ge=0.1, le=0.99)
    min_tracking_confidence: float = Field(default=0.45, ge=0.1, le=0.99)
    hand_loss_grace_ms: int = Field(default=500, ge=100, le=3000)
    invert_mediapipe_handedness_for_mirrored: bool = False


class RecognitionConfig(BaseModel):
    static_confidence_threshold: float = Field(default=0.68, ge=0.3, le=0.99)
    dynamic_confidence_threshold: float = Field(default=0.88, ge=0.3, le=0.99)
    dwell_duration_ms: int = Field(default=350, ge=120, le=3000)
    stability_window_frames: int = Field(default=6, ge=2, le=60)
    release_threshold: float = Field(default=0.35, ge=0.05, le=0.95)
    transition_cosine_threshold: float = Field(default=0.12, ge=0.05, le=0.95)
    dynamic_sequence_length: int = Field(default=25, ge=10, le=60)
    dynamic_motion_threshold: float = Field(default=0.075, ge=0.005, le=0.5)
    dynamic_cooldown_ms: int = Field(default=850, ge=100, le=5000)


class NLPAlignmentConfig(BaseModel):
    enabled: bool = True
    mode: Literal["off", "validate_and_suggest", "auto_align"] = "auto_align"
    max_edit_distance: int = Field(default=2, ge=1, le=3)
    asl_confusion_aware: bool = True
    preserve_proper_nouns: bool = True
    use_online_nlp: bool = True


class SpeechConfig(BaseModel):
    enabled: bool = True
    voice_id: str = ""
    rate_wpm: int = Field(default=175, ge=80, le=350)
    volume: float = Field(default=1.0, ge=0.0, le=1.0)


class PathsConfig(BaseModel):
    models_dir: str = "models"
    user_data_subdir: str = "ASLFingerspelling"


class AppConfig(BaseModel):
    config_version: str = "1.0.0"
    camera: CameraConfig = Field(default_factory=CameraConfig)
    hand_tracking: HandTrackingConfig = Field(default_factory=HandTrackingConfig)
    recognition: RecognitionConfig = Field(default_factory=RecognitionConfig)
    nlp_alignment: NLPAlignmentConfig = Field(default_factory=NLPAlignmentConfig)
    speech: SpeechConfig = Field(default_factory=SpeechConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)


def get_user_data_dir(subdir: str = "ASLFingerspelling") -> Path:
    """Return a writable user-data directory outside protected installation folders."""
    import tempfile

    candidates: list[Path] = []
    override_dir = os.environ.get("ASL_USER_DATA_DIR")
    if override_dir:
        candidates.append(Path(override_dir))

    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        candidates.append(Path(local_app_data) / subdir)
    else:
        candidates.append(Path.home() / ".local" / "share" / subdir)

    candidates.append(REPO_ROOT / ".user_data" / subdir)
    candidates.append(Path(tempfile.gettempdir()) / subdir)

    for target in candidates:
        try:
            target.mkdir(parents=True, exist_ok=True)
            probe = target / ".write_probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            return target
        except OSError:
            continue

    raise PermissionError(f"No writable user-data directory found among: {candidates}")


def resolve_app_path(path_str: str, base_dir: Path = REPO_ROOT) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (base_dir / p)


def load_app_config(
    default_path: Path = DEFAULT_CONFIG_PATH,
    user_override_path: Path | None = None,
) -> tuple[AppConfig, list[str]]:
    """Load default config + optional user overrides, returning safe defaults & warnings on errors."""
    warnings: list[str] = []
    merged: dict = {}

    if default_path.is_file():
        try:
            merged = json.loads(default_path.read_text(encoding="utf-8"))
        except Exception as exc:
            warnings.append(f"Failed to read {default_path}: {exc}. Using built-in defaults.")
            merged = {}
    else:
        warnings.append(f"Default config missing at {default_path}. Using built-in defaults.")

    if user_override_path is None:
        subdir = merged.get("paths", {}).get("user_data_subdir", "ASLFingerspelling")
        user_override_path = get_user_data_dir(subdir) / "user_config.json"

    if user_override_path.is_file():
        try:
            overrides = json.loads(user_override_path.read_text(encoding="utf-8"))
            for section, val in overrides.items():
                if isinstance(val, dict) and isinstance(merged.get(section), dict):
                    merged[section] = {**merged[section], **val}
                else:
                    merged[section] = val
        except Exception as exc:
            warnings.append(f"Ignored corrupt user override config {user_override_path}: {exc}.")

    try:
        cfg = AppConfig.model_validate(merged)
    except ValidationError as exc:
        warnings.append(f"Invalid configuration values fell back to defaults: {exc}")
        cfg = AppConfig()

    return cfg, warnings


def save_user_config(cfg: AppConfig, user_override_path: Path | None = None) -> Path:
    if user_override_path is None:
        user_override_path = get_user_data_dir(cfg.paths.user_data_subdir) / "user_config.json"
    user_override_path.parent.mkdir(parents=True, exist_ok=True)
    user_override_path.write_text(cfg.model_dump_json(indent=2), encoding="utf-8")
    return user_override_path
