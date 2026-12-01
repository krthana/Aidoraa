"""Configuration and secure secret management for AIDORA."""

from __future__ import annotations

import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv(override=False)

SUPPORTED_IMAGE_EXTENSIONS = ("jpg", "jpeg", "png", "webp")
SUPPORTED_VIDEO_EXTENSIONS = ("mp4", "avi", "mov", "mkv")
SUPPORTED_DISASTER_TYPES = (
    "Flood",
    "Cyclone / Storm Surge",
    "Urban Waterlogging",
    "Earthquake / Structural Collapse",
    "Landslide",
    "Wildfire",
)


def get_secret(key: str, default: str = "") -> str:
    """Safely retrieve a secret from Streamlit secrets or environment variables.

    Never raises if secrets.toml is missing (e.g., during pytest or Cloud Run).
    """
    env_val = os.environ.get(key, "").strip()
    if env_val:
        return env_val

    try:
        import streamlit as st

        if key in st.secrets:
            val = str(st.secrets[key]).strip()
            if val:
                return val
    except Exception:
        # Streamlit secrets file may not exist in local/test environments.
        pass

    return default


def mask_secret(value: str) -> str:
    """Mask an API key or secret for safe status display."""
    if not value:
        return "Not configured"
    if len(value) <= 8:
        return "Configured (****)"
    return f"Configured ({value[:4]}...{value[-4:]})"


@dataclass(frozen=True)
class AppConfig:
    """Runtime configuration parameters with safe bounds."""

    gemini_api_key: str
    gemini_model: str
    firebase_credentials_path: str
    firebase_project_id: str
    max_image_mb: int
    max_video_mb: int
    cv_max_image_dim: int
    cv_video_sample_frames: int
    yolo_model_path: str

    @property
    def gemini_configured(self) -> bool:
        return bool(self.gemini_api_key)

    @property
    def firebase_configured(self) -> bool:
        if self.firebase_credentials_path and os.path.isfile(self.firebase_credentials_path):
            return True
        try:
            import streamlit as st

            return "firebase_service_account" in st.secrets
        except Exception:
            return False


def _safe_int(value: str, default: int, min_val: int, max_val: int) -> int:
    try:
        parsed = int(value)
        return max(min_val, min(max_val, parsed))
    except (TypeError, ValueError):
        return default


def load_config() -> AppConfig:
    """Load validated runtime configuration."""
    return AppConfig(
        gemini_api_key=get_secret("GEMINI_API_KEY", ""),
        gemini_model=get_secret("GEMINI_MODEL", "gemini-2.5-flash") or "gemini-2.5-flash",
        firebase_credentials_path=get_secret("FIREBASE_CREDENTIALS_PATH", ""),
        firebase_project_id=get_secret("FIREBASE_PROJECT_ID", ""),
        max_image_mb=_safe_int(get_secret("MAX_IMAGE_UPLOAD_MB", "25"), 25, 1, 100),
        max_video_mb=_safe_int(get_secret("MAX_VIDEO_UPLOAD_MB", "50"), 50, 1, 200),
        cv_max_image_dim=_safe_int(get_secret("CV_MAX_IMAGE_DIM", "1280"), 1280, 320, 4096),
        cv_video_sample_frames=_safe_int(get_secret("CV_VIDEO_SAMPLE_FRAMES", "5"), 5, 1, 15),
        yolo_model_path=get_secret("YOLO_MODEL_PATH", ""),
    )
