"""Application configuration and external Google service capability checks."""

from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Environment-driven settings. Secrets remain strictly server-side."""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR.parent / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = "development"
    app_port: int = 8000
    allowed_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    max_upload_mb: int = 50
    demo_auth_enabled: bool = True
    jwt_demo_secret: str = "local-dev-demo-secret-replace-in-prod"

    # Google AI (Gemini / Vertex AI)
    gemini_api_key: Optional[str] = None
    gemini_model: str = "gemini-2.5-flash"
    google_cloud_project: Optional[str] = None
    google_cloud_location: str = "us-central1"

    # Firebase & GCS
    firebase_credentials_path: Optional[str] = None
    firebase_project_id: Optional[str] = None
    gcs_bucket_name: Optional[str] = None

    # Maps & Earth Engine
    google_maps_api_key: Optional[str] = None
    gee_service_account: Optional[str] = None
    gee_private_key_path: Optional[str] = None

    # Computer Vision
    yolo_model_path: Optional[str] = None
    cv_max_image_dim: int = 1280
    cv_video_sample_fps: int = 2

    # Local storage paths (used when GCS/Firestore are not configured)
    storage_dir: Path = BASE_DIR / "storage"
    data_store_dir: Path = BASE_DIR / "data_store"

    @property
    def cors_origins_list(self) -> List[str]:
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    def integration_status(self) -> Dict[str, Dict[str, object]]:
        """Accurately report which external integrations are active vs simulated/local."""
        firebase_creds_exists = bool(
            self.firebase_credentials_path and Path(self.firebase_credentials_path).exists()
        )
        gee_key_exists = bool(
            self.gee_private_key_path and Path(self.gee_private_key_path).exists()
        )
        yolo_exists = bool(self.yolo_model_path and Path(self.yolo_model_path).exists())

        return {
            "gemini_ai": {
                "configured": bool(self.gemini_api_key),
                "mode": "live" if self.gemini_api_key else "simulated_fallback",
                "detail": (
                    f"Gemini API ({self.gemini_model})"
                    if self.gemini_api_key
                    else "Demo Mode: Deterministic agentic reasoning fallback (set GEMINI_API_KEY for live Gemini)"
                ),
            },
            "vertex_ai": {
                "configured": bool(self.google_cloud_project and not self.gemini_api_key),
                "mode": "live" if self.google_cloud_project else "not_configured",
                "detail": (
                    f"Vertex AI project {self.google_cloud_project}"
                    if self.google_cloud_project
                    else "Not configured (optional alternative to GEMINI_API_KEY)"
                ),
            },
            "firebase_auth": {
                "configured": firebase_creds_exists,
                "mode": "live" if firebase_creds_exists else "demo_rbac",
                "detail": (
                    "Firebase Admin SDK token verification"
                    if firebase_creds_exists
                    else "Demo RBAC Auth active (set FIREBASE_CREDENTIALS_PATH for Firebase Auth)"
                ),
            },
            "firestore": {
                "configured": firebase_creds_exists,
                "mode": "live" if firebase_creds_exists else "local_json_store",
                "detail": (
                    "Cloud Firestore persistence"
                    if firebase_creds_exists
                    else "Local persistent JSON datastore (set FIREBASE_CREDENTIALS_PATH for Firestore)"
                ),
            },
            "cloud_storage": {
                "configured": bool(self.gcs_bucket_name),
                "mode": "live" if self.gcs_bucket_name else "local_disk",
                "detail": (
                    f"GCS bucket {self.gcs_bucket_name}"
                    if self.gcs_bucket_name
                    else "Local secure upload storage (set GCS_BUCKET_NAME for GCS)"
                ),
            },
            "google_maps": {
                "configured": bool(self.google_maps_api_key),
                "mode": "live" if self.google_maps_api_key else "local_cached_geospatial",
                "detail": (
                    "Google Maps Directions/Places API"
                    if self.google_maps_api_key
                    else "Cached geospatial road/facility graph + interactive map (set GOOGLE_MAPS_API_KEY)"
                ),
            },
            "google_earth_engine": {
                "configured": bool(self.gee_service_account and gee_key_exists),
                "mode": "live" if (self.gee_service_account and gee_key_exists) else "simulated_eo",
                "detail": (
                    f"GEE account {self.gee_service_account}"
                    if (self.gee_service_account and gee_key_exists)
                    else "Simulated Sentinel-2 / EO multi-temporal flood layer (ISRO DMSP-inspired workflow)"
                ),
            },
            "computer_vision": {
                "configured": True,
                "mode": "yolo_onnx" if yolo_exists else "opencv_cv_pipeline",
                "detail": (
                    f"YOLO model ({self.yolo_model_path}) + OpenCV"
                    if yolo_exists
                    else "OpenCV multi-feature CV detector (YOLO-compatible schema; set YOLO_MODEL_PATH for custom weights)"
                ),
            },
        }


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.storage_dir.mkdir(parents=True, exist_ok=True)
    settings.data_store_dir.mkdir(parents=True, exist_ok=True)
    return settings
