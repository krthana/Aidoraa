"""Storage service supporting Google Cloud Storage / Firebase Storage with local disk fallback."""

from pathlib import Path
from typing import Optional

from app.config import Settings


class StorageService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.local_root = settings.storage_dir
        self.local_root.mkdir(parents=True, exist_ok=True)
        self._gcs_bucket = None

        if settings.gcs_bucket_name:
            try:
                from google.cloud import storage

                client = storage.Client()
                self._gcs_bucket = client.bucket(settings.gcs_bucket_name)
            except Exception:
                self._gcs_bucket = None

    @property
    def mode(self) -> str:
        return "gcs" if self._gcs_bucket is not None else "local_disk"

    def save_bytes(self, relative_key: str, data: bytes, content_type: str = "application/octet-stream") -> Path:
        safe_key = relative_key.replace("..", "").lstrip("/\\")
        local_path = (self.local_root / safe_key).resolve()
        if not str(local_path).startswith(str(self.local_root.resolve())):
            raise ValueError("Invalid storage key path")
        local_path.parent.mkdir(parents=True, exist_ok=True)
        local_path.write_bytes(data)

        if self._gcs_bucket is not None:
            try:
                blob = self._gcs_bucket.blob(safe_key.replace("\\", "/"))
                blob.upload_from_string(data, content_type=content_type)
            except Exception:
                pass
        return local_path

    def get_local_path(self, relative_key: str) -> Optional[Path]:
        safe_key = relative_key.replace("..", "").lstrip("/\\")
        target = (self.local_root / safe_key).resolve()
        if not str(target).startswith(str(self.local_root.resolve())):
            return None
        return target if target.exists() else None
