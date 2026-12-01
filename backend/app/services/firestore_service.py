"""Persistence service supporting Firebase Firestore with local JSON datastore fallback."""

import json
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import Settings


class FirestoreService:
    """Unified document persistence layer (Cloud Firestore when configured, local JSON otherwise)."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.db_path: Path = settings.data_store_dir / "db.json"
        self._lock = threading.Lock()
        self._firestore_client = None

        if settings.firebase_credentials_path and Path(settings.firebase_credentials_path).exists():
            try:
                import firebase_admin
                from firebase_admin import credentials, firestore

                if not firebase_admin._apps:
                    cred = credentials.Certificate(settings.firebase_credentials_path)
                    firebase_admin.initialize_app(cred)
                self._firestore_client = firestore.client()
            except Exception:
                self._firestore_client = None

        self._ensure_local_db()

    @property
    def mode(self) -> str:
        return "firestore" if self._firestore_client is not None else "local_json_store"

    def _ensure_local_db(self) -> None:
        if not self.db_path.exists():
            initial = {
                "incidents": {},
                "detections": {},
                "agent_runs": {},
                "recommendations": {},
                "facilities": {},
                "jobs": {},
                "ground_truth": {},
            }
            self.db_path.write_text(json.dumps(initial, indent=2), encoding="utf-8")

    def _read_local(self) -> Dict[str, Any]:
        self._ensure_local_db()
        return json.loads(self.db_path.read_text(encoding="utf-8"))

    def _write_local(self, data: Dict[str, Any]) -> None:
        tmp_path = self.db_path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp_path.replace(self.db_path)

    def upsert(self, collection: str, doc_id: str, payload: Dict[str, Any]) -> None:
        with self._lock:
            data = self._read_local()
            data.setdefault(collection, {})[doc_id] = payload
            self._write_local(data)

        if self._firestore_client is not None:
            try:
                self._firestore_client.collection(collection).document(doc_id).set(payload)
            except Exception:
                pass

    def get(self, collection: str, doc_id: str) -> Optional[Dict[str, Any]]:
        if self._firestore_client is not None:
            try:
                snap = self._firestore_client.collection(collection).document(doc_id).get()
                if snap.exists:
                    return snap.to_dict()
            except Exception:
                pass
        with self._lock:
            data = self._read_local()
            return data.get(collection, {}).get(doc_id)

    def list_all(self, collection: str) -> List[Dict[str, Any]]:
        with self._lock:
            data = self._read_local()
            return list(data.get(collection, {}).values())

    def query_by_field(self, collection: str, field: str, value: Any) -> List[Dict[str, Any]]:
        items = self.list_all(collection)
        return [item for item in items if item.get(field) == value]

    def replace_for_incident(self, collection: str, incident_id: str, docs: List[Dict[str, Any]]) -> None:
        with self._lock:
            data = self._read_local()
            col = data.setdefault(collection, {})
            to_delete = [k for k, v in col.items() if v.get("incident_id") == incident_id]
            for k in to_delete:
                del col[k]
            for doc in docs:
                col[doc["id"]] = doc
            self._write_local(data)

        if self._firestore_client is not None:
            try:
                batch = self._firestore_client.batch()
                col_ref = self._firestore_client.collection(collection)
                for doc in docs:
                    batch.set(col_ref.document(doc["id"]), doc)
                batch.commit()
            except Exception:
                pass
