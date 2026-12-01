"""Optional Firebase Firestore persistence with safe local fallback."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List

from disaster_ai.config import AppConfig


def save_incident_record(
    record: Dict[str, Any],
    config: AppConfig,
    local_history: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Save an incident or approved response plan to Firestore if configured, else session store."""
    local_history.append(record)

    if not config.firebase_configured:
        return {
            "saved_to_firestore": False,
            "saved_to_local_session": True,
            "status_message": "Saved to local session store (Firebase Firestore not configured).",
        }

    try:
        import firebase_admin
        from firebase_admin import credentials, firestore

        if not firebase_admin._apps:
            if config.firebase_credentials_path and os.path.isfile(config.firebase_credentials_path):
                cred = credentials.Certificate(config.firebase_credentials_path)
            else:
                import streamlit as st

                sa_dict = dict(st.secrets["firebase_service_account"])
                cred = credentials.Certificate(sa_dict)
            firebase_admin.initialize_app(cred)

        db = firestore.client()
        doc_ref = db.collection("disaster_ai_incidents").document()
        doc_ref.set(json.loads(json.dumps(record, default=str)))
        return {
            "saved_to_firestore": True,
            "saved_to_local_session": True,
            "document_id": doc_ref.id,
            "status_message": f"Saved to Firebase Firestore (doc: {doc_ref.id}) and local session.",
        }
    except Exception as exc:
        return {
            "saved_to_firestore": False,
            "saved_to_local_session": True,
            "status_message": f"Saved to local session only; Firestore write failed safely ({type(exc).__name__}).",
        }
