"""Audit logging for security-sensitive actions."""

import json
import uuid
from datetime import datetime, timezone
from typing import List

from app.config import Settings
from app.models.schemas import AuditLogEntry, UserSession


class AuditLogger:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.log_path = settings.data_store_dir / "audit_logs.jsonl"

    def record(
        self,
        user: UserSession,
        action: str,
        resource: str,
        status: str = "success",
        details: str = "",
    ) -> AuditLogEntry:
        entry = AuditLogEntry(
            id=f"aud_{uuid.uuid4().hex[:10]}",
            timestamp=datetime.now(timezone.utc).isoformat(),
            actor_email=user.email,
            actor_role=user.role.value,
            action=action,
            resource=resource,
            status=status,
            details=details[:400],
        )
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(entry.model_dump_json() + "\n")
        return entry

    def list_recent(self, limit: int = 50) -> List[AuditLogEntry]:
        if not self.log_path.exists():
            return []
        lines = self.log_path.read_text(encoding="utf-8").splitlines()
        entries: List[AuditLogEntry] = []
        for line in reversed(lines[-limit:]):
            try:
                entries.append(AuditLogEntry(**json.loads(line)))
            except Exception:
                continue
        return entries
