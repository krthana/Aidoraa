"""Structured 7-step Agentic AI Workflow Orchestrator."""

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import List

from app.agents.damage_agent import DamageAssessmentAgent
from app.agents.geospatial_agent import GeospatialAgent
from app.agents.priority_agent import PriorityAssessmentAgent
from app.agents.response_agent import EmergencyResponseAgent
from app.agents.vision_agent import VisionAgent
from app.models.schemas import (
    AgentStepState,
    AnalysisJobStatus,
    CameraMetadata,
    DisasterType,
    Facility,
    IncidentSummary,
)
from app.services.cv_service import ComputerVisionService
from app.services.firestore_service import FirestoreService
from app.services.gemini_service import GeminiReasoningService
from app.services.maps_service import MapsRoutingService
from app.services.storage_service import StorageService


class WorkflowOrchestrator:
    """Coordinates Steps 1 -> 7 with structured JSON handoffs and progress persistence."""

    def __init__(
        self,
        db: FirestoreService,
        storage: StorageService,
        cv_service: ComputerVisionService,
        maps_service: MapsRoutingService,
        gemini: GeminiReasoningService,
    ):
        self.db = db
        self.storage = storage
        self.vision_agent = VisionAgent(cv_service, storage)
        self.damage_agent = DamageAssessmentAgent()
        self.geospatial_agent = GeospatialAgent()
        self.priority_agent = PriorityAssessmentAgent(maps_service)
        self.response_agent = EmergencyResponseAgent(maps_service, gemini)

    def _update_job(
        self,
        job_id: str,
        incident_id: str,
        status: str,
        progress: int,
        step: str,
        elapsed_ms: float = 0.0,
        error: str | None = None,
    ) -> None:
        job = AnalysisJobStatus(
            job_id=job_id,
            incident_id=incident_id,
            status=status,
            progress_pct=progress,
            current_step=step,
            processing_time_ms=round(elapsed_ms, 2),
            error=error,
        )
        self.db.upsert("jobs", job_id, job.model_dump())

    def execute_pipeline(
        self,
        job_id: str,
        incident_id: str,
        media_id: str,
        title: str,
        location_name: str,
        disaster_type: DisasterType,
        media_kind: str,
        local_source_path: Path,
        original_rel_key: str,
        file_size_bytes: int,
        camera: CameraMetadata,
        is_sample_scenario: bool = False,
    ) -> IncidentSummary:
        t_start = time.perf_counter()
        try:
            self._update_job(job_id, incident_id, "processing", 15, "Step 1/7: Ingesting UAV/Satellite media & telemetry")

            # Load existing facilities
            facilities = [Facility(**f) for f in self.db.list_all("facilities")]

            # Step 2: Vision Agent
            self._update_job(job_id, incident_id, "processing", 30, "Step 2/7: Vision Agent running object detection")
            raw_dets, img_w, img_h, annotated_rel_key, vision_state = self.vision_agent.run(
                incident_id, media_id, media_kind, local_source_path, disaster_type
            )

            # Step 3: Damage Assessment Agent
            self._update_job(job_id, incident_id, "processing", 48, "Step 3/7: Damage Assessment Agent classifying structures")
            enriched, damage_state = self.damage_agent.run(raw_dets, disaster_type)

            # Step 4: Geospatial Agent
            self._update_job(job_id, incident_id, "processing", 65, "Step 4/7: Geospatial Agent projecting coordinates")
            records, geo_state = self.geospatial_agent.run(
                incident_id,
                media_id,
                enriched,
                camera,
                img_w,
                img_h,
                is_simulated=is_sample_scenario,
            )

            # Step 5: Priority Assessment Agent
            self._update_job(job_id, incident_id, "processing", 80, "Step 5/7: Priority Agent ranking affected sectors")
            fallback_lat = camera.uav_lat or 16.5062
            fallback_lon = camera.uav_lon or 80.6480
            records, ranked_zones, priority_state = self.priority_agent.run(
                records, facilities, fallback_lat, fallback_lon
            )

            people_cnt = sum(1 for r in records if r.object_class == "person")
            bldgs_dmg_cnt = sum(
                1 for r in records
                if r.object_class == "building" and r.damage_level.value in ("moderate", "severe", "destroyed")
            )
            vehicles_cnt = sum(1 for r in records if r.object_class == "vehicle")

            # Step 6: Emergency Response Agent
            self._update_job(job_id, incident_id, "processing", 92, "Step 6/7: Emergency Response Agent drafting recommendations")
            recommendations, ai_summary, response_state = self.response_agent.run(
                incident_id,
                disaster_type,
                location_name,
                ranked_zones,
                facilities,
                people_cnt,
                bldgs_dmg_cnt,
                vehicles_cnt,
            )

            # Step 7: Persist & publish to Command Dashboard
            total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            critical_cnt = sum(1 for z in ranked_zones if z["priority"] == "high")
            max_prio = max((z["priority_score"] for z in ranked_zones), default=0.35)
            severity_label = (
                "Critical" if max_prio >= 0.72 else "High" if max_prio >= 0.55 else "Moderate"
            )

            incident = IncidentSummary(
                id=incident_id,
                title=title,
                disaster_type=disaster_type,
                location_name=location_name,
                center_lat=fallback_lat,
                center_lon=fallback_lon,
                created_at=datetime.now(timezone.utc).isoformat(),
                status="assessed",
                is_sample_scenario=is_sample_scenario,
                media_type=media_kind,
                original_media_url=f"/api/analysis/media/{original_rel_key}",
                annotated_media_url=f"/api/analysis/media/{annotated_rel_key}" if annotated_rel_key else None,
                file_name=local_source_path.name,
                file_size_bytes=file_size_bytes,
                processing_time_ms=total_ms,
                total_affected_areas=len(ranked_zones),
                people_detected=people_cnt,
                buildings_damaged=bldgs_dmg_cnt,
                vehicles_detected=vehicles_cnt,
                critical_locations=critical_cnt,
                active_response_teams=len(recommendations),
                severity_index=round(max_prio * 100.0, 1),
                severity_label=severity_label,
                summary_narrative=ai_summary.get("executive_summary", ""),
            )

            agent_states: List[AgentStepState] = [
                vision_state,
                damage_state,
                geo_state,
                priority_state,
                response_state,
            ]

            self.db.upsert("incidents", incident_id, incident.model_dump())
            self.db.replace_for_incident(
                "detections", incident_id, [r.model_dump() for r in records]
            )
            self.db.replace_for_incident(
                "recommendations", incident_id, [rec.model_dump() for rec in recommendations]
            )
            self.db.upsert(
                "agent_runs",
                incident_id,
                {
                    "incident_id": incident_id,
                    "steps": [s.model_dump() for s in agent_states],
                    "ai_summary": ai_summary,
                },
            )

            self._update_job(
                job_id,
                incident_id,
                "completed",
                100,
                "Step 7/7: Assessment published to Command Dashboard & Map",
                elapsed_ms=total_ms,
            )
            return incident
        except Exception as exc:
            elapsed = (time.perf_counter() - t_start) * 1000.0
            self._update_job(
                job_id,
                incident_id,
                "failed",
                100,
                "Pipeline failed",
                elapsed_ms=elapsed,
                error=str(exc),
            )
            raise
