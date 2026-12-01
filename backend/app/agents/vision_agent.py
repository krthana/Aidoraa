"""Step 2: Vision Agent — processes imagery/video frames and detects disaster-relevant objects."""

import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2

from app.models.schemas import AgentStepState, DisasterType
from app.services.cv_service import ComputerVisionService, RawDetection
from app.services.storage_service import StorageService


class VisionAgent:
    name = "Vision Agent"
    step_number = 2

    def __init__(self, cv_service: ComputerVisionService, storage: StorageService):
        self.cv_service = cv_service
        self.storage = storage

    def run(
        self,
        incident_id: str,
        media_id: str,
        media_kind: str,
        local_source_path: Path,
        disaster_type: DisasterType,
    ) -> Tuple[List[RawDetection], int, int, str, AgentStepState]:
        t0 = time.perf_counter()
        raw_detections: List[RawDetection] = []
        annotated_rel_key = ""
        img_w, img_h = 1280, 720

        if media_kind == "image":
            raw_bytes = local_source_path.read_bytes()
            resized, annotated, raw_detections = self.cv_service.process_image_bytes(
                raw_bytes, disaster_type
            )
            img_h, img_w = resized.shape[:2]
            ok, enc = cv2.imencode(".png", annotated)
            if ok:
                annotated_rel_key = f"annotated/{incident_id}_{media_id}_annotated.png"
                self.storage.save_bytes(annotated_rel_key, enc.tobytes(), "image/png")
        else:
            out_vid_name = f"{incident_id}_{media_id}_annotated.mp4"
            annotated_rel_key = f"annotated/{out_vid_name}"
            out_vid_path = self.storage.local_root / annotated_rel_key
            out_vid_path.parent.mkdir(parents=True, exist_ok=True)
            img_w, img_h, duration_s, raw_detections, preview = self.cv_service.process_video_file(
                local_source_path, out_vid_path, disaster_type
            )
            if preview is not None:
                ok, enc = cv2.imencode(".png", preview)
                if ok:
                    self.storage.save_bytes(
                        f"annotated/{incident_id}_{media_id}_preview.png",
                        enc.tobytes(),
                        "image/png",
                    )

        counts = Counter(d.object_class for d in raw_detections)
        avg_conf = (
            round(sum(d.confidence for d in raw_detections) / len(raw_detections), 3)
            if raw_detections
            else 0.0
        )
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        state = AgentStepState(
            step_number=self.step_number,
            agent_name=self.name,
            status="completed",
            current_task="Object detection, flood segmentation, and bounding-box annotation",
            input_received={
                "incident_id": incident_id,
                "media_kind": media_kind,
                "disaster_type": disaster_type.value,
                "cv_engine": self.cv_service.engine_label,
            },
            analysis_result={
                "total_detections": len(raw_detections),
                "class_counts": dict(counts),
                "image_dimensions": f"{img_w}x{img_h}",
                "annotated_artifact": annotated_rel_key,
            },
            confidence=avg_conf,
            uncertainty_note=(
                "Confidence reflects CV contour/HOG/YOLO detection scores; small aerial targets may have higher false-negative rates."
                if raw_detections
                else "No objects exceeded detection threshold."
            ),
            output_to_next_agent={
                "detections_count": len(raw_detections),
                "class_counts": dict(counts),
                "image_dimensions": {"width": img_w, "height": img_h},
            },
            duration_ms=duration_ms,
            reasoning_source=self.cv_service.engine_label,
        )
        return raw_detections, img_w, img_h, annotated_rel_key, state
