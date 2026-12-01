"""Step 4: Geospatial Agent — projects image detections to real-world WGS84 coordinates."""

import time
import uuid
from collections import Counter
from typing import Any, Dict, List, Tuple

from app.georeferencing.projector import project_pixel_to_ground
from app.models.schemas import (
    AgentStepState,
    CameraMetadata,
    DetectionRecord,
    GeorefAccuracyMode,
)
from app.services.cv_service import to_bounding_box


class GeospatialAgent:
    name = "Geospatial Agent"
    step_number = 4

    def _assign_sector(self, det_lat: float | None, det_lon: float | None, center_lat: float, center_lon: float, px_x: float, px_y: float, w: int, h: int) -> str:
        if det_lat is not None and det_lon is not None:
            if det_lat >= center_lat + 0.0005:
                return "Sector-A North Lowland"
            if det_lon >= center_lon + 0.0005:
                return "Sector-B Canal Corridor"
            return "Sector-C Urban Core"
        if px_y < h * 0.45:
            return "Sector-A North Lowland"
        if px_x > w * 0.55:
            return "Sector-B Canal Corridor"
        return "Sector-C Urban Core"

    def run(
        self,
        incident_id: str,
        media_id: str,
        enriched_detections: List[Dict[str, Any]],
        camera: CameraMetadata,
        img_w: int,
        img_h: int,
        is_simulated: bool = False,
    ) -> Tuple[List[DetectionRecord], AgentStepState]:
        t0 = time.perf_counter()
        # Keep camera dimensions synchronized with processed image/video resolution
        cam_copy = camera.model_copy(update={"image_width_px": img_w, "image_height_px": img_h})
        center_lat = cam_copy.uav_lat or 16.5062
        center_lon = cam_copy.uav_lon or 80.6480

        records: List[DetectionRecord] = []
        mode_counts: Counter = Counter()
        uncertainties: List[float] = []

        for item in enriched_detections:
            raw = item["raw"]
            px_x = (raw.x1 + raw.x2) / 2.0
            # Use bottom edge (ground-contact) for upright objects, center for zones
            px_y = raw.y2 if raw.object_class in ("person", "vehicle", "building") else (raw.y1 + raw.y2) / 2.0

            geo = project_pixel_to_ground(px_x, px_y, cam_copy)
            mode_counts[geo.accuracy_mode.value] += 1
            uncertainties.append(geo.uncertainty_m)

            sector = self._assign_sector(
                geo.latitude, geo.longitude, center_lat, center_lon, px_x, px_y, img_w, img_h
            )
            records.append(
                DetectionRecord(
                    id=f"det_{uuid.uuid4().hex[:10]}",
                    incident_id=incident_id,
                    media_id=media_id,
                    object_class=raw.object_class,
                    confidence=raw.confidence,
                    bbox=to_bounding_box(raw, img_w, img_h),
                    frame_index=raw.frame_index,
                    timestamp_sec=raw.timestamp_sec,
                    latitude=geo.latitude,
                    longitude=geo.longitude,
                    coord_accuracy_mode=geo.accuracy_mode,
                    uncertainty_m=geo.uncertainty_m,
                    damage_level=item["damage_level"],
                    damage_score=item["damage_score"],
                    damage_reason=item["damage_reason"],
                    zone_name=sector,
                    is_simulated=is_simulated or (geo.accuracy_mode != GeorefAccuracyMode.CALIBRATED_METADATA),
                )
            )

        mean_unc = round(sum(uncertainties) / len(uncertainties), 2) if uncertainties else 0.0
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        state = AgentStepState(
            step_number=self.step_number,
            agent_name=self.name,
            status="completed",
            current_task="Camera ray-ground projection using GNSS, AGL altitude, gimbal angles & intrinsics",
            input_received={
                "metadata_available": cam_copy.metadata_available,
                "uav_gnss": [cam_copy.uav_lat, cam_copy.uav_lon],
                "altitude_m": cam_copy.altitude_m,
                "orientation_deg": {
                    "yaw": cam_copy.yaw_deg,
                    "pitch": cam_copy.pitch_deg,
                    "roll": cam_copy.roll_deg,
                },
            },
            analysis_result={
                "georeferenced_records": len(records),
                "accuracy_modes": dict(mode_counts),
                "mean_estimated_uncertainty_m": mean_unc,
            },
            confidence=0.89 if cam_copy.metadata_available else 0.45,
            uncertainty_note=(
                f"Estimated projection uncertainty ±{mean_unc} m based on GNSS/IMU error budget."
                if cam_copy.metadata_available
                else "Telemetry missing: coordinates marked approximate/simulated."
            ),
            output_to_next_agent={
                "georeferenced_count": len(records),
                "sectors_populated": sorted({r.zone_name for r in records}),
                "mean_uncertainty_m": mean_unc,
            },
            duration_ms=duration_ms,
            reasoning_source="pinhole_camera_enu_projection",
        )
        return records, state
