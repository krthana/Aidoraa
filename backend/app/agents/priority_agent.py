"""Step 5: Priority Assessment Agent — ranks affected areas by risk, exposure, and accessibility."""

import time
from collections import defaultdict
from typing import Any, Dict, List, Tuple

from app.models.schemas import (
    AgentStepState,
    DetectionRecord,
    Facility,
    PriorityLevel,
)
from app.services.maps_service import MapsRoutingService


class PriorityAssessmentAgent:
    name = "Priority Assessment Agent"
    step_number = 5

    def __init__(self, maps_service: MapsRoutingService):
        self.maps_service = maps_service

    def run(
        self,
        detections: List[DetectionRecord],
        facilities: List[Facility],
        fallback_lat: float,
        fallback_lon: float,
    ) -> Tuple[List[DetectionRecord], List[Dict[str, Any]], AgentStepState]:
        t0 = time.perf_counter()

        by_zone: Dict[str, List[DetectionRecord]] = defaultdict(list)
        for det in detections:
            by_zone[det.zone_name].append(det)

        if not by_zone:
            by_zone["Sector-A North Lowland"] = []

        ranked_zones: List[Dict[str, Any]] = []
        for zone_name, zone_dets in by_zone.items():
            people = sum(1 for d in zone_dets if d.object_class == "person")
            damaged_bldgs = sum(
                1 for d in zone_dets
                if d.object_class == "building" and d.damage_level.value in ("moderate", "severe", "destroyed")
            )
            road_blocks = sum(1 for d in zone_dets if d.object_class == "road_block")
            mean_dmg = (
                sum(d.damage_score for d in zone_dets) / len(zone_dets)
                if zone_dets
                else 0.25
            )

            coords = [(d.latitude, d.longitude) for d in zone_dets if d.latitude is not None and d.longitude is not None]
            z_lat = round(sum(c[0] for c in coords) / len(coords), 6) if coords else fallback_lat
            z_lon = round(sum(c[1] for c in coords) / len(coords), 6) if coords else fallback_lon

            nearest_hosp, hosp_dist_km = self.maps_service.nearest_accessible_facility(
                z_lat, z_lon, facilities, ("hospital",)
            )

            exposure_term = min(0.32, people * 0.08)
            damage_term = min(0.38, mean_dmg * 0.45)
            isolation_term = min(0.18, road_blocks * 0.12 + min(0.10, hosp_dist_km * 0.02))
            density_term = min(0.12, damaged_bldgs * 0.04)

            score = round(min(0.99, exposure_term + damage_term + isolation_term + density_term), 3)
            if score >= 0.60:
                prio = PriorityLevel.HIGH
            elif score >= 0.36:
                prio = PriorityLevel.MEDIUM
            else:
                prio = PriorityLevel.LOW

            for d in zone_dets:
                d.priority = prio
                d.priority_score = score

            ranked_zones.append(
                {
                    "zone_name": zone_name,
                    "priority": prio.value,
                    "priority_score": score,
                    "latitude": z_lat,
                    "longitude": z_lon,
                    "people_detected": people,
                    "damaged_structures": damaged_bldgs,
                    "road_blocks": road_blocks,
                    "nearest_hospital": nearest_hosp.name if nearest_hosp else "None in sector",
                    "nearest_hospital_km": hosp_dist_km,
                }
            )

        ranked_zones.sort(key=lambda z: z["priority_score"], reverse=True)
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        state = AgentStepState(
            step_number=self.step_number,
            agent_name=self.name,
            status="completed",
            current_task="Multi-factor risk ranking (exposure + structural damage + facility proximity + road blocks)",
            input_received={
                "zones_evaluated": len(ranked_zones),
                "facilities_checked": len(facilities),
            },
            analysis_result={
                "ranked_zones": ranked_zones,
                "high_priority_count": sum(1 for z in ranked_zones if z["priority"] == "high"),
            },
            confidence=0.87,
            uncertainty_note="Population exposure estimated from visible UAV detections; occluded persons inside structures cannot be directly counted.",
            output_to_next_agent={
                "top_priority_zone": ranked_zones[0]["zone_name"] if ranked_zones else None,
                "ranked_zones": ranked_zones,
            },
            duration_ms=duration_ms,
            reasoning_source="weighted_risk_matrix",
        )
        return detections, ranked_zones, state
