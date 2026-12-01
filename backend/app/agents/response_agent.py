"""Step 6: Emergency Response Agent — recommends teams, equipment, and accessible routes."""

import time
import uuid
from typing import Any, Dict, List, Tuple

from app.models.schemas import (
    AgentStepState,
    ApprovalStatus,
    DisasterType,
    Facility,
    PriorityLevel,
    ResponseRecommendation,
)
from app.services.gemini_service import GeminiReasoningService
from app.services.maps_service import MapsRoutingService


class EmergencyResponseAgent:
    name = "Emergency Response Agent"
    step_number = 6

    def __init__(self, maps_service: MapsRoutingService, gemini: GeminiReasoningService):
        self.maps_service = maps_service
        self.gemini = gemini

    def run(
        self,
        incident_id: str,
        disaster_type: DisasterType,
        location_name: str,
        ranked_zones: List[Dict[str, Any]],
        facilities: List[Facility],
        total_people: int,
        total_damaged: int,
        total_vehicles: int,
    ) -> Tuple[List[ResponseRecommendation], Dict[str, Any], AgentStepState]:
        t0 = time.perf_counter()
        blocked_facilities = [f for f in facilities if f.facility_type == "road_block" or f.status == "blocked"]

        context_for_ai = {
            "people_detected": total_people,
            "buildings_damaged": total_damaged,
            "vehicles_detected": total_vehicles,
            "blocked_roads": len(blocked_facilities) + sum(z.get("road_blocks", 0) for z in ranked_zones),
            "high_priority_zones": [z["zone_name"] for z in ranked_zones if z["priority"] == "high"],
            "ranked_zones": ranked_zones,
        }
        ai_summary, reasoning_source = self.gemini.generate_structured_assessment(
            disaster_type.value, location_name, context_for_ai
        )

        recommendations: List[ResponseRecommendation] = []
        for idx, zone in enumerate(ranked_zones):
            prio = PriorityLevel(zone["priority"])
            origin, _ = self.maps_service.nearest_accessible_facility(
                zone["latitude"],
                zone["longitude"],
                facilities,
                ("command_post", "shelter", "hospital"),
            )
            o_lat = origin.latitude if origin else zone["latitude"] - 0.012
            o_lon = origin.longitude if origin else zone["longitude"] - 0.014
            origin_name = origin.name if origin else "District Staging Depot"

            waypoints, dist_km, eta_min, access_status = self.maps_service.compute_accessible_route(
                o_lat, o_lon, zone["latitude"], zone["longitude"], blocked_facilities
            )

            if prio == PriorityLevel.HIGH:
                teams = ["NDRF Swift-Water Rescue Team Alpha", "Mobile Trauma & Triage Unit"]
                supplies = ["20x Inflatable Life Jackets", "2x Trauma Med Kits", "50L Potable Water & ORS"]
                vehicles = ["2x Inflatable Rescue Boats", "1x High-Clearance 4x4 Ambulance"]
            elif prio == PriorityLevel.MEDIUM:
                teams = ["SDRF Flood Evacuation Squad", "Structural Safety Assessment Pair"]
                supplies = ["10x Emergency Blankets", "1x Basic First-Aid Pack", "Solar Lanterns"]
                vehicles = ["1x Utility Rescue Truck", "1x Portable Dewatering Pump"]
            else:
                teams = ["Local Civil Defence Reconnaissance Patrol"]
                supplies = ["Field Radio Relay", "Warning Signage Kit"]
                vehicles = ["1x Light Survey Vehicle"]

            reason_text = (
                f"{zone['zone_name']} ranked {prio.value.upper()} (score {zone['priority_score']:.2f}) due to "
                f"{zone['people_detected']} detected person(s), {zone['damaged_structures']} damaged structure(s), "
                f"and proximity to {zone['nearest_hospital']} ({zone['nearest_hospital_km']} km). "
                f"Route from {origin_name}: {access_status}."
            )
            if idx == 0 and ai_summary.get("tactical_guidance"):
                reason_text += f" AI Guidance: {ai_summary['tactical_guidance']}"

            recommendations.append(
                ResponseRecommendation(
                    id=f"rec_{uuid.uuid4().hex[:10]}",
                    incident_id=incident_id,
                    zone_name=zone["zone_name"],
                    priority=prio,
                    priority_score=zone["priority_score"],
                    latitude=zone["latitude"],
                    longitude=zone["longitude"],
                    affected_population_est=max(zone["people_detected"] * 4, zone["damaged_structures"] * 5),
                    damaged_structures_count=zone["damaged_structures"],
                    rescue_teams=teams,
                    medical_supplies=supplies,
                    vehicles_equipment=vehicles,
                    suggested_route=waypoints,
                    route_label=f"{origin_name} -> {zone['zone_name']}",
                    route_distance_km=dist_km,
                    route_eta_min=eta_min,
                    accessibility_status=access_status,
                    reasoning=reason_text,
                    reasoning_source=reasoning_source,
                    approval_status=ApprovalStatus.PENDING_APPROVAL,
                    auto_dispatched=False,
                )
            )

        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        state = AgentStepState(
            step_number=self.step_number,
            agent_name=self.name,
            status="completed",
            current_task="Explainable resource allocation, route detouring, and human-approval staging",
            input_received={
                "ranked_zones_count": len(ranked_zones),
                "blocked_road_markers": len(blocked_facilities),
            },
            analysis_result={
                "recommendations_generated": len(recommendations),
                "auto_dispatch_blocked": True,
                "executive_summary": ai_summary.get("executive_summary", ""),
            },
            confidence=0.88,
            uncertainty_note="Recommendations require authorised human commander review before field dispatch.",
            output_to_next_agent={
                "recommendations_pending_approval": len(recommendations),
                "ready_for_dashboard_visualization": True,
            },
            duration_ms=duration_ms,
            reasoning_source=reasoning_source,
        )
        return recommendations, ai_summary, state
