"""Five independent Agentic AI Python agents passing structured JSON payloads."""

from __future__ import annotations

import json
import time
from typing import Any, Callable, Dict, List, Optional

from disaster_ai.demo_data import utc_now_iso
from disaster_ai.geospatial import (
    COORD_SOURCE_SYNTHETIC,
    build_google_maps_directions_url,
    find_nearest_facilities,
)
from disaster_ai.risk_scoring import compute_risk_score, score_breakdown_dict


def _gemini_reason(
    prompt: str,
    api_key: str,
    model_name: str,
) -> Optional[Dict[str, Any]]:
    """Invoke Gemini for structured JSON agent reasoning when an API key is configured."""
    if not api_key:
        return None
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.2,
            ),
        )
        return json.loads((response.text or "").strip())
    except Exception:
        return None


def vision_agent(
    zones: List[Dict[str, Any]],
    media_analysis: Optional[Dict[str, Any]] = None,
    api_key: str = "",
    model_name: str = "gemini-2.5-flash",
) -> Dict[str, Any]:
    """Agent 1: Identifies people, vehicles, buildings, and affected regions."""
    start = time.perf_counter()
    started_at = utc_now_iso()

    total_people = sum(int(z.get("people_detected", 0)) for z in zones)
    total_vehicles = sum(int(z.get("vehicles_detected", 0)) for z in zones)
    total_buildings = sum(int(z.get("buildings_affected", 0)) for z in zones)

    extra_people = int((media_analysis or {}).get("estimated_people_visible", 0))
    extra_vehicles = int((media_analysis or {}).get("estimated_vehicles_visible", 0))
    extra_buildings = int((media_analysis or {}).get("estimated_buildings_affected", 0))

    region_summaries = [
        {
            "zone_id": z["zone_id"],
            "zone_name": z["zone_name"],
            "people_detected": z["people_detected"],
            "vehicles_detected": z["vehicles_detected"],
            "buildings_affected": z["buildings_affected"],
            "is_simulated": z.get("is_simulated", True),
        }
        for z in zones
    ]

    mode = "Deterministic Simulation (No Gemini Key)"
    explanation = (
        f"Aggregated {len(zones)} monitored regions detecting {total_people} people, "
        f"{total_vehicles} vehicles, and {total_buildings} affected buildings in the active scenario."
    )
    if media_analysis:
        explanation += (
            f" Latest uploaded media ({media_analysis.get('mode', 'Media')}) added "
            f"{extra_people} visible people and {extra_vehicles} vehicles."
        )

    ai_payload = _gemini_reason(
        (
            "You are the Vision Agent in AIDORA. Summarize detected entities and key visual hotspots "
            "from this structured JSON input. Return JSON with keys: "
            '{"key_finding": string, "hotspot_zones": [string], "reasoning": string}.\n'
            f"Input: {json.dumps({'regions': region_summaries, 'media': media_analysis or {}}, default=str)}"
        ),
        api_key=api_key,
        model_name=model_name,
    )
    if ai_payload:
        mode = "Gemini AI Reasoning"
        explanation = str(ai_payload.get("reasoning", explanation))

    duration_ms = round((time.perf_counter() - start) * 1000, 1)
    return {
        "agent_id": "agent_1_vision",
        "agent_name": "Vision Agent",
        "status": "COMPLETED",
        "mode": mode,
        "started_at": started_at,
        "duration_ms": duration_ms,
        "totals": {
            "affected_regions": len(zones),
            "people_detected": total_people + extra_people,
            "vehicles_detected": total_vehicles + extra_vehicles,
            "buildings_affected": total_buildings + extra_buildings,
        },
        "regions": region_summaries,
        "media_observation": (media_analysis or {}).get("scene_summary", "Using active scenario telemetry."),
        "findings": ai_payload.get("key_finding") if ai_payload else f"Detected {total_people + extra_people} people and {total_buildings + extra_buildings} impacted buildings across {len(zones)} zones.",
        "explanation": explanation,
    }


def damage_assessment_agent(
    vision_output: Dict[str, Any],
    zones: List[Dict[str, Any]],
    media_analysis: Optional[Dict[str, Any]] = None,
    api_key: str = "",
    model_name: str = "gemini-2.5-flash",
) -> Dict[str, Any]:
    """Agent 2: Assesses infrastructure damage using Vision Agent JSON output."""
    start = time.perf_counter()
    started_at = utc_now_iso()

    assessments = []
    for z in zones:
        dmg_score = float(z.get("damage_severity", 0))
        if dmg_score >= 75:
            structural_state = "Severe structural inundation & critical road disruption"
        elif dmg_score >= 55:
            structural_state = "Significant ground-floor flooding & utility disruption"
        elif dmg_score >= 30:
            structural_state = "Moderate waterlogging & localized traffic impedance"
        else:
            structural_state = "Minor surface flooding"

        assessments.append(
            {
                "zone_id": z["zone_id"],
                "zone_name": z["zone_name"],
                "damage_severity": dmg_score,
                "water_depth_m": z.get("water_depth_m", 0.0),
                "buildings_affected": z.get("buildings_affected", 0),
                "blocked_road_segment": z.get("blocked_road_segment", "None"),
                "structural_state": structural_state,
            }
        )

    avg_damage = round(sum(a["damage_severity"] for a in assessments) / max(1, len(assessments)), 1)
    severe_zones = [a["zone_name"] for a in assessments if a["damage_severity"] >= 75]

    mode = "Deterministic Simulation (No Gemini Key)"
    explanation = (
        f"Evaluated infrastructure damage across {len(assessments)} zones based on Vision Agent counts "
        f"({vision_output['totals']['buildings_affected']} buildings). Mean damage severity: {avg_damage}/100."
    )

    ai_payload = _gemini_reason(
        (
            "You are the Damage Assessment Agent in AIDORA. Given the Vision Agent summary and zone "
            "damage metrics, return JSON with keys: "
            '{"infrastructure_summary": string, "primary_failure_modes": [string], "reasoning": string}.\n'
            f"Input: {json.dumps({'vision_totals': vision_output['totals'], 'assessments': assessments, 'media_damage': (media_analysis or {}).get('damage_classification')}, default=str)}"
        ),
        api_key=api_key,
        model_name=model_name,
    )
    if ai_payload:
        mode = "Gemini AI Reasoning"
        explanation = str(ai_payload.get("reasoning", explanation))

    duration_ms = round((time.perf_counter() - start) * 1000, 1)
    return {
        "agent_id": "agent_2_damage",
        "agent_name": "Damage Assessment Agent",
        "status": "COMPLETED",
        "mode": mode,
        "started_at": started_at,
        "duration_ms": duration_ms,
        "mean_damage_severity": avg_damage,
        "severe_zone_count": len(severe_zones),
        "zone_assessments": assessments,
        "findings": ai_payload.get("infrastructure_summary") if ai_payload else f"{len(severe_zones)} zone(s) show severe infrastructure damage (>=75/100); mean severity {avg_damage}/100.",
        "explanation": explanation,
    }


def geospatial_agent(
    damage_output: Dict[str, Any],
    zones: List[Dict[str, Any]],
    facilities: List[Dict[str, Any]],
    blocked_roads: List[Dict[str, Any]],
    uav_gps: Optional[Dict[str, Any]] = None,
    api_key: str = "",
    model_name: str = "gemini-2.5-flash",
) -> Dict[str, Any]:
    """Agent 3: Analyses coordinates, GPS metadata, blocked roads, hospitals, and shelters."""
    start = time.perf_counter()
    started_at = utc_now_iso()

    geo_zones = []
    for z in zones:
        lat = float(z["latitude"])
        lon = float(z["longitude"])
        nearest_hospitals = find_nearest_facilities(lat, lon, facilities, facility_type="hospital", limit=2)
        nearest_shelters = find_nearest_facilities(lat, lon, facilities, facility_type="shelter", limit=2)
        nearest_rescue = find_nearest_facilities(lat, lon, facilities, facility_type="rescue", limit=1)

        geo_zones.append(
            {
                "zone_id": z["zone_id"],
                "zone_name": z["zone_name"],
                "latitude": lat,
                "longitude": lon,
                "coord_source": z.get("coord_source", COORD_SOURCE_SYNTHETIC),
                "road_accessibility": z.get("road_accessibility", 50),
                "blocked_road_segment": z.get("blocked_road_segment", "None"),
                "nearest_hospital": nearest_hospitals[0] if nearest_hospitals else None,
                "nearest_shelter": nearest_shelters[0] if nearest_shelters else None,
                "nearest_rescue_base": nearest_rescue[0] if nearest_rescue else None,
                "google_maps_url": build_google_maps_directions_url(lat, lon),
            }
        )

    gps_note = (
        f"Actual UAV EXIF GPS detected ({uav_gps['latitude']}, {uav_gps['longitude']})."
        if uav_gps and uav_gps.get("latitude") is not None
        else "No UAV EXIF GPS in uploaded media; using labelled zone coordinates."
    )

    mode = "Deterministic Simulation (No Gemini Key)"
    explanation = (
        f"Mapped {len(geo_zones)} zones against {len(facilities)} emergency facilities and "
        f"{len(blocked_roads)} blocked road corridors. {gps_note}"
    )

    ai_payload = _gemini_reason(
        (
            "You are the Geospatial Agent in AIDORA. Analyze spatial access constraints and facility proximity "
            "from this JSON. Return JSON with keys: "
            '{"spatial_summary": string, "access_bottlenecks": [string], "reasoning": string}.\n'
            f"Input: {json.dumps({'damage_severe_count': damage_output['severe_zone_count'], 'geo_zones': geo_zones, 'blocked_roads': blocked_roads, 'uav_gps': uav_gps}, default=str)}"
        ),
        api_key=api_key,
        model_name=model_name,
    )
    if ai_payload:
        mode = "Gemini AI Reasoning"
        explanation = str(ai_payload.get("reasoning", explanation))

    duration_ms = round((time.perf_counter() - start) * 1000, 1)
    return {
        "agent_id": "agent_3_geospatial",
        "agent_name": "Geospatial Agent",
        "status": "COMPLETED",
        "mode": mode,
        "started_at": started_at,
        "duration_ms": duration_ms,
        "uav_gps_status": gps_note,
        "blocked_road_count": len(blocked_roads),
        "georeferenced_zones": geo_zones,
        "findings": ai_payload.get("spatial_summary") if ai_payload else f"Matched all {len(geo_zones)} zones to nearest hospitals/shelters; {len(blocked_roads)} critical corridors blocked.",
        "explanation": explanation,
    }


def priority_agent(
    vision_output: Dict[str, Any],
    damage_output: Dict[str, Any],
    geospatial_output: Dict[str, Any],
    zones: List[Dict[str, Any]],
    api_key: str = "",
    model_name: str = "gemini-2.5-flash",
) -> Dict[str, Any]:
    """Agent 4: Ranks affected areas based on population exposure, damage, and accessibility."""
    start = time.perf_counter()
    started_at = utc_now_iso()

    ranked = []
    for z in zones:
        assessment = compute_risk_score(
            damage_severity=float(z.get("damage_severity", 0)),
            estimated_population=int(z.get("estimated_population_exposed", 0)),
            road_accessibility=float(z.get("road_accessibility", 50)),
        )
        entry = {
            "zone_id": z["zone_id"],
            "zone_name": z["zone_name"],
            "estimated_population_exposed": z.get("estimated_population_exposed", 0),
            "damage_severity": z.get("damage_severity", 0),
            "road_accessibility": z.get("road_accessibility", 50),
            **score_breakdown_dict(assessment),
        }
        ranked.append(entry)

    ranked.sort(key=lambda item: item["risk_score"], reverse=True)
    for idx, item in enumerate(ranked, start=1):
        item["rank"] = idx

    top_zone = ranked[0] if ranked else None
    counts_by_level = {
        lvl: sum(1 for r in ranked if r["priority_level"] == lvl)
        for lvl in ("Critical", "High", "Medium", "Low")
    }

    mode = "Deterministic Simulation (No Gemini Key)"
    explanation = (
        "Ranked all zones using transparent weighted risk scoring (45% damage severity, 35% population exposure, "
        "20% road inaccessibility). "
        + (f"Top priority: {top_zone['zone_name']} ({top_zone['risk_score']}/100 - {top_zone['priority_level']})." if top_zone else "")
    )

    ai_payload = _gemini_reason(
        (
            "You are the Priority Agent in AIDORA. Explain why the top-ranked zones require immediate triage "
            "based on these deterministic risk scores. Return JSON with keys: "
            '{"priority_summary": string, "reasoning": string}.\n'
            f"Input: {json.dumps({'counts': counts_by_level, 'ranked_top_4': ranked[:4], 'vision_people': vision_output['totals']['people_detected'], 'mean_damage': damage_output['mean_damage_severity']}, default=str)}"
        ),
        api_key=api_key,
        model_name=model_name,
    )
    if ai_payload:
        mode = "Gemini AI Reasoning"
        explanation = str(ai_payload.get("reasoning", explanation))

    duration_ms = round((time.perf_counter() - start) * 1000, 1)
    return {
        "agent_id": "agent_4_priority",
        "agent_name": "Priority Agent",
        "status": "COMPLETED",
        "mode": mode,
        "started_at": started_at,
        "duration_ms": duration_ms,
        "counts_by_priority": counts_by_level,
        "ranked_zones": ranked,
        "findings": ai_payload.get("priority_summary") if ai_payload else f"Classified {counts_by_level['Critical']} Critical and {counts_by_level['High']} High priority zones.",
        "explanation": explanation,
    }


def emergency_response_agent(
    priority_output: Dict[str, Any],
    geospatial_output: Dict[str, Any],
    resources: List[Dict[str, Any]],
    api_key: str = "",
    model_name: str = "gemini-2.5-flash",
) -> Dict[str, Any]:
    """Agent 5: Recommends rescue teams, equipment, supplies, and routes (pending human approval)."""
    start = time.perf_counter()
    started_at = utc_now_iso()

    geo_lookup = {g["zone_id"]: g for g in geospatial_output.get("georeferenced_zones", [])}
    ranked_zones = priority_output.get("ranked_zones", [])

    recommendations: List[Dict[str, Any]] = []
    for idx, zone in enumerate(ranked_zones[:4]):
        team = resources[idx % len(resources)] if resources else {
            "team_id": "RESCUE-DEFAULT",
            "team_name": "Rapid Response Unit",
            "vehicles": ["4x4 Rescue Truck"],
            "supplies": ["First Aid Kit"],
        }
        geo = geo_lookup.get(zone["zone_id"], {})
        hospital = geo.get("nearest_hospital") or {}
        shelter = geo.get("nearest_shelter") or {}
        rescue_base = geo.get("nearest_rescue_base") or {}

        route_note = (
            f"Dispatch from {rescue_base.get('name', team.get('base', 'Staging Base'))} avoiding "
            f"'{geo.get('blocked_road_segment', 'flooded corridor')}'; evacuate casualties to "
            f"{hospital.get('name', 'nearest hospital')} and displaced residents to {shelter.get('name', 'nearest shelter')}."
        )

        recommendations.append(
            {
                "action_id": f"ACT-{idx + 1:02d}",
                "rank": zone.get("rank", idx + 1),
                "zone_id": zone["zone_id"],
                "zone_name": zone["zone_name"],
                "priority_level": zone["priority_level"],
                "risk_score": zone["risk_score"],
                "team_id": team["team_id"],
                "team_name": team["team_name"],
                "vehicles": team.get("vehicles", []),
                "medical_and_relief_supplies": team.get("supplies", []),
                "suggested_route": route_note,
                "nearest_hospital": hospital.get("name", "N/A"),
                "hospital_distance_km": hospital.get("distance_km"),
                "nearest_shelter": shelter.get("name", "N/A"),
                "shelter_distance_km": shelter.get("distance_km"),
                "google_maps_route_url": geo.get("google_maps_url", ""),
                "requires_human_approval": True,
                "approval_status": "PENDING_HUMAN_APPROVAL",
                "rationale": (
                    f"Assigned {team['team_name']} due to {zone['priority_level']} risk ({zone['risk_score']}/100) "
                    f"and {zone['road_accessibility']}/100 road passability."
                ),
            }
        )

    mode = "Deterministic Simulation (No Gemini Key)"
    summary = (
        f"Generated {len(recommendations)} prioritized dispatch recommendations pairing rescue squads, "
        "vehicles, supplies, and safe routing. All actions require human operator approval before execution."
    )

    ai_payload = _gemini_reason(
        (
            "You are the Emergency Response Agent in AIDORA. Review these dispatch recommendations and "
            "produce an operational coordination summary. Return JSON with keys: "
            '{"operational_summary": string, "safety_precautions": [string], "reasoning": string}.\n'
            f"Input: {json.dumps(recommendations, default=str)}"
        ),
        api_key=api_key,
        model_name=model_name,
    )
    if ai_payload:
        mode = "Gemini AI Reasoning"
        summary = str(ai_payload.get("operational_summary", summary))

    duration_ms = round((time.perf_counter() - start) * 1000, 1)
    return {
        "agent_id": "agent_5_response",
        "agent_name": "Emergency Response Agent",
        "status": "COMPLETED",
        "mode": mode,
        "started_at": started_at,
        "duration_ms": duration_ms,
        "requires_human_approval": True,
        "recommendations": recommendations,
        "summary": summary,
        "findings": summary,
        "explanation": ai_payload.get("reasoning") if ai_payload else summary,
    }


def run_agent_pipeline(
    zones: List[Dict[str, Any]],
    facilities: List[Dict[str, Any]],
    blocked_roads: List[Dict[str, Any]],
    resources: List[Dict[str, Any]],
    media_analysis: Optional[Dict[str, Any]] = None,
    uav_gps: Optional[Dict[str, Any]] = None,
    api_key: str = "",
    model_name: str = "gemini-2.5-flash",
    progress_callback: Optional[Callable[[int, str], None]] = None,
) -> Dict[str, Any]:
    """Execute all 5 agents sequentially, passing structured JSON between each stage."""
    if progress_callback:
        progress_callback(10, "Running Agent 1/5: Vision Agent...")
    a1 = vision_agent(zones, media_analysis=media_analysis, api_key=api_key, model_name=model_name)

    if progress_callback:
        progress_callback(30, "Running Agent 2/5: Damage Assessment Agent...")
    a2 = damage_assessment_agent(
        a1, zones, media_analysis=media_analysis, api_key=api_key, model_name=model_name
    )

    if progress_callback:
        progress_callback(55, "Running Agent 3/5: Geospatial Agent...")
    a3 = geospatial_agent(
        a2, zones, facilities, blocked_roads, uav_gps=uav_gps, api_key=api_key, model_name=model_name
    )

    if progress_callback:
        progress_callback(78, "Running Agent 4/5: Priority Agent...")
    a4 = priority_agent(a1, a2, a3, zones, api_key=api_key, model_name=model_name)

    if progress_callback:
        progress_callback(95, "Running Agent 5/5: Emergency Response Agent...")
    a5 = emergency_response_agent(a4, a3, resources, api_key=api_key, model_name=model_name)

    if progress_callback:
        progress_callback(100, "All 5 agents completed.")

    timeline = [
        {
            "step": idx + 1,
            "agent_name": agent["agent_name"],
            "status": agent["status"],
            "mode": agent["mode"],
            "duration_ms": agent["duration_ms"],
            "findings": agent["findings"],
            "explanation": agent["explanation"],
        }
        for idx, agent in enumerate([a1, a2, a3, a4, a5])
    ]

    return {
        "executed_at": utc_now_iso(),
        "vision": a1,
        "damage_assessment": a2,
        "geospatial": a3,
        "priority": a4,
        "emergency_response": a5,
        "timeline": timeline,
    }
