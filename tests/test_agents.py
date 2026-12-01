"""Tests for the five coordinated Agentic AI Python agents."""

from disaster_ai.agents import (
    damage_assessment_agent,
    emergency_response_agent,
    geospatial_agent,
    priority_agent,
    run_agent_pipeline,
    vision_agent,
)
from disaster_ai.demo_data import (
    get_blocked_roads,
    get_chennai_demo_zones,
    get_chennai_facilities,
    get_rescue_resources,
)


def test_individual_agents_pass_structured_json():
    zones = get_chennai_demo_zones()
    facilities = get_chennai_facilities()
    blocked = get_blocked_roads()
    resources = get_rescue_resources()

    a1 = vision_agent(zones)
    assert a1["status"] == "COMPLETED"
    assert a1["totals"]["affected_regions"] == len(zones)
    assert a1["totals"]["people_detected"] > 0

    a2 = damage_assessment_agent(a1, zones)
    assert a2["status"] == "COMPLETED"
    assert len(a2["zone_assessments"]) == len(zones)

    a3 = geospatial_agent(a2, zones, facilities, blocked)
    assert a3["status"] == "COMPLETED"
    assert a3["blocked_road_count"] == len(blocked)
    assert a3["georeferenced_zones"][0]["nearest_hospital"] is not None

    a4 = priority_agent(a1, a2, a3, zones)
    assert a4["status"] == "COMPLETED"
    scores = [z["risk_score"] for z in a4["ranked_zones"]]
    assert scores == sorted(scores, reverse=True)

    a5 = emergency_response_agent(a4, a3, resources)
    assert a5["status"] == "COMPLETED"
    assert a5["requires_human_approval"] is True
    assert len(a5["recommendations"]) > 0
    assert all(r["approval_status"] == "PENDING_HUMAN_APPROVAL" for r in a5["recommendations"])


def test_full_agent_pipeline_timeline():
    zones = get_chennai_demo_zones()
    result = run_agent_pipeline(
        zones=zones,
        facilities=get_chennai_facilities(),
        blocked_roads=get_blocked_roads(),
        resources=get_rescue_resources(),
    )
    assert len(result["timeline"]) == 5
    names = [step["agent_name"] for step in result["timeline"]]
    assert names == [
        "Vision Agent",
        "Damage Assessment Agent",
        "Geospatial Agent",
        "Priority Agent",
        "Emergency Response Agent",
    ]
