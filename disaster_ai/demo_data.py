"""Clearly labelled synthetic Chennai flood disaster demonstration dataset."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List

from disaster_ai.geospatial import COORD_SOURCE_SYNTHETIC
from disaster_ai.risk_scoring import compute_risk_score

DEMO_SCENARIO_TITLE = "SYNTHETIC DEMO SCENARIO: Chennai Northeast Monsoon Floods"
DEMO_DISCLAIMER = (
    "All coordinates, sensor counts, and incident logs in Demo Mode are synthetic "
    "demonstration data for Chennai and are explicitly labelled as simulated."
)


def get_chennai_demo_zones() -> List[Dict[str, Any]]:
    """Return synthetic Chennai flood-affected zones with transparent risk scoring."""
    raw_zones = [
        {
            "zone_id": "CHN-Z01",
            "zone_name": "Velachery - Vijayanagar Junction",
            "latitude": 12.9792,
            "longitude": 80.2215,
            "coord_source": COORD_SOURCE_SYNTHETIC,
            "disaster_type": "Flood",
            "water_depth_m": 1.6,
            "people_detected": 48,
            "estimated_population_exposed": 4600,
            "buildings_affected": 34,
            "vehicles_detected": 22,
            "damage_severity": 86,
            "road_accessibility": 18,
            "blocked_road_segment": "Velachery Main Rd & 100ft Bypass",
            "timestamp": "2026-12-01T08:15:00Z",
            "is_simulated": True,
            "data_origin": "Synthetic Chennai Demo Dataset",
        },
        {
            "zone_id": "CHN-Z02",
            "zone_name": "Mudichur - West Tambaram Basin",
            "latitude": 12.9175,
            "longitude": 80.0889,
            "coord_source": COORD_SOURCE_SYNTHETIC,
            "disaster_type": "Flood",
            "water_depth_m": 1.4,
            "people_detected": 39,
            "estimated_population_exposed": 4100,
            "buildings_affected": 29,
            "vehicles_detected": 15,
            "damage_severity": 82,
            "road_accessibility": 22,
            "blocked_road_segment": "Mudichur Rd - Outer Ring Access",
            "timestamp": "2026-12-01T08:22:00Z",
            "is_simulated": True,
            "data_origin": "Synthetic Chennai Demo Dataset",
        },
        {
            "zone_id": "CHN-Z03",
            "zone_name": "Saidapet - Adyar Riverbank",
            "latitude": 13.0213,
            "longitude": 80.2231,
            "coord_source": COORD_SOURCE_SYNTHETIC,
            "disaster_type": "Flood",
            "water_depth_m": 1.1,
            "people_detected": 26,
            "estimated_population_exposed": 2900,
            "buildings_affected": 18,
            "vehicles_detected": 12,
            "damage_severity": 66,
            "road_accessibility": 42,
            "blocked_road_segment": "Maraimalai Adigal Bridge Approach",
            "timestamp": "2026-12-01T08:30:00Z",
            "is_simulated": True,
            "data_origin": "Synthetic Chennai Demo Dataset",
        },
        {
            "zone_id": "CHN-Z04",
            "zone_name": "Kotturpuram Low-Lying Stretch",
            "latitude": 13.0185,
            "longitude": 80.2428,
            "coord_source": COORD_SOURCE_SYNTHETIC,
            "disaster_type": "Urban Waterlogging",
            "water_depth_m": 0.9,
            "people_detected": 19,
            "estimated_population_exposed": 2100,
            "buildings_affected": 14,
            "vehicles_detected": 11,
            "damage_severity": 58,
            "road_accessibility": 48,
            "blocked_road_segment": "Gandhi Mandapam Rd Underpass",
            "timestamp": "2026-12-01T08:38:00Z",
            "is_simulated": True,
            "data_origin": "Synthetic Chennai Demo Dataset",
        },
        {
            "zone_id": "CHN-Z05",
            "zone_name": "T. Nagar - Mambalam Canal Zone",
            "latitude": 13.0418,
            "longitude": 80.2341,
            "coord_source": COORD_SOURCE_SYNTHETIC,
            "disaster_type": "Urban Waterlogging",
            "water_depth_m": 0.6,
            "people_detected": 14,
            "estimated_population_exposed": 1650,
            "buildings_affected": 9,
            "vehicles_detected": 17,
            "damage_severity": 41,
            "road_accessibility": 64,
            "blocked_road_segment": "Mambalam High Rd Subway",
            "timestamp": "2026-12-01T08:45:00Z",
            "is_simulated": True,
            "data_origin": "Synthetic Chennai Demo Dataset",
        },
        {
            "zone_id": "CHN-Z06",
            "zone_name": "Ennore Creek Coastal Settlement",
            "latitude": 13.2145,
            "longitude": 80.3204,
            "coord_source": COORD_SOURCE_SYNTHETIC,
            "disaster_type": "Cyclone / Storm Surge",
            "water_depth_m": 0.4,
            "people_detected": 8,
            "estimated_population_exposed": 800,
            "buildings_affected": 5,
            "vehicles_detected": 4,
            "damage_severity": 25,
            "road_accessibility": 78,
            "blocked_road_segment": "None (minor tidal waterlogging)",
            "timestamp": "2026-12-01T08:52:00Z",
            "is_simulated": True,
            "data_origin": "Synthetic Chennai Demo Dataset",
        },
    ]

    zones = []
    for z in raw_zones:
        assessment = compute_risk_score(
            damage_severity=z["damage_severity"],
            estimated_population=z["estimated_population_exposed"],
            road_accessibility=z["road_accessibility"],
        )
        z_copy = dict(z)
        z_copy["risk_score"] = assessment.risk_score
        z_copy["priority_level"] = assessment.priority_level
        z_copy["badge_label"] = assessment.badge_label
        z_copy["damage_component"] = assessment.damage_component
        z_copy["exposure_component"] = assessment.exposure_component
        z_copy["inaccessibility_component"] = assessment.inaccessibility_component
        z_copy["risk_explanation"] = assessment.explanation
        zones.append(z_copy)

    zones.sort(key=lambda item: item["risk_score"], reverse=True)
    return zones


def get_chennai_facilities() -> List[Dict[str, Any]]:
    """Return synthetic Chennai hospitals, shelters, and rescue staging points."""
    return [
        {
            "id": "HOSP-01",
            "name": "Apollo Specialty Hospital OMR (Synthetic Ref)",
            "type": "hospital",
            "latitude": 12.9682,
            "longitude": 80.2462,
            "capacity": "120 Emergency Beds",
            "coord_source": COORD_SOURCE_SYNTHETIC,
        },
        {
            "id": "HOSP-02",
            "name": "MIOT International Hospital (Synthetic Ref)",
            "type": "hospital",
            "latitude": 13.0211,
            "longitude": 80.1852,
            "capacity": "180 Trauma & ICU Beds",
            "coord_source": COORD_SOURCE_SYNTHETIC,
        },
        {
            "id": "HOSP-03",
            "name": "Fortis Malar Hospital Adyar (Synthetic Ref)",
            "type": "hospital",
            "latitude": 13.0085,
            "longitude": 80.2586,
            "capacity": "95 Emergency Beds",
            "coord_source": COORD_SOURCE_SYNTHETIC,
        },
        {
            "id": "HOSP-04",
            "name": "Hindu Mission Hospital Tambaram (Synthetic Ref)",
            "type": "hospital",
            "latitude": 12.9249,
            "longitude": 80.1142,
            "capacity": "110 Emergency Beds",
            "coord_source": COORD_SOURCE_SYNTHETIC,
        },
        {
            "id": "SHLT-01",
            "name": "Velachery Govt Higher Sec School Relief Camp",
            "type": "shelter",
            "latitude": 12.9848,
            "longitude": 80.2286,
            "capacity": "650 Evacuees",
            "coord_source": COORD_SOURCE_SYNTHETIC,
        },
        {
            "id": "SHLT-02",
            "name": "Tambaram Municipal Community Relief Hall",
            "type": "shelter",
            "latitude": 12.9295,
            "longitude": 80.1032,
            "capacity": "800 Evacuees",
            "coord_source": COORD_SOURCE_SYNTHETIC,
        },
        {
            "id": "SHLT-03",
            "name": "Anna University Guindy Emergency Shelter",
            "type": "shelter",
            "latitude": 13.0109,
            "longitude": 80.2354,
            "capacity": "1,200 Evacuees",
            "coord_source": COORD_SOURCE_SYNTHETIC,
        },
        {
            "id": "RESC-01",
            "name": "NDRF Staging Base - Guindy",
            "type": "rescue",
            "latitude": 13.0067,
            "longitude": 80.2108,
            "capacity": "2 Swift-Water Boat Squads",
            "coord_source": COORD_SOURCE_SYNTHETIC,
        },
        {
            "id": "RESC-02",
            "name": "TNSDMA Forward Rescue Post - Tambaram",
            "type": "rescue",
            "latitude": 12.9221,
            "longitude": 80.1278,
            "capacity": "1 Amphibious Unit + 1 Medical Van",
            "coord_source": COORD_SOURCE_SYNTHETIC,
        },
        {
            "id": "RESC-03",
            "name": "Coast Guard Aerial Dispatch - Meenambakkam",
            "type": "rescue",
            "latitude": 12.9901,
            "longitude": 80.1693,
            "capacity": "1 Rescue Helicopter",
            "coord_source": COORD_SOURCE_SYNTHETIC,
        },
    ]


def get_blocked_roads() -> List[Dict[str, Any]]:
    """Return synthetic blocked road corridors in Chennai."""
    return [
        {
            "road_id": "BLK-01",
            "name": "Velachery Main Rd & 100ft Bypass",
            "latitude": 12.9788,
            "longitude": 80.2202,
            "status": "Impassable (1.6m floodwater)",
            "coord_source": COORD_SOURCE_SYNTHETIC,
        },
        {
            "road_id": "BLK-02",
            "name": "Mudichur Rd - Outer Ring Access",
            "latitude": 12.9168,
            "longitude": 80.0871,
            "status": "Impassable (1.4m water & debris)",
            "coord_source": COORD_SOURCE_SYNTHETIC,
        },
        {
            "road_id": "BLK-03",
            "name": "Gandhi Mandapam Rd Underpass",
            "latitude": 13.0189,
            "longitude": 80.2412,
            "status": "Submerged Underpass",
            "coord_source": COORD_SOURCE_SYNTHETIC,
        },
    ]


def get_rescue_resources() -> List[Dict[str, Any]]:
    """Return available emergency response teams and equipment (synthetic demo)."""
    return [
        {
            "team_id": "NDRF-ALPHA",
            "team_name": "NDRF Swift-Water Boat Team Alpha",
            "type": "Water Rescue",
            "status": "Available",
            "base": "Guindy Staging Base",
            "vehicles": ["3 Inflatable Motor Boats", "1 High-Clearance 4x4 Truck"],
            "supplies": ["40 Life Jackets", "2 Trauma Kits", "Satellite Radio"],
        },
        {
            "team_id": "TNSDMA-BRAVO",
            "team_name": "TNSDMA Amphibious Squad Bravo",
            "type": "Evacuation & Medical",
            "status": "Available",
            "base": "Tambaram Forward Post",
            "vehicles": ["2 Amphibious Rescue Vehicles", "1 Mobile Medical Van"],
            "supplies": ["60 Emergency Ration Packs", "50 Water Purification Kits", "First Aid"],
        },
        {
            "team_id": "MED-CHARLIE",
            "team_name": "Emergency Medical & Triage Unit Charlie",
            "type": "Medical",
            "status": "Available",
            "base": "Adyar Staging Area",
            "vehicles": ["2 ALS Ambulances", "1 Supply Utility Van"],
            "supplies": ["IV Fluids", "Trauma Dressings", "Insulin & Chronic Meds", "AED"],
        },
        {
            "team_id": "INFRA-DELTA",
            "team_name": "PWD Pump & Debris Clearance Crew Delta",
            "type": "Infrastructure",
            "status": "Available",
            "base": "T. Nagar Depot",
            "vehicles": ["2 High-Capacity Dewatering Pumps", "1 Crane Loader"],
            "supplies": ["Generator Fuel", "Barricades", "Portable Floodlights"],
        },
    ]


def get_recent_incident_alerts() -> List[Dict[str, Any]]:
    """Return recent synthetic alerts for the Command Dashboard."""
    return [
        {
            "alert_id": "ALT-101",
            "timestamp": "2026-12-01 08:50 UTC",
            "zone": "Velachery - Vijayanagar Junction",
            "severity": "Critical",
            "badge": "[CRITICAL]",
            "message": "Synthetic UAV sweep reports 1.6m water depth and 48 stranded civilians near Vijayanagar Bus Stand.",
            "is_simulated": True,
        },
        {
            "alert_id": "ALT-102",
            "timestamp": "2026-12-01 08:44 UTC",
            "zone": "Mudichur - West Tambaram Basin",
            "severity": "Critical",
            "badge": "[CRITICAL]",
            "message": "Synthetic sensor alert: Mudichur Rd blocked; 29 residential structures experiencing ground-floor inundation.",
            "is_simulated": True,
        },
        {
            "alert_id": "ALT-103",
            "timestamp": "2026-12-01 08:36 UTC",
            "zone": "Saidapet - Adyar Riverbank",
            "severity": "High",
            "badge": "[HIGH]",
            "message": "Synthetic flood watch: Adyar embankment overflow impacting 18 structures; approach bridge restricted.",
            "is_simulated": True,
        },
        {
            "alert_id": "ALT-104",
            "timestamp": "2026-12-01 08:25 UTC",
            "zone": "Kotturpuram Low-Lying Stretch",
            "severity": "High",
            "badge": "[HIGH]",
            "message": "Synthetic alert: Gandhi Mandapam underpass submerged; 11 vehicles stranded.",
            "is_simulated": True,
        },
    ]


def build_demo_detection_records() -> List[Dict[str, Any]]:
    """Build clearly labelled synthetic detection records (no invented bounding boxes)."""
    zones = get_chennai_demo_zones()
    records: List[Dict[str, Any]] = []
    idx = 1

    for zone in zones:
        entries = [
            ("person", zone["people_detected"], zone["priority_level"]),
            ("building_affected", zone["buildings_affected"], zone["priority_level"]),
            ("vehicle", zone["vehicles_detected"], zone["priority_level"]),
        ]
        for obj_class, count, damage_cls in entries:
            records.append(
                {
                    "record_id": f"DET-{idx:03d}",
                    "timestamp": zone["timestamp"],
                    "zone_name": zone["zone_name"],
                    "object_class": obj_class,
                    "count": count,
                    "damage_classification": damage_cls,
                    "latitude": zone["latitude"],
                    "longitude": zone["longitude"],
                    "coord_source": zone["coord_source"],
                    "detection_method": "Synthetic Chennai Demo Dataset",
                    "confidence": None,
                    "bbox": None,
                    "is_simulated": True,
                }
            )
            idx += 1

    return records


def utc_now_iso() -> str:
    """Return current UTC ISO timestamp."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
