"""Export helpers for CSV, GeoJSON, and structured disaster summary reports."""

from __future__ import annotations

import json
from typing import Any, Dict, List

import pandas as pd


def has_real_bounding_boxes(records: List[Dict[str, Any]]) -> bool:
    """Return True only if at least one record has an actual non-empty bounding box."""
    for rec in records:
        bbox = rec.get("bbox")
        if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            return True
    return False


def records_to_dataframe(records: List[Dict[str, Any]]) -> pd.DataFrame:
    """Convert detection records to a clean DataFrame.

    Includes bounding box columns ONLY when actual detections with bounding boxes exist.
    """
    include_bbox = has_real_bounding_boxes(records)
    include_frame_ts = any(rec.get("frame_timestamp_sec") is not None for rec in records)
    rows = []
    for rec in records:
        row: Dict[str, Any] = {
            "record_id": rec.get("record_id", ""),
            "timestamp": rec.get("timestamp", ""),
            "zone_name": rec.get("zone_name", ""),
            "object_class": rec.get("object_class", ""),
            "count": rec.get("count", 1),
            "damage_classification": rec.get("damage_classification", "Unknown"),
            "latitude": rec.get("latitude"),
            "longitude": rec.get("longitude"),
            "coord_source": rec.get("coord_source", ""),
            "detection_method": rec.get("detection_method", ""),
            "confidence": rec.get("confidence"),
            "is_simulated": bool(rec.get("is_simulated", False)),
        }
        if include_frame_ts:
            row["frame_timestamp_sec"] = rec.get("frame_timestamp_sec")
        if include_bbox:
            bbox = rec.get("bbox")
            row["bbox_x1_y1_x2_y2"] = json.dumps(bbox) if bbox is not None else ""
        rows.append(row)

    return pd.DataFrame(rows)


def records_to_csv_bytes(records: List[Dict[str, Any]]) -> bytes:
    """Serialize detection records to UTF-8 CSV bytes."""
    df = records_to_dataframe(records)
    return df.to_csv(index=False).encode("utf-8")


def records_to_geojson_string(records: List[Dict[str, Any]]) -> str:
    """Serialize georeferenced detection records to a GeoJSON FeatureCollection string."""
    include_bbox = has_real_bounding_boxes(records)
    features = []

    for rec in records:
        lat = rec.get("latitude")
        lon = rec.get("longitude")
        if lat is None or lon is None:
            continue

        props: Dict[str, Any] = {
            "record_id": rec.get("record_id", ""),
            "timestamp": rec.get("timestamp", ""),
            "zone_name": rec.get("zone_name", ""),
            "object_class": rec.get("object_class", ""),
            "count": rec.get("count", 1),
            "damage_classification": rec.get("damage_classification", "Unknown"),
            "coord_source": rec.get("coord_source", ""),
            "detection_method": rec.get("detection_method", ""),
            "confidence": rec.get("confidence"),
            "is_simulated": bool(rec.get("is_simulated", False)),
        }
        if include_bbox and rec.get("bbox") is not None:
            props["bbox"] = rec.get("bbox")
        if rec.get("frame_timestamp_sec") is not None:
            props["frame_timestamp_sec"] = rec.get("frame_timestamp_sec")

        features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [float(lon), float(lat)],
                },
                "properties": props,
            }
        )

    collection = {
        "type": "FeatureCollection",
        "features": features,
    }
    return json.dumps(collection, indent=2)


def generate_disaster_summary_markdown(
    scenario_title: str,
    zones: List[Dict[str, Any]],
    agent_results: Dict[str, Any] | None = None,
    approved_actions: List[Dict[str, Any]] | None = None,
) -> str:
    """Generate a structured Markdown situation report (SITREP)."""
    total_people = sum(int(z.get("people_detected", 0)) for z in zones)
    total_buildings = sum(int(z.get("buildings_affected", 0)) for z in zones)
    total_vehicles = sum(int(z.get("vehicles_detected", 0)) for z in zones)
    critical_count = sum(1 for z in zones if z.get("priority_level") == "Critical")

    lines = [
        f"# AIDORA Situation Report (SITREP)",
        f"**Scenario:** {scenario_title}",
        "",
        "## Executive Metrics",
        f"- **Affected Locations:** {len(zones)}",
        f"- **Critical Priority Zones:** {critical_count}",
        f"- **People Detected / Exposed:** {total_people} (zone detections)",
        f"- **Buildings Affected:** {total_buildings}",
        f"- **Vehicles Detected:** {total_vehicles}",
        "",
        "## Priority Zone Breakdown",
    ]

    for z in zones:
        lines.append(
            f"- **{z.get('zone_name')}** | Priority: **{z.get('priority_level')}** "
            f"(Score: {z.get('risk_score')}/100) | Coord Source: `{z.get('coord_source')}` "
            f"| ({z.get('latitude')}, {z.get('longitude')})"
        )

    if agent_results and "emergency_response" in agent_results:
        resp = agent_results["emergency_response"]
        lines.extend(
            [
                "",
                "## Agentic AI Emergency Recommendations",
                f"- **Execution Mode:** {resp.get('mode', 'Simulated')}",
                f"- **Summary:** {resp.get('summary', 'See Emergency Response Planner.')}",
            ]
        )

    lines.extend(["", "## Human-Approved Actions"])
    if approved_actions:
        for act in approved_actions:
            lines.append(
                f"- [{act.get('status', 'APPROVED')}] {act.get('zone_name')} - "
                f"{act.get('team_name')} (Approved by {act.get('approved_by', 'Operator')} at {act.get('timestamp', '')})"
            )
    else:
        lines.append("- No actions finalized yet (awaiting human operator approval).")

    return "\n".join(lines)
