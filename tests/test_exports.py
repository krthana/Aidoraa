"""Tests for CSV, GeoJSON, and SITREP exports."""

import csv
import io
import json

from disaster_ai.demo_data import build_demo_detection_records, get_chennai_demo_zones
from disaster_ai.exports import (
    generate_disaster_summary_markdown,
    has_real_bounding_boxes,
    records_to_csv_bytes,
    records_to_geojson_string,
)


def test_csv_export_omits_bbox_when_simulated():
    records = build_demo_detection_records()
    assert has_real_bounding_boxes(records) is False

    csv_text = records_to_csv_bytes(records).decode("utf-8")
    reader = csv.DictReader(io.StringIO(csv_text))
    assert "bbox_x1_y1_x2_y2" not in (reader.fieldnames or [])
    rows = list(reader)
    assert len(rows) == len(records)


def test_csv_export_includes_bbox_only_for_real_detections():
    records = [
        {
            "record_id": "REAL-1",
            "timestamp": "2026-12-01T09:00:00Z",
            "zone_name": "Velachery",
            "object_class": "person",
            "count": 1,
            "damage_classification": "Critical",
            "latitude": 12.9792,
            "longitude": 80.2215,
            "coord_source": "ACTUAL_UAV_GPS_METADATA",
            "detection_method": "YOLOv8",
            "confidence": 0.91,
            "bbox": [10.0, 20.0, 100.0, 200.0],
            "is_simulated": False,
        }
    ]
    assert has_real_bounding_boxes(records) is True
    csv_text = records_to_csv_bytes(records).decode("utf-8")
    reader = csv.DictReader(io.StringIO(csv_text))
    assert "bbox_x1_y1_x2_y2" in (reader.fieldnames or [])


def test_geojson_export_valid_feature_collection():
    records = build_demo_detection_records()
    geojson_str = records_to_geojson_string(records)
    parsed = json.loads(geojson_str)
    assert parsed["type"] == "FeatureCollection"
    assert len(parsed["features"]) == len(records)
    first = parsed["features"][0]
    assert first["geometry"]["type"] == "Point"
    # GeoJSON coordinates must be [longitude, latitude]
    lon, lat = first["geometry"]["coordinates"]
    assert 79.0 < lon < 81.0
    assert 12.0 < lat < 14.0
    assert "bbox" not in first["properties"]


def test_summary_markdown_generation():
    zones = get_chennai_demo_zones()
    md = generate_disaster_summary_markdown("Chennai Flood Demo", zones)
    assert "AIDORA Situation Report" in md
    assert "Velachery" in md
