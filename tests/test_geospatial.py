"""Tests for geospatial calculations, EXIF GPS extraction, and positional accuracy."""

import io
from fractions import Fraction
from PIL import Image

from disaster_ai.demo_data import get_chennai_facilities
from disaster_ai.geospatial import (
    COORD_SOURCE_UAV_EXIF,
    build_google_maps_directions_url,
    evaluate_positional_accuracy,
    extract_uav_exif_gps,
    find_nearest_facilities,
    haversine_km,
    haversine_meters,
)


def test_haversine_distance_sanity():
    # Velachery to Saidapet is roughly ~4.5 - 5 km
    dist_km = haversine_km(12.9792, 80.2215, 13.0213, 80.2231)
    assert 4.0 < dist_km < 5.5
    assert haversine_meters(12.9792, 80.2215, 12.9792, 80.2215) == 0.0


def test_nearest_facilities_sorting():
    facilities = get_chennai_facilities()
    hospitals = find_nearest_facilities(12.9792, 80.2215, facilities, facility_type="hospital", limit=2)
    assert len(hospitals) == 2
    assert hospitals[0]["distance_km"] <= hospitals[1]["distance_km"]
    assert "google.com/maps/dir" in hospitals[0]["maps_url"]


def test_positional_accuracy_honesty_without_ground_truth():
    acc = evaluate_positional_accuracy([(12.9792, 80.2215)], [])
    assert acc["measured"] is False
    assert acc["mean_error_m"] is None


def test_positional_accuracy_with_ground_truth():
    # ~111m difference in latitude (0.001 deg)
    acc = evaluate_positional_accuracy([(12.9802, 80.2215)], [(12.9792, 80.2215)])
    assert acc["measured"] is True
    assert acc["sample_count"] == 1
    assert 100.0 < acc["mean_error_m"] < 120.0


def test_exif_gps_extraction_absent_and_present():
    # Plain image without EXIF returns None
    buf_no_exif = io.BytesIO()
    Image.new("RGB", (20, 20), color=(0, 0, 0)).save(buf_no_exif, format="JPEG")
    assert extract_uav_exif_gps(buf_no_exif.getvalue()) is None

    # Image with synthetic EXIF GPS IFD returns ACTUAL_UAV_GPS_METADATA
    img = Image.new("RGB", (20, 20), color=(255, 255, 255))
    exif = img.getexif()
    # Tag 34853 is GPSInfo
    exif[34853] = {
        1: "N",
        2: (Fraction(13, 1), Fraction(4, 1), Fraction(57, 1)),
        3: "E",
        4: (Fraction(80, 1), Fraction(16, 1), Fraction(14, 1)),
        6: Fraction(45, 1),
    }
    buf_with_exif = io.BytesIO()
    img.save(buf_with_exif, format="JPEG", exif=exif)
    gps = extract_uav_exif_gps(buf_with_exif.getvalue())
    assert gps is not None
    assert gps.coord_source == COORD_SOURCE_UAV_EXIF
    assert 13.0 < gps.latitude < 13.2
    assert 80.2 < gps.longitude < 80.4
    assert gps.altitude_m == 45.0


def test_google_maps_url_format():
    url = build_google_maps_directions_url(12.9792, 80.2215, 13.0067, 80.2108)
    assert url.startswith("https://www.google.com/maps/dir/?api=1")
    assert "destination=12.979200,80.221500" in url
    assert "origin=13.006700,80.210800" in url
