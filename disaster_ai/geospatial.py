"""Georeferencing, EXIF UAV GPS parsing, distance calculations, and accuracy metrics."""

from __future__ import annotations

import io
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from PIL import ExifTags, Image

EARTH_RADIUS_METERS = 6_371_000.0

COORD_SOURCE_UAV_EXIF = "ACTUAL_UAV_GPS_METADATA"
COORD_SOURCE_ESTIMATED = "ESTIMATED_COORDINATE"
COORD_SOURCE_SYNTHETIC = "SYNTHETIC_DEMO_COORDINATE"


@dataclass(frozen=True)
class GeoPoint:
    """Georeferenced coordinate with explicit provenance."""

    latitude: float
    longitude: float
    coord_source: str
    altitude_m: Optional[float] = None
    note: str = ""


def haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance between two WGS84 points in meters."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)

    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    return EARTH_RADIUS_METERS * c


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in kilometers."""
    return haversine_meters(lat1, lon1, lat2, lon2) / 1000.0


def _ratio_to_float(val: Any) -> float:
    if isinstance(val, tuple) and len(val) == 2:
        num, den = val
        return float(num) / float(den) if den else 0.0
    return float(val)


def _dms_to_decimal(dms: Any, ref: str) -> Optional[float]:
    try:
        deg = _ratio_to_float(dms[0])
        minutes = _ratio_to_float(dms[1])
        seconds = _ratio_to_float(dms[2])
        decimal = deg + (minutes / 60.0) + (seconds / 3600.0)
        if ref in ("S", "W"):
            decimal = -decimal
        return round(decimal, 6)
    except (IndexError, TypeError, ValueError, ZeroDivisionError):
        return None


def extract_uav_exif_gps(image_bytes: bytes) -> Optional[GeoPoint]:
    """Extract actual GPS metadata from UAV/drone image EXIF tags when available.

    Returns None if no valid EXIF GPS metadata exists in the image.
    """
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            exif = img.getexif()
            if not exif:
                return None

            gps_ifd = None
            for tag_id, value in exif.items():
                tag_name = ExifTags.TAGS.get(tag_id, tag_id)
                if tag_name == "GPSInfo":
                    gps_ifd = exif.get_ifd(tag_id) if hasattr(exif, "get_ifd") else value
                    break

            if not gps_ifd:
                return None

            gps_parsed: Dict[str, Any] = {}
            for key, val in gps_ifd.items():
                gps_parsed[ExifTags.GPSTAGS.get(key, key)] = val

            lat_raw = gps_parsed.get("GPSLatitude")
            lat_ref = gps_parsed.get("GPSLatitudeRef", "N")
            lon_raw = gps_parsed.get("GPSLongitude")
            lon_ref = gps_parsed.get("GPSLongitudeRef", "E")

            if not lat_raw or not lon_raw:
                return None

            lat = _dms_to_decimal(lat_raw, str(lat_ref))
            lon = _dms_to_decimal(lon_raw, str(lon_ref))
            if lat is None or lon is None:
                return None

            alt = None
            if "GPSAltitude" in gps_parsed:
                try:
                    alt = round(_ratio_to_float(gps_parsed["GPSAltitude"]), 2)
                except (TypeError, ValueError, ZeroDivisionError):
                    alt = None

            return GeoPoint(
                latitude=lat,
                longitude=lon,
                coord_source=COORD_SOURCE_UAV_EXIF,
                altitude_m=alt,
                note="Extracted directly from image EXIF GPS metadata.",
            )
    except Exception:
        return None


def evaluate_positional_accuracy(
    measured_points: List[Tuple[float, float]],
    ground_truth_points: List[Tuple[float, float]],
) -> Dict[str, Any]:
    """Evaluate positional accuracy using supplied ground-truth coordinates.

    Honesty guarantee: never reports a mean positional error below 10m unless
    actual ground-truth paired measurements yield that result.
    """
    if not measured_points or not ground_truth_points:
        return {
            "measured": False,
            "sample_count": 0,
            "mean_error_m": None,
            "max_error_m": None,
            "rmse_m": None,
            "status": "Not measured (ground-truth coordinates not supplied).",
        }

    pair_count = min(len(measured_points), len(ground_truth_points))
    errors_m = [
        haversine_meters(
            measured_points[i][0],
            measured_points[i][1],
            ground_truth_points[i][0],
            ground_truth_points[i][1],
        )
        for i in range(pair_count)
    ]

    mean_err = sum(errors_m) / pair_count
    max_err = max(errors_m)
    rmse = math.sqrt(sum(e * e for e in errors_m) / pair_count)

    return {
        "measured": True,
        "sample_count": pair_count,
        "mean_error_m": round(mean_err, 2),
        "max_error_m": round(max_err, 2),
        "rmse_m": round(rmse, 2),
        "errors_m": [round(e, 2) for e in errors_m],
        "status": f"Measured across {pair_count} ground-truth point(s).",
    }


def find_nearest_facilities(
    lat: float,
    lon: float,
    facilities: List[Dict[str, Any]],
    facility_type: Optional[str] = None,
    limit: int = 3,
) -> List[Dict[str, Any]]:
    """Return nearest facilities sorted by Haversine distance in kilometers."""
    candidates = [
        f for f in facilities if facility_type is None or f.get("type") == facility_type
    ]
    enriched = []
    for fac in candidates:
        dist_km = haversine_km(lat, lon, float(fac["latitude"]), float(fac["longitude"]))
        item = dict(fac)
        item["distance_km"] = round(dist_km, 2)
        item["maps_url"] = build_google_maps_directions_url(
            float(fac["latitude"]),
            float(fac["longitude"]),
            origin_lat=lat,
            origin_lon=lon,
        )
        enriched.append(item)

    enriched.sort(key=lambda x: x["distance_km"])
    return enriched[: max(1, limit)]


def build_google_maps_directions_url(
    dest_lat: float,
    dest_lon: float,
    origin_lat: Optional[float] = None,
    origin_lon: Optional[float] = None,
) -> str:
    """Build a standard Google Maps navigation link."""
    base = f"https://www.google.com/maps/dir/?api=1&destination={dest_lat:.6f},{dest_lon:.6f}"
    if origin_lat is not None and origin_lon is not None:
        base += f"&origin={origin_lat:.6f},{origin_lon:.6f}"
    return base
