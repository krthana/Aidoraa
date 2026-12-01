"""Georeferencing accuracy evaluation against ground-truth coordinates."""

import math
from statistics import median
from typing import Dict, List

from app.models.schemas import GeorefEvaluationResult, GroundTruthPair

EARTH_RADIUS_M = 6371000.0


def haversine_distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in metres between two WGS84 coordinates."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)

    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    return EARTH_RADIUS_M * c


def evaluate_georeferencing_accuracy(
    pairs: List[GroundTruthPair],
    validation_source: str = "user_supplied_gcp",
    target_threshold_m: float = 10.0,
) -> GeorefEvaluationResult:
    """Evaluate estimated coordinates against supplied ground-truth checkpoints."""
    errors: List[float] = []
    per_point: List[Dict[str, object]] = []

    for pair in pairs:
        err_m = haversine_distance_m(
            pair.estimated_lat,
            pair.estimated_lon,
            pair.ground_truth_lat,
            pair.ground_truth_lon,
        )
        errors.append(err_m)
        per_point.append(
            {
                "label": pair.label,
                "estimated": [pair.estimated_lat, pair.estimated_lon],
                "ground_truth": [pair.ground_truth_lat, pair.ground_truth_lon],
                "error_m": round(err_m, 3),
                "within_target": err_m <= target_threshold_m,
            }
        )

    mean_err = sum(errors) / len(errors)
    med_err = median(errors)
    max_err = max(errors)
    rmse = math.sqrt(sum(e * e for e in errors) / len(errors))
    achieved = mean_err <= target_threshold_m

    return GeorefEvaluationResult(
        sample_count=len(pairs),
        mean_error_m=round(mean_err, 3),
        median_error_m=round(med_err, 3),
        max_error_m=round(max_err, 3),
        rmse_m=round(rmse, 3),
        target_threshold_m=target_threshold_m,
        target_achieved=achieved,
        validation_source=validation_source,
        per_point_errors_m=per_point,
        honesty_notice=(
            f"Accuracy metrics computed strictly against {len(pairs)} supplied checkpoint(s) "
            f"(source: {validation_source}). Do not generalize beyond validated survey conditions."
        ),
    )
