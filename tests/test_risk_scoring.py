"""Tests for transparent disaster risk scoring and priority classification."""

from disaster_ai.risk_scoring import (
    classify_priority,
    compute_risk_score,
    normalize_population_exposure,
)


def test_critical_priority_threshold():
    res = compute_risk_score(damage_severity=90, estimated_population=4500, road_accessibility=10)
    assert res.priority_level == "Critical"
    assert res.badge_label == "[CRITICAL]"
    assert res.risk_score >= 75.0
    assert "damage" in res.explanation.lower()


def test_high_medium_low_thresholds():
    high_res = compute_risk_score(damage_severity=65, estimated_population=2500, road_accessibility=40)
    assert high_res.priority_level == "High"

    med_res = compute_risk_score(damage_severity=40, estimated_population=1500, road_accessibility=70)
    assert med_res.priority_level == "Medium"

    low_res = compute_risk_score(damage_severity=15, estimated_population=200, road_accessibility=95)
    assert low_res.priority_level == "Low"


def test_score_clamping_and_component_sum():
    res = compute_risk_score(damage_severity=150, estimated_population=50000, road_accessibility=-20)
    assert res.risk_score == 100.0
    assert res.damage_component == 45.0
    assert res.exposure_component == 35.0
    assert res.inaccessibility_component == 20.0


def test_population_normalization_bounds():
    assert normalize_population_exposure(0) == 0.0
    assert normalize_population_exposure(-10) == 0.0
    assert normalize_population_exposure(2500, cap=5000) == 50.0
    assert normalize_population_exposure(10000, cap=5000) == 100.0


def test_classify_priority_boundaries():
    assert classify_priority(75.0)[0] == "Critical"
    assert classify_priority(55.0)[0] == "High"
    assert classify_priority(30.0)[0] == "Medium"
    assert classify_priority(29.9)[0] == "Low"
