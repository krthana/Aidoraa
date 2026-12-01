"""Transparent disaster risk scoring and priority classification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

# Transparent, auditable weights summing to 1.0
WEIGHT_DAMAGE = 0.45
WEIGHT_EXPOSURE = 0.35
WEIGHT_INACCESSIBILITY = 0.20

# Reference population cap for normalizing exposure into 0-100 scale
EXPOSURE_NORMALIZATION_CAP = 5000


@dataclass(frozen=True)
class RiskAssessment:
    """Structured risk assessment with transparent factor breakdown."""

    risk_score: float
    priority_level: str
    badge_label: str
    damage_component: float
    exposure_component: float
    inaccessibility_component: float
    explanation: str


def clamp_score(value: float, low: float = 0.0, high: float = 100.0) -> float:
    """Clamp numeric score into [low, high]."""
    return max(low, min(high, float(value)))


def normalize_population_exposure(
    estimated_population: int,
    cap: int = EXPOSURE_NORMALIZATION_CAP,
) -> float:
    """Convert raw affected population count to a bounded 0-100 exposure score."""
    if estimated_population <= 0 or cap <= 0:
        return 0.0
    return clamp_score((float(estimated_population) / float(cap)) * 100.0)


def classify_priority(risk_score: float) -> tuple[str, str]:
    """Map composite risk score (0-100) to priority level and accessible badge."""
    if risk_score >= 75.0:
        return "Critical", "[CRITICAL]"
    if risk_score >= 55.0:
        return "High", "[HIGH]"
    if risk_score >= 30.0:
        return "Medium", "[MEDIUM]"
    return "Low", "[LOW]"


def compute_risk_score(
    damage_severity: float,
    estimated_population: int,
    road_accessibility: float,
    population_cap: int = EXPOSURE_NORMALIZATION_CAP,
) -> RiskAssessment:
    """Compute transparent risk score from damage, population exposure, and road access.

    Parameters:
        damage_severity: 0 (no damage) to 100 (catastrophic damage).
        estimated_population: Estimated exposed residents in the zone.
        road_accessibility: 0 (completely blocked/isolated) to 100 (fully passable).
    """
    dmg = clamp_score(damage_severity)
    acc = clamp_score(road_accessibility)
    inaccessibility = 100.0 - acc
    exposure_norm = normalize_population_exposure(estimated_population, cap=population_cap)

    dmg_contrib = round(WEIGHT_DAMAGE * dmg, 2)
    exp_contrib = round(WEIGHT_EXPOSURE * exposure_norm, 2)
    inacc_contrib = round(WEIGHT_INACCESSIBILITY * inaccessibility, 2)
    total = round(clamp_score(dmg_contrib + exp_contrib + inacc_contrib), 2)

    level, badge = classify_priority(total)

    reasons = []
    if dmg >= 70:
        reasons.append(f"severe infrastructure damage ({dmg:.0f}/100)")
    elif dmg >= 45:
        reasons.append(f"moderate-to-high damage ({dmg:.0f}/100)")
    else:
        reasons.append(f"limited damage ({dmg:.0f}/100)")

    reasons.append(f"~{max(0, int(estimated_population)):,} people exposed")

    if acc <= 30:
        reasons.append(f"severely restricted road access ({acc:.0f}/100 passable)")
    elif acc <= 60:
        reasons.append(f"partially disrupted road access ({acc:.0f}/100 passable)")
    else:
        reasons.append(f"roads mostly passable ({acc:.0f}/100)")

    explanation = (
        f"Score {total:.1f}/100 ({level}): Driven by "
        + ", ".join(reasons)
        + f". Breakdown = {dmg_contrib:.1f} (damage) + {exp_contrib:.1f} (exposure) + {inacc_contrib:.1f} (road blockage)."
    )

    return RiskAssessment(
        risk_score=total,
        priority_level=level,
        badge_label=badge,
        damage_component=dmg_contrib,
        exposure_component=exp_contrib,
        inaccessibility_component=inacc_contrib,
        explanation=explanation,
    )


def score_breakdown_dict(assessment: RiskAssessment) -> Dict[str, object]:
    """Serialize RiskAssessment to JSON-friendly dictionary."""
    return {
        "risk_score": assessment.risk_score,
        "priority_level": assessment.priority_level,
        "badge_label": assessment.badge_label,
        "damage_component": assessment.damage_component,
        "exposure_component": assessment.exposure_component,
        "inaccessibility_component": assessment.inaccessibility_component,
        "explanation": assessment.explanation,
    }
