"""Step 3: Damage Assessment Agent — classifies structural and corridor damage."""

import time
from collections import Counter
from typing import Any, Dict, List, Tuple

from app.models.schemas import AgentStepState, DamageLevel, DisasterType
from app.services.cv_service import RawDetection


class DamageAssessmentAgent:
    name = "Damage Assessment Agent"
    step_number = 3

    def classify(self, det: RawDetection, disaster_type: DisasterType) -> Tuple[DamageLevel, float, str]:
        if det.object_class == "building":
            score = min(1.0, round(det.structural_fragmentation * 0.55 + det.flood_overlap * 0.45, 3))
            if score >= 0.78:
                return DamageLevel.DESTROYED, score, (
                    f"Severe structural fragmentation ({det.structural_fragmentation:.2f}) "
                    f"combined with {det.flood_overlap:.0%} flood inundation."
                )
            if score >= 0.55:
                return DamageLevel.SEVERE, score, (
                    f"High flood perimeter overlap ({det.flood_overlap:.0%}) and roof/wall distress."
                )
            if score >= 0.34:
                return DamageLevel.MODERATE, score, (
                    f"Moderate water contact ({det.flood_overlap:.0%}) around foundation."
                )
            return DamageLevel.LOW, score, "Intact structure with minimal hazard contact."

        if det.object_class == "road_block":
            return DamageLevel.SEVERE, 0.82, "Roadway inundated or obstructed by debris; impassable for standard vehicles."

        if det.object_class == "flood_zone":
            return DamageLevel.SEVERE, 0.76, f"Active {disaster_type.value} hazard zone."

        if det.object_class == "vehicle":
            if det.flood_overlap >= 0.35:
                return DamageLevel.SEVERE, 0.72, "Vehicle partially submerged or stranded in floodwater."
            return DamageLevel.MODERATE, 0.42, "Vehicle positioned in affected perimeter."

        # person
        if det.flood_overlap >= 0.25:
            return DamageLevel.SEVERE, 0.85, "Person detected inside or adjacent to active floodwater."
        return DamageLevel.MODERATE, 0.48, "Person detected in disaster sector."

    def run(
        self,
        raw_detections: List[RawDetection],
        disaster_type: DisasterType,
    ) -> Tuple[List[Dict[str, Any]], AgentStepState]:
        t0 = time.perf_counter()
        enriched: List[Dict[str, Any]] = []
        dmg_counts: Counter = Counter()

        for idx, det in enumerate(raw_detections):
            level, score, reason = self.classify(det, disaster_type)
            if det.object_class == "building":
                dmg_counts[level.value] += 1
            enriched.append(
                {
                    "index": idx,
                    "raw": det,
                    "damage_level": level,
                    "damage_score": score,
                    "damage_reason": reason,
                }
            )

        building_scores = [e["damage_score"] for e in enriched if e["raw"].object_class == "building"]
        mean_bldg_dmg = round(sum(building_scores) / len(building_scores), 3) if building_scores else 0.0
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        state = AgentStepState(
            step_number=self.step_number,
            agent_name=self.name,
            status="completed",
            current_task="Infrastructure damage classification (low / moderate / severe / destroyed)",
            input_received={
                "detections_received": len(raw_detections),
                "disaster_type": disaster_type.value,
            },
            analysis_result={
                "building_damage_breakdown": dict(dmg_counts),
                "mean_building_damage_score": mean_bldg_dmg,
                "blocked_corridors": sum(1 for d in raw_detections if d.object_class == "road_block"),
            },
            confidence=0.84 if enriched else 0.0,
            uncertainty_note="Structural damage inferred from top-down RGB fragmentation and floodwater adjacency; interior damage requires ground inspection.",
            output_to_next_agent={
                "classified_objects": len(enriched),
                "building_damage_breakdown": dict(dmg_counts),
                "mean_building_damage_score": mean_bldg_dmg,
            },
            duration_ms=duration_ms,
            reasoning_source="structural_cv_heuristic",
        )
        return enriched, state
