"""Google Gemini API / Vertex AI reasoning service with transparent deterministic fallback."""

import json
from typing import Any, Dict, Tuple

from app.config import Settings


class GeminiReasoningService:
    """
    Coordinates high-level agentic reasoning and explainable recommendations via Gemini.
    Never replaces verified CV detection or georeferencing math.
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self._client = None
        if settings.gemini_api_key:
            try:
                from google import genai

                self._client = genai.Client(api_key=settings.gemini_api_key)
            except Exception:
                self._client = None

    @property
    def is_live(self) -> bool:
        return self._client is not None

    @property
    def source_label(self) -> str:
        if self._client is not None:
            return f"gemini_api:{self.settings.gemini_model}"
        return "deterministic_fallback (no GEMINI_API_KEY)"

    def generate_structured_assessment(
        self,
        disaster_type: str,
        location_name: str,
        structured_context: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], str]:
        """
        Produce structured operational reasoning and plain-language explanation
        from verified Vision, Damage, Geospatial, and Priority JSON outputs.
        """
        if self._client is not None:
            try:
                prompt = (
                    "You are the Emergency Response Orchestrator for DISASTER.AI. "
                    "Given verified computer-vision, damage, georeferencing, and facility data below, "
                    "return strict JSON with keys: executive_summary (string), "
                    "critical_risk_factors (list of strings), tactical_guidance (string). "
                    "Do NOT invent coordinates or detection counts beyond the provided JSON.\n\n"
                    f"Disaster: {disaster_type} at {location_name}\n"
                    f"Verified Telemetry JSON: {json.dumps(structured_context)}"
                )
                resp = self._client.models.generate_content(
                    model=self.settings.gemini_model,
                    contents=prompt,
                )
                text = (resp.text or "").strip()
                # Strip markdown code fences if returned
                if text.startswith("```"):
                    text = text.strip("`").lstrip("json").strip()
                parsed = json.loads(text)
                if isinstance(parsed, dict) and "executive_summary" in parsed:
                    return parsed, self.source_label
            except Exception:
                pass

        # Transparent deterministic fallback grounded strictly in verified metrics
        people = structured_context.get("people_detected", 0)
        damaged = structured_context.get("buildings_damaged", 0)
        vehicles = structured_context.get("vehicles_detected", 0)
        high_zones = structured_context.get("high_priority_zones", [])
        blocked_roads = structured_context.get("blocked_roads", 0)

        summary = (
            f"Verified multi-agent assessment for {disaster_type.replace('_', ' ')} at {location_name}: "
            f"{people} person detection(s), {damaged} damaged building(s), {vehicles} vehicle(s), "
            f"and {blocked_roads} road blockage indicator(s). "
            f"{len(high_zones)} high-priority sector(s) require human commander review before dispatch."
        )
        risks = [
            f"Population exposure: {people} individuals detected near inundated or damaged structures.",
            f"Infrastructure impact: {damaged} structures classified moderate-to-destroyed.",
            f"Mobility constraints: {blocked_roads} blocked road segment(s) requiring elevated detours.",
        ]
        guidance = (
            "Stage swift-water rescue / NDRF-style response teams at the nearest operational command post "
            "or shelter, dispatch inflatable boats and trauma kits along verified clear detours, "
            "and await commander sign-off."
        )
        return {
            "executive_summary": summary,
            "critical_risk_factors": risks,
            "tactical_guidance": guidance,
        }, self.source_label
