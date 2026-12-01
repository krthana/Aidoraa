"""Geospatial caching, facility proximity, and accessible route planning service."""

import time
from typing import Any, Dict, List, Tuple

from app.config import Settings
from app.georeferencing.evaluator import haversine_distance_m
from app.models.schemas import Facility, RoutePoint


class MapsRoutingService:
    """Provides cached facility queries and flood-aware accessible routing."""

    def __init__(self, settings: Settings, cache_ttl_sec: int = 120):
        self.settings = settings
        self.cache_ttl_sec = cache_ttl_sec
        self._cache: Dict[str, Tuple[float, Any]] = {}

    @property
    def mode(self) -> str:
        return "google_maps_live" if self.settings.google_maps_api_key else "local_cached_geospatial"

    def get_cached(self, key: str) -> Any:
        entry = self._cache.get(key)
        if not entry:
            return None
        expires_at, value = entry
        if time.time() > expires_at:
            self._cache.pop(key, None)
            return None
        return value

    def set_cached(self, key: str, value: Any) -> None:
        self._cache[key] = (time.time() + self.cache_ttl_sec, value)

    def clear_cache(self) -> None:
        self._cache.clear()

    def nearest_accessible_facility(
        self,
        lat: float,
        lon: float,
        facilities: List[Facility],
        preferred_types: Tuple[str, ...] = ("command_post", "hospital", "shelter"),
    ) -> Tuple[Facility | None, float]:
        cache_key = f"nearest:{round(lat, 4)}:{round(lon, 4)}:{','.join(preferred_types)}:{len(facilities)}"
        cached = self.get_cached(cache_key)
        if cached is not None:
            return cached

        candidates = [
            f for f in facilities
            if f.accessible and f.status != "blocked" and f.facility_type in preferred_types
        ]
        if not candidates:
            candidates = [f for f in facilities if f.accessible and f.status != "blocked"]

        best_fac = None
        best_dist_m = float("inf")
        for fac in candidates:
            d = haversine_distance_m(lat, lon, fac.latitude, fac.longitude)
            if d < best_dist_m:
                best_dist_m = d
                best_fac = fac

        result = (best_fac, round(best_dist_m / 1000.0, 2) if best_fac else 0.0)
        self.set_cached(cache_key, result)
        return result

    def compute_accessible_route(
        self,
        origin_lat: float,
        origin_lon: float,
        dest_lat: float,
        dest_lon: float,
        blocked_points: List[Facility],
    ) -> Tuple[List[RoutePoint], float, int, str]:
        """
        Compute a safe detour route avoiding blocked/flooded road markers.
        Returns (waypoints, distance_km, eta_min, accessibility_status).
        """
        cache_key = (
            f"route:{round(origin_lat,4)},{round(origin_lon,4)}->"
            f"{round(dest_lat,4)},{round(dest_lon,4)}:b{len(blocked_points)}"
        )
        cached = self.get_cached(cache_key)
        if cached is not None:
            return cached

        mid_lat = (origin_lat + dest_lat) / 2.0
        mid_lon = (origin_lon + dest_lon) / 2.0

        detour_needed = False
        for blk in blocked_points:
            d_mid = haversine_distance_m(mid_lat, mid_lon, blk.latitude, blk.longitude)
            if d_mid < 650.0:
                detour_needed = True
                # Shift midpoint perpendicular/north-east away from blocked corridor
                mid_lat += 0.0045
                mid_lon += 0.0040

        waypoints = [
            RoutePoint(lat=round(origin_lat, 6), lon=round(origin_lon, 6)),
            RoutePoint(
                lat=round((origin_lat + mid_lat) / 2.0 + (0.0012 if detour_needed else 0.0), 6),
                lon=round((origin_lon + mid_lon) / 2.0, 6),
            ),
            RoutePoint(lat=round(mid_lat, 6), lon=round(mid_lon, 6)),
            RoutePoint(lat=round(dest_lat, 6), lon=round(dest_lon, 6)),
        ]

        total_m = 0.0
        for i in range(len(waypoints) - 1):
            total_m += haversine_distance_m(
                waypoints[i].lat,
                waypoints[i].lon,
                waypoints[i + 1].lat,
                waypoints[i + 1].lon,
            )
        dist_km = round(max(0.4, total_m / 1000.0), 2)
        speed_kmh = 22.0 if detour_needed else 32.0
        eta_min = max(4, int(round((dist_km / speed_kmh) * 60)))
        access_status = (
            "Detour via elevated corridor (primary road blocked)"
            if detour_needed
            else "Clear arterial access"
        )

        result = (waypoints, dist_km, eta_min, access_status)
        self.set_cached(cache_key, result)
        return result
