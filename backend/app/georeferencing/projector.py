"""Pinhole camera projection and GNSS/gimbal georeferencing module."""

import math
from typing import Tuple

import numpy as np

from app.models.schemas import CameraMetadata, GeorefAccuracyMode, GeorefPointResponse

EARTH_RADIUS_M = 6371000.0
METERS_PER_DEG_LAT = 111320.0


def _focal_lengths_px(camera: CameraMetadata) -> Tuple[float, float]:
    w = float(camera.image_width_px)
    h = float(camera.image_height_px)
    if camera.focal_length_mm and camera.sensor_width_mm and camera.sensor_height_mm:
        fx = (camera.focal_length_mm / camera.sensor_width_mm) * w
        fy = (camera.focal_length_mm / camera.sensor_height_mm) * h
        return fx, fy
    fx = (w / 2.0) / math.tan(math.radians(camera.fov_h_deg / 2.0))
    fy = (h / 2.0) / math.tan(math.radians(camera.fov_v_deg / 2.0))
    return fx, fy


def _camera_to_enu_matrix(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """
    Build rotation matrix mapping camera coordinates (x=right, y=down, z=forward)
    into local ENU (East, North, Up) coordinates.
    Convention:
      yaw_deg = 0 -> North, 90 -> East
      pitch_deg = -90 -> straight down (nadir), 0 -> horizontal
      roll_deg = 0 -> wings level
    """
    # Base orientation at yaw=0, pitch=0, roll=0 (looking North horizontally):
    # cam_x (right) -> East [1, 0, 0]
    # cam_y (down)  -> Down [0, 0, -1]
    # cam_z (fwd)   -> North [0, 1, 0]
    r_base = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, -1.0, 0.0],
    ], dtype=float)

    # Apply roll around camera optical axis (z_cam)
    r_rad = math.radians(roll_deg)
    c_r, s_r = math.cos(r_rad), math.sin(r_rad)
    r_roll = np.array([
        [c_r, -s_r, 0.0],
        [s_r, c_r, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=float)

    # Apply pitch around local East axis (x_cam): negative pitch tilts z_fwd downward (-Up)
    p_rad = math.radians(pitch_deg)
    c_p, s_p = math.cos(p_rad), math.sin(p_rad)
    r_pitch_enu = np.array([
        [1.0, 0.0, 0.0],
        [0.0, c_p, -s_p],
        [0.0, s_p, c_p],
    ], dtype=float)

    # Apply yaw clockwise around Up axis (0=North, 90=East)
    y_rad = math.radians(yaw_deg)
    c_y, s_y = math.cos(y_rad), math.sin(y_rad)
    r_yaw_enu = np.array([
        [c_y, s_y, 0.0],
        [-s_y, c_y, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=float)

    return r_yaw_enu @ r_pitch_enu @ r_base @ r_roll


def project_pixel_to_ground(
    pixel_x: float,
    pixel_y: float,
    camera: CameraMetadata,
) -> GeorefPointResponse:
    """
    Project an image pixel (u, v) to ground coordinates (lat, lon) using
    UAV GNSS, altitude AGL, camera orientation, intrinsic parameters, and terrain datum.
    """
    if not camera.metadata_available or camera.uav_lat is None or camera.uav_lon is None or camera.altitude_m is None:
        # Never invent precise GPS coordinates when metadata is missing.
        # Compute relative pixel offset as uncalibrated simulated/approximate estimate.
        rel_x = (pixel_x - camera.image_width_px / 2.0) / max(1.0, camera.image_width_px)
        rel_y = (camera.image_height_px / 2.0 - pixel_y) / max(1.0, camera.image_height_px)
        est_east_m = rel_x * 120.0
        est_north_m = rel_y * 90.0
        if camera.uav_lat is not None and camera.uav_lon is not None:
            dlat = est_north_m / METERS_PER_DEG_LAT
            dlon = est_east_m / (METERS_PER_DEG_LAT * max(0.1, math.cos(math.radians(camera.uav_lat))))
            return GeorefPointResponse(
                latitude=round(camera.uav_lat + dlat, 6),
                longitude=round(camera.uav_lon + dlon, 6),
                ground_offset_north_m=round(est_north_m, 2),
                ground_offset_east_m=round(est_east_m, 2),
                slant_range_m=150.0,
                gsd_cm_per_px=12.0,
                uncertainty_m=45.0,
                accuracy_mode=GeorefAccuracyMode.APPROXIMATE,
                notes="Approximate estimate: full camera intrinsics/altitude metadata unavailable.",
            )
        return GeorefPointResponse(
            latitude=None,
            longitude=None,
            ground_offset_north_m=round(est_north_m, 2),
            ground_offset_east_m=round(est_east_m, 2),
            slant_range_m=0.0,
            gsd_cm_per_px=0.0,
            uncertainty_m=100.0,
            accuracy_mode=GeorefAccuracyMode.SIMULATED,
            notes="Simulated/uncalibrated: UAV GNSS metadata unavailable; real-world GPS cannot be determined.",
        )

    fx, fy = _focal_lengths_px(camera)
    cx = camera.image_width_px / 2.0
    cy = camera.image_height_px / 2.0

    ray_cam = np.array([(pixel_x - cx) / fx, (pixel_y - cy) / fy, 1.0], dtype=float)
    rot_enu = _camera_to_enu_matrix(camera.yaw_deg, camera.pitch_deg, camera.roll_deg)
    ray_enu = rot_enu @ ray_cam

    agl_m = max(5.0, float(camera.altitude_m))
    horizon_clamped = False
    if ray_enu[2] >= -0.05:
        # Ray points near or above the horizon; clamp downward angle to avoid infinite projection
        ray_enu[2] = -0.05
        horizon_clamped = True

    scale = agl_m / (-ray_enu[2])
    east_m = float(scale * ray_enu[0])
    north_m = float(scale * ray_enu[1])
    slant_range_m = float(scale * np.linalg.norm(ray_enu))

    dlat = north_m / METERS_PER_DEG_LAT
    cos_lat = max(0.1, math.cos(math.radians(camera.uav_lat)))
    dlon = east_m / (METERS_PER_DEG_LAT * cos_lat)

    lat = round(camera.uav_lat + dlat, 6)
    lon = round(camera.uav_lon + dlon, 6)

    # Ground Sampling Distance (cm/px) at slant range
    gsd_m = slant_range_m / ((fx + fy) / 2.0)
    gsd_cm = round(gsd_m * 100.0, 2)

    # Error budget: GNSS (~1.5m) + IMU angular jitter (~1.0 deg) * slant + terrain relief factor
    angular_err_m = slant_range_m * math.tan(math.radians(1.2))
    terrain_err_m = abs(camera.terrain_elevation_m) * 0.02
    uncertainty_m = round(math.sqrt(1.5**2 + angular_err_m**2 + terrain_err_m**2), 2)

    mode = GeorefAccuracyMode.APPROXIMATE if horizon_clamped else GeorefAccuracyMode.CALIBRATED_METADATA
    note = (
        f"Projected via pinhole camera model (AGL={agl_m:.1f}m, pitch={camera.pitch_deg:.1f}°, "
        f"yaw={camera.yaw_deg:.1f}°, GSD={gsd_cm:.2f} cm/px, DEM={camera.terrain_elevation_m:.1f}m)."
    )
    if horizon_clamped:
        note += " Ray near horizon clamped; accuracy degraded."

    return GeorefPointResponse(
        latitude=lat,
        longitude=lon,
        ground_offset_north_m=round(north_m, 2),
        ground_offset_east_m=round(east_m, 2),
        slant_range_m=round(slant_range_m, 2),
        gsd_cm_per_px=gsd_cm,
        uncertainty_m=uncertainty_m,
        accuracy_mode=mode,
        notes=note,
    )
