"""Pydantic schemas for DISASTER.AI."""

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class UserRole(str, Enum):
    VIEWER = "viewer"
    ANALYST = "analyst"
    COMMANDER = "commander"
    ADMIN = "admin"


class DisasterType(str, Enum):
    FLOOD = "flood"
    EARTHQUAKE = "earthquake"
    CYCLONE = "cyclone"
    LANDSLIDE = "landslide"
    WILDFIRE = "wildfire"
    URBAN_COLLAPSE = "urban_collapse"


class DamageLevel(str, Enum):
    LOW = "low"
    MODERATE = "moderate"
    SEVERE = "severe"
    DESTROYED = "destroyed"


class PriorityLevel(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class GeorefAccuracyMode(str, Enum):
    CALIBRATED_METADATA = "calibrated_metadata"
    APPROXIMATE = "approximate"
    SIMULATED = "simulated"


class ApprovalStatus(str, Enum):
    PENDING_APPROVAL = "pending_approval"
    APPROVED = "approved"
    REJECTED = "rejected"


class UserSession(BaseModel):
    uid: str
    email: str
    display_name: str
    role: UserRole
    auth_mode: str = "demo"


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=120)
    role: UserRole = UserRole.COMMANDER
    display_name: Optional[str] = Field(default=None, max_length=80)


class BoundingBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float
    width: float
    height: float
    image_width: int
    image_height: int


class CameraMetadata(BaseModel):
    uav_lat: Optional[float] = Field(default=None, ge=-90, le=90)
    uav_lon: Optional[float] = Field(default=None, ge=-180, le=180)
    altitude_m: Optional[float] = Field(default=None, gt=0, le=15000)
    terrain_elevation_m: float = Field(default=12.0, ge=-400, le=9000)
    yaw_deg: float = Field(default=0.0, ge=-360, le=360)
    pitch_deg: float = Field(default=-65.0, ge=-90, le=10)
    roll_deg: float = Field(default=0.0, ge=-90, le=90)
    fov_h_deg: float = Field(default=78.0, gt=1, le=175)
    fov_v_deg: float = Field(default=52.0, gt=1, le=175)
    focal_length_mm: Optional[float] = Field(default=24.0, gt=1, le=1000)
    sensor_width_mm: Optional[float] = Field(default=13.2, gt=1, le=100)
    sensor_height_mm: Optional[float] = Field(default=8.8, gt=1, le=100)
    image_width_px: int = Field(default=1280, gt=16)
    image_height_px: int = Field(default=720, gt=16)
    metadata_available: bool = True
    source_note: str = "UAV telemetry"


class DetectionRecord(BaseModel):
    id: str
    incident_id: str
    media_id: str
    object_class: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    bbox: BoundingBox
    frame_index: int = 0
    timestamp_sec: float = 0.0
    detected_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    coord_accuracy_mode: GeorefAccuracyMode = GeorefAccuracyMode.APPROXIMATE
    uncertainty_m: Optional[float] = None
    damage_level: DamageLevel = DamageLevel.LOW
    damage_score: float = Field(default=0.25, ge=0.0, le=1.0)
    damage_reason: str = ""
    priority: PriorityLevel = PriorityLevel.LOW
    priority_score: float = Field(default=0.2, ge=0.0, le=1.0)
    zone_name: str = "Sector-A"
    is_simulated: bool = False


class AgentStepState(BaseModel):
    step_number: int
    agent_name: str
    status: str  # pending, running, completed, failed
    current_task: str
    input_received: Dict[str, Any] = Field(default_factory=dict)
    analysis_result: Dict[str, Any] = Field(default_factory=dict)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    uncertainty_note: str = ""
    output_to_next_agent: Dict[str, Any] = Field(default_factory=dict)
    duration_ms: float = 0.0
    reasoning_source: str = "deterministic"


class Facility(BaseModel):
    id: str
    name: str
    facility_type: str  # hospital, shelter, helipad, command_post, road_block
    latitude: float
    longitude: float
    capacity: Optional[int] = None
    status: str = "operational"  # operational, limited, blocked
    accessible: bool = True
    notes: str = ""


class RoutePoint(BaseModel):
    lat: float
    lon: float


class ResponseRecommendation(BaseModel):
    id: str
    incident_id: str
    zone_name: str
    priority: PriorityLevel
    priority_score: float
    latitude: float
    longitude: float
    affected_population_est: int
    damaged_structures_count: int
    rescue_teams: List[str]
    medical_supplies: List[str]
    vehicles_equipment: List[str]
    suggested_route: List[RoutePoint]
    route_label: str
    route_distance_km: float
    route_eta_min: int
    accessibility_status: str
    reasoning: str
    reasoning_source: str = "deterministic"
    approval_status: ApprovalStatus = ApprovalStatus.PENDING_APPROVAL
    reviewed_by: Optional[str] = None
    reviewed_at: Optional[str] = None
    review_notes: Optional[str] = None
    auto_dispatched: bool = False


class ApprovalActionRequest(BaseModel):
    decision: ApprovalStatus
    notes: Optional[str] = Field(default="", max_length=500)


class IncidentSummary(BaseModel):
    id: str
    title: str
    disaster_type: DisasterType
    location_name: str
    center_lat: float
    center_lon: float
    created_at: str
    status: str
    is_sample_scenario: bool = False
    media_type: str = "image"  # image, video, multimodal
    original_media_url: Optional[str] = None
    annotated_media_url: Optional[str] = None
    file_name: Optional[str] = None
    file_size_bytes: int = 0
    processing_time_ms: float = 0.0
    total_affected_areas: int = 0
    people_detected: int = 0
    buildings_damaged: int = 0
    vehicles_detected: int = 0
    critical_locations: int = 0
    active_response_teams: int = 0
    severity_index: float = 0.0
    severity_label: str = "Moderate"
    summary_narrative: str = ""


class AnalysisJobStatus(BaseModel):
    job_id: str
    incident_id: str
    status: str  # queued, processing, completed, failed
    progress_pct: int = 0
    current_step: str = "Queued"
    processing_time_ms: float = 0.0
    error: Optional[str] = None


class GeorefPointRequest(BaseModel):
    pixel_x: float
    pixel_y: float
    camera: CameraMetadata


class GeorefPointResponse(BaseModel):
    latitude: Optional[float]
    longitude: Optional[float]
    ground_offset_north_m: float
    ground_offset_east_m: float
    slant_range_m: float
    gsd_cm_per_px: float
    uncertainty_m: float
    accuracy_mode: GeorefAccuracyMode
    notes: str


class GroundTruthPair(BaseModel):
    label: str
    estimated_lat: float = Field(..., ge=-90, le=90)
    estimated_lon: float = Field(..., ge=-180, le=180)
    ground_truth_lat: float = Field(..., ge=-90, le=90)
    ground_truth_lon: float = Field(..., ge=-180, le=180)


class GeorefEvaluationRequest(BaseModel):
    pairs: List[GroundTruthPair] = Field(..., min_length=1, max_length=200)
    validation_source: str = Field(default="user_supplied_gcp", max_length=120)


class GeorefEvaluationResult(BaseModel):
    sample_count: int
    mean_error_m: float
    median_error_m: float
    max_error_m: float
    rmse_m: float
    target_threshold_m: float = 10.0
    target_achieved: bool
    validation_source: str
    per_point_errors_m: List[Dict[str, Any]]
    honesty_notice: str


class AuditLogEntry(BaseModel):
    id: str
    timestamp: str
    actor_email: str
    actor_role: str
    action: str
    resource: str
    status: str
    details: str
