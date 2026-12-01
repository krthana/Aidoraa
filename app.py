"""AIDORA - Agentic AI-Powered Disaster Assessment and Emergency Response System."""

from __future__ import annotations

import hashlib
from typing import Any, Dict, List

import folium
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from streamlit_folium import st_folium

from disaster_ai.agents import run_agent_pipeline
from disaster_ai.config import (
    SUPPORTED_DISASTER_TYPES,
    SUPPORTED_IMAGE_EXTENSIONS,
    SUPPORTED_VIDEO_EXTENSIONS,
    load_config,
)
from disaster_ai.demo_data import (
    DEMO_DISCLAIMER,
    DEMO_SCENARIO_TITLE,
    build_demo_detection_records,
    get_blocked_roads,
    get_chennai_demo_zones,
    get_chennai_facilities,
    get_recent_incident_alerts,
    get_rescue_resources,
    utc_now_iso,
)
from disaster_ai.exports import (
    generate_disaster_summary_markdown,
    has_real_bounding_boxes,
    records_to_csv_bytes,
    records_to_dataframe,
    records_to_geojson_string,
)
from disaster_ai.geospatial import (
    COORD_SOURCE_ESTIMATED,
    COORD_SOURCE_SYNTHETIC,
    build_google_maps_directions_url,
    evaluate_positional_accuracy,
    extract_uav_exif_gps,
)
from disaster_ai.risk_scoring import compute_risk_score
from disaster_ai.storage import save_incident_record
from disaster_ai.ui_styles import inject_dashboard_css, priority_badge_html
from disaster_ai.validation import (
    sanitize_text_input,
    validate_coordinates,
    validate_disaster_type,
    validate_uploaded_media,
)
from disaster_ai.vision import (
    analyze_media_with_gemini,
    resize_image_bytes,
    run_yolo_on_frames,
    sample_video_frames,
)

st.set_page_config(
    page_title="AIDORA | Intelligence that saves lives",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_dashboard_css()


@st.cache_data(show_spinner=False)
def get_cached_demo_bundle() -> Dict[str, Any]:
    """Cache static Chennai synthetic demo scenario objects."""
    return {
        "zones": get_chennai_demo_zones(),
        "facilities": get_chennai_facilities(),
        "blocked_roads": get_blocked_roads(),
        "resources": get_rescue_resources(),
        "alerts": get_recent_incident_alerts(),
        "records": build_demo_detection_records(),
    }


def init_session_state() -> None:
    """Initialize required Streamlit session state keys safely."""
    demo = get_cached_demo_bundle()
    if "zones" not in st.session_state:
        st.session_state["zones"] = demo["zones"]
    if "detection_records" not in st.session_state:
        st.session_state["detection_records"] = list(demo["records"])
    if "media_analysis_cache" not in st.session_state:
        st.session_state["media_analysis_cache"] = {}
    if "latest_media_analysis" not in st.session_state:
        st.session_state["latest_media_analysis"] = None
    if "latest_uav_gps" not in st.session_state:
        st.session_state["latest_uav_gps"] = None
    if "agent_results" not in st.session_state:
        st.session_state["agent_results"] = None
    if "approved_actions" not in st.session_state:
        st.session_state["approved_actions"] = []
    if "action_decisions" not in st.session_state:
        st.session_state["action_decisions"] = {}
    if "saved_incidents_log" not in st.session_state:
        st.session_state["saved_incidents_log"] = []


def render_header() -> None:
    """Render top application banner."""
    st.markdown(
        """
        <div class="disaster-header">
            <div class="disaster-header-top">
                <div class="disaster-title">AIDORA</div>
                <div class="hero-status-chip">● AI COMMAND CENTER</div>
            </div>
            <div class="disaster-tagline">Intelligence that saves lives. &nbsp;|&nbsp; Agentic AI Disaster Assessment &amp; Emergency Response</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="demo-banner"><strong>DEMO MODE ACTIVE:</strong> {DEMO_SCENARIO_TITLE} — {DEMO_DISCLAIMER}</div>',
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: Any, subtext: str) -> None:
    """Render a dark-navy accessible KPI card."""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


SIDEBAR_NAV_LABELS = {
    "1. Command Dashboard": "Command Dashboard",
    "2. Image & Video Analysis": "Image & Video Analysis",
    "3. Five Agentic AI Agents": "Five Agentic AI Agents",
    "4. Interactive Disaster Map": "Interactive Disaster Map",
    "5. Damage & Priority Assessment": "Damage & Priority",
    "6. Emergency Response Planner": "Response Planner",
    "7. Reports & Exports": "Reports & Exports",
}


def render_sidebar() -> str:
    """Render modern sidebar navigation for AIDORA."""
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand-card">
                <div class="sidebar-brand-row">
                    <div class="sidebar-brand-title">AIDORA</div>
                    <span class="sidebar-live-pill"><span class="sidebar-live-dot"></span>LIVE</span>
                </div>
                <div class="sidebar-brand-tagline">Intelligence that saves lives.</div>
            </div>
            <div class="sidebar-nav-label">Command Modules</div>
            """,
            unsafe_allow_html=True,
        )

        pages = list(SIDEBAR_NAV_LABELS.keys())
        selected_page = st.radio(
            "Navigation",
            pages,
            format_func=lambda p: SIDEBAR_NAV_LABELS.get(p, p),
            label_visibility="collapsed",
        )

    return selected_page


def page_command_dashboard(demo: Dict[str, Any]) -> None:
    """Module 1: Command Dashboard."""
    st.subheader("Command Dashboard — Chennai Synthetic Flood Scenario")
    zones = st.session_state["zones"]
    resources = demo["resources"]
    alerts = demo["alerts"]

    total_locations = len(zones)
    total_people = sum(int(z["people_detected"]) for z in zones)
    total_buildings = sum(int(z["buildings_affected"]) for z in zones)
    total_vehicles = sum(int(z["vehicles_detected"]) for z in zones)
    critical_zones = sum(1 for z in zones if z["priority_level"] == "Critical")
    available_teams = sum(1 for r in resources if r["status"] == "Available")

    c1, c2, c3 = st.columns(3)
    with c1:
        render_kpi_card("Affected Locations", total_locations, "Synthetic Chennai flood zones")
        render_kpi_card("Vehicles Detected", total_vehicles, "Stranded / submerged vehicles")
    with c2:
        render_kpi_card("People Detected", total_people, "Visible in simulated UAV sweeps")
        render_kpi_card("Critical Zones", critical_zones, "Score >= 75/100 (Immediate triage)")
    with c3:
        render_kpi_card("Buildings Affected", total_buildings, "Inundated / structurally impacted")
        render_kpi_card("Available Rescue Teams", available_teams, "Ready for human-approved dispatch")

    col_left, col_right = st.columns(2)
    df_zones = pd.DataFrame(zones)

    with col_left:
        st.markdown("#### Disaster Severity Distribution")
        severity_counts = (
            df_zones["priority_level"]
            .value_counts()
            .reindex(["Critical", "High", "Medium", "Low"], fill_value=0)
            .reset_index()
        )
        severity_counts.columns = ["Priority", "Zones"]
        color_map = {
            "Critical": "#EF4444",
            "High": "#F97316",
            "Medium": "#EAB308",
            "Low": "#22C55E",
        }
        fig_pie = px.pie(
            severity_counts,
            names="Priority",
            values="Zones",
            color="Priority",
            color_discrete_map=color_map,
            hole=0.45,
        )
        fig_pie.update_layout(
            paper_bgcolor="#0F1A2E",
            plot_bgcolor="#0F1A2E",
            font_color="#F1F5F9",
            margin=dict(t=20, b=20, l=20, r=20),
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_right:
        st.markdown("#### Zone Risk Score & Exposed Population")
        fig_bar = px.bar(
            df_zones.sort_values("risk_score", ascending=True),
            x="risk_score",
            y="zone_name",
            color="priority_level",
            color_discrete_map=color_map,
            orientation="h",
            text="risk_score",
            hover_data=["estimated_population_exposed", "damage_severity", "road_accessibility"],
        )
        fig_bar.update_layout(
            paper_bgcolor="#0F1A2E",
            plot_bgcolor="#0F1A2E",
            font_color="#F1F5F9",
            xaxis_title="Composite Risk Score (0-100)",
            yaxis_title="",
            margin=dict(t=20, b=20, l=20, r=20),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    st.markdown("#### Recent Incident Alerts (Synthetic Demo Feed)")
    for alert in alerts:
        card_cls = "alert-card" if alert["severity"] == "Critical" else "alert-card alert-card-high"
        badge = priority_badge_html(alert["severity"])
        st.markdown(
            f"""
            <div class="{card_cls}">
                {badge} &nbsp; <strong>{alert['zone']}</strong>
                <span style="color:#94A3B8; font-size:0.82rem; float:right;">{alert['timestamp']}</span>
                <div style="margin-top:0.35rem; color:#E2E8F0;">{alert['message']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def page_media_analysis(cfg: Any, demo: Dict[str, Any]) -> None:
    """Module 2: Image and Video Analysis with EXIF GPS & optional YOLO + Gemini."""
    st.subheader("Image & Video Disaster Analysis")
    st.write(
        "Upload disaster imagery or UAV/drone video for efficient preprocessing, "
        "optional YOLO object detection, UAV GPS metadata extraction, and Gemini multimodal assessment."
    )

    if not cfg.gemini_configured:
        st.info(
            "Gemini API is not currently connected (`GEMINI_API_KEY` not set). "
            "Media validation, OpenCV frame sampling, EXIF GPS extraction, and YOLO (if installed) still run locally, "
            "while AI scene interpretation uses a clearly labelled simulated fallback."
        )

    col_up, col_opts = st.columns([2, 1])
    with col_up:
        allowed_exts = list(SUPPORTED_IMAGE_EXTENSIONS + SUPPORTED_VIDEO_EXTENSIONS)
        uploaded = st.file_uploader(
            f"Upload Disaster Image ({', '.join(SUPPORTED_IMAGE_EXTENSIONS)}) or Video ({', '.join(SUPPORTED_VIDEO_EXTENSIONS)})",
            type=allowed_exts,
            help=f"Max image size: {cfg.max_image_mb} MB | Max video size: {cfg.max_video_mb} MB",
        )
    with col_opts:
        disaster_type = st.selectbox("Select Disaster Type", SUPPORTED_DISASTER_TYPES, index=0)
        zone_names = [z["zone_name"] for z in st.session_state["zones"]]
        ref_zone_name = st.selectbox(
            "Fallback Reference Zone (used only if image lacks UAV EXIF GPS)",
            zone_names,
        )

    with st.expander("Optional: Ground-Truth Coordinates for Positional Accuracy Evaluation"):
        gt_enabled = st.checkbox("Supply ground-truth coordinates to measure positional error")
        gt_lat = st.number_input("Ground-Truth Latitude", value=12.9792, format="%.6f", disabled=not gt_enabled)
        gt_lon = st.number_input("Ground-Truth Longitude", value=80.2215, format="%.6f", disabled=not gt_enabled)

    if uploaded is None:
        st.caption("No file uploaded yet. Upload a flood, cyclone, or infrastructure image/video to analyze.")
        return

    file_bytes = uploaded.getvalue()
    val = validate_uploaded_media(
        uploaded.name,
        file_bytes,
        max_image_mb=cfg.max_image_mb,
        max_video_mb=cfg.max_video_mb,
    )
    if not val.valid:
        st.error(val.message)
        return

    dt_ok, dt_msg = validate_disaster_type(disaster_type)
    if not dt_ok:
        st.error(dt_msg)
        return

    st.success(val.message)

    if val.media_kind == "image":
        st.image(file_bytes, caption=f"Preview: {uploaded.name}", use_container_width=True)
    else:
        st.video(file_bytes)

    if st.button("Analyse Disaster", type="primary", use_container_width=True):
        file_hash = hashlib.sha256(file_bytes).hexdigest()[:16]
        cache_key = f"{file_hash}:{disaster_type}:{cfg.gemini_configured}"

        progress = st.progress(0, text="Validating and preprocessing media...")
        uav_gps_point = extract_uav_exif_gps(file_bytes) if val.media_kind == "image" else None

        ref_zone = next(
            (z for z in st.session_state["zones"] if z["zone_name"] == ref_zone_name),
            st.session_state["zones"][0],
        )
        if uav_gps_point is not None:
            coord_info = {
                "latitude": uav_gps_point.latitude,
                "longitude": uav_gps_point.longitude,
                "coord_source": uav_gps_point.coord_source,
                "altitude_m": uav_gps_point.altitude_m,
                "note": uav_gps_point.note,
            }
        else:
            coord_info = {
                "latitude": ref_zone["latitude"],
                "longitude": ref_zone["longitude"],
                "coord_source": COORD_SOURCE_ESTIMATED,
                "altitude_m": None,
                "note": f"No EXIF GPS metadata found; estimated from selected reference zone ({ref_zone_name}).",
            }
        st.session_state["latest_uav_gps"] = coord_info

        frames_for_ai: List[Dict[str, Any]] = []
        video_meta: Dict[str, Any] = {}

        if val.media_kind == "image":
            progress.progress(25, text="Resizing image efficiently...")
            resized_bytes, dims = resize_image_bytes(file_bytes, max_dim=cfg.cv_max_image_dim)
            frames_for_ai.append({"timestamp_sec": None, "dimensions": dims, "image_bytes": resized_bytes})
        else:
            progress.progress(25, text="Sampling video keyframes with OpenCV...")
            suffix = "." + uploaded.name.rsplit(".", 1)[-1].lower()
            vid_res = sample_video_frames(
                file_bytes,
                suffix=suffix,
                num_frames=cfg.cv_video_sample_frames,
                max_dim=cfg.cv_max_image_dim,
            )
            if not vid_res.get("ok"):
                st.error(vid_res.get("error", "Video processing failed."))
                return
            video_meta = vid_res
            frames_for_ai = vid_res["frames"]

        progress.progress(50, text="Checking object detection pipeline...")
        yolo_res = run_yolo_on_frames(frames_for_ai, model_path=cfg.yolo_model_path)

        progress.progress(75, text="Running multimodal disaster analysis...")
        if cache_key in st.session_state["media_analysis_cache"]:
            analysis = dict(st.session_state["media_analysis_cache"][cache_key])
        else:
            raw_analysis = analyze_media_with_gemini(
                images_with_meta=frames_for_ai,
                disaster_type=disaster_type,
                api_key=cfg.gemini_api_key,
                model_name=cfg.gemini_model,
                yolo_summary=yolo_res,
            )
            st.session_state["media_analysis_cache"][cache_key] = raw_analysis
            analysis = dict(raw_analysis)

        analysis["coord_info"] = coord_info
        analysis["video_meta"] = {
            k: v for k, v in video_meta.items() if k != "frames"
        } if video_meta else {}
        analysis["sampled_frames_preview"] = [
            {"timestamp_sec": f["timestamp_sec"], "image_bytes": f["image_bytes"]}
            for f in frames_for_ai
        ]
        analysis["yolo_annotated_bytes"] = yolo_res.get("annotated_image_bytes")
        st.session_state["latest_media_analysis"] = analysis

        # Append real YOLO detections (with real bbox & confidence) or summary record (without fake bbox)
        ts_now = utc_now_iso()
        if yolo_res.get("ran") and yolo_res.get("detections"):
            for det_idx, det in enumerate(yolo_res["detections"], start=1):
                st.session_state["detection_records"].append(
                    {
                        "record_id": f"UPL-{file_hash[:6]}-{det_idx:02d}",
                        "timestamp": ts_now,
                        "frame_timestamp_sec": det.get("frame_timestamp_sec"),
                        "zone_name": ref_zone_name,
                        "object_class": det["object_class"],
                        "count": 1,
                        "damage_classification": analysis["damage_classification"],
                        "latitude": coord_info["latitude"],
                        "longitude": coord_info["longitude"],
                        "coord_source": coord_info["coord_source"],
                        "detection_method": "YOLOv8 + Multimodal Analysis",
                        "confidence": det["confidence"],
                        "bbox": det["bbox"],
                        "is_simulated": analysis["is_simulated"],
                    }
                )
        else:
            st.session_state["detection_records"].append(
                {
                    "record_id": f"UPL-{file_hash[:6]}-01",
                    "timestamp": ts_now,
                    "zone_name": ref_zone_name,
                    "object_class": f"{disaster_type.lower().replace(' ', '_')}_assessment",
                    "count": max(1, analysis["estimated_people_visible"] + analysis["estimated_vehicles_visible"]),
                    "damage_classification": analysis["damage_classification"],
                    "latitude": coord_info["latitude"],
                    "longitude": coord_info["longitude"],
                    "coord_source": coord_info["coord_source"],
                    "detection_method": analysis["mode"],
                    "confidence": None,
                    "bbox": None,
                    "is_simulated": analysis["is_simulated"],
                }
            )

        progress.progress(100, text="Analysis complete.")

    latest = st.session_state.get("latest_media_analysis")
    if latest:
        st.divider()
        st.markdown(f"### Analysis Results — `{latest['mode']}`")
        if latest.get("setup_message"):
            st.warning(latest["setup_message"])

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Damage Level", latest["damage_classification"])
        m2.metric("Damage Severity", f"{latest['damage_severity_score']}/100")
        m3.metric("People Visible", latest["estimated_people_visible"])
        m4.metric("Vehicles Visible", latest["estimated_vehicles_visible"])

        st.markdown(f"**Scene Summary:** {latest['scene_summary']}")
        st.markdown(f"**Road Access:** {latest['road_access_assessment']} ({latest['estimated_road_accessibility_score']}/100)")
        if latest.get("detected_object_classes"):
            st.markdown(f"**Object Classifications:** {', '.join(str(c) for c in latest['detected_object_classes'])}")
        if latest.get("visible_hazards"):
            st.markdown(f"**Visible Hazards:** {', '.join(str(h) for h in latest['visible_hazards'])}")
        st.markdown(f"**Uncertainty / Notes:** {latest['uncertainty_notes']}")

        coord = latest.get("coord_info", {})
        st.info(
            f"**Georeferencing:** ({coord.get('latitude')}, {coord.get('longitude')}) | "
            f"Provenance: `{coord.get('coord_source')}` — {coord.get('note', '')}"
        )

        if gt_enabled:
            gt_ok, gt_msg = validate_coordinates(gt_lat, gt_lon)
            if not gt_ok:
                st.error(gt_msg)
            else:
                acc = evaluate_positional_accuracy(
                    [(coord["latitude"], coord["longitude"])],
                    [(gt_lat, gt_lon)],
                )
                st.markdown("#### Positional Accuracy Evaluation (Measured Against Ground Truth)")
                st.json(acc)

        if latest.get("yolo_annotated_bytes"):
            st.image(latest["yolo_annotated_bytes"], caption="Actual YOLO Detections (Real Bounding Boxes)", use_container_width=True)
            yolo_dets = latest.get("yolo_summary", {}).get("detections", [])
            if yolo_dets:
                st.markdown("#### Object Detection Confidence & Frame Timestamps (Real YOLO)")
                st.dataframe(pd.DataFrame(yolo_dets), use_container_width=True, hide_index=True)
        else:
            st.caption(latest.get("yolo_summary", {}).get("note", "No bounding boxes generated."))

        if latest.get("video_meta"):
            vm = latest["video_meta"]
            st.caption(
                f"Video telemetry: {vm.get('sampled_count', 0)} keyframes sampled across "
                f"{vm.get('duration_sec', 0.0)}s ({vm.get('fps', 0.0)} FPS, {vm.get('total_frames', 0)} total frames)."
            )

        if latest.get("sampled_frames_preview") and len(latest["sampled_frames_preview"]) > 1:
            st.markdown("#### Sampled Video Keyframes (OpenCV)")
            cols = st.columns(min(5, len(latest["sampled_frames_preview"])))
            for idx, frame in enumerate(latest["sampled_frames_preview"][:5]):
                with cols[idx]:
                    st.image(frame["image_bytes"], caption=f"t = {frame['timestamp_sec']}s", use_container_width=True)


def page_agentic_agents(cfg: Any, demo: Dict[str, Any]) -> None:
    """Module 3: Five Independent Agentic AI Agents passing structured JSON."""
    st.subheader("Five Agentic AI Agents — Coordinated Pipeline")
    st.write(
        "Five specialized Python agents execute sequentially, passing structured JSON outputs from "
        "Vision → Damage Assessment → Geospatial → Priority → Emergency Response."
    )

    if st.button("Run 5-Agent Coordination Pipeline", type="primary", use_container_width=True):
        prog = st.progress(0, text="Initializing agent pipeline...")
        results = run_agent_pipeline(
            zones=st.session_state["zones"],
            facilities=demo["facilities"],
            blocked_roads=demo["blocked_roads"],
            resources=demo["resources"],
            media_analysis=st.session_state.get("latest_media_analysis"),
            uav_gps=st.session_state.get("latest_uav_gps"),
            api_key=cfg.gemini_api_key,
            model_name=cfg.gemini_model,
            progress_callback=lambda pct, msg: prog.progress(pct, text=msg),
        )
        st.session_state["agent_results"] = results

    results = st.session_state.get("agent_results")
    if not results:
        st.info("Click **Run 5-Agent Coordination Pipeline** above to execute all five agents and inspect their structured JSON handoffs.")
        return

    st.markdown(f"**Last Executed:** `{results['executed_at']}`")
    st.markdown("#### Agent Execution Timeline")
    timeline_df = pd.DataFrame(results["timeline"])
    st.dataframe(timeline_df, use_container_width=True, hide_index=True)

    st.markdown("#### Agent Findings & Structured JSON Payloads")
    agent_keys = [
        ("vision", "1. Vision Agent"),
        ("damage_assessment", "2. Damage Assessment Agent"),
        ("geospatial", "3. Geospatial Agent"),
        ("priority", "4. Priority Agent"),
        ("emergency_response", "5. Emergency Response Agent"),
    ]
    for key, label in agent_keys:
        payload = results[key]
        with st.expander(f"{label} — {payload['status']} ({payload['mode']})"):
            st.markdown(f"**Key Finding:** {payload['findings']}")
            st.markdown(f"**Explanation:** {payload['explanation']}")
            st.json(payload)


def page_interactive_map(demo: Dict[str, Any]) -> None:
    """Module 4: Interactive Folium Disaster Map."""
    st.subheader("Interactive Disaster Map — Chennai Synthetic Scenario")
    st.caption(
        "Coordinates shown for Chennai flood zones, hospitals, shelters, and blocked roads are "
        "SYNTHETIC_DEMO_COORDINATE markers unless labelled ACTUAL_UAV_GPS_METADATA."
    )

    zones = st.session_state["zones"]
    facilities = demo["facilities"]
    blocked_roads = demo["blocked_roads"]
    records = st.session_state["detection_records"]

    all_layers = [
        "Affected Locations",
        "High-Risk Zones",
        "Detected Objects",
        "Hospitals",
        "Shelters",
        "Blocked Roads",
        "Rescue Locations",
    ]
    f_col, b_col = st.columns([3, 1])
    with f_col:
        selected_layers = st.multiselect("Map Layer Filters", all_layers, default=all_layers)
    with b_col:
        basemap_choice = st.selectbox("Map Basemap", ["Dark Command (CARTO)", "OpenStreetMap Standard"], index=0)

    if basemap_choice == "Dark Command (CARTO)":
        m = folium.Map(
            location=[12.995, 80.205],
            zoom_start=11,
            tiles="https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png",
            attr="&copy; OpenStreetMap contributors &copy; CARTO",
        )
    else:
        m = folium.Map(location=[12.995, 80.205], zoom_start=11, tiles="OpenStreetMap")

    if "High-Risk Zones" in selected_layers:
        for z in zones:
            if z["priority_level"] in ("Critical", "High"):
                color = "#EF4444" if z["priority_level"] == "Critical" else "#F97316"
                folium.Circle(
                    location=[z["latitude"], z["longitude"]],
                    radius=1100 if z["priority_level"] == "Critical" else 800,
                    color=color,
                    fill=True,
                    fill_opacity=0.22,
                    popup=f"{z['zone_name']} ({z['priority_level']} - Score {z['risk_score']})",
                ).add_to(m)

    if "Affected Locations" in selected_layers:
        for z in zones:
            color = (
                "red"
                if z["priority_level"] == "Critical"
                else "orange"
                if z["priority_level"] == "High"
                else "beige"
                if z["priority_level"] == "Medium"
                else "green"
            )
            popup_html = (
                f"<b>{z['zone_name']}</b><br>"
                f"Priority: {z['priority_level']} ({z['risk_score']}/100)<br>"
                f"People Detected: {z['people_detected']}<br>"
                f"Buildings Affected: {z['buildings_affected']}<br>"
                f"Coord Source: {z['coord_source']}"
            )
            folium.Marker(
                location=[z["latitude"], z["longitude"]],
                popup=folium.Popup(popup_html, max_width=280),
                tooltip=f"[{z['priority_level'].upper()}] {z['zone_name']}",
                icon=folium.Icon(color=color, icon="exclamation-sign"),
            ).add_to(m)

    if "Detected Objects" in selected_layers:
        for rec in records[-50:]:
            if rec.get("latitude") is None or rec.get("longitude") is None:
                continue
            is_synthetic = rec.get("coord_source") == COORD_SOURCE_SYNTHETIC
            lat_pos = float(rec["latitude"]) + (0.0015 if is_synthetic else 0.0)
            lon_pos = float(rec["longitude"]) + (0.0015 if is_synthetic else 0.0)
            folium.CircleMarker(
                location=[lat_pos, lon_pos],
                radius=5,
                color="#38BDF8",
                fill=True,
                fill_opacity=0.85,
                tooltip=f"Detection: {rec['object_class']} ({rec['count']}) [{rec['coord_source']}]",
            ).add_to(m)

    for fac in facilities:
        ftype = fac["type"]
        if ftype == "hospital" and "Hospitals" in selected_layers:
            folium.Marker(
                [fac["latitude"], fac["longitude"]],
                tooltip=f"Hospital: {fac['name']}",
                popup=f"<b>{fac['name']}</b><br>{fac['capacity']}<br>Source: {fac['coord_source']}",
                icon=folium.Icon(color="blue", icon="plus-sign"),
            ).add_to(m)
        elif ftype == "shelter" and "Shelters" in selected_layers:
            folium.Marker(
                [fac["latitude"], fac["longitude"]],
                tooltip=f"Shelter: {fac['name']}",
                popup=f"<b>{fac['name']}</b><br>{fac['capacity']}<br>Source: {fac['coord_source']}",
                icon=folium.Icon(color="green", icon="home"),
            ).add_to(m)
        elif ftype == "rescue" and "Rescue Locations" in selected_layers:
            folium.Marker(
                [fac["latitude"], fac["longitude"]],
                tooltip=f"Rescue Base: {fac['name']}",
                popup=f"<b>{fac['name']}</b><br>{fac['capacity']}<br>Source: {fac['coord_source']}",
                icon=folium.Icon(color="purple", icon="flag"),
            ).add_to(m)

    if "Blocked Roads" in selected_layers:
        for blk in blocked_roads:
            folium.Marker(
                [blk["latitude"], blk["longitude"]],
                tooltip=f"Blocked Road: {blk['name']}",
                popup=f"<b>{blk['name']}</b><br>Status: {blk['status']}<br>Source: {blk['coord_source']}",
                icon=folium.Icon(color="black", icon="road"),
            ).add_to(m)

    col_map, col_leg = st.columns([3, 1])
    with col_map:
        st_folium(m, width=None, height=540, returned_objects=[])
    with col_leg:
        st.markdown("#### Map Legend")
        st.markdown(
            """
            - ▲ **Red Marker / Circle**: Critical Zone (`Score >= 75`)
            - ◆ **Orange Marker / Circle**: High-Risk Zone (`55–74`)
            - ● **Yellow / Beige Marker**: Medium Zone (`30–54`)
            - ✓ **Green Marker**: Low Zone / Relief Shelter
            - ➕ **Blue Marker**: Hospital Facility
            - ⚑ **Purple Marker**: Rescue Staging Base
            - ⛔ **Black Marker**: Blocked Road Corridor
            - 🔵 **Cyan Dot**: Object Detection Record
            """
        )
        st.markdown("#### Google Maps Navigation")
        for z in zones[:4]:
            url = build_google_maps_directions_url(z["latitude"], z["longitude"])
            st.markdown(f"- [{z['zone_name']}]({url})")


def page_damage_and_priority() -> None:
    """Module 5: Transparent Damage & Priority Assessment."""
    st.subheader("Damage & Priority Assessment")
    st.info(
        "**Transparent Risk Scoring Formula:** "
        "`Risk Score = 0.45 × Damage Severity + 0.35 × Population Exposure (normalized / 5,000) + 0.20 × Road Inaccessibility (100 - Road Passability)`\n\n"
        "**Priority Thresholds:** `Critical >= 75` | `High 55–74.9` | `Medium 30–54.9` | `Low < 30`"
    )

    zones = st.session_state["zones"]
    rows = []
    for z in zones:
        rows.append(
            {
                "Priority": f"{z['badge_label']} {z['priority_level']}",
                "Zone": z["zone_name"],
                "Risk Score": z["risk_score"],
                "Damage (0-100)": z["damage_severity"],
                "Exposed Pop.": z["estimated_population_exposed"],
                "Road Access (0-100)": z["road_accessibility"],
                "Coord Source": z["coord_source"],
                "Reasoning": z["risk_explanation"],
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.markdown("#### Factor Contribution Breakdown by Zone")
    fig = go.Figure()
    zone_labels = [z["zone_name"] for z in zones]
    fig.add_trace(go.Bar(name="Damage (45%)", x=zone_labels, y=[z["damage_component"] for z in zones], marker_color="#EF4444"))
    fig.add_trace(go.Bar(name="Population Exposure (35%)", x=zone_labels, y=[z["exposure_component"] for z in zones], marker_color="#F97316"))
    fig.add_trace(go.Bar(name="Road Blockage (20%)", x=zone_labels, y=[z["inaccessibility_component"] for z in zones], marker_color="#38BDF8"))
    fig.update_layout(
        barmode="stack",
        paper_bgcolor="#0F1A2E",
        plot_bgcolor="#0F1A2E",
        font_color="#F1F5F9",
        yaxis_title="Score Points (0-100)",
    )
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Interactive Risk Score Sensitivity Calculator"):
        s_dmg = st.slider("Damage Severity (0-100)", 0, 100, 75)
        s_pop = st.slider("Estimated Population Exposed", 0, 10000, 3200, step=100)
        s_acc = st.slider("Road Accessibility (0=Blocked, 100=Open)", 0, 100, 25)
        sim_res = compute_risk_score(s_dmg, s_pop, s_acc)
        st.markdown(f"{priority_badge_html(sim_res.priority_level)} &nbsp; **{sim_res.explanation}**", unsafe_allow_html=True)


def page_response_planner(cfg: Any, demo: Dict[str, Any]) -> None:
    """Module 6: Emergency Response Planner with mandatory Human-in-the-Loop Approval."""
    st.subheader("Emergency Response Planner (Human Approval Required)")
    st.warning(
        "Safety Control: No dispatch recommendation is considered final until an authorized human operator "
        "reviews and explicitly approves the action."
    )

    if st.session_state["agent_results"] is None:
        st.session_state["agent_results"] = run_agent_pipeline(
            zones=st.session_state["zones"],
            facilities=demo["facilities"],
            blocked_roads=demo["blocked_roads"],
            resources=demo["resources"],
            media_analysis=st.session_state.get("latest_media_analysis"),
            uav_gps=st.session_state.get("latest_uav_gps"),
            api_key=cfg.gemini_api_key,
            model_name=cfg.gemini_model,
        )

    recs = st.session_state["agent_results"]["emergency_response"]["recommendations"]
    operator_name = sanitize_text_input(
        st.text_input("Incident Commander / Operator Name", value="Duty Officer"),
        max_length=80,
    ) or "Duty Officer"

    for rec in recs:
        aid = rec["action_id"]
        current_status = st.session_state["action_decisions"].get(aid, rec["approval_status"])

        with st.container(border=True):
            c_head, c_stat = st.columns([3, 1])
            with c_head:
                st.markdown(
                    f"### #{rec['rank']} {rec['zone_name']} &nbsp; {priority_badge_html(rec['priority_level'])}",
                    unsafe_allow_html=True,
                )
            with c_stat:
                if current_status == "APPROVED":
                    st.success("STATUS: APPROVED")
                elif current_status == "REJECTED":
                    st.error("STATUS: HELD / REJECTED")
                else:
                    st.warning("STATUS: PENDING APPROVAL")

            col1, col2 = st.columns(2)
            with col1:
                st.markdown(f"**Recommended Team:** {rec['team_name']}")
                st.markdown(f"**Emergency Vehicles:** {', '.join(rec['vehicles'])}")
                st.markdown(f"**Medical & Relief Supplies:** {', '.join(rec['medical_and_relief_supplies'])}")
            with col2:
                st.markdown(f"**Nearest Hospital:** {rec['nearest_hospital']} ({rec['hospital_distance_km']} km)")
                st.markdown(f"**Nearest Shelter:** {rec['nearest_shelter']} ({rec['shelter_distance_km']} km)")
                if rec.get("google_maps_route_url"):
                    st.markdown(f"**Navigation:** [Open Route in Google Maps]({rec['google_maps_route_url']})")

            st.markdown(f"**Suggested Route:** {rec['suggested_route']}")
            st.caption(f"**AI Rationale:** {rec['rationale']}")

            verified = st.checkbox(
                f"I confirm field safety & resource availability for {aid}",
                key=f"verify_{aid}",
            )
            b1, b2, _ = st.columns([1, 1, 3])
            with b1:
                if st.button("Approve Dispatch", key=f"approve_{aid}", disabled=not verified, type="primary"):
                    st.session_state["action_decisions"][aid] = "APPROVED"
                    st.session_state["approved_actions"].append(
                        {
                            "action_id": aid,
                            "zone_name": rec["zone_name"],
                            "team_name": rec["team_name"],
                            "status": "APPROVED",
                            "approved_by": operator_name,
                            "timestamp": utc_now_iso(),
                        }
                    )
                    st.rerun()
            with b2:
                if st.button("Hold / Reject", key=f"reject_{aid}"):
                    st.session_state["action_decisions"][aid] = "REJECTED"
                    st.session_state["approved_actions"].append(
                        {
                            "action_id": aid,
                            "zone_name": rec["zone_name"],
                            "team_name": rec["team_name"],
                            "status": "REJECTED",
                            "approved_by": operator_name,
                            "timestamp": utc_now_iso(),
                        }
                    )
                    st.rerun()

    if st.session_state["approved_actions"]:
        st.markdown("#### Human Decision Audit Log")
        st.dataframe(pd.DataFrame(st.session_state["approved_actions"]), use_container_width=True, hide_index=True)


def page_reports_and_exports(cfg: Any) -> None:
    """Module 7: Reports, CSV/GeoJSON downloads, SITREP, and optional Firestore save."""
    st.subheader("Reports, Detection Logs & Exports")
    records = st.session_state["detection_records"]

    zones_avail = sorted({str(r.get("zone_name", "")) for r in records})
    classes_avail = sorted({str(r.get("object_class", "")) for r in records})

    f1, f2 = st.columns(2)
    with f1:
        zone_filter = st.multiselect("Filter by Zone", zones_avail, default=zones_avail)
    with f2:
        class_filter = st.multiselect("Filter by Object Class", classes_avail, default=classes_avail)

    filtered = [
        r for r in records
        if r.get("zone_name") in zone_filter and r.get("object_class") in class_filter
    ]

    if has_real_bounding_boxes(filtered):
        st.success("Actual YOLO bounding box coordinates are included for real detections.")
    else:
        st.info("Bounding box columns are omitted because current records contain no real YOLO bounding boxes (no fake boxes invented).")

    df = records_to_dataframe(filtered)
    st.dataframe(df, use_container_width=True, hide_index=True)

    d1, d2, d3 = st.columns(3)
    with d1:
        st.download_button(
            "Download CSV",
            data=records_to_csv_bytes(filtered),
            file_name="aidora_detections.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with d2:
        st.download_button(
            "Download GeoJSON",
            data=records_to_geojson_string(filtered),
            file_name="aidora_detections.geojson",
            mime="application/geo+json",
            use_container_width=True,
        )

    summary_md = generate_disaster_summary_markdown(
        scenario_title=DEMO_SCENARIO_TITLE,
        zones=st.session_state["zones"],
        agent_results=st.session_state.get("agent_results"),
        approved_actions=st.session_state.get("approved_actions"),
    )
    with d3:
        st.download_button(
            "Download SITREP (.md)",
            data=summary_md.encode("utf-8"),
            file_name="aidora_sitrep.md",
            mime="text/markdown",
            use_container_width=True,
        )

    st.divider()
    st.markdown("#### Generated Disaster Situation Report (SITREP)")
    st.markdown(summary_md)

    st.divider()
    if st.button("Save Incident Snapshot (Firestore if configured / Local Session)", use_container_width=True):
        snapshot = {
            "saved_at": utc_now_iso(),
            "scenario": DEMO_SCENARIO_TITLE,
            "zone_count": len(st.session_state["zones"]),
            "record_count": len(filtered),
            "approved_actions": st.session_state.get("approved_actions", []),
        }
        res = save_incident_record(snapshot, cfg, st.session_state["saved_incidents_log"])
        if res["saved_to_firestore"]:
            st.success(res["status_message"])
        else:
            st.info(res["status_message"])


def main() -> None:
    cfg = load_config()
    demo = get_cached_demo_bundle()
    init_session_state()

    selected_page = render_sidebar()
    render_header()

    if selected_page == "1. Command Dashboard":
        page_command_dashboard(demo)
    elif selected_page == "2. Image & Video Analysis":
        page_media_analysis(cfg, demo)
    elif selected_page == "3. Five Agentic AI Agents":
        page_agentic_agents(cfg, demo)
    elif selected_page == "4. Interactive Disaster Map":
        page_interactive_map(demo)
    elif selected_page == "5. Damage & Priority Assessment":
        page_damage_and_priority()
    elif selected_page == "6. Emergency Response Planner":
        page_response_planner(cfg, demo)
    elif selected_page == "7. Reports & Exports":
        page_reports_and_exports(cfg)


if __name__ == "__main__":
    main()
