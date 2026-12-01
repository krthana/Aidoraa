"""Computer vision, video frame sampling, optional YOLO detection, and Gemini multimodal analysis."""

from __future__ import annotations

import importlib.util
import io
import json
import os
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from disaster_ai.demo_data import utc_now_iso

# COCO classes relevant to disaster assessment when YOLO is available
DISASTER_COCO_CLASSES = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
    8: "boat",
}


def resize_image_bytes(
    image_bytes: bytes,
    max_dim: int = 1280,
) -> Tuple[bytes, Tuple[int, int]]:
    """Resize an image keeping aspect ratio and return JPEG bytes plus (width, height)."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        rgb = img.convert("RGB")
        width, height = rgb.size
        if max(width, height) > max_dim:
            scale = max_dim / float(max(width, height))
            new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
            rgb = rgb.resize(new_size, Image.Resampling.LANCZOS)
            width, height = rgb.size

        out = io.BytesIO()
        rgb.save(out, format="JPEG", quality=88, optimize=True)
        return out.getvalue(), (width, height)


def sample_video_frames(
    video_bytes: bytes,
    suffix: str = ".mp4",
    num_frames: int = 5,
    max_dim: int = 1280,
) -> Dict[str, Any]:
    """Sample evenly spaced frames from an uploaded video using OpenCV."""
    tmp_path = ""
    frames: List[Dict[str, Any]] = []
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(video_bytes)
            tmp_path = tmp.name

        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            return {"ok": False, "error": "Unable to decode video stream.", "frames": []}

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0:
            fps = 25.0

        duration_sec = round(total_frames / fps, 2) if total_frames > 0 else 0.0
        target_count = max(1, min(num_frames, total_frames if total_frames > 0 else num_frames))

        if total_frames > 0:
            indices = sorted(
                set(int(i) for i in np.linspace(0, max(0, total_frames - 1), target_count))
            )
        else:
            indices = [0]

        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                continue

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(frame_rgb)
            buf = io.BytesIO()
            pil_img.save(buf, format="JPEG", quality=88)
            resized_bytes, dims = resize_image_bytes(buf.getvalue(), max_dim=max_dim)

            ts_sec = round(idx / fps, 2)
            frames.append(
                {
                    "frame_index": idx,
                    "timestamp_sec": ts_sec,
                    "dimensions": dims,
                    "image_bytes": resized_bytes,
                }
            )

        cap.release()
        if not frames:
            return {"ok": False, "error": "No readable frames found in video.", "frames": []}

        return {
            "ok": True,
            "total_frames": total_frames,
            "fps": round(fps, 2),
            "duration_sec": duration_sec,
            "sampled_count": len(frames),
            "frames": frames,
        }
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def is_yolo_available() -> bool:
    """Check whether Ultralytics YOLO is installed in the current environment."""
    return importlib.util.find_spec("ultralytics") is not None


def run_yolo_detection(
    image_bytes: bytes,
    model_path: str = "",
) -> Dict[str, Any]:
    """Run real Ultralytics YOLO object detection if installed; never fabricates boxes."""
    if not is_yolo_available():
        return {
            "available": False,
            "ran": False,
            "detections": [],
            "class_counts": {},
            "annotated_image_bytes": None,
            "note": "Ultralytics YOLO is not installed in this environment. Using OpenCV + Gemini / simulation pipeline without bounding boxes.",
        }

    try:
        from ultralytics import YOLO

        weights = model_path.strip() if model_path and model_path.strip() else "yolov8n.pt"
        model = YOLO(weights)
        with Image.open(io.BytesIO(image_bytes)) as img:
            rgb_img = img.convert("RGB")
            results = model.predict(rgb_img, conf=0.25, verbose=False)

        detections: List[Dict[str, Any]] = []
        class_counts: Dict[str, int] = {}
        annotated_bytes: Optional[bytes] = None

        if results:
            res = results[0]
            if res.boxes is not None:
                for box in res.boxes:
                    cls_id = int(box.cls[0].item())
                    if cls_id not in DISASTER_COCO_CLASSES:
                        continue
                    label = DISASTER_COCO_CLASSES[cls_id]
                    conf = round(float(box.conf[0].item()), 3)
                    xyxy = [round(float(v), 1) for v in box.xyxy[0].tolist()]
                    detections.append(
                        {
                            "object_class": label,
                            "confidence": conf,
                            "bbox": xyxy,
                        }
                    )
                    class_counts[label] = class_counts.get(label, 0) + 1

            plotted_bgr = res.plot()
            plotted_rgb = cv2.cvtColor(plotted_bgr, cv2.COLOR_BGR2RGB)
            out_buf = io.BytesIO()
            Image.fromarray(plotted_rgb).save(out_buf, format="JPEG", quality=88)
            annotated_bytes = out_buf.getvalue()

        return {
            "available": True,
            "ran": True,
            "detections": detections,
            "class_counts": class_counts,
            "annotated_image_bytes": annotated_bytes,
            "note": f"Real YOLO object detection completed ({len(detections)} supported object(s) detected).",
        }
    except Exception as exc:
        return {
            "available": True,
            "ran": False,
            "detections": [],
            "class_counts": {},
            "annotated_image_bytes": None,
            "note": f"YOLO weights unavailable or failed safely: {type(exc).__name__}.",
        }


def run_yolo_on_frames(
    frames: List[Dict[str, Any]],
    model_path: str = "",
) -> Dict[str, Any]:
    """Run YOLO across one or more sampled frames, attaching frame_timestamp_sec when available."""
    if not frames:
        return {
            "available": is_yolo_available(),
            "ran": False,
            "detections": [],
            "class_counts": {},
            "annotated_image_bytes": None,
            "note": "No frames available for object detection.",
        }

    if not is_yolo_available():
        return run_yolo_detection(frames[0]["image_bytes"], model_path=model_path)

    all_detections: List[Dict[str, Any]] = []
    class_counts: Dict[str, int] = {}
    annotated_bytes: Optional[bytes] = None
    ran_any = False
    last_note = ""

    for frame in frames:
        res = run_yolo_detection(frame["image_bytes"], model_path=model_path)
        last_note = res.get("note", "")
        if not res.get("ran"):
            continue
        ran_any = True
        if annotated_bytes is None and res.get("annotated_image_bytes"):
            annotated_bytes = res["annotated_image_bytes"]
        ts = frame.get("timestamp_sec")
        for det in res.get("detections", []):
            enriched = dict(det)
            enriched["frame_timestamp_sec"] = ts
            all_detections.append(enriched)
            cls = det["object_class"]
            class_counts[cls] = class_counts.get(cls, 0) + 1

    return {
        "available": True,
        "ran": ran_any,
        "detections": all_detections,
        "class_counts": class_counts,
        "annotated_image_bytes": annotated_bytes,
        "note": (
            f"Real YOLO object detection completed across {len(frames)} frame(s) ({len(all_detections)} detection(s))."
            if ran_any
            else last_note
        ),
    }


def analyze_media_with_gemini(
    images_with_meta: List[Dict[str, Any]],
    disaster_type: str,
    api_key: str,
    model_name: str = "gemini-2.5-flash",
    yolo_summary: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Analyze image or sampled video frames using Google Gemini multimodal API.

    Falls back to a clearly marked simulated summary if GEMINI_API_KEY is not configured.
    Never invents bounding boxes or fake confidence scores.
    """
    timestamp = utc_now_iso()
    if not api_key:
        return _build_unconfigured_fallback(
            disaster_type=disaster_type,
            frame_count=len(images_with_meta),
            yolo_summary=yolo_summary,
            timestamp=timestamp,
        )

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)

        yolo_hint = ""
        if yolo_summary and yolo_summary.get("ran"):
            yolo_hint = f"Real YOLO object counts observed: {json.dumps(yolo_summary.get('class_counts', {}))}."

        prompt = (
            "You are a disaster assessment vision analyst. Inspect the provided aerial/ground disaster media "
            f"for a reported '{disaster_type}' incident. {yolo_hint}\n"
            "Return ONLY valid JSON with these exact keys:\n"
            "{\n"
            '  "scene_summary": "concise factual description of visible conditions",\n'
            '  "visible_hazards": ["list of visible hazards"],\n'
            '  "detected_object_classes": ["list of visible object categories such as person, car, boat, flooded_building, debris"],\n'
            '  "estimated_people_visible": <integer >= 0>,\n'
            '  "estimated_vehicles_visible": <integer >= 0>,\n'
            '  "estimated_buildings_affected": <integer >= 0>,\n'
            '  "damage_severity_score": <integer 0-100>,\n'
            '  "damage_classification": "Critical|High|Medium|Low",\n'
            '  "road_access_assessment": "Passable|Partially Blocked|Severely Blocked",\n'
            '  "estimated_road_accessibility_score": <integer 0-100>,\n'
            '  "uncertainty_notes": "brief note on visibility, occlusion, or limits"\n'
            "}\n"
            "Do not invent GPS coordinates, confidence scores, or bounding boxes. Only report what is visually supported."
        )

        contents: List[Any] = [prompt]
        for item in images_with_meta[:6]:
            if item.get("timestamp_sec") is not None:
                contents.append(f"Frame timestamp: {item['timestamp_sec']}s")
            contents.append(
                types.Part.from_bytes(
                    data=item["image_bytes"],
                    mime_type="image/jpeg",
                )
            )

        response = client.models.generate_content(
            model=model_name,
            contents=contents,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.2,
            ),
        )

        raw_text = (response.text or "").strip()
        parsed = json.loads(raw_text)

        return {
            "mode": "Gemini Multimodal AI (Connected)",
            "is_simulated": False,
            "timestamp": timestamp,
            "disaster_type": disaster_type,
            "frames_analyzed": len(images_with_meta),
            "scene_summary": str(parsed.get("scene_summary", "")),
            "visible_hazards": list(parsed.get("visible_hazards", [])),
            "detected_object_classes": list(parsed.get("detected_object_classes", [])),
            "estimated_people_visible": max(0, int(parsed.get("estimated_people_visible", 0))),
            "estimated_vehicles_visible": max(0, int(parsed.get("estimated_vehicles_visible", 0))),
            "estimated_buildings_affected": max(0, int(parsed.get("estimated_buildings_affected", 0))),
            "damage_severity_score": min(100, max(0, int(parsed.get("damage_severity_score", 50)))),
            "damage_classification": str(parsed.get("damage_classification", "Medium")),
            "road_access_assessment": str(parsed.get("road_access_assessment", "Partially Blocked")),
            "estimated_road_accessibility_score": min(
                100, max(0, int(parsed.get("estimated_road_accessibility_score", 50)))
            ),
            "uncertainty_notes": str(parsed.get("uncertainty_notes", "")),
            "yolo_summary": yolo_summary or {},
            "setup_message": "",
        }
    except Exception as exc:
        fallback = _build_unconfigured_fallback(
            disaster_type=disaster_type,
            frame_count=len(images_with_meta),
            yolo_summary=yolo_summary,
            timestamp=timestamp,
        )
        fallback["setup_message"] = (
            f"Gemini API call could not be completed ({type(exc).__name__}). "
            "Check your GEMINI_API_KEY and network access. Showing clearly labelled simulated fallback."
        )
        return fallback


def _build_unconfigured_fallback(
    disaster_type: str,
    frame_count: int,
    yolo_summary: Optional[Dict[str, Any]],
    timestamp: str,
) -> Dict[str, Any]:
    """Return an honest, clearly marked simulated analysis when Gemini is unavailable."""
    yolo_counts = (yolo_summary or {}).get("class_counts", {})
    people_cnt = int(yolo_counts.get("person", 0))
    veh_cnt = sum(
        int(yolo_counts.get(k, 0))
        for k in ("car", "truck", "bus", "motorcycle", "bicycle", "boat")
    )

    return {
        "mode": "SIMULATED FALLBACK (Gemini API Not Connected)",
        "is_simulated": True,
        "timestamp": timestamp,
        "disaster_type": disaster_type,
        "frames_analyzed": frame_count,
        "scene_summary": (
            f"[SIMULATED ANALYSIS] Media previewed for '{disaster_type}' ({frame_count} frame(s)). "
            "Real multimodal scene understanding requires a configured GEMINI_API_KEY."
        ),
        "visible_hazards": [f"Simulated {disaster_type} hazard indicator (Demo Mode)"],
        "detected_object_classes": list(yolo_counts.keys()) if yolo_counts else [f"simulated_{disaster_type.lower().split()[0]}_scene"],
        "estimated_people_visible": people_cnt,
        "estimated_vehicles_visible": veh_cnt,
        "estimated_buildings_affected": 0,
        "damage_severity_score": 65 if disaster_type in ("Flood", "Cyclone / Storm Surge", "Earthquake / Structural Collapse") else 45,
        "damage_classification": "High" if disaster_type in ("Flood", "Cyclone / Storm Surge", "Earthquake / Structural Collapse") else "Medium",
        "road_access_assessment": "Partially Blocked (Simulated)",
        "estimated_road_accessibility_score": 40,
        "uncertainty_notes": (
            "Gemini API is not connected; counts reflect actual YOLO detections if available (otherwise 0) "
            "and simulated severity placeholders. No bounding boxes or confidence scores were invented."
        ),
        "yolo_summary": yolo_summary or {},
        "setup_message": (
            "Gemini API key not configured. Add GEMINI_API_KEY in .env or Streamlit Cloud Secrets "
            "to enable real multimodal AI image/video analysis."
        ),
    }
