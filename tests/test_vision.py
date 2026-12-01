"""Tests for vision preprocessing, OpenCV video frame sampling, and fallback behavior."""

import io
import os
import tempfile

import cv2
import numpy as np
from PIL import Image

from disaster_ai.vision import (
    analyze_media_with_gemini,
    resize_image_bytes,
    run_yolo_on_frames,
    sample_video_frames,
)


def test_resize_image_respects_max_dim():
    buf = io.BytesIO()
    Image.new("RGB", (2400, 1200), color=(20, 60, 120)).save(buf, format="PNG")
    resized, (w, h) = resize_image_bytes(buf.getvalue(), max_dim=1200)
    assert max(w, h) == 1200
    assert w == 1200 and h == 600
    assert len(resized) > 0


def test_sample_video_frames_with_opencv():
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".avi")
    tmp_path = tmp.name
    tmp.close()
    try:
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        writer = cv2.VideoWriter(tmp_path, fourcc, 10.0, (160, 120))
        for i in range(20):
            frame = np.full((120, 160, 3), i * 10, dtype=np.uint8)
            writer.write(frame)
        writer.release()

        with open(tmp_path, "rb") as f:
            video_bytes = f.read()

        res = sample_video_frames(video_bytes, suffix=".avi", num_frames=4, max_dim=160)
        assert res["ok"] is True
        assert res["sampled_count"] == 4
        assert len(res["frames"]) == 4
        assert res["frames"][0]["timestamp_sec"] == 0.0
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def test_gemini_fallback_when_unconfigured():
    buf = io.BytesIO()
    Image.new("RGB", (100, 100), color=(50, 50, 50)).save(buf, format="JPEG")
    res = analyze_media_with_gemini(
        images_with_meta=[{"timestamp_sec": None, "image_bytes": buf.getvalue()}],
        disaster_type="Flood",
        api_key="",
    )
    assert res["is_simulated"] is True
    assert "GEMINI_API_KEY" in res["setup_message"]
    assert isinstance(res["detected_object_classes"], list)
    assert len(res["detected_object_classes"]) > 0


def test_run_yolo_on_frames_handles_unavailable_gracefully():
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(10, 20, 30)).save(buf, format="JPEG")
    res = run_yolo_on_frames([{"timestamp_sec": 0.5, "image_bytes": buf.getvalue()}])
    assert "detections" in res
    assert isinstance(res["detections"], list)
