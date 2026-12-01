"""Computer Vision service: OpenCV + optional YOLO ONNX object detection, frame sampling, and annotation."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.config import Settings
from app.models.schemas import BoundingBox, DisasterType


@dataclass
class RawDetection:
    object_class: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    frame_index: int = 0
    timestamp_sec: float = 0.0
    structural_fragmentation: float = 0.25
    flood_overlap: float = 0.0


CLASS_COLORS: Dict[str, Tuple[int, int, int]] = {
    "person": (60, 220, 255),      # bright amber/yellow in BGR
    "vehicle": (255, 190, 50),     # sky blue in BGR
    "building": (80, 140, 255),    # orange in BGR
    "flood_zone": (235, 130, 40),  # deep cyan/blue in BGR
    "road_block": (60, 60, 245),   # crimson red in BGR
}

COCO_TO_DISASTER = {
    0: "person",
    1: "vehicle",
    2: "vehicle",
    3: "vehicle",
    5: "vehicle",
    7: "vehicle",
    8: "vehicle",
}


class ComputerVisionService:
    """Runs YOLO ONNX (when configured) + OpenCV multi-feature disaster object detection."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._yolo_net = None
        if settings.yolo_model_path and Path(settings.yolo_model_path).exists():
            try:
                self._yolo_net = cv2.dnn.readNetFromONNX(settings.yolo_model_path)
            except Exception:
                self._yolo_net = None

        self._hog = cv2.HOGDescriptor()
        self._hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    @property
    def engine_label(self) -> str:
        return "yolo_onnx+opencv" if self._yolo_net is not None else "opencv_cv_pipeline"

    def resize_for_inference(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        max_dim = self.settings.cv_max_image_dim
        if max(h, w) <= max_dim:
            return image
        scale = max_dim / float(max(h, w))
        new_w = max(32, int(round(w * scale)))
        new_h = max(32, int(round(h * scale)))
        return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

    def _run_yolo_onnx(self, image: np.ndarray, frame_index: int, timestamp_sec: float) -> List[RawDetection]:
        if self._yolo_net is None:
            return []
        h, w = image.shape[:2]
        blob = cv2.dnn.blobFromImage(image, 1 / 255.0, (640, 640), swapRB=True, crop=False)
        self._yolo_net.setInput(blob)
        outputs = self._yolo_net.forward()
        preds = np.squeeze(outputs)
        if preds.ndim == 2 and preds.shape[0] < preds.shape[1]:
            preds = preds.T

        boxes, confs, cls_ids = [], [], []
        x_factor, y_factor = w / 640.0, h / 640.0
        for row in preds:
            if len(row) < 6:
                continue
            scores = row[4:]
            cls_id = int(np.argmax(scores))
            conf = float(scores[cls_id])
            if conf >= 0.35 and cls_id in COCO_TO_DISASTER:
                cx, cy, bw, bh = row[0], row[1], row[2], row[3]
                x1 = int((cx - bw / 2) * x_factor)
                y1 = int((cy - bh / 2) * y_factor)
                boxes.append([x1, y1, int(bw * x_factor), int(bh * y_factor)])
                confs.append(conf)
                cls_ids.append(cls_id)

        detections: List[RawDetection] = []
        if boxes:
            indices = cv2.dnn.NMSBoxes(boxes, confs, 0.35, 0.45)
            for idx in indices.flatten():
                bx, by, bw, bh = boxes[idx]
                detections.append(
                    RawDetection(
                        object_class=COCO_TO_DISASTER[cls_ids[idx]],
                        confidence=round(confs[idx], 3),
                        x1=float(max(0, bx)),
                        y1=float(max(0, by)),
                        x2=float(min(w, bx + bw)),
                        y2=float(min(h, by + bh)),
                        frame_index=frame_index,
                        timestamp_sec=timestamp_sec,
                    )
                )
        return detections

    def _compute_flood_mask(self, image: np.ndarray, disaster_type: DisasterType) -> np.ndarray:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Low-texture water surface + muddy brown/teal flood hue ranges
        lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
        smooth = (lap < 18.0).astype(np.uint8) * 255

        if disaster_type in (DisasterType.FLOOD, DisasterType.CYCLONE):
            # Muddy floodwater (amber/brownish) + deep water (blue/teal)
            mask_mud = cv2.inRange(hsv, np.array([10, 30, 45]), np.array([35, 190, 210]))
            mask_blue = cv2.inRange(hsv, np.array([85, 35, 40]), np.array([130, 230, 220]))
            water = cv2.bitwise_or(mask_mud, mask_blue)
            water = cv2.bitwise_and(water, smooth)
        else:
            # Dark/charred or landslide zone proxy for other disasters
            water = cv2.inRange(hsv, np.array([0, 20, 25]), np.array([25, 180, 140]))
            water = cv2.bitwise_and(water, smooth)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        water = cv2.morphologyEx(water, cv2.MORPH_OPEN, kernel)
        water = cv2.morphologyEx(water, cv2.MORPH_CLOSE, kernel)
        return water

    def detect_frame(
        self,
        image: np.ndarray,
        disaster_type: DisasterType,
        frame_index: int = 0,
        timestamp_sec: float = 0.0,
    ) -> List[RawDetection]:
        h, w = image.shape[:2]
        frame_area = float(h * w)
        detections: List[RawDetection] = []

        # 1. Optional YOLO ONNX pass for person/vehicle
        yolo_dets = self._run_yolo_onnx(image, frame_index, timestamp_sec)
        detections.extend(yolo_dets)

        # 2. Flood / hazard zone segmentation
        hazard_mask = self._compute_flood_mask(image, disaster_type)
        contours, _ = cv2.findContours(hazard_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:4]:
            area = cv2.contourArea(cnt)
            if area < frame_area * 0.025:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            fill_ratio = area / max(1.0, float(bw * bh))
            conf = min(0.94, round(0.68 + fill_ratio * 0.25, 3))
            detections.append(
                RawDetection(
                    object_class="flood_zone",
                    confidence=conf,
                    x1=float(x),
                    y1=float(y),
                    x2=float(x + bw),
                    y2=float(y + bh),
                    frame_index=frame_index,
                    timestamp_sec=timestamp_sec,
                    structural_fragmentation=0.5,
                    flood_overlap=1.0,
                )
            )

        # 3. Building / infrastructure structural contour detection
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 55, 165)
        dilated = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)), iterations=1)
        b_contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        building_boxes: List[Tuple[int, int, int, int]] = []
        for cnt in sorted(b_contours, key=cv2.contourArea, reverse=True):
            area = cv2.contourArea(cnt)
            if area < frame_area * 0.006 or area > frame_area * 0.22:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            aspect = bw / max(1.0, float(bh))
            if aspect < 0.35 or aspect > 3.2:
                continue
            # Avoid duplicates overlapping > 55% with existing buildings
            if any(_iou((x, y, x + bw, y + bh), (bx, by, bx + bbw, by + bbh)) > 0.45 for bx, by, bbw, bbh in building_boxes):
                continue

            roi_flood = hazard_mask[y : y + bh, x : x + bw]
            flood_overlap = float(np.count_nonzero(roi_flood)) / max(1.0, float(bw * bh))

            # Expand slightly around building perimeter to measure adjacent flooding
            pad_x1, pad_y1 = max(0, x - 12), max(0, y - 12)
            pad_x2, pad_y2 = min(w, x + bw + 12), min(h, y + bh + 12)
            surround_flood = float(np.count_nonzero(hazard_mask[pad_y1:pad_y2, pad_x1:pad_x2])) / max(
                1.0, float((pad_x2 - pad_x1) * (pad_y2 - pad_y1))
            )

            roi_edges = edges[y : y + bh, x : x + bw]
            edge_density = float(np.count_nonzero(roi_edges)) / max(1.0, float(bw * bh))
            frag_score = min(1.0, round(edge_density * 3.1 + surround_flood * 0.55, 3))

            conf = min(0.95, round(0.66 + min(0.25, edge_density * 1.4), 3))
            building_boxes.append((x, y, bw, bh))
            detections.append(
                RawDetection(
                    object_class="building",
                    confidence=conf,
                    x1=float(x),
                    y1=float(y),
                    x2=float(x + bw),
                    y2=float(y + bh),
                    frame_index=frame_index,
                    timestamp_sec=timestamp_sec,
                    structural_fragmentation=frag_score,
                    flood_overlap=round(max(flood_overlap, surround_flood * 0.85), 3),
                )
            )
            if len(building_boxes) >= 8:
                break

        # 4. Person detection (if YOLO didn't already find people, run HOG + high-vis human cluster detector)
        if not any(d.object_class == "person" for d in detections):
            # Standard HOG pedestrian check
            if w >= 128 and h >= 128:
                rects, weights = self._hog.detectMultiScale(
                    image, winStride=(8, 8), padding=(8, 8), scale=1.08
                )
                for (rx, ry, rw, rh), wt in zip(rects, weights):
                    if float(wt) >= 0.45:
                        detections.append(
                            RawDetection(
                                object_class="person",
                                confidence=min(0.93, round(0.62 + float(wt) * 0.2, 3)),
                                x1=float(rx),
                                y1=float(ry),
                                x2=float(rx + rw),
                                y2=float(ry + rh),
                                frame_index=frame_index,
                                timestamp_sec=timestamp_sec,
                            )
                        )
            # High-visibility / compact UAV top-down person clusters (orange/red/yellow vests or bright clusters)
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            hi_vis_orange = cv2.inRange(hsv, np.array([0, 145, 130]), np.array([18, 255, 255]))
            hi_vis_yellow = cv2.inRange(hsv, np.array([20, 145, 145]), np.array([34, 255, 255]))
            p_mask = cv2.bitwise_or(hi_vis_orange, hi_vis_yellow)
            p_cnts, _ = cv2.findContours(p_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            person_count = sum(1 for d in detections if d.object_class == "person")
            for cnt in sorted(p_cnts, key=cv2.contourArea, reverse=True):
                if person_count >= 10:
                    break
                area = cv2.contourArea(cnt)
                if area < 35 or area > frame_area * 0.008:
                    continue
                px, py, pw, ph = cv2.boundingRect(cnt)
                if pw > 90 or ph > 110:
                    continue
                pad = 6
                detections.append(
                    RawDetection(
                        object_class="person",
                        confidence=min(0.91, round(0.70 + min(0.2, area / 900.0), 3)),
                        x1=float(max(0, px - pad)),
                        y1=float(max(0, py - pad)),
                        x2=float(min(w, px + pw + pad)),
                        y2=float(min(h, py + ph + pad)),
                        frame_index=frame_index,
                        timestamp_sec=timestamp_sec,
                        flood_overlap=round(
                            float(np.count_nonzero(hazard_mask[py : py + ph, px : px + pw]))
                            / max(1.0, float(pw * ph)),
                            3,
                        ),
                    )
                )
                person_count += 1

        # 5. Vehicle detection (if YOLO didn't find vehicles, detect compact vehicle-sized saturated/metallic rects)
        if not any(d.object_class == "vehicle" for d in detections):
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            veh_blue = cv2.inRange(hsv, np.array([95, 110, 80]), np.array([128, 255, 245]))
            veh_red = cv2.inRange(hsv, np.array([165, 110, 80]), np.array([180, 255, 245]))
            veh_white = cv2.inRange(hsv, np.array([0, 0, 210]), np.array([180, 38, 255]))
            v_mask = cv2.bitwise_or(cv2.bitwise_or(veh_blue, veh_red), veh_white)
            v_mask = cv2.morphologyEx(v_mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            v_cnts, _ = cv2.findContours(v_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            veh_count = 0
            for cnt in sorted(v_cnts, key=cv2.contourArea, reverse=True):
                if veh_count >= 8:
                    break
                area = cv2.contourArea(cnt)
                if area < frame_area * 0.0007 or area > frame_area * 0.015:
                    continue
                vx, vy, vw, vh = cv2.boundingRect(cnt)
                aspect = max(vw, vh) / max(1.0, float(min(vw, vh)))
                if aspect < 1.25 or aspect > 3.6:
                    continue
                # Ensure it isn't overlapping an already detected building
                if any(_iou((vx, vy, vx + vw, vy + vh), (d.x1, d.y1, d.x2, d.y2)) > 0.4 for d in detections if d.object_class == "building"):
                    continue
                flood_ov = float(np.count_nonzero(hazard_mask[vy : vy + vh, vx : vx + vw])) / max(1.0, float(vw * vh))
                detections.append(
                    RawDetection(
                        object_class="vehicle",
                        confidence=min(0.89, round(0.69 + min(0.18, area / (frame_area * 0.01)), 3)),
                        x1=float(vx),
                        y1=float(vy),
                        x2=float(vx + vw),
                        y2=float(vy + vh),
                        frame_index=frame_index,
                        timestamp_sec=timestamp_sec,
                        flood_overlap=round(flood_ov, 3),
                    )
                )
                veh_count += 1

        # 6. Road blockage detection: dark asphalt strip intersecting flood mask
        road_mask = cv2.inRange(gray, 35, 92)
        road_flood_overlap = cv2.bitwise_and(road_mask, cv2.dilate(hazard_mask, np.ones((11, 11), np.uint8)))
        rb_cnts, _ = cv2.findContours(road_flood_overlap, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in sorted(rb_cnts, key=cv2.contourArea, reverse=True)[:2]:
            area = cv2.contourArea(cnt)
            if area < frame_area * 0.003:
                continue
            rx, ry, rw, rh = cv2.boundingRect(cnt)
            detections.append(
                RawDetection(
                    object_class="road_block",
                    confidence=0.78,
                    x1=float(rx),
                    y1=float(ry),
                    x2=float(rx + rw),
                    y2=float(ry + rh),
                    frame_index=frame_index,
                    timestamp_sec=timestamp_sec,
                    flood_overlap=0.95,
                )
            )

        return detections

    def annotate_image(
        self,
        image: np.ndarray,
        detections: List[RawDetection],
        banner_text: str = "DISASTER.AI CV INSPECTION",
    ) -> np.ndarray:
        canvas = image.copy()
        h, w = canvas.shape[:2]

        for det in detections:
            x1, y1, x2, y2 = int(det.x1), int(det.y1), int(det.x2), int(det.y2)
            color = CLASS_COLORS.get(det.object_class, (220, 220, 220))
            thickness = 2 if det.object_class != "flood_zone" else 2
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

            label = f"{det.object_class} {det.confidence:.0%}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            ly = max(th + 6, y1)
            cv2.rectangle(canvas, (x1, ly - th - 6), (min(w, x1 + tw + 8), ly), color, -1)
            cv2.putText(
                canvas,
                label,
                (x1 + 4, ly - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (15, 20, 28),
                1,
                cv2.LINE_AA,
            )

        # Top HUD overlay
        cv2.rectangle(canvas, (0, 0), (w, 28), (15, 23, 42), -1)
        cv2.putText(
            canvas,
            f"{banner_text} | Detections: {len(detections)}",
            (10, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (226, 232, 240),
            1,
            cv2.LINE_AA,
        )
        return canvas

    def process_image_bytes(
        self,
        raw_bytes: bytes,
        disaster_type: DisasterType,
    ) -> Tuple[np.ndarray, np.ndarray, List[RawDetection]]:
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Unable to decode uploaded image.")
        resized = self.resize_for_inference(img)
        detections = self.detect_frame(resized, disaster_type, frame_index=0, timestamp_sec=0.0)
        annotated = self.annotate_image(resized, detections, f"DISASTER.AI | {disaster_type.value.upper()}")
        return resized, annotated, detections

    def process_video_file(
        self,
        video_path: Path,
        output_video_path: Path,
        disaster_type: DisasterType,
        max_sampled_frames: int = 18,
    ) -> Tuple[int, int, float, List[RawDetection], Optional[np.ndarray]]:
        """Sample frames from video, run CV detection, and write an annotated MP4."""
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError("Unable to open uploaded video stream.")

        fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        sample_interval = max(1, int(round(fps / max(1, self.settings.cv_video_sample_fps))))

        all_detections: List[RawDetection] = []
        preview_annotated: Optional[np.ndarray] = None
        writer = None
        out_w, out_h = 0, 0

        idx = 0
        sampled = 0
        last_dets: List[RawDetection] = []

        while sampled < max_sampled_frames:
            ret, frame = cap.read()
            if not ret:
                break
            resized = self.resize_for_inference(frame)
            if writer is None:
                out_h, out_w = resized.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(output_video_path), fourcc, min(fps, 12.0), (out_w, out_h))

            ts = round(idx / fps, 2)
            if idx % sample_interval == 0:
                last_dets = self.detect_frame(resized, disaster_type, frame_index=idx, timestamp_sec=ts)
                all_detections.extend(last_dets)
                sampled += 1

            annotated = self.annotate_image(
                resized,
                last_dets,
                f"DISASTER.AI VIDEO | t={ts:.2f}s | {disaster_type.value.upper()}",
            )
            if preview_annotated is None:
                preview_annotated = annotated
            writer.write(annotated)
            idx += 1

        cap.release()
        if writer is not None:
            writer.release()

        return out_w or 1280, out_h or 720, float(idx / fps), all_detections, preview_annotated


def _iou(box_a: Tuple[float, float, float, float], box_b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1.0, (bx2 - bx1) * (by2 - by1))
    return inter / (area_a + area_b - inter)


def to_bounding_box(det: RawDetection, img_w: int, img_h: int) -> BoundingBox:
    return BoundingBox(
        x1=round(det.x1, 1),
        y1=round(det.y1, 1),
        x2=round(det.x2, 1),
        y2=round(det.y2, 1),
        width=round(det.x2 - det.x1, 1),
        height=round(det.y2 - det.y1, 1),
        image_width=img_w,
        image_height=img_h,
    )
