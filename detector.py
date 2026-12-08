"""Blur Studio — local offline NudeNet 320n + YOLOv8n-pose ONNX detectors via OpenCV DNN."""

import logging
import threading
from pathlib import Path

import cv2
import numpy as np

from config import (
    DETECTOR_FLOOR_CONFIDENCE,
    MODEL_PATH,
    NMS_IOU_THRESHOLD,
    POSE_CONF,
    POSE_MODEL_PATH,
    POSE_NMS_IOU,
    POSE_TILE_MIN_DIM,
    TARGET_CLASSES,
    TILE_MIN_DIM,
    TILE_WINDOW_FRACTION,
    TTA_FLIP,
)

log = logging.getLogger("blurstudio.detector")

# Exact 18-class order from NudeNet 3.4.2 (320n.onnx)
NUDENET_CLASSES = (
    "FEMALE_GENITALIA_COVERED",
    "FACE_FEMALE",
    "BUTTOCKS_EXPOSED",
    "FEMALE_BREAST_EXPOSED",
    "FEMALE_GENITALIA_EXPOSED",
    "MALE_BREAST_EXPOSED",
    "ANUS_EXPOSED",
    "FEET_EXPOSED",
    "BELLY_COVERED",
    "FEET_COVERED",
    "ARMPITS_COVERED",
    "ARMPITS_EXPOSED",
    "FACE_MALE",
    "BELLY_EXPOSED",
    "MALE_GENITALIA_EXPOSED",
    "ANUS_COVERED",
    "FEMALE_BREAST_COVERED",
    "BUTTOCKS_COVERED",
)

TARGET_CLASS_SET = set(TARGET_CLASSES)
TARGET_CLASS_INDICES = [(idx, name) for idx, name in enumerate(NUDENET_CLASSES) if name in TARGET_CLASS_SET]
NUDENET_INPUT_SIZE = 320
POSE_INPUT_SIZE = 640


def _nms_xyxy(boxes, scores, iou_thr):
    """Greedy NMS on Nx4 [x1, y1, x2, y2] arrays."""
    if len(boxes) == 0:
        return []
    boxes_arr = np.asarray(boxes, dtype=np.float64)
    scores_arr = np.asarray(scores, dtype=np.float64)
    order = np.argsort(-scores_arr)
    areas = (boxes_arr[:, 2] - boxes_arr[:, 0]).clip(0) * (boxes_arr[:, 3] - boxes_arr[:, 1]).clip(0)
    keep = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes_arr[i, 0], boxes_arr[rest, 0])
        yy1 = np.maximum(boxes_arr[i, 1], boxes_arr[rest, 1])
        xx2 = np.minimum(boxes_arr[i, 2], boxes_arr[rest, 2])
        yy2 = np.minimum(boxes_arr[i, 3], boxes_arr[rest, 3])
        inter = (xx2 - xx1).clip(0) * (yy2 - yy1).clip(0)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = rest[iou <= iou_thr]
    return keep


class NudeNetDetector:
    """Runs NudeNet 320n ONNX via cv2.dnn with multi-label decoding, per-class NMS, TTA flip, and 2x2 tiling."""

    def __init__(self, model_path=None, tta_flip=TTA_FLIP):
        self.model_path = Path(model_path) if model_path is not None else MODEL_PATH
        self.tta_flip = bool(tta_flip)
        self._net = None
        self._lock = threading.Lock()
        self.error = None
        self._load()

    def _load(self):
        if not self.model_path or not self.model_path.is_file():
            self.error = f"Model not found: {self.model_path}"
            log.warning(self.error)
            return
        try:
            self._net = cv2.dnn.readNetFromONNX(str(self.model_path))
            self.error = None
        except Exception as exc:
            self._net = None
            self.error = f"Failed to load ONNX model: {exc}"
            log.exception("Failed to load ONNX model from %s", self.model_path)

    @property
    def available(self):
        return self._net is not None

    def _run_crop(self, crop_bgr, score_threshold=DETECTOR_FLOOR_CONFIDENCE):
        """Multi-label inference on a BGR crop; returns list of [x1, y1, x2, y2, score, label]."""
        h, w = crop_bgr.shape[:2]
        if h == 0 or w == 0 or self._net is None:
            return []

        side = max(h, w)
        if h == side and w == side:
            padded = crop_bgr
        else:
            padded = np.zeros((side, side, 3), dtype=np.uint8)
            padded[:h, :w] = crop_bgr

        blob = cv2.dnn.blobFromImage(
            padded,
            scalefactor=1.0 / 255.0,
            size=(NUDENET_INPUT_SIZE, NUDENET_INPUT_SIZE),
            mean=(0, 0, 0),
            swapRB=True,
            crop=False,
        )
        with self._lock:
            self._net.setInput(blob)
            raw = self._net.forward()

        # Output shape: (1, 22, 2100) -> (2100, 22)
        preds = np.squeeze(raw, axis=0).T
        if preds.ndim != 2 or preds.shape[1] < 4 + len(NUDENET_CLASSES):
            return []

        scale = side / float(NUDENET_INPUT_SIZE)
        candidates = []
        for cls_idx, label in TARGET_CLASS_INDICES:
            col_scores = preds[:, 4 + cls_idx]
            mask = col_scores >= score_threshold
            if not np.any(mask):
                continue
            rows = preds[mask]
            scores = col_scores[mask]
            cx = rows[:, 0]
            cy = rows[:, 1]
            bw = rows[:, 2]
            bh = rows[:, 3]
            x1s = np.clip(np.rint((cx - bw * 0.5) * scale), 0, w).astype(np.int32)
            y1s = np.clip(np.rint((cy - bh * 0.5) * scale), 0, h).astype(np.int32)
            x2s = np.clip(np.rint((cx + bw * 0.5) * scale), 0, w).astype(np.int32)
            y2s = np.clip(np.rint((cy + bh * 0.5) * scale), 0, h).astype(np.int32)
            valid = (x2s > x1s) & (y2s > y1s)
            if not np.any(valid):
                continue
            boxes = np.stack([x1s[valid], y1s[valid], x2s[valid], y2s[valid]], axis=1)
            v_scores = scores[valid]
            for keep_i in _nms_xyxy(boxes, v_scores, NMS_IOU_THRESHOLD):
                bx1, by1, bx2, by2 = boxes[keep_i]
                candidates.append([int(bx1), int(by1), int(bx2), int(by2), float(v_scores[keep_i]), label])
        return candidates

    def detect(self, img_bgr, floor_confidence=DETECTOR_FLOOR_CONFIDENCE):
        """Detect sensitive exposed regions >= floor_confidence (default 0.05).

        Runs multi-label detection on:
        - full image (+ horizontal mirror TTA when tta_flip is enabled),
        - 4 overlapping 2x2 tiles when max(h, w) >= 640 px,
        and merges with per-class NMS (IoU 0.45).
        """
        if img_bgr is None or img_bgr.size == 0 or not self.available:
            return []

        h, w = img_bgr.shape[:2]
        raw_boxes = list(self._run_crop(img_bgr, floor_confidence))

        if self.tta_flip:
            flipped = np.ascontiguousarray(img_bgr[:, ::-1])
            for x1, y1, x2, y2, score, label in self._run_crop(flipped, floor_confidence):
                fx1 = max(0, min(w, w - x2))
                fx2 = max(0, min(w, w - x1))
                if fx2 > fx1 and y2 > y1:
                    raw_boxes.append([fx1, y1, fx2, y2, score, label])

        if max(h, w) >= TILE_MIN_DIM:
            tile_w = max(1, int(round(w * TILE_WINDOW_FRACTION)))
            tile_h = max(1, int(round(h * TILE_WINDOW_FRACTION)))
            x_offsets = [0, max(0, w - tile_w)]
            y_offsets = [0, max(0, h - tile_h)]
            seen_tiles = set()
            for ty in y_offsets:
                for tx in x_offsets:
                    key = (tx, ty, min(w, tx + tile_w), min(h, ty + tile_h))
                    if key in seen_tiles:
                        continue
                    seen_tiles.add(key)
                    tile = img_bgr[key[1]:key[3], key[0]:key[2]]
                    for x1, y1, x2, y2, score, label in self._run_crop(tile, floor_confidence):
                        gx1 = max(0, min(w, x1 + tx))
                        gy1 = max(0, min(h, y1 + ty))
                        gx2 = max(0, min(w, x2 + tx))
                        gy2 = max(0, min(h, y2 + ty))
                        if gx2 > gx1 and gy2 > gy1:
                            raw_boxes.append([gx1, gy1, gx2, gy2, score, label])

        if not raw_boxes:
            return []

        # Merge per class so overlapping distinct classes (e.g. buttocks + genitalia) survive
        detections = []
        by_class = {}
        for item in raw_boxes:
            by_class.setdefault(item[5], []).append(item)

        for label, group in by_class.items():
            boxes = np.array([g[:4] for g in group], dtype=np.float64)
            scores = np.array([g[4] for g in group], dtype=np.float64)
            for idx in _nms_xyxy(boxes, scores, NMS_IOU_THRESHOLD):
                x1, y1, x2, y2, score, _ = group[idx]
                detections.append({
                    "box": [int(x1), int(y1), int(x2), int(y2)],
                    "score": round(float(score), 4),
                    "label": label,
                })

        detections.sort(key=lambda d: d["score"], reverse=True)
        return detections


class PoseDetector:
    """Lightweight YOLOv8n-pose ONNX detector via cv2.dnn (no PyTorch / Ultralytics runtime)."""

    def __init__(self, model_path=None, conf_threshold=POSE_CONF):
        self.model_path = Path(model_path) if model_path is not None else POSE_MODEL_PATH
        self.conf_threshold = float(conf_threshold)
        self._net = None
        self._lock = threading.Lock()
        self.error = None
        self._load()

    def _load(self):
        if not self.model_path or not self.model_path.is_file():
            self.error = f"Pose model not found: {self.model_path}"
            log.warning(self.error)
            return
        try:
            self._net = cv2.dnn.readNetFromONNX(str(self.model_path))
            self.error = None
        except Exception as exc:
            self._net = None
            self.error = f"Failed to load pose ONNX model: {exc}"
            log.exception("Failed to load pose ONNX model from %s", self.model_path)

    @property
    def available(self):
        return self._net is not None

    def _run_crop(self, crop_bgr):
        h, w = crop_bgr.shape[:2]
        if h < 16 or w < 16 or self._net is None:
            return []

        side = max(h, w)
        padded = np.full((side, side, 3), 114, dtype=np.uint8)
        padded[:h, :w] = crop_bgr

        blob = cv2.dnn.blobFromImage(
            padded,
            scalefactor=1.0 / 255.0,
            size=(POSE_INPUT_SIZE, POSE_INPUT_SIZE),
            mean=(0, 0, 0),
            swapRB=True,
            crop=False,
        )
        with self._lock:
            self._net.setInput(blob)
            raw = self._net.forward()

        # Output shape: (1, 56, 8400) -> (8400, 56)
        preds = np.squeeze(raw, axis=0).T
        if preds.ndim != 2 or preds.shape[1] < 56:
            return []

        scores = preds[:, 4]
        mask = scores >= self.conf_threshold
        if not np.any(mask):
            return []

        rows = preds[mask]
        v_scores = scores[mask]
        scale = side / float(POSE_INPUT_SIZE)

        cx = rows[:, 0] * scale
        cy = rows[:, 1] * scale
        bw = rows[:, 2] * scale
        bh = rows[:, 3] * scale
        x1s = np.clip(cx - bw * 0.5, 0, w)
        y1s = np.clip(cy - bh * 0.5, 0, h)
        x2s = np.clip(cx + bw * 0.5, 0, w)
        y2s = np.clip(cy + bh * 0.5, 0, h)

        valid = (x2s > x1s) & (y2s > y1s)
        if not np.any(valid):
            return []

        boxes = np.stack([x1s[valid], y1s[valid], x2s[valid], y2s[valid]], axis=1)
        f_scores = v_scores[valid]
        kpts_raw = rows[valid, 5:56].reshape(-1, 17, 3).copy()
        kpts_raw[..., 0] = np.clip(kpts_raw[..., 0] * scale, 0, w)
        kpts_raw[..., 1] = np.clip(kpts_raw[..., 1] * scale, 0, h)

        out = []
        for idx in _nms_xyxy(boxes, f_scores, POSE_NMS_IOU):
            out.append({
                "box": [round(float(v), 1) for v in boxes[idx]],
                "score": round(float(f_scores[idx]), 4),
                "kpts": kpts_raw[idx].tolist(),
            })
        return out

    def detect(self, img_bgr):
        """Detect persons and 17 COCO keypoints across the image (plus 2x2 tiles on large images)."""
        if img_bgr is None or img_bgr.size == 0 or not self.available:
            return []

        h, w = img_bgr.shape[:2]
        persons = list(self._run_crop(img_bgr))

        if max(h, w) >= POSE_TILE_MIN_DIM:
            tile_w = max(1, int(round(w * TILE_WINDOW_FRACTION)))
            tile_h = max(1, int(round(h * TILE_WINDOW_FRACTION)))
            x_offsets = [0, max(0, w - tile_w)]
            y_offsets = [0, max(0, h - tile_h)]
            seen = set()
            for ty in y_offsets:
                for tx in x_offsets:
                    key = (tx, ty, min(w, tx + tile_w), min(h, ty + tile_h))
                    if key in seen:
                        continue
                    seen.add(key)
                    tile = img_bgr[key[1]:key[3], key[0]:key[2]]
                    for p in self._run_crop(tile):
                        bx1, by1, bx2, by2 = p["box"]
                        shifted_kpts = [[kp[0] + tx, kp[1] + ty, kp[2]] for kp in p["kpts"]]
                        persons.append({
                            "box": [
                                round(max(0.0, min(float(w), bx1 + tx)), 1),
                                round(max(0.0, min(float(h), by1 + ty)), 1),
                                round(max(0.0, min(float(w), bx2 + tx)), 1),
                                round(max(0.0, min(float(h), by2 + ty)), 1),
                            ],
                            "score": p["score"],
                            "kpts": shifted_kpts,
                        })

        if not persons:
            return []

        boxes = np.array([p["box"] for p in persons], dtype=np.float64)
        scores = np.array([p["score"] for p in persons], dtype=np.float64)
        merged = [persons[i] for i in _nms_xyxy(boxes, scores, POSE_NMS_IOU)]
        merged.sort(key=lambda p: p["score"], reverse=True)
        return merged
