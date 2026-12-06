"""Blur Studio — local offline NudeNet 320n detector via OpenCV DNN."""

import logging
import threading
from pathlib import Path

import cv2
import numpy as np

from config import (
    DETECTOR_FLOOR_CONFIDENCE,
    MODEL_PATH,
    NMS_IOU_THRESHOLD,
    TARGET_CLASSES,
    TILE_MIN_DIM,
    TILE_WINDOW_FRACTION,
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
INPUT_SIZE = 320


class NudeNetDetector:
    """Runs NudeNet 320n ONNX via cv2.dnn with multi-scale 2x2 tiling and NMS."""

    def __init__(self, model_path=None):
        self.model_path = Path(model_path) if model_path is not None else MODEL_PATH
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
        """Run inference on a single BGR crop; returns list of [x1, y1, x2, y2, score, label]."""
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
            size=(INPUT_SIZE, INPUT_SIZE),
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

        class_scores = preds[:, 4:4 + len(NUDENET_CLASSES)]
        class_ids = np.argmax(class_scores, axis=1)
        best_scores = class_scores[np.arange(preds.shape[0]), class_ids]

        mask = best_scores >= score_threshold
        if not np.any(mask):
            return []

        scale = side / float(INPUT_SIZE)
        candidates = []
        for row, cls_idx, score in zip(preds[mask], class_ids[mask], best_scores[mask]):
            label = NUDENET_CLASSES[int(cls_idx)]
            if label not in TARGET_CLASS_SET:
                continue
            cx, cy, bw, bh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            x1 = max(0, int(round((cx - bw * 0.5) * scale)))
            y1 = max(0, int(round((cy - bh * 0.5) * scale)))
            x2 = min(w, int(round((cx + bw * 0.5) * scale)))
            y2 = min(h, int(round((cy + bh * 0.5) * scale)))
            if x2 > x1 and y2 > y1:
                candidates.append([x1, y1, x2, y2, float(score), label])
        return candidates

    def detect(self, img_bgr, floor_confidence=DETECTOR_FLOOR_CONFIDENCE):
        """Detect sensitive exposed regions >= floor_confidence (default 0.05).

        Runs on the full image plus 4 overlapping 2x2 tiles when max(h, w) >= 640 px,
        then merges detections with NMS (IoU 0.45).
        """
        if img_bgr is None or img_bgr.size == 0 or not self.available:
            return []

        h, w = img_bgr.shape[:2]
        raw_boxes = list(self._run_crop(img_bgr, floor_confidence))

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

        xywh = [[b[0], b[1], b[2] - b[0], b[3] - b[1]] for b in raw_boxes]
        scores = [b[4] for b in raw_boxes]
        keep = cv2.dnn.NMSBoxes(xywh, scores, float(floor_confidence), float(NMS_IOU_THRESHOLD))
        if len(keep) == 0:
            return []

        indices = np.asarray(keep).reshape(-1).tolist()
        detections = []
        for idx in indices:
            x1, y1, x2, y2, score, label = raw_boxes[idx]
            detections.append({
                "box": [int(x1), int(y1), int(x2), int(y2)],
                "score": round(float(score), 4),
                "label": label,
            })
        detections.sort(key=lambda d: d["score"], reverse=True)
        return detections
