"""Blur Studio — local offline NudeNet (320n / 640m) + YOLOv8n-pose + YOLOv8n-seg via OpenCV DNN."""

import logging
import threading
from pathlib import Path

import cv2
import numpy as np

from config import (
    DETECTOR_FLOOR_CONFIDENCE,
    MODEL_PATH,
    NMS_IOU_THRESHOLD,
    PERSON_CROP_MARGIN,
    PERSON_CROP_MAX_AREA_FRAC,
    PERSON_CROP_MIN_PX,
    POSE_CONF,
    POSE_MODEL_PATH,
    POSE_NMS_IOU,
    POSE_TILE_MIN_DIM,
    SEG_CONF,
    SEG_MODEL_PATH,
    SEG_NMS_IOU,
    TARGET_CLASSES,
    TILE_MIN_DIM,
    TILE_WINDOW_FRACTION,
    TTA_FLIP,
)

log = logging.getLogger("blurstudio.detector")

# Exact 18-class order from NudeNet 3.4.2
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

# MALE_BREAST_EXPOSED is explicitly excluded from target blur classes
TARGET_CLASS_SET = set(TARGET_CLASSES) - {"MALE_BREAST_EXPOSED"}
TARGET_CLASS_INDICES = [(idx, name) for idx, name in enumerate(NUDENET_CLASSES) if name in TARGET_CLASS_SET]
CONTEXT_CLASSES = ("MALE_BREAST_EXPOSED", "FACE_MALE", "FACE_FEMALE")
CONTEXT_CLASS_INDICES = [(idx, name) for idx, name in enumerate(NUDENET_CLASSES) if name in CONTEXT_CLASSES]

MALE_BREAST_IDX = NUDENET_CLASSES.index("MALE_BREAST_EXPOSED")
FEMALE_BREAST_IDX = NUDENET_CLASSES.index("FEMALE_BREAST_EXPOSED")

POSE_INPUT_SIZE = 640
SEG_INPUT_SIZE = 640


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


def _box_iou(a, b):
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return inter / float(area_a + area_b - inter + 1e-9)


def _infer_input_size(model_path, explicit=None):
    if explicit is not None:
        return int(explicit)
    name = Path(model_path).name.lower() if model_path else ""
    if "640" in name:
        return 640
    if "480" in name:
        return 480
    return 320


class NudeNetDetector:
    """Runs NudeNet ONNX (320n or 640m) via cv2.dnn with multi-label, TTA flip, tiling, and person crops."""

    def __init__(self, model_path=None, input_size=None, tta_flip=TTA_FLIP):
        self.model_path = Path(model_path) if model_path is not None else MODEL_PATH
        self.input_size = _infer_input_size(self.model_path, input_size)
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
            # Smoke-check input resolution if model requires 640 vs 320
            self.error = None
        except Exception as exc:
            self._net = None
            self.error = f"Failed to load ONNX model: {exc}"
            log.exception("Failed to load ONNX model from %s", self.model_path)

    @property
    def available(self):
        return self._net is not None

    def _extract_class_boxes(self, preds, cls_idx, label, threshold, scale, w, h, suppress_mask=None):
        col_scores = preds[:, 4 + cls_idx]
        mask = col_scores >= threshold
        if suppress_mask is not None:
            mask = mask & (~suppress_mask)
        if not np.any(mask):
            return []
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
            return []
        boxes = np.stack([x1s[valid], y1s[valid], x2s[valid], y2s[valid]], axis=1)
        v_scores = scores[valid]
        out = []
        for keep_i in _nms_xyxy(boxes, v_scores, NMS_IOU_THRESHOLD):
            bx1, by1, bx2, by2 = boxes[keep_i]
            out.append([int(bx1), int(by1), int(bx2), int(by2), float(v_scores[keep_i]), label])
        return out

    def _run_crop(self, crop_bgr, score_threshold=DETECTOR_FLOOR_CONFIDENCE):
        """Multi-label inference on a BGR crop; returns (target_boxes, context_boxes)."""
        h, w = crop_bgr.shape[:2]
        if h == 0 or w == 0 or self._net is None:
            return [], []

        side = max(h, w)
        if h == side and w == side:
            padded = crop_bgr
        else:
            padded = np.zeros((side, side, 3), dtype=np.uint8)
            padded[:h, :w] = crop_bgr

        sz = self.input_size
        blob = cv2.dnn.blobFromImage(
            padded,
            scalefactor=1.0 / 255.0,
            size=(sz, sz),
            mean=(0, 0, 0),
            swapRB=True,
            crop=False,
        )
        with self._lock:
            self._net.setInput(blob)
            raw = self._net.forward()

        # Output shape: (1, 22, N) -> (N, 22)
        preds = np.squeeze(raw, axis=0).T
        if preds.ndim != 2 or preds.shape[1] < 4 + len(NUDENET_CLASSES):
            return [], []

        scale = side / float(sz)
        male_dominates = (
            (preds[:, 4 + MALE_BREAST_IDX] >= 0.15)
            & (preds[:, 4 + MALE_BREAST_IDX] > preds[:, 4 + FEMALE_BREAST_IDX])
        )

        candidates = []
        for cls_idx, label in TARGET_CLASS_INDICES:
            sup = male_dominates if cls_idx == FEMALE_BREAST_IDX else None
            candidates.extend(
                self._extract_class_boxes(preds, cls_idx, label, score_threshold, scale, w, h, suppress_mask=sup)
            )

        context = []
        ctx_thr = max(0.20, float(score_threshold))
        for cls_idx, label in CONTEXT_CLASS_INDICES:
            context.extend(self._extract_class_boxes(preds, cls_idx, label, ctx_thr, scale, w, h))

        return candidates, context

    def _run_crop_with_tta(self, crop_bgr, floor_confidence):
        h, w = crop_bgr.shape[:2]
        t_boxes, c_boxes = self._run_crop(crop_bgr, floor_confidence)
        if not self.tta_flip:
            return t_boxes, c_boxes
        flipped = np.ascontiguousarray(crop_bgr[:, ::-1])
        ft_boxes, fc_boxes = self._run_crop(flipped, floor_confidence)
        for x1, y1, x2, y2, score, label in ft_boxes:
            fx1, fx2 = max(0, min(w, w - x2)), max(0, min(w, w - x1))
            if fx2 > fx1 and y2 > y1:
                t_boxes.append([fx1, y1, fx2, y2, score, label])
        for x1, y1, x2, y2, score, label in fc_boxes:
            fx1, fx2 = max(0, min(w, w - x2)), max(0, min(w, w - x1))
            if fx2 > fx1 and y2 > y1:
                c_boxes.append([fx1, y1, fx2, y2, score, label])
        return t_boxes, c_boxes

    def _merge_per_class(self, raw_boxes):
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

    def detect_with_context(self, img_bgr, floor_confidence=DETECTOR_FLOOR_CONFIDENCE, persons=None, person_crops=False):
        """Return (target_detections, context_detections) using full+TTA, 2x2 tiles, and optional person crops."""
        if img_bgr is None or img_bgr.size == 0 or not self.available:
            return [], []

        h, w = img_bgr.shape[:2]
        raw_targets, raw_context = self._run_crop_with_tta(img_bgr, floor_confidence)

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
                    tt_boxes, tc_boxes = self._run_crop(tile, floor_confidence)
                    for arr_dest, arr_src in ((raw_targets, tt_boxes), (raw_context, tc_boxes)):
                        for x1, y1, x2, y2, score, label in arr_src:
                            gx1 = max(0, min(w, x1 + tx))
                            gy1 = max(0, min(h, y1 + ty))
                            gx2 = max(0, min(w, x2 + tx))
                            gy2 = max(0, min(h, y2 + ty))
                            if gx2 > gx1 and gy2 > gy1:
                                arr_dest.append([gx1, gy1, gx2, gy2, score, label])

        # Stage 2: Zoomed person crops (+ TTA flip) for distant / small figures
        if person_crops and persons:
            img_area = float(w * h)
            for p in persons:
                px0, py0, px1, py1 = p["box"]
                pw = px1 - px0
                ph = py1 - py0
                if max(pw, ph) < PERSON_CROP_MIN_PX:
                    continue
                margin = PERSON_CROP_MARGIN * max(pw, ph)
                cx0 = max(0, int(round(px0 - margin)))
                cy0 = max(0, int(round(py0 - margin)))
                cx1 = min(w, int(round(px1 + margin)))
                cy1 = min(h, int(round(py1 + margin)))
                if cx1 <= cx0 or cy1 <= cy0:
                    continue
                if ((cx1 - cx0) * (cy1 - cy0)) > PERSON_CROP_MAX_AREA_FRAC * img_area:
                    continue
                crop = img_bgr[cy0:cy1, cx0:cx1]
                ct_boxes, cc_boxes = self._run_crop_with_tta(crop, floor_confidence)
                for arr_dest, arr_src in ((raw_targets, ct_boxes), (raw_context, cc_boxes)):
                    for x1, y1, x2, y2, score, label in arr_src:
                        gx1 = max(0, min(w, x1 + cx0))
                        gy1 = max(0, min(h, y1 + cy0))
                        gx2 = max(0, min(w, x2 + cx0))
                        gy2 = max(0, min(h, y2 + cy0))
                        if gx2 > gx1 and gy2 > gy1:
                            arr_dest.append([gx1, gy1, gx2, gy2, score, label])

        targets = self._merge_per_class(raw_targets) if raw_targets else []
        contexts = self._merge_per_class(raw_context) if raw_context else []

        male_breasts = [c for c in contexts if c["label"] == "MALE_BREAST_EXPOSED" and c["score"] >= 0.25]
        if male_breasts and targets:
            filtered = []
            for d in targets:
                if d["label"] == "FEMALE_BREAST_EXPOSED" and any(
                    _box_iou(d["box"], mb["box"]) >= 0.35 and mb["score"] >= d["score"]
                    for mb in male_breasts
                ):
                    continue
                filtered.append(d)
            targets = filtered

        return targets, contexts

    def detect(self, img_bgr, floor_confidence=DETECTOR_FLOOR_CONFIDENCE, persons=None, person_crops=False):
        """Detect sensitive exposed regions >= floor_confidence (default 0.05)."""
        targets, _ = self.detect_with_context(
            img_bgr,
            floor_confidence=floor_confidence,
            persons=persons,
            person_crops=person_crops,
        )
        return targets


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


class PersonSegmenter:
    """Lightweight YOLOv8n-seg ONNX person-silhouette segmenter via cv2.dnn."""

    def __init__(self, model_path=None, conf_threshold=SEG_CONF):
        self.model_path = Path(model_path) if model_path is not None else SEG_MODEL_PATH
        self.conf_threshold = float(conf_threshold)
        self._net = None
        self._out_names = None
        self._lock = threading.Lock()
        self.error = None
        self._load()

    def _load(self):
        if not self.model_path or not self.model_path.is_file():
            self.error = f"Segmentation model not found: {self.model_path}"
            log.warning(self.error)
            return
        try:
            self._net = cv2.dnn.readNetFromONNX(str(self.model_path))
            self._out_names = self._net.getUnconnectedOutLayersNames()
            self.error = None
        except Exception as exc:
            self._net = None
            self._out_names = None
            self.error = f"Failed to load segmentation ONNX model: {exc}"
            log.exception("Failed to load segmentation ONNX model from %s", self.model_path)

    @property
    def available(self):
        return self._net is not None

    def segment_persons(self, img_bgr):
        """Return uint8 binary mask (0 or 255) of detected person silhouettes, or None if none/unavailable."""
        if img_bgr is None or img_bgr.size == 0 or not self.available:
            return None

        h, w = img_bgr.shape[:2]
        side = max(h, w)
        padded = np.full((side, side, 3), 114, dtype=np.uint8)
        padded[:h, :w] = img_bgr

        blob = cv2.dnn.blobFromImage(
            padded,
            scalefactor=1.0 / 255.0,
            size=(SEG_INPUT_SIZE, SEG_INPUT_SIZE),
            mean=(0, 0, 0),
            swapRB=True,
            crop=False,
        )
        with self._lock:
            self._net.setInput(blob)
            outs = self._net.forward(self._out_names)

        # Identify detection tensor (1, 116, 8400) and proto tensor (1, 32, 160, 160)
        det_out, proto_out = None, None
        for arr in outs:
            if arr.ndim == 3:
                det_out = arr
            elif arr.ndim == 4:
                proto_out = arr
        if det_out is None or proto_out is None:
            return None

        preds = np.squeeze(det_out, axis=0).T  # (8400, 116)
        if preds.ndim != 2 or preds.shape[1] < 116:
            return None

        # Class 0 = person
        person_scores = preds[:, 4]
        mask = person_scores >= self.conf_threshold
        if not np.any(mask):
            return None

        rows = preds[mask]
        scores = person_scores[mask]
        scale = side / float(SEG_INPUT_SIZE)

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
            return None

        boxes = np.stack([x1s[valid], y1s[valid], x2s[valid], y2s[valid]], axis=1)
        v_scores = scores[valid]
        coeffs = rows[valid, 84:116]

        keep = _nms_xyxy(boxes, v_scores, SEG_NMS_IOU)
        if not keep:
            return None

        protos = np.squeeze(proto_out, axis=0)  # (32, 160, 160)
        pm_h, pm_w = protos.shape[1], protos.shape[2]
        proto_flat = protos.reshape(32, -1)

        sel_coeffs = coeffs[keep]  # (K, 32)
        logits = (sel_coeffs @ proto_flat).reshape(-1, pm_h, pm_w)
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))

        # Clip each instance mask to its person bbox in proto-mask coordinates
        combined_proto = np.zeros((pm_h, pm_w), dtype=np.float32)
        proto_scale = pm_w / float(side)
        for k_idx, box_idx in enumerate(keep):
            bx1, by1, bx2, by2 = boxes[box_idx]
            mx1 = max(0, int(np.floor(bx1 * proto_scale)))
            my1 = max(0, int(np.floor(by1 * proto_scale)))
            mx2 = min(pm_w, int(np.ceil(bx2 * proto_scale)))
            my2 = min(pm_h, int(np.ceil(by2 * proto_scale)))
            if mx2 > mx1 and my2 > my1:
                combined_proto[my1:my2, mx1:mx2] = np.maximum(
                    combined_proto[my1:my2, mx1:mx2],
                    probs[k_idx, my1:my2, mx1:mx2],
                )

        valid_w = max(1, min(pm_w, int(round(w * proto_scale))))
        valid_h = max(1, min(pm_h, int(round(h * proto_scale))))
        cropped = combined_proto[:valid_h, :valid_w]
        if not np.any(cropped > 0.45):
            return None

        resized = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)
        return np.where(resized > 0.45, np.uint8(255), np.uint8(0))
