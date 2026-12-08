"""Blur Studio — session state, editable parameters, model switching, and region editing."""

import atexit
import json
import logging
import shutil
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import cv2

from blur import apply_blur
from config import (
    APP_NAME,
    APP_VERSION,
    BLUR_EXPAND_RATIO,
    BLUR_PIXEL_BLOCKS,
    CHECK_CONFIDENCE,
    DEFAULT_MODEL_MODE,
    DEFAULT_THRESHOLD,
    DETECTOR_FLOOR_CONFIDENCE,
    GENITAL_OK_SCORE,
    MAX_SESSION_IMAGES,
    MAX_UPLOAD_FILE_BYTES,
    MODEL_640_PATH,
    MODEL_MODES,
    POSE_KP_CONF,
    TARGET_CLASSES,
    THRESHOLD_MAX,
    THRESHOLD_MIN,
)
from detector import NudeNetDetector, PersonSegmenter, PoseDetector
from geometry import (
    ALLOWED_BLUR_CLASSES,
    diagnose_detections,
    filter_active_detections,
    plan_safety_regions,
)
from media import (
    decode_image_bytes,
    encode_export_jpeg,
    encode_preview_jpeg,
    encode_thumbnail_jpeg,
    is_supported_filename,
    load_image_path,
    sanitize_filename,
    unique_output_path,
)

log = logging.getLogger("blurstudio.service")

TEMP_PREFIX = "blurstudio_session_"
STALE_TEMP_AGE_SECONDS = 24 * 3600
FULLRES_CACHE_MAX_BYTES = 250 * 1024 * 1024

ORDERED_ALLOWED_CLASSES = [c for c in TARGET_CLASSES if c in ALLOWED_BLUR_CLASSES]


def default_session_settings(model_mode=None):
    """Return a fresh copy of the default session parameters."""
    return {
        "model_mode": model_mode or DEFAULT_MODEL_MODE,
        "default_threshold": DEFAULT_THRESHOLD,
        "default_sensitivity": threshold_to_sensitivity(DEFAULT_THRESHOLD),
        "enabled_classes": list(ORDERED_ALLOWED_CLASSES),
        "pelvis_safety_net": True,
        "chest_span": True,
        "suppress_male_chest": True,
        "suppress_limb_fp": True,
        "use_person_segmentation": True,
        "genital_ok_score": GENITAL_OK_SCORE,
        "blur_expand_ratio": BLUR_EXPAND_RATIO,
        "blur_pixel_blocks": BLUR_PIXEL_BLOCKS,
        "save_json_sidecar": True,
    }


def clamp_threshold(value):
    """Clamp detection threshold into [0.05, 0.60]."""
    val = float(value)
    return max(THRESHOLD_MIN, min(THRESHOLD_MAX, val))


def threshold_to_sensitivity(threshold):
    """Map threshold [0.05..0.60] -> sensitivity [100..0] (inverted)."""
    t = clamp_threshold(threshold)
    span = THRESHOLD_MAX - THRESHOLD_MIN
    pct = ((THRESHOLD_MAX - t) / span) * 100.0
    return int(round(max(0.0, min(100.0, pct))))


def sensitivity_to_threshold(sensitivity):
    """Map sensitivity [0..100] -> threshold [0.60..0.05] (inverted)."""
    s = max(0.0, min(100.0, float(sensitivity)))
    span = THRESHOLD_MAX - THRESHOLD_MIN
    return round(THRESHOLD_MAX - (s / 100.0) * span, 4)


def cleanup_stale_temp_dirs(max_age_seconds=STALE_TEMP_AGE_SECONDS):
    """Remove leftover temporary session directories older than max_age_seconds."""
    tmp_root = Path(tempfile.gettempdir())
    now = time.time()
    for entry in tmp_root.iterdir():
        if entry.is_dir() and entry.name.startswith(TEMP_PREFIX):
            try:
                if now - entry.stat().st_mtime > max_age_seconds:
                    shutil.rmtree(entry, ignore_errors=True)
            except OSError:
                pass


class PayloadTooLargeError(ValueError):
    """Raised when an uploaded image exceeds the configured size limit."""


@dataclass
class ImageRecord:
    """In-session metadata, segmentation mask, and user region edits for one image."""

    id: str
    filename: str
    width: int
    height: int
    raw_path: Path
    orig_preview_path: Path
    blurred_preview_path: Path
    blurred_thumb_path: Path
    person_mask_path: Path
    candidates: list = field(default_factory=list)
    context_detections: list = field(default_factory=list)
    persons: list = field(default_factory=list)
    disabled_region_ids: set = field(default_factory=set)
    deleted_region_ids: set = field(default_factory=set)
    box_overrides: dict = field(default_factory=dict)
    manual_boxes: list = field(default_factory=list)
    threshold: float = DEFAULT_THRESHOLD
    revision: int = 1
    lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def sensitivity(self):
        return threshold_to_sensitivity(self.threshold)

    def _parse_box_payload(self, payload):
        """Parse norm_box or pixel box from payload, clamped to image bounds."""
        norm_box = payload.get("norm_box")
        px_box = payload.get("box")
        if isinstance(norm_box, list) and len(norm_box) == 4:
            nx1, ny1, nx2, ny2 = [max(0.0, min(1.0, float(v))) for v in norm_box]
            x1 = int(round(min(nx1, nx2) * self.width))
            y1 = int(round(min(ny1, ny2) * self.height))
            x2 = int(round(max(nx1, nx2) * self.width))
            y2 = int(round(max(ny1, ny2) * self.height))
        elif isinstance(px_box, list) and len(px_box) == 4:
            x1, y1, x2, y2 = [int(round(float(v))) for v in px_box]
            x1, x2 = max(0, min(x1, x2)), min(self.width, max(x1, x2))
            y1, y2 = max(0, min(y1, y2)), min(self.height, max(y1, y2))
        else:
            raise ValueError("norm_box or box [x1, y1, x2, y2] is required")
        if x2 - x1 < 4 or y2 - y1 < 4:
            raise ValueError("Blur box is too small")
        return [x1, y1, x2, y2]

    def _norm_box(self, box):
        w = max(1, self.width)
        h = max(1, self.height)
        x1, y1, x2, y2 = box
        return [
            round(max(0.0, min(1.0, float(x1) / w)), 5),
            round(max(0.0, min(1.0, float(y1) / h)), 5),
            round(max(0.0, min(1.0, float(x2) / w)), 5),
            round(max(0.0, min(1.0, float(y2) / h)), 5),
        ]

    def _indexed_candidates(self):
        out = []
        for idx, cand in enumerate(self.candidates):
            rid = f"cand_{idx}"
            if rid in self.deleted_region_ids:
                continue
            item = dict(cand)
            item["_cid"] = rid
            if rid in self.box_overrides:
                item["box"] = list(self.box_overrides[rid])
            out.append(item)
        return out

    def available_candidates(self, settings=None):
        return filter_active_detections(
            self._indexed_candidates(),
            self.persons,
            self.context_detections,
            DETECTOR_FLOOR_CONFIDENCE,
            settings=settings,
        )

    def resolve_render_plan(self, settings=None):
        """Return (active_dets, active_safety, active_manual, ui_regions, qc_flags)."""
        filtered = filter_active_detections(
            self._indexed_candidates(),
            self.persons,
            self.context_detections,
            self.threshold,
            settings=settings,
        )

        ui_regions = []
        active_dets = []
        for det in filtered:
            rid = det["_cid"]
            disabled = rid in self.disabled_region_ids
            ui_regions.append({
                "id": rid,
                "kind": "detection",
                "label": det["label"],
                "score": round(float(det["score"]), 3),
                "box": [int(v) for v in det["box"]],
                "norm_box": self._norm_box(det["box"]),
                "disabled": disabled,
            })
            if not disabled:
                active_dets.append(det)

        raw_safety, qc_flags = plan_safety_regions(
            self.candidates,
            self.persons,
            (self.height, self.width),
            self.threshold,
            settings=settings,
            context_detections=self.context_detections,
            active_override=active_dets,
        )

        active_safety = []
        for idx, reg in enumerate(raw_safety):
            rid = f"safety_{reg['kind']}_{idx}"
            if rid in self.deleted_region_ids:
                continue
            reg_copy = dict(reg)
            if rid in self.box_overrides:
                bx = list(self.box_overrides[rid])
                x1, y1, x2, y2 = bx
                reg_copy["box"] = bx
                reg_copy["clip_box"] = bx
                reg_copy["center"] = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
                reg_copy["semi_x"] = max(2.0, (x2 - x1) / 2.0)
                reg_copy["semi_y"] = max(2.0, (y2 - y1) / 2.0)
            disabled = rid in self.disabled_region_ids
            box = reg_copy.get("box") or [0, 0, 0, 0]
            ui_regions.append({
                "id": rid,
                "kind": reg_copy["kind"],
                "label": "PELVIS_SAFETY_NET" if reg_copy["kind"] == "pelvis_ellipse" else "CHEST_SPAN",
                "score": None,
                "box": [int(v) for v in box],
                "norm_box": self._norm_box(box),
                "disabled": disabled,
            })
            if not disabled:
                active_safety.append(reg_copy)

        active_manual = []
        for mbox in self.manual_boxes:
            mid = mbox["id"]
            disabled = mid in self.disabled_region_ids
            ui_regions.append({
                "id": mid,
                "kind": "manual",
                "label": "MANUAL_BLUR",
                "score": 1.0,
                "box": [int(v) for v in mbox["box"]],
                "norm_box": self._norm_box(mbox["box"]),
                "disabled": disabled,
            })
            if not disabled:
                active_manual.append(mbox)

        return active_dets, active_safety, active_manual, ui_regions, qc_flags

    def to_dict(self, settings=None):
        all_allowed = self.available_candidates(settings=settings)
        active_dets, active_safety, active_manual, ui_regions, qc_flags = self.resolve_render_plan(settings=settings)
        blurred_count = len(active_dets) + len(active_manual)
        total_candidates = len(all_allowed) + len(active_manual)
        check_count = sum(1 for d in active_dets if d["score"] < CHECK_CONFIDENCE)
        return {
            "id": self.id,
            "filename": self.filename,
            "width": self.width,
            "height": self.height,
            "threshold": round(self.threshold, 4),
            "sensitivity": self.sensitivity,
            "blurred_count": blurred_count,
            "total_candidates": total_candidates,
            "safety_count": len(active_safety),
            "manual_count": len(active_manual),
            "persons_count": len(self.persons),
            "qc_flags": qc_flags,
            "regions": ui_regions,
            "has_region_edits": bool(
                self.disabled_region_ids
                or self.deleted_region_ids
                or self.box_overrides
                or self.manual_boxes
            ),
            "check_count": check_count,
            "no_detections": blurred_count == 0 and len(active_safety) == 0,
            "needs_check": check_count > 0,
            "revision": self.revision,
            "thumb_url": f"/preview/{self.id}/thumb?v={self.revision}",
            "orig_url": f"/preview/{self.id}/orig?v=1",
            "blurred_url": f"/preview/{self.id}/blurred?v={self.revision}",
        }

    def build_report(self, settings=None, export_info=None):
        """Return full diagnostic verification JSON dict (parameters, QC, all candidates, and edits)."""
        cfg = dict(settings or {})
        summary = self.to_dict(settings=cfg)
        active_dets, active_safety, active_manual, ui_regions, qc_flags = self.resolve_render_plan(settings=cfg)

        diag_rows = diagnose_detections(
            self._indexed_candidates(),
            self.persons,
            self.context_detections,
            self.threshold,
            settings=cfg,
        )
        diag_by_id = {row["id"]: row for row in diag_rows}

        candidates_detail = []
        for idx, raw_cand in enumerate(self.candidates):
            rid = f"cand_{idx}"
            if rid in self.deleted_region_ids:
                decision = "deleted_by_user"
                effective_box = [int(v) for v in raw_cand["box"]]
                person_idx = None
            else:
                d_row = diag_by_id.get(rid, {})
                decision = d_row.get("decision", "filtered")
                if decision == "kept" and rid in self.disabled_region_ids:
                    decision = "disabled_by_user"
                effective_box = d_row.get("box") or [int(v) for v in self.box_overrides.get(rid, raw_cand["box"])]
                person_idx = d_row.get("person_index")
            candidates_detail.append({
                "id": rid,
                "label": raw_cand["label"],
                "score": round(float(raw_cand["score"]), 4),
                "original_box": [int(v) for v in raw_cand["box"]],
                "effective_box": effective_box,
                "norm_box": self._norm_box(effective_box),
                "moved_or_resized": rid in self.box_overrides,
                "person_index": person_idx,
                "decision": decision,
            })

        raw_safety, _ = plan_safety_regions(
            self.candidates,
            self.persons,
            (self.height, self.width),
            self.threshold,
            settings=cfg,
            context_detections=self.context_detections,
            active_override=active_dets,
        )
        safety_detail = []
        for idx, reg in enumerate(raw_safety):
            rid = f"safety_{reg['kind']}_{idx}"
            if rid in self.deleted_region_ids:
                status = "deleted_by_user"
            elif rid in self.disabled_region_ids:
                status = "disabled_by_user"
            else:
                status = "active"
            eff_box = list(self.box_overrides.get(rid, reg.get("box") or [0, 0, 0, 0]))
            safety_detail.append({
                "id": rid,
                "kind": reg["kind"],
                "status": status,
                "box": [int(v) for v in eff_box],
                "norm_box": self._norm_box(eff_box),
                "moved_or_resized": rid in self.box_overrides,
                "center": [round(float(v), 2) for v in (reg.get("center") or [])],
                "semi_x": round(float(reg["semi_x"]), 2) if reg.get("semi_x") is not None else None,
                "semi_y": round(float(reg["semi_y"]), 2) if reg.get("semi_y") is not None else None,
                "angle_deg": round(float(reg["angle_deg"]), 2) if reg.get("angle_deg") is not None else None,
                "facing": reg.get("facing"),
                "facing_source": reg.get("facing_source"),
                "flags": list(reg.get("flags") or []),
            })

        persons_detail = [
            {
                "index": idx,
                "box": [round(float(v), 2) for v in p.get("box", [])],
                "score": round(float(p.get("score", 0.0)), 4),
                "keypoints_count": sum(
                    1 for kp in (p.get("kpts") or [])
                    if len(kp) >= 3 and float(kp[2]) >= POSE_KP_CONF
                ),
            }
            for idx, p in enumerate(self.persons)
        ]

        context_detail = [
            {
                "label": c["label"],
                "score": round(float(c["score"]), 4),
                "box": [int(v) for v in c["box"]],
                "norm_box": self._norm_box(c["box"]),
            }
            for c in self.context_detections
        ]

        report = {
            "schema_version": "1.0",
            "app_name": APP_NAME,
            "app_version": APP_VERSION,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "image": {
                "id": self.id,
                "filename": self.filename,
                "width": self.width,
                "height": self.height,
                "revision": self.revision,
            },
            "parameters": {
                **cfg,
                "image_threshold": round(self.threshold, 4),
                "image_sensitivity": self.sensitivity,
                "excluded_classes": ["MALE_BREAST_EXPOSED"],
                "person_mask_available": self.person_mask_path.is_file(),
            },
            "assessment": {
                "blurred_count": summary["blurred_count"],
                "total_candidates": summary["total_candidates"],
                "safety_count": len(active_safety),
                "manual_count": len(active_manual),
                "persons_count": len(self.persons),
                "check_count": summary["check_count"],
                "needs_check": summary["needs_check"],
                "no_detections": summary["no_detections"],
                "qc_flags": qc_flags,
                "has_region_edits": summary["has_region_edits"],
                "raw_candidates_count": len(self.candidates),
                "context_detections_count": len(self.context_detections),
            },
            "regions": ui_regions,
            "diagnostics": {
                "candidates": candidates_detail,
                "safety_regions": safety_detail,
                "context_detections": context_detail,
                "persons": persons_detail,
                "manual_edits": {
                    "disabled_region_ids": sorted(self.disabled_region_ids),
                    "deleted_region_ids": sorted(self.deleted_region_ids),
                    "box_overrides": {k: [int(x) for x in v] for k, v in self.box_overrides.items()},
                    "manual_boxes": [
                        {
                            "id": m["id"],
                            "box": [int(x) for x in m["box"]],
                            "disabled": m["id"] in self.disabled_region_ids,
                        }
                        for m in self.manual_boxes
                    ],
                },
            },
        }
        if export_info:
            report["export"] = dict(export_info)
        return report


class _ImageCache:
    """Small thread-safe LRU cache for decoded full-resolution images."""

    def __init__(self, max_bytes=FULLRES_CACHE_MAX_BYTES):
        self.max_bytes = max_bytes
        self._items = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()

    def get(self, image_id):
        with self._lock:
            entry = self._items.get(image_id)
            if entry is not None:
                self._items.move_to_end(image_id)
            return entry

    def put(self, image_id, bgr, icc):
        size = int(bgr.nbytes)
        if size > self.max_bytes:
            return
        with self._lock:
            if image_id in self._items:
                old_bgr, _ = self._items.pop(image_id)
                self._bytes -= int(old_bgr.nbytes)
            self._items[image_id] = (bgr, icc)
            self._bytes += size
            while self._bytes > self.max_bytes:
                _, (old_bgr, _) = self._items.popitem(last=False)
                self._bytes -= int(old_bgr.nbytes)

    def remove(self, image_id):
        with self._lock:
            if image_id in self._items:
                old_bgr, _ = self._items.pop(image_id)
                self._bytes -= int(old_bgr.nbytes)

    def clear(self):
        with self._lock:
            self._items.clear()
            self._bytes = 0


class BlurSession:
    """Manages uploaded images, model selection, live settings, and temporary workspace."""

    def __init__(self, detector=None, pose_detector=None, segmenter=None, detector_640=None):
        cleanup_stale_temp_dirs()
        self.detector = detector if detector is not None else NudeNetDetector()
        if detector_640 is not None:
            self.detector_640 = detector_640
        elif MODEL_640_PATH.is_file():
            self.detector_640 = NudeNetDetector(model_path=MODEL_640_PATH, input_size=640)
        else:
            self.detector_640 = None

        self.pose_detector = pose_detector if pose_detector is not None else PoseDetector()
        self.segmenter = segmenter if segmenter is not None else PersonSegmenter()

        self._temp_dir_obj = tempfile.TemporaryDirectory(prefix=TEMP_PREFIX)
        self.temp_dir = Path(self._temp_dir_obj.name)
        self._images = OrderedDict()
        self._lock = threading.Lock()
        self._cache = _ImageCache()
        initial_mode = "640m" if (self.detector_640 and self.detector_640.available) else "320n_hq"
        self._settings = default_session_settings(model_mode=initial_mode)
        self.output_dir = ""
        atexit.register(self.close)

    def close(self):
        self._cache.clear()
        with self._lock:
            self._images.clear()
        try:
            self._temp_dir_obj.cleanup()
        except Exception:
            pass

    @property
    def model_640_available(self):
        return self.detector_640 is not None and self.detector_640.available

    def get_settings(self):
        with self._lock:
            return {
                **self._settings,
                "enabled_classes": list(self._settings["enabled_classes"]),
            }

    def _load_fullres(self, rec):
        cached = self._cache.get(rec.id)
        if cached is not None:
            return cached
        bgr, icc = load_image_path(rec.raw_path)
        if bgr is not None:
            self._cache.put(rec.id, bgr, icc)
        return bgr, icc

    def _load_person_mask(self, rec, settings):
        if not settings.get("use_person_segmentation", True):
            return None
        if not rec.person_mask_path.is_file():
            return None
        mask = cv2.imread(str(rec.person_mask_path), cv2.IMREAD_GRAYSCALE)
        return mask

    def _run_nudenet(self, bgr, persons, model_mode):
        if model_mode == "640m" and self.model_640_available:
            det = self.detector_640
            use_crops = True
        else:
            det = self.detector
            use_crops = model_mode != "320n_fast"

        if hasattr(det, "detect_with_context"):
            return det.detect_with_context(
                bgr,
                floor_confidence=DETECTOR_FLOOR_CONFIDENCE,
                persons=persons,
                person_crops=use_crops,
            )
        return det.detect(bgr, floor_confidence=DETECTOR_FLOOR_CONFIDENCE), []

    def _render_blurred_previews(self, rec, full_bgr, settings):
        active_dets, active_safety, active_manual, _, _ = rec.resolve_render_plan(settings=settings)
        person_mask = self._load_person_mask(rec, settings)
        blurred_bgr = apply_blur(
            full_bgr,
            active_dets,
            extra_regions=active_safety,
            expand_ratio=settings["blur_expand_ratio"],
            pixel_blocks=settings["blur_pixel_blocks"],
            person_mask=person_mask,
            manual_boxes=active_manual,
        )
        rec.blurred_preview_path.write_bytes(encode_preview_jpeg(blurred_bgr))
        rec.blurred_thumb_path.write_bytes(encode_thumbnail_jpeg(blurred_bgr))

    def load_model_640(self, onnx_path):
        """Load an external NudeNet 640m.onnx file, verify it in cv2.dnn, and switch to 640m mode."""
        path = Path(str(onnx_path or "").strip()).expanduser()
        if not path.is_file() or path.suffix.lower() != ".onnx":
            raise ValueError(f"Invalid ONNX model file: {onnx_path}")
        det640 = NudeNetDetector(model_path=path, input_size=640)
        if not det640.available:
            raise ValueError(det640.error or "Failed to load 640m ONNX model")
        self.detector_640 = det640
        return self.update_settings({"model_mode": "640m"})

    def update_settings(self, payload, reset=False):
        """Validate and apply settings updates; re-detects or re-renders images as needed."""
        render_keys = {
            "enabled_classes",
            "pelvis_safety_net",
            "chest_span",
            "suppress_male_chest",
            "suppress_limb_fp",
            "use_person_segmentation",
            "genital_ok_score",
            "blur_expand_ratio",
            "blur_pixel_blocks",
        }
        with self._lock:
            old = dict(self._settings)
            default_mode = "640m" if self.model_640_available else "320n_hq"
            new_cfg = default_session_settings(model_mode=default_mode) if reset else dict(self._settings)
            new_cfg["enabled_classes"] = list(new_cfg["enabled_classes"])

            if not reset and isinstance(payload, dict):
                if payload.get("model_mode") is not None:
                    mode = str(payload["model_mode"])
                    if mode not in MODEL_MODES:
                        raise ValueError(f"Unsupported model_mode: {mode}")
                    if mode == "640m" and not self.model_640_available:
                        raise ValueError("640m.onnx is not available locally. Load a 640m.onnx file first.")
                    new_cfg["model_mode"] = mode

                if payload.get("default_threshold") is not None:
                    new_cfg["default_threshold"] = round(clamp_threshold(payload["default_threshold"]), 4)
                    new_cfg["default_sensitivity"] = threshold_to_sensitivity(new_cfg["default_threshold"])
                elif payload.get("default_sensitivity") is not None:
                    new_cfg["default_threshold"] = sensitivity_to_threshold(payload["default_sensitivity"])
                    new_cfg["default_sensitivity"] = threshold_to_sensitivity(new_cfg["default_threshold"])

                if "enabled_classes" in payload:
                    raw_classes = payload["enabled_classes"]
                    if not isinstance(raw_classes, list):
                        raise ValueError("enabled_classes must be a list")
                    new_cfg["enabled_classes"] = [c for c in ORDERED_ALLOWED_CLASSES if c in set(raw_classes)]

                for bool_key in (
                    "pelvis_safety_net",
                    "chest_span",
                    "suppress_male_chest",
                    "suppress_limb_fp",
                    "use_person_segmentation",
                    "save_json_sidecar",
                ):
                    if bool_key in payload:
                        new_cfg[bool_key] = bool(payload[bool_key])

                if payload.get("genital_ok_score") is not None:
                    val = float(payload["genital_ok_score"])
                    new_cfg["genital_ok_score"] = round(max(0.10, min(0.60, val)), 3)

                if payload.get("blur_expand_ratio") is not None:
                    val = float(payload["blur_expand_ratio"])
                    new_cfg["blur_expand_ratio"] = round(max(0.10, min(0.60, val)), 3)

                if payload.get("blur_pixel_blocks") is not None:
                    val = int(round(float(payload["blur_pixel_blocks"])))
                    new_cfg["blur_pixel_blocks"] = max(3, min(16, val))

            self._settings = new_cfg
            model_changed = old.get("model_mode") != new_cfg.get("model_mode")
            render_changed = model_changed or any(old.get(k) != new_cfg.get(k) for k in render_keys)
            records = list(self._images.values())

        if render_changed and records:
            for rec in records:
                with rec.lock:
                    full_bgr, _ = self._load_fullres(rec)
                    if full_bgr is None:
                        continue
                    if model_changed:
                        candidates, context_dets = self._run_nudenet(full_bgr, rec.persons, new_cfg["model_mode"])
                        rec.candidates = candidates
                        rec.context_detections = context_dets
                        rec.disabled_region_ids.clear()
                    rec.revision += 1
                    self._render_blurred_previews(rec, full_bgr, new_cfg)

        return self.get_settings(), [r.to_dict(settings=new_cfg) for r in records]

    def add_image(self, filename, raw_bytes):
        """Validate, store, run pose/segmentation/NudeNet, blur, and generate previews."""
        safe_name = sanitize_filename(Path(str(filename or "")).name, "")
        if not safe_name or not is_supported_filename(safe_name):
            raise ValueError(f"Unsupported file format: {filename}")
        if not raw_bytes:
            raise ValueError(f"Empty image file: {safe_name}")
        if len(raw_bytes) > MAX_UPLOAD_FILE_BYTES:
            raise PayloadTooLargeError(f"File exceeds {MAX_UPLOAD_FILE_BYTES // (1024 * 1024)} MB limit: {safe_name}")

        with self._lock:
            if len(self._images) >= MAX_SESSION_IMAGES:
                raise ValueError(f"Session limit reached ({MAX_SESSION_IMAGES} images)")
            settings_snapshot = {
                **self._settings,
                "enabled_classes": list(self._settings["enabled_classes"]),
            }

        bgr, icc = decode_image_bytes(raw_bytes)
        if bgr is None or bgr.size == 0:
            raise ValueError(f"Could not decode image: {safe_name}")

        img_id = uuid.uuid4().hex[:12]
        img_dir = self.temp_dir / img_id
        img_dir.mkdir(parents=True, exist_ok=True)

        ext = Path(safe_name).suffix.lower()
        raw_path = img_dir / f"raw{ext}"
        raw_path.write_bytes(raw_bytes)

        orig_preview_path = img_dir / "orig_preview.jpg"
        blurred_preview_path = img_dir / "blurred_preview.jpg"
        blurred_thumb_path = img_dir / "blurred_thumb.jpg"
        person_mask_path = img_dir / "person_mask.png"

        orig_preview_path.write_bytes(encode_preview_jpeg(bgr))

        persons = self.pose_detector.detect(bgr) if self.pose_detector.available else []
        if self.segmenter.available:
            pmask = self.segmenter.segment_persons(bgr)
            if pmask is not None:
                cv2.imwrite(str(person_mask_path), pmask)

        candidates, context_dets = self._run_nudenet(bgr, persons, settings_snapshot["model_mode"])
        h, w = bgr.shape[:2]

        rec = ImageRecord(
            id=img_id,
            filename=safe_name,
            width=w,
            height=h,
            raw_path=raw_path,
            orig_preview_path=orig_preview_path,
            blurred_preview_path=blurred_preview_path,
            blurred_thumb_path=blurred_thumb_path,
            person_mask_path=person_mask_path,
            candidates=candidates,
            context_detections=context_dets,
            persons=persons,
            threshold=settings_snapshot["default_threshold"],
        )
        self._render_blurred_previews(rec, bgr, settings_snapshot)
        self._cache.put(img_id, bgr, icc)

        with self._lock:
            self._images[img_id] = rec
        return rec.to_dict(settings=settings_snapshot)

    def list_images(self):
        settings = self.get_settings()
        with self._lock:
            records = list(self._images.values())
        return [r.to_dict(settings=settings) for r in records]

    def get_record(self, image_id):
        with self._lock:
            return self._images.get(str(image_id or ""))

    def update_sensitivity(self, image_id, *, threshold=None, sensitivity=None):
        rec = self.get_record(image_id)
        if rec is None:
            raise KeyError("Image not found")

        if threshold is not None:
            new_threshold = clamp_threshold(threshold)
        elif sensitivity is not None:
            new_threshold = sensitivity_to_threshold(sensitivity)
        else:
            raise ValueError("threshold or sensitivity is required")

        settings = self.get_settings()
        with rec.lock:
            full_bgr, _ = self._load_fullres(rec)
            if full_bgr is None:
                raise RuntimeError("Original image data is missing")
            rec.threshold = new_threshold
            rec.revision += 1
            self._render_blurred_previews(rec, full_bgr, settings)
            return rec.to_dict(settings=settings)

    def update_regions(self, image_id, payload):
        """Interactive per-photo region editing: toggle detected/safety region or add/remove manual box."""
        rec = self.get_record(image_id)
        if rec is None:
            raise KeyError("Image not found")
        action = str((payload or {}).get("action") or "").strip()
        settings = self.get_settings()

        with rec.lock:
            full_bgr, _ = self._load_fullres(rec)
            if full_bgr is None:
                raise RuntimeError("Original image data is missing")

            if action == "toggle":
                rid = str(payload.get("region_id") or "")
                if not rid:
                    raise ValueError("region_id is required")
                if rid in rec.disabled_region_ids:
                    rec.disabled_region_ids.remove(rid)
                else:
                    rec.disabled_region_ids.add(rid)
            elif action == "add_manual":
                box = rec._parse_box_payload(payload)
                rec.manual_boxes.append({
                    "id": f"manual_{uuid.uuid4().hex[:8]}",
                    "box": box,
                })
            elif action == "update_box":
                rid = str(payload.get("region_id") or "")
                if not rid:
                    raise ValueError("region_id is required")
                if rid in rec.deleted_region_ids:
                    raise ValueError("Cannot update a deleted region")
                box = rec._parse_box_payload(payload)
                if rid.startswith("manual_"):
                    matched = False
                    for mbox in rec.manual_boxes:
                        if mbox["id"] == rid:
                            mbox["box"] = box
                            matched = True
                            break
                    if not matched:
                        raise ValueError("Manual blur box not found")
                else:
                    rec.box_overrides[rid] = box
            elif action in ("delete", "remove_manual"):
                rid = str(payload.get("region_id") or "")
                if not rid:
                    raise ValueError("region_id is required")
                if rid.startswith("manual_"):
                    rec.manual_boxes = [m for m in rec.manual_boxes if m["id"] != rid]
                else:
                    rec.deleted_region_ids.add(rid)
                    rec.box_overrides.pop(rid, None)
                rec.disabled_region_ids.discard(rid)
            elif action == "reset_regions":
                rec.disabled_region_ids.clear()
                rec.deleted_region_ids.clear()
                rec.box_overrides.clear()
                rec.manual_boxes.clear()
            else:
                raise ValueError(f"Unsupported region action: {action}")

            rec.revision += 1
            self._render_blurred_previews(rec, full_bgr, settings)
            return rec.to_dict(settings=settings)

    def remove_image(self, image_id):
        with self._lock:
            rec = self._images.pop(str(image_id or ""), None)
        if rec is None:
            return False
        self._cache.remove(rec.id)
        shutil.rmtree(rec.raw_path.parent, ignore_errors=True)
        return True

    def clear(self):
        self._cache.clear()
        with self._lock:
            records = list(self._images.values())
            self._images.clear()
        for rec in records:
            shutil.rmtree(rec.raw_path.parent, ignore_errors=True)

    def set_output_dir(self, folder_path):
        text = str(folder_path or "").strip()
        if not text:
            self.output_dir = ""
            return ""
        path = Path(text).expanduser()
        if path.exists() and not path.is_dir():
            raise ValueError(f"Not a directory: {text}")
        self.output_dir = str(path)
        return self.output_dir

    def get_image_report(self, image_id):
        """Return full diagnostic JSON report for one image, or None if not found."""
        rec = self.get_record(image_id)
        if rec is None:
            return None
        settings = self.get_settings()
        with rec.lock:
            return rec.build_report(settings=settings)

    def get_all_reports(self):
        """Return full diagnostic JSON reports for all images in the current session."""
        settings = self.get_settings()
        with self._lock:
            records = list(self._images.values())
        reports = []
        for rec in records:
            with rec.lock:
                reports.append(rec.build_report(settings=settings))
        return {
            "schema_version": "1.0",
            "app_name": APP_NAME,
            "app_version": APP_VERSION,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "count": len(reports),
            "settings": settings,
            "reports": reports,
        }

    def save_images(self, output_dir, image_id=None):
        """Render and save full-resolution blurred JPEG(s) without overwriting existing files."""
        out_text = str(output_dir or "").strip() or self.output_dir
        if not out_text:
            raise ValueError("Select an output folder first")
        out_path = Path(out_text).expanduser()
        if out_path.exists() and not out_path.is_dir():
            raise ValueError(f"Output path is not a folder: {out_text}")
        out_path.mkdir(parents=True, exist_ok=True)
        self.output_dir = str(out_path)

        settings = self.get_settings()
        save_sidecar = bool(settings.get("save_json_sidecar", True))
        if image_id:
            rec = self.get_record(image_id)
            if rec is None:
                raise KeyError("Image not found")
            records = [rec]
        else:
            with self._lock:
                records = list(self._images.values())
            if not records:
                raise ValueError("No images loaded to save")

        saved = []
        for rec in records:
            with rec.lock:
                full_bgr, icc = self._load_fullres(rec)
                if full_bgr is None:
                    raise RuntimeError(f"Original image missing: {rec.filename}")
                active_dets, active_safety, active_manual, _, _ = rec.resolve_render_plan(settings=settings)
                person_mask = self._load_person_mask(rec, settings)
                blurred_bgr = apply_blur(
                    full_bgr,
                    active_dets,
                    extra_regions=active_safety,
                    expand_ratio=settings["blur_expand_ratio"],
                    pixel_blocks=settings["blur_pixel_blocks"],
                    person_mask=person_mask,
                    manual_boxes=active_manual,
                )
                jpeg_bytes = encode_export_jpeg(blurred_bgr, icc_profile=icc)
                dest = unique_output_path(out_path, rec.filename)
                dest.write_bytes(jpeg_bytes)
                entry = {
                    "id": rec.id,
                    "source": rec.filename,
                    "output_name": dest.name,
                    "output_path": str(dest),
                    "blurred_count": len(active_dets) + len(active_manual),
                    "safety_count": len(active_safety),
                }
                if save_sidecar:
                    report_dest = dest.with_suffix(".json")
                    report_data = rec.build_report(
                        settings=settings,
                        export_info={
                            "output_name": dest.name,
                            "output_path": str(dest),
                        },
                    )
                    report_dest.write_text(
                        json.dumps(report_data, indent=2, ensure_ascii=False),
                        encoding="utf-8",
                    )
                    entry["report_name"] = report_dest.name
                    entry["report_path"] = str(report_dest)
                saved.append(entry)

        return {
            "success": True,
            "output_dir": str(out_path),
            "count": len(saved),
            "saved": saved,
        }
