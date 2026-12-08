"""Blur Studio — session state, editable parameters, and image processing pipeline."""

import atexit
import logging
import shutil
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

from blur import apply_blur
from config import (
    BLUR_EXPAND_RATIO,
    BLUR_PIXEL_BLOCKS,
    CHECK_CONFIDENCE,
    DEFAULT_THRESHOLD,
    DETECTOR_FLOOR_CONFIDENCE,
    GENITAL_OK_SCORE,
    MAX_SESSION_IMAGES,
    MAX_UPLOAD_FILE_BYTES,
    TARGET_CLASSES,
    THRESHOLD_MAX,
    THRESHOLD_MIN,
)
from detector import NudeNetDetector, PoseDetector
from geometry import (
    ALLOWED_BLUR_CLASSES,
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


def default_session_settings():
    """Return a fresh copy of the default session parameters."""
    return {
        "default_threshold": DEFAULT_THRESHOLD,
        "default_sensitivity": threshold_to_sensitivity(DEFAULT_THRESHOLD),
        "enabled_classes": list(ORDERED_ALLOWED_CLASSES),
        "pelvis_safety_net": True,
        "chest_span": True,
        "suppress_male_chest": True,
        "genital_ok_score": GENITAL_OK_SCORE,
        "blur_expand_ratio": BLUR_EXPAND_RATIO,
        "blur_pixel_blocks": BLUR_PIXEL_BLOCKS,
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
    """In-session metadata and preview file references for one uploaded image."""

    id: str
    filename: str
    width: int
    height: int
    raw_path: Path
    orig_preview_path: Path
    blurred_preview_path: Path
    blurred_thumb_path: Path
    candidates: list = field(default_factory=list)
    context_detections: list = field(default_factory=list)
    persons: list = field(default_factory=list)
    threshold: float = DEFAULT_THRESHOLD
    revision: int = 1
    lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def sensitivity(self):
        return threshold_to_sensitivity(self.threshold)

    def available_candidates(self, settings=None):
        return filter_active_detections(
            self.candidates,
            self.persons,
            self.context_detections,
            DETECTOR_FLOOR_CONFIDENCE,
            settings=settings,
        )

    def active_detections(self, settings=None):
        return filter_active_detections(
            self.candidates,
            self.persons,
            self.context_detections,
            self.threshold,
            settings=settings,
        )

    def extra_regions_and_flags(self, settings=None):
        return plan_safety_regions(
            self.candidates,
            self.persons,
            (self.height, self.width),
            self.threshold,
            settings=settings,
            context_detections=self.context_detections,
        )

    def to_dict(self, settings=None):
        all_allowed = self.available_candidates(settings=settings)
        active = self.active_detections(settings=settings)
        extra_regions, qc_flags = self.extra_regions_and_flags(settings=settings)
        blurred_count = len(active)
        total_candidates = len(all_allowed)
        check_count = sum(1 for d in active if d["score"] < CHECK_CONFIDENCE)
        return {
            "id": self.id,
            "filename": self.filename,
            "width": self.width,
            "height": self.height,
            "threshold": round(self.threshold, 4),
            "sensitivity": self.sensitivity,
            "blurred_count": blurred_count,
            "total_candidates": total_candidates,
            "safety_count": len(extra_regions),
            "persons_count": len(self.persons),
            "qc_flags": qc_flags,
            "check_count": check_count,
            "no_detections": blurred_count == 0 and len(extra_regions) == 0,
            "needs_check": check_count > 0,
            "revision": self.revision,
            "thumb_url": f"/preview/{self.id}/thumb?v={self.revision}",
            "orig_url": f"/preview/{self.id}/orig?v=1",
            "blurred_url": f"/preview/{self.id}/blurred?v={self.revision}",
        }


class _ImageCache:
    """Small thread-safe LRU cache for decoded full-resolution images to speed up slider updates."""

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
    """Manages uploaded images and live settings in a temporary directory cleaned up at exit."""

    def __init__(self, detector=None, pose_detector=None):
        cleanup_stale_temp_dirs()
        self.detector = detector if detector is not None else NudeNetDetector()
        self.pose_detector = pose_detector if pose_detector is not None else PoseDetector()
        self._temp_dir_obj = tempfile.TemporaryDirectory(prefix=TEMP_PREFIX)
        self.temp_dir = Path(self._temp_dir_obj.name)
        self._images = OrderedDict()
        self._lock = threading.Lock()
        self._cache = _ImageCache()
        self._settings = default_session_settings()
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

    def _render_blurred_previews(self, rec, full_bgr, settings):
        active = rec.active_detections(settings=settings)
        extra_regions, _ = rec.extra_regions_and_flags(settings=settings)
        blurred_bgr = apply_blur(
            full_bgr,
            active,
            extra_regions=extra_regions,
            expand_ratio=settings["blur_expand_ratio"],
            pixel_blocks=settings["blur_pixel_blocks"],
        )
        rec.blurred_preview_path.write_bytes(encode_preview_jpeg(blurred_bgr))
        rec.blurred_thumb_path.write_bytes(encode_thumbnail_jpeg(blurred_bgr))

    def update_settings(self, payload, reset=False):
        """Validate and apply settings updates; re-renders existing images when render options change."""
        render_keys = {
            "enabled_classes",
            "pelvis_safety_net",
            "chest_span",
            "suppress_male_chest",
            "genital_ok_score",
            "blur_expand_ratio",
            "blur_pixel_blocks",
        }
        with self._lock:
            old = dict(self._settings)
            new_cfg = default_session_settings() if reset else dict(self._settings)
            new_cfg["enabled_classes"] = list(new_cfg["enabled_classes"])

            if not reset and isinstance(payload, dict):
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
                    # MALE_BREAST_EXPOSED is explicitly excluded and can never be enabled
                    filtered = [c for c in ORDERED_ALLOWED_CLASSES if c in set(raw_classes)]
                    new_cfg["enabled_classes"] = filtered

                for bool_key in ("pelvis_safety_net", "chest_span", "suppress_male_chest"):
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
            render_changed = any(old.get(k) != new_cfg.get(k) for k in render_keys)
            records = list(self._images.values())

        if render_changed and records:
            for rec in records:
                with rec.lock:
                    full_bgr, _ = self._load_fullres(rec)
                    if full_bgr is not None:
                        rec.revision += 1
                        self._render_blurred_previews(rec, full_bgr, new_cfg)

        return self.get_settings(), [r.to_dict(settings=new_cfg) for r in records]

    def add_image(self, filename, raw_bytes):
        """Validate, store, detect (>= 0.05) + pose, blur at current default threshold, and render previews."""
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

        orig_preview_path.write_bytes(encode_preview_jpeg(bgr))

        if hasattr(self.detector, "detect_with_context"):
            candidates, context_dets = self.detector.detect_with_context(bgr, floor_confidence=DETECTOR_FLOOR_CONFIDENCE)
        else:
            candidates = self.detector.detect(bgr, floor_confidence=DETECTOR_FLOOR_CONFIDENCE)
            context_dets = []
        persons = self.pose_detector.detect(bgr) if self.pose_detector.available else []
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
                active = rec.active_detections(settings=settings)
                extra_regions, _ = rec.extra_regions_and_flags(settings=settings)
                blurred_bgr = apply_blur(
                    full_bgr,
                    active,
                    extra_regions=extra_regions,
                    expand_ratio=settings["blur_expand_ratio"],
                    pixel_blocks=settings["blur_pixel_blocks"],
                )
                jpeg_bytes = encode_export_jpeg(blurred_bgr, icc_profile=icc)
                dest = unique_output_path(out_path, rec.filename)
                dest.write_bytes(jpeg_bytes)
                saved.append({
                    "id": rec.id,
                    "source": rec.filename,
                    "output_name": dest.name,
                    "output_path": str(dest),
                    "blurred_count": len(active),
                    "safety_count": len(extra_regions),
                })

        return {
            "success": True,
            "output_dir": str(out_path),
            "count": len(saved),
            "saved": saved,
        }
