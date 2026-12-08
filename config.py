"""Blur Studio — application configuration and constants."""

import os
import sys
from pathlib import Path

APP_NAME = "Blur Studio"
APP_VERSION = "1.2.0"
MIN_MACOS = "13.0"

if getattr(sys, "frozen", False):
    BASE_DIR = Path(sys._MEIPASS)
else:
    BASE_DIR = Path(__file__).resolve().parent

WEB_DIR = BASE_DIR / "web"


def _resolve_asset(env_name, primary_rel, fallback_rel):
    override = os.environ.get(env_name)
    if override is not None:
        return Path(override)
    primary = BASE_DIR / primary_rel
    if primary.is_file():
        return primary
    fallback = BASE_DIR / fallback_rel
    if fallback.is_file():
        return fallback
    return primary


def resolve_model_path():
    """Return the path to the NudeNet 320n.onnx model file."""
    return _resolve_asset("BLURSTUDIO_MODEL_PATH", "models/320n.onnx", "320n.onnx")


def resolve_model_640_path():
    """Return the path to an optional NudeNet 640m.onnx model file."""
    return _resolve_asset("BLURSTUDIO_MODEL_640_PATH", "models/640m.onnx", "640m.onnx")


def resolve_pose_model_path():
    """Return the path to the YOLOv8n-pose ONNX model file."""
    return _resolve_asset("BLURSTUDIO_POSE_MODEL_PATH", "models/yolov8n-pose.onnx", "yolov8n-pose.onnx")


def resolve_seg_model_path():
    """Return the path to the YOLOv8n-seg ONNX model file."""
    return _resolve_asset("BLURSTUDIO_SEG_MODEL_PATH", "models/yolov8n-seg.onnx", "yolov8n-seg.onnx")


MODEL_PATH = resolve_model_path()
MODEL_640_PATH = resolve_model_640_path()
POSE_MODEL_PATH = resolve_pose_model_path()
SEG_MODEL_PATH = resolve_seg_model_path()

# Model modes available in UI
MODEL_MODES = ("320n_hq", "320n_fast", "640m")
DEFAULT_MODEL_MODE = "640m" if MODEL_640_PATH.is_file() else "320n_hq"

# Port 5060/5061 are blocked by Chrome (ERR_UNSAFE_PORT); use 5071 with free-port fallback.
SERVER_CONFIG = {
    "host": "127.0.0.1",
    "port": int(os.environ.get("BLURSTUDIO_PORT", 5071)),
    "app_name": APP_NAME,
    "version": APP_VERSION,
}

# Supported image extensions (V1)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}

# NudeNet detection parameters
TARGET_CLASSES = (
    "BUTTOCKS_EXPOSED",
    "FEMALE_BREAST_EXPOSED",
    "FEMALE_GENITALIA_EXPOSED",
    "ANUS_EXPOSED",
    "MALE_GENITALIA_EXPOSED",
)
TRIGGER_CLASSES = ("BUTTOCKS_EXPOSED", "ANUS_EXPOSED", "FEMALE_BREAST_EXPOSED")
GENITAL_CLASSES = ("FEMALE_GENITALIA_EXPOSED", "MALE_GENITALIA_EXPOSED")

DETECTOR_FLOOR_CONFIDENCE = 0.05
THRESHOLD_MIN = 0.05
THRESHOLD_MAX = 0.60
DEFAULT_THRESHOLD = 0.20
CHECK_CONFIDENCE = 0.45
GENITAL_OK_SCORE = 0.35
NMS_IOU_THRESHOLD = 0.45
TILE_MIN_DIM = 640
TILE_WINDOW_FRACTION = 0.60
TTA_FLIP = True

# Two-stage person crop parameters
PERSON_CROP_MARGIN = 0.15
PERSON_CROP_MIN_PX = 48
PERSON_CROP_MAX_AREA_FRAC = 0.60

# Lightweight ONNX pose & segmentation parameters
POSE_CONF = 0.25
POSE_NMS_IOU = 0.60
POSE_KP_CONF = 0.30
POSE_TILE_MIN_DIM = 1600
SEG_CONF = 0.30
SEG_NMS_IOU = 0.55

# Pelvis safety-net ellipse geometry (fractions of person scale S)
ELLIPSE_SEMI_PERP = 0.13
ELLIPSE_SEMI_TORSO = 0.095
ELLIPSE_OFFSET = 0.045
ELLIPSE_DOWN = 0.03
ELLIPSE_SYM_RADIUS = 0.14
ELLIPSE_CLIP_MARGIN = 0.10
FACING_NOSE_THR = 0.12
FACING_BUTT_THR = 0.02

# Chest / both-breasts span geometry when FEMALE_BREAST_EXPOSED is detected
CHEST_MIN_SHOULDER_FRAC = 0.08
CHEST_SPAN_MIN_SHOULDER_MULT = 0.36
CHEST_SPAN_MAX_SHOULDER_MULT = 0.56

# Blur rendering parameters
BLUR_EXPAND_RATIO = 0.30
BLUR_MIN_EXPAND_PX = 12
BLUR_PIXEL_BLOCKS = 6
BLUR_ELLIPSE_SCALE = 1.2

# Preview & export settings
PREVIEW_MAX_DIM = 1600
THUMB_MAX_DIM = 480
PREVIEW_JPEG_QUALITY = 85
EXPORT_JPEG_QUALITY = 95

# Upload / request limits
MAX_UPLOAD_FILE_BYTES = 500 * 1024 * 1024  # 500 MB per image
MAX_BODY_BYTES = 600 * 1024 * 1024  # 600 MB max HTTP request body
MAX_SESSION_IMAGES = 200
