"""Blur Studio — application configuration and constants."""

import os
import sys
from pathlib import Path

APP_NAME = "Blur Studio"
APP_VERSION = "1.0.0"
MIN_MACOS = "13.0"

if getattr(sys, "frozen", False):
    BASE_DIR = Path(sys._MEIPASS)
else:
    BASE_DIR = Path(__file__).resolve().parent

WEB_DIR = BASE_DIR / "web"


def resolve_model_path():
    """Return the path to the NudeNet 320n.onnx model file."""
    override = os.environ.get("BLURSTUDIO_MODEL_PATH")
    if override is not None:
        return Path(override)
    primary = BASE_DIR / "models" / "320n.onnx"
    if primary.is_file():
        return primary
    fallback = BASE_DIR / "320n.onnx"
    if fallback.is_file():
        return fallback
    return primary


MODEL_PATH = resolve_model_path()

# Port 5060/5061 are blocked by Chrome (ERR_UNSAFE_PORT); use 5071 with free-port fallback.
SERVER_CONFIG = {
    "host": "127.0.0.1",
    "port": int(os.environ.get("BLURSTUDIO_PORT", 5071)),
    "app_name": APP_NAME,
    "version": APP_VERSION,
}

# Supported image extensions (V1)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}

# NudeNet 320n detection parameters
TARGET_CLASSES = (
    "BUTTOCKS_EXPOSED",
    "FEMALE_BREAST_EXPOSED",
    "FEMALE_GENITALIA_EXPOSED",
    "ANUS_EXPOSED",
    "MALE_GENITALIA_EXPOSED",
)
DETECTOR_FLOOR_CONFIDENCE = 0.05
THRESHOLD_MIN = 0.05
THRESHOLD_MAX = 0.60
DEFAULT_THRESHOLD = 0.20
CHECK_CONFIDENCE = 0.45
NMS_IOU_THRESHOLD = 0.45
TILE_MIN_DIM = 640
TILE_WINDOW_FRACTION = 0.60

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
