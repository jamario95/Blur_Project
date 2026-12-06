"""Blur Studio — image decoding, EXIF orientation, ICC-only JPEG export, and naming."""

import io
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from config import (
    EXPORT_JPEG_QUALITY,
    IMAGE_EXTENSIONS,
    PREVIEW_JPEG_QUALITY,
    PREVIEW_MAX_DIM,
    THUMB_MAX_DIM,
)

_UNSAFE_FILENAME_CHARS = re.compile(r'[\x00-\x1f/\\:*?"<>|]')


def is_supported_filename(filename):
    """True when filename has an allowed V1 image extension."""
    return Path(str(filename or "")).suffix.lower() in IMAGE_EXTENSIONS


def sanitize_filename(name, fallback="image"):
    """Remove path separators and unsafe characters from a file name."""
    cleaned = _UNSAFE_FILENAME_CHARS.sub("_", str(name or "")).strip().lstrip(".")
    return cleaned[:180] or fallback


def build_blurred_filename(source_name):
    """Build `<stem>_blurred.jpg` from a source filename."""
    safe = sanitize_filename(Path(str(source_name or "image")).name, "image.jpg")
    stem = sanitize_filename(Path(safe).stem, "image")
    return f"{stem}_blurred.jpg"


def unique_output_path(output_dir, source_name):
    """Return `<stem>_blurred.jpg` or `_2.jpg`, `_3.jpg`... without overwriting existing files."""
    out_dir = Path(output_dir)
    filename = build_blurred_filename(source_name)
    base_stem = Path(filename).stem
    candidate = out_dir / filename
    counter = 2
    while candidate.exists():
        candidate = out_dir / f"{base_stem}_{counter}.jpg"
        counter += 1
    return candidate


def _to_bgr8(img):
    """Convert gray / BGRA / 16-bit image to 8-bit 3-channel BGR (alpha flattened onto white)."""
    if img.dtype == np.uint16:
        img = (img.astype(np.uint32) * 255 // 65535).astype(np.uint8)
    elif np.issubdtype(img.dtype, np.floating):
        img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    elif img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)

    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        color = img[..., :3].astype(np.float32)
        alpha = img[..., 3:4].astype(np.float32) / 255.0
        blended = color * alpha + 255.0 * (1.0 - alpha)
        return np.clip(blended + 0.5, 0, 255).astype(np.uint8)
    return img


def _apply_exif_orientation(img, orientation):
    """Rotate/flip BGR pixels to upright orientation (EXIF 1..8)."""
    if orientation == 2:
        img = img[:, ::-1]
    elif orientation == 3:
        img = img[::-1, ::-1]
    elif orientation == 4:
        img = img[::-1]
    elif orientation == 5:
        img = np.swapaxes(img, 0, 1)
    elif orientation == 6:
        img = np.swapaxes(img, 0, 1)[:, ::-1]
    elif orientation == 7:
        img = np.swapaxes(img, 0, 1)[::-1, ::-1]
    elif orientation == 8:
        img = np.swapaxes(img, 0, 1)[::-1]
    return np.ascontiguousarray(img)


def decode_image_bytes(data):
    """Decode image bytes into (bgr8_upright, icc_profile_bytes_or_None).

    Returns (None, None) if bytes are not a valid image.
    EXIF/GPS/XMP metadata are intentionally discarded except ICC color profile and
    EXIF orientation (applied directly to pixels).
    """
    if not data:
        return None, None

    icc_profile = None
    orientation = 1
    pil_fallback_img = None

    try:
        with Image.open(io.BytesIO(data)) as im:
            icc_profile = im.info.get("icc_profile") or None
            exif = im.getexif()
            raw_orient = int(exif.get(0x0112, 1)) if exif else 1
            orientation = raw_orient if 1 <= raw_orient <= 8 else 1
            im.load()
            pil_fallback_img = im.copy()
    except Exception:
        pass

    pixels = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if pixels is not None:
        bgr = _to_bgr8(pixels)
        bgr = _apply_exif_orientation(bgr, orientation)
        return bgr, icc_profile

    if pil_fallback_img is not None:
        try:
            upright = ImageOps.exif_transpose(pil_fallback_img)
            if upright.mode in ("RGBA", "LA") or (upright.mode == "P" and "transparency" in upright.info):
                rgba = upright.convert("RGBA")
                bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                rgb = Image.alpha_composite(bg, rgba).convert("RGB")
            else:
                rgb = upright.convert("RGB")
            bgr = cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)
            return bgr, icc_profile
        except Exception:
            return None, None

    return None, None


def load_image_path(path):
    """Read an image file from disk into (bgr8_upright, icc_profile)."""
    try:
        data = Path(path).read_bytes()
    except OSError:
        return None, None
    return decode_image_bytes(data)


def encode_export_jpeg(bgr_img, icc_profile=None, quality=EXPORT_JPEG_QUALITY):
    """Encode BGR8 image as full-res JPEG q95, 4:4:4 (no subsampling), ICC only, no EXIF/GPS."""
    rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb, mode="RGB")
    buf = io.BytesIO()
    save_kwargs = {
        "format": "JPEG",
        "quality": int(quality),
        "subsampling": 0,
    }
    if icc_profile:
        save_kwargs["icc_profile"] = icc_profile
    pil_img.save(buf, **save_kwargs)
    return buf.getvalue()


def encode_preview_jpeg(bgr_img, max_dim=PREVIEW_MAX_DIM, quality=PREVIEW_JPEG_QUALITY):
    """Encode downscaled BGR8 image as JPEG bytes for browser preview / thumbnails."""
    h, w = bgr_img.shape[:2]
    scale = min(1.0, float(max_dim) / float(max(h, w)))
    if scale < 1.0:
        resized = cv2.resize(
            bgr_img,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        resized = bgr_img
    ok, buf = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise ValueError("Failed to encode preview JPEG")
    return buf.tobytes()


def encode_thumbnail_jpeg(bgr_img):
    """Convenience helper for gallery thumbnails."""
    return encode_preview_jpeg(bgr_img, max_dim=THUMB_MAX_DIM, quality=80)
