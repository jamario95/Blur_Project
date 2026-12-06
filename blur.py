"""Blur Studio — irreversible pixel-baked region anonymization."""

import cv2
import numpy as np

from config import (
    BLUR_ELLIPSE_SCALE,
    BLUR_EXPAND_RATIO,
    BLUR_MIN_EXPAND_PX,
    BLUR_PIXEL_BLOCKS,
)


def clamp_box(box, width, height):
    """Clamp [x1, y1, x2, y2] to image bounds; returns None if degenerate."""
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1 = max(0, min(width, x1))
    y1 = max(0, min(height, y1))
    x2 = max(0, min(width, x2))
    y2 = max(0, min(height, y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def expand_box(box, width, height, ratio=BLUR_EXPAND_RATIO, min_px=BLUR_MIN_EXPAND_PX):
    """Expand [x1, y1, x2, y2] by `ratio` (at least `min_px`) on each side, clamped to image."""
    clamped = clamp_box(box, width, height)
    if clamped is None:
        return None
    x1, y1, x2, y2 = clamped
    bw = x2 - x1
    bh = y2 - y1
    pad_x = max(min_px, int(round(bw * ratio)))
    pad_y = max(min_px, int(round(bh * ratio)))
    return (
        max(0, x1 - pad_x),
        max(0, y1 - pad_y),
        min(width, x2 + pad_x),
        min(height, y2 + pad_y),
    )


def _pixelate_and_blur(patch):
    """Reduce patch to ~6 blocks and apply strong Gaussian blur to destroy all detail."""
    ph, pw = patch.shape[:2]
    blocks = max(2, int(BLUR_PIXEL_BLOCKS))
    small_w = max(2, min(pw, blocks))
    small_h = max(2, min(ph, blocks))
    small = cv2.resize(patch, (small_w, small_h), interpolation=cv2.INTER_AREA)
    pixelated = cv2.resize(small, (pw, ph), interpolation=cv2.INTER_NEAREST)

    sigma_x = min(65.0, max(10.0, pw * 0.16))
    sigma_y = min(65.0, max(10.0, ph * 0.16))
    return cv2.GaussianBlur(pixelated, (0, 0), sigmaX=sigma_x, sigmaY=sigma_y)


def apply_blur(img_bgr, detections):
    """Return a copy of `img_bgr` with each detection permanently pixelated & blurred.

    - If `detections` is empty, returns an identical copy.
    - Expands each box by 30% (min 12 px), pixelates to ~6 blocks, applies strong Gaussian,
      and composites via a feathered ellipse whose semi-axes cover the entire original box.
    """
    out = img_bgr.copy()
    if not detections:
        return out

    h, w = out.shape[:2]
    for det in detections:
        raw_box = det["box"] if isinstance(det, dict) else det
        orig = clamp_box(raw_box, w, h)
        if orig is None:
            continue
        x1, y1, x2, y2 = orig
        bw = x2 - x1
        bh = y2 - y1

        # Expanded region for blur generation (30%, min 12 px on each side)
        pad_x = max(BLUR_MIN_EXPAND_PX, int(round(bw * BLUR_EXPAND_RATIO)))
        pad_y = max(BLUR_MIN_EXPAND_PX, int(round(bh * BLUR_EXPAND_RATIO)))

        # Working ROI includes an extra feather margin so the ellipse fades to 0 inside the ROI
        rx = max(bw * 0.5 + 8.0, BLUR_ELLIPSE_SCALE * (bw * (1.0 + BLUR_EXPAND_RATIO) * 0.5))
        ry = max(bh * 0.5 + 8.0, BLUR_ELLIPSE_SCALE * (bh * (1.0 + BLUR_EXPAND_RATIO) * 0.5))
        outer_scale = 1.08
        inner_scale = 0.91

        roi_pad_x = max(pad_x, int(np.ceil(rx * outer_scale - bw * 0.5)) + 2)
        roi_pad_y = max(pad_y, int(np.ceil(ry * outer_scale - bh * 0.5)) + 2)

        ex1 = max(0, x1 - roi_pad_x)
        ey1 = max(0, y1 - roi_pad_y)
        ex2 = min(w, x2 + roi_pad_x)
        ey2 = min(h, y2 + roi_pad_y)

        patch = out[ey1:ey2, ex1:ex2]
        if patch.size == 0:
            continue

        blurred_patch = _pixelate_and_blur(patch)

        ph, pw = patch.shape[:2]
        cx = ((x1 + x2) * 0.5) - ex1
        cy = ((y1 + y2) * 0.5) - ey1

        xs = np.arange(pw, dtype=np.float32)[None, :] - cx
        ys = np.arange(ph, dtype=np.float32)[:, None] - cy
        dist = np.sqrt((xs / rx) ** 2 + (ys / ry) ** 2)

        t = np.clip((outer_scale - dist) / (outer_scale - inner_scale), 0.0, 1.0)
        alpha = (t * t * (3.0 - 2.0 * t))[..., None]

        composited = blurred_patch.astype(np.float32) * alpha + patch.astype(np.float32) * (1.0 - alpha)
        out[ey1:ey2, ex1:ex2] = np.clip(composited + 0.5, 0, 255).astype(np.uint8)

    return out
