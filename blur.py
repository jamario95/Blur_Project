"""Blur Studio — irreversible pixel-baked region anonymization with optional silhouette clipping."""

import math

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


def _pixelate_and_blur(patch, pixel_blocks=BLUR_PIXEL_BLOCKS):
    """Apply strong smooth privacy blur matching manual reference strength."""
    ph, pw = patch.shape[:2]
    blocks = max(2, int(pixel_blocks))
    small_w = max(2, min(pw, blocks))
    small_h = max(2, min(ph, blocks))
    small = cv2.resize(patch, (small_w, small_h), interpolation=cv2.INTER_AREA)

    # Blur on a fast working grid proportional to patch size (avoids blocky grid artifacts on large DSLRs)
    work_w = min(pw, max(64, blocks * 12))
    work_h = min(ph, max(64, blocks * 12))
    work = cv2.resize(small, (work_w, work_h), interpolation=cv2.INTER_LINEAR)
    blurred_work = cv2.GaussianBlur(
        work,
        (0, 0),
        sigmaX=max(8.0, work_w * 0.28),
        sigmaY=max(8.0, work_h * 0.28),
    )
    return cv2.resize(blurred_work, (pw, ph), interpolation=cv2.INTER_CUBIC)


def _prepare_soft_person_mask(person_mask):
    """Dilate and soften binary person mask into float32 [0..1] for smooth silhouette clipping."""
    if person_mask is None:
        return None
    h, w = person_mask.shape[:2]
    if not np.any(person_mask):
        return None
    pad = max(4, int(round(min(h, w) * 0.008)))
    k = 2 * pad + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    dilated = cv2.dilate(person_mask, kernel)
    return cv2.GaussianBlur(dilated.astype(np.float32) / 255.0, (0, 0), sigmaX=max(2.0, pad * 0.5))


def _blend_ellipse_region(
    out,
    src_img,
    cx,
    cy,
    rx,
    ry,
    angle_deg,
    clip_box=None,
    pixel_blocks=BLUR_PIXEL_BLOCKS,
    soft_person_mask=None,
):
    """Blur an oriented ellipse from `src_img` and composite onto `out`."""
    h, w = out.shape[:2]
    rx = max(2.0, float(rx))
    ry = max(2.0, float(ry))
    outer_scale = 1.08
    inner_scale = 0.90

    rad = math.radians(float(angle_deg))
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)

    orx = rx * outer_scale
    ory = ry * outer_scale
    half_bb_x = math.hypot(orx * cos_a, ory * sin_a) + 2.0
    half_bb_y = math.hypot(orx * sin_a, ory * cos_a) + 2.0

    ex1 = max(0, int(math.floor(cx - half_bb_x)))
    ey1 = max(0, int(math.floor(cy - half_bb_y)))
    ex2 = min(w, int(math.ceil(cx + half_bb_x)))
    ey2 = min(h, int(math.ceil(cy + half_bb_y)))

    if clip_box is not None:
        cbx1, cby1, cbx2, cby2 = [int(round(v)) for v in clip_box]
        ex1 = max(ex1, max(0, cbx1))
        ey1 = max(ey1, max(0, cby1))
        ex2 = min(ex2, min(w, cbx2))
        ey2 = min(ey2, min(h, cby2))

    if ex2 <= ex1 or ey2 <= ey1:
        return

    src_patch = src_img[ey1:ey2, ex1:ex2]
    if src_patch.size == 0:
        return

    blurred_patch = _pixelate_and_blur(src_patch, pixel_blocks=pixel_blocks)

    ph, pw = src_patch.shape[:2]
    lx = cx - ex1
    ly = cy - ey1
    xs = np.arange(pw, dtype=np.float32)[None, :] - lx
    ys = np.arange(ph, dtype=np.float32)[:, None] - ly

    xr = xs * cos_a + ys * sin_a
    yr = -xs * sin_a + ys * cos_a
    dist = np.sqrt((xr / rx) ** 2 + (yr / ry) ** 2)

    t = np.clip((outer_scale - dist) / (outer_scale - inner_scale), 0.0, 1.0)
    alpha = t * t * (3.0 - 2.0 * t)

    if clip_box is not None:
        fade = 6.0
        dist_left = (np.arange(pw, dtype=np.float32) + 1.0) / fade
        dist_right = (pw - np.arange(pw, dtype=np.float32)) / fade
        dist_top = (np.arange(ph, dtype=np.float32) + 1.0) / fade
        dist_bottom = (ph - np.arange(ph, dtype=np.float32)) / fade
        edge_x = np.minimum(dist_left, dist_right)[None, :] if ex1 > 0 or ex2 < w else 1.0
        edge_y = np.minimum(dist_top, dist_bottom)[:, None] if ey1 > 0 or ey2 < h else 1.0
        if ex1 == 0:
            edge_x = dist_right[None, :] if ex2 < w else 1.0
        elif ex2 == w:
            edge_x = dist_left[None, :]
        if ey1 == 0:
            edge_y = dist_bottom[:, None] if ey2 < h else 1.0
        elif ey2 == h:
            edge_y = dist_top[:, None]
        clip_taper = np.clip(np.minimum(edge_x, edge_y), 0.0, 1.0)
        alpha = alpha * clip_taper

    if soft_person_mask is not None:
        mask_roi = soft_person_mask[ey1:ey2, ex1:ex2]
        # Only clip to person silhouette when the mask actually covers a meaningful share of the region
        if float(np.mean(mask_roi > 0.2)) >= 0.15:
            alpha = alpha * mask_roi

    alpha = alpha[..., None]

    base = out[ey1:ey2, ex1:ex2].astype(np.float32)
    composited = blurred_patch.astype(np.float32) * alpha + base * (1.0 - alpha)
    out[ey1:ey2, ex1:ex2] = np.clip(composited + 0.5, 0, 255).astype(np.uint8)


def apply_blur(
    img_bgr,
    detections,
    extra_regions=None,
    expand_ratio=BLUR_EXPAND_RATIO,
    pixel_blocks=BLUR_PIXEL_BLOCKS,
    person_mask=None,
    manual_boxes=None,
):
    """Return a copy of `img_bgr` with detections, safety regions, and manual boxes permanently blurred.

    - Automatic detections & safety regions are clipped to `person_mask` when provided.
    - `manual_boxes` are never clipped by `person_mask` so user-drawn boxes always blur as drawn.
    """
    out = img_bgr.copy()
    if not detections and not extra_regions and not manual_boxes:
        return out

    h, w = out.shape[:2]
    ratio = max(0.05, float(expand_ratio))
    soft_mask = _prepare_soft_person_mask(person_mask)

    for det in detections or ():
        raw_box = det["box"] if isinstance(det, dict) else det
        orig = clamp_box(raw_box, w, h)
        if orig is None:
            continue
        x1, y1, x2, y2 = orig
        bw = x2 - x1
        bh = y2 - y1

        rx = max(bw * 0.5 + 8.0, BLUR_ELLIPSE_SCALE * (bw * (1.0 + ratio) * 0.5))
        ry = max(bh * 0.5 + 8.0, BLUR_ELLIPSE_SCALE * (bh * (1.0 + ratio) * 0.5))
        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        _blend_ellipse_region(
            out,
            img_bgr,
            cx,
            cy,
            rx,
            ry,
            0.0,
            clip_box=None,
            pixel_blocks=pixel_blocks,
            soft_person_mask=soft_mask,
        )

    for reg in extra_regions or ():
        cx, cy = reg["center"]
        _blend_ellipse_region(
            out,
            img_bgr,
            float(cx),
            float(cy),
            float(reg["semi_x"]),
            float(reg["semi_y"]),
            float(reg.get("angle_deg", 0.0)),
            clip_box=reg.get("clip_box"),
            pixel_blocks=pixel_blocks,
            soft_person_mask=soft_mask,
        )

    for mbox in manual_boxes or ():
        raw_box = mbox["box"] if isinstance(mbox, dict) else mbox
        orig = clamp_box(raw_box, w, h)
        if orig is None:
            continue
        x1, y1, x2, y2 = orig
        bw = x2 - x1
        bh = y2 - y1
        rx = max(bw * 0.5 + 6.0, bw * 0.72)
        ry = max(bh * 0.5 + 6.0, bh * 0.72)
        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        _blend_ellipse_region(
            out,
            img_bgr,
            cx,
            cy,
            rx,
            ry,
            0.0,
            clip_box=None,
            pixel_blocks=pixel_blocks,
            soft_person_mask=None,
        )

    return out
