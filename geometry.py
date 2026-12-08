"""Blur Studio — pose-guided pelvis safety net, both-breasts span, male-chest & limb filtering."""

import math

import numpy as np

from config import (
    CHEST_MIN_SHOULDER_FRAC,
    CHEST_SPAN_MAX_SHOULDER_MULT,
    CHEST_SPAN_MIN_SHOULDER_MULT,
    ELLIPSE_CLIP_MARGIN,
    ELLIPSE_DOWN,
    ELLIPSE_OFFSET,
    ELLIPSE_SEMI_PERP,
    ELLIPSE_SEMI_TORSO,
    ELLIPSE_SYM_RADIUS,
    FACING_BUTT_THR,
    FACING_NOSE_THR,
    GENITAL_CLASSES,
    GENITAL_OK_SCORE,
    POSE_KP_CONF,
    TARGET_CLASSES,
    TRIGGER_CLASSES,
)

# COCO-17 keypoint indices
KP_NOSE = 0
KP_LSH, KP_RSH = 5, 6
KP_LELB, KP_RELB = 7, 8
KP_LWRI, KP_RWRI = 9, 10
KP_LHIP, KP_RHIP = 11, 12
KP_LKNEE, KP_RKNEE = 13, 14

ALLOWED_BLUR_CLASSES = set(TARGET_CLASSES) - {"MALE_BREAST_EXPOSED"}
TRIGGER_CLASS_SET = set(TRIGGER_CLASSES)
GENITAL_CLASS_SET = set(GENITAL_CLASSES)


def _kp(person, idx, thr=POSE_KP_CONF):
    kpts = person.get("kpts")
    if not kpts or idx >= len(kpts):
        return None
    x, y, conf = kpts[idx]
    if float(conf) < thr:
        return None
    return np.array([float(x), float(y)], dtype=np.float64)


def _mean_pt(points):
    pts = [p for p in points if p is not None]
    return np.mean(pts, axis=0) if pts else None


def _det_center(det):
    x1, y1, x2, y2 = det["box"]
    return np.array([(x1 + x2) * 0.5, (y1 + y2) * 0.5], dtype=np.float64)


def assign_detections_to_persons(detections, persons, margin=0.05):
    """Assign each detection to the smallest person box (plus margin) containing its center."""
    assigned = {i: [] for i in range(len(persons))}
    orphans = []
    for det in detections:
        cx, cy = _det_center(det)
        best_idx = None
        best_area = None
        for i, person in enumerate(persons):
            x0, y0, x1, y1 = person["box"]
            m = margin * max(x1 - x0, y1 - y0)
            if x0 - m <= cx <= x1 + m and y0 - m <= cy <= y1 + m:
                area = (x1 - x0) * (y1 - y0)
                if best_idx is None or area < best_area:
                    best_idx = i
                    best_area = area
        if best_idx is not None:
            assigned[best_idx].append(det)
        else:
            orphans.append(det)
    return assigned, orphans


def _clip_box_for_person(person_box, scale, img_w, img_h):
    bx0, by0, bx1, by1 = person_box
    m = ELLIPSE_CLIP_MARGIN * scale
    return [
        int(max(0, math.floor(bx0 - m))),
        int(max(0, math.floor(by0 - m))),
        int(min(img_w, math.ceil(bx1 + m))),
        int(min(img_h, math.ceil(by1 + m))),
    ]


def _person_appears_male(person_ctx):
    """True when person context strongly indicates a male chest/subject without female face."""
    if not person_ctx:
        return False
    max_male_breast = max((c["score"] for c in person_ctx if c["label"] == "MALE_BREAST_EXPOSED"), default=0.0)
    max_male_face = max((c["score"] for c in person_ctx if c["label"] == "FACE_MALE"), default=0.0)
    max_female_face = max((c["score"] for c in person_ctx if c["label"] == "FACE_FEMALE"), default=0.0)
    if max_male_breast >= 0.25:
        return True
    if max_male_face >= 0.45 and max_female_face < max_male_face:
        return True
    return False


def is_limb_false_positive(det, person):
    """True when a low/medium-confidence detection (< 0.50) clearly sits on an elbow/wrist/knee/head."""
    if float(det.get("score", 0.0)) >= 0.50 or not person:
        return False
    bx0, by0, bx1, by1 = person["box"]
    scale = max(bx1 - bx0, by1 - by0)
    if scale <= 0:
        return False
    kpts = person.get("kpts")
    if not kpts or len(kpts) < 15:
        return False

    cx, cy = _det_center(det)

    def dist(idx):
        kx, ky, kc = kpts[idx]
        if float(kc) < 0.25:
            return None
        return float(math.hypot(cx - float(kx), cy - float(ky)) / scale)

    limbs = [d for d in (dist(KP_LELB), dist(KP_RELB), dist(KP_LWRI), dist(KP_RWRI), dist(KP_LKNEE), dist(KP_RKNEE)) if d is not None]
    if not limbs:
        return False

    hips = [d for d in (dist(KP_LHIP), dist(KP_RHIP)) if d is not None]
    shoulders = [d for d in (dist(KP_LSH), dist(KP_RSH)) if d is not None]
    nose = dist(KP_NOSE)
    lbl = det["label"]

    if lbl in ("BUTTOCKS_EXPOSED", "MALE_GENITALIA_EXPOSED", "FEMALE_GENITALIA_EXPOSED", "ANUS_EXPOSED"):
        min_limb = min(limbs)
        min_hip = min(hips) if hips else 999.0
        if min_limb < 0.16 and min_hip > min_limb + 0.06:
            return True
        if nose is not None and nose < 0.22 and min_hip > 0.30:
            return True
        if shoulders and min(shoulders) < 0.15 and min_hip > 0.30:
            return True

    if lbl == "FEMALE_BREAST_EXPOSED":
        arms = [d for d in (dist(KP_LELB), dist(KP_RELB), dist(KP_LWRI), dist(KP_RWRI)) if d is not None]
        if arms:
            min_arm = min(arms)
            min_sh = min(shoulders) if shoulders else 999.0
            if min_arm < 0.14 and min_sh > min_arm + 0.08:
                return True

    return False


def _evaluate_detections(detections, persons, context_detections, threshold, settings=None):
    """Evaluate raw candidates against threshold, classes, male-chest, and limb filters.

    Returns (kept_detections, diagnostics_per_candidate).
    `MALE_BREAST_EXPOSED` is never allowed through regardless of settings.
    """
    cfg = settings or {}
    enabled = set(cfg.get("enabled_classes") or ALLOWED_BLUR_CLASSES) & ALLOWED_BLUR_CLASSES
    suppress_male = bool(cfg.get("suppress_male_chest", True))
    suppress_limb = bool(cfg.get("suppress_limb_fp", True))

    decisions = {}
    person_indices = {}
    pass_stage1 = []

    for idx, d in enumerate(detections):
        key = d.get("_cid") or f"idx_{idx}"
        if d["label"] not in enabled:
            decisions[key] = "class_disabled"
        elif float(d["score"]) < float(threshold):
            decisions[key] = "below_threshold"
        else:
            pass_stage1.append((key, d))

    kept = []
    if pass_stage1:
        if not persons:
            has_male_ctx = False
            if suppress_male and context_detections:
                male_hit = any(
                    (c["label"] == "MALE_BREAST_EXPOSED" and c["score"] >= 0.25)
                    or (c["label"] == "FACE_MALE" and c["score"] >= 0.50)
                    for c in context_detections
                )
                female_face = any(c["label"] == "FACE_FEMALE" and c["score"] >= 0.40 for c in context_detections)
                has_male_ctx = male_hit and not female_face
            for key, d in pass_stage1:
                if has_male_ctx and d["label"] == "FEMALE_BREAST_EXPOSED" and d["score"] < 0.55:
                    decisions[key] = "suppressed_male_chest"
                else:
                    decisions[key] = "kept"
                    kept.append(d)
        else:
            assigned_ctx, _ = assign_detections_to_persons(context_detections or [], persons)
            assigned_act, orphans = assign_detections_to_persons([d for _, d in pass_stage1], persons)
            orphan_ids = {id(d) for d in orphans}
            for key, d in pass_stage1:
                if id(d) in orphan_ids:
                    decisions[key] = "kept"
                    kept.append(d)
            for i, person_dets in assigned_act.items():
                person = persons[i]
                is_male = suppress_male and _person_appears_male(assigned_ctx.get(i, []))
                matched_ids = {id(d) for d in person_dets}
                for key, d in pass_stage1:
                    if id(d) not in matched_ids:
                        continue
                    person_indices[key] = i
                    if is_male and d["label"] == "FEMALE_BREAST_EXPOSED" and d["score"] < 0.55:
                        decisions[key] = "suppressed_male_chest"
                    elif suppress_limb and is_limb_false_positive(d, person):
                        decisions[key] = "suppressed_limb_fp"
                    else:
                        decisions[key] = "kept"
                        kept.append(d)

    diagnostics = []
    for idx, d in enumerate(detections):
        key = d.get("_cid") or f"idx_{idx}"
        diagnostics.append({
            "id": key,
            "label": d["label"],
            "score": round(float(d["score"]), 4),
            "box": [int(v) for v in d["box"]],
            "person_index": person_indices.get(key),
            "decision": decisions.get(key, "filtered"),
        })
    return kept, diagnostics


def filter_active_detections(detections, persons, context_detections, threshold, settings=None):
    """Filter raw candidates by threshold, enabled_classes, male-chest, and limb false-positive filters.

    `MALE_BREAST_EXPOSED` is never allowed through regardless of settings.
    """
    kept, _ = _evaluate_detections(detections, persons, context_detections, threshold, settings=settings)
    return kept


def diagnose_detections(detections, persons, context_detections, threshold, settings=None):
    """Return per-candidate diagnostic decisions explaining why each box was kept or filtered."""
    _, diagnostics = _evaluate_detections(detections, persons, context_detections, threshold, settings=settings)
    return diagnostics


def pelvis_ellipse(person, person_dets, threshold, img_shape):
    """Compute pelvis safety-net ellipse for a person (side profile or ambiguous fallback)."""
    img_h, img_w = img_shape[:2]
    flags = []
    x0, y0, x1, y1 = person["box"]
    bw, bh = x1 - x0, y1 - y0
    scale = max(bw, bh)
    thr = POSE_KP_CONF

    sc = _mean_pt([_kp(person, KP_LSH, thr), _kp(person, KP_RSH, thr)])
    hc = _mean_pt([_kp(person, KP_LHIP, thr), _kp(person, KP_RHIP, thr)])
    kc = _mean_pt([_kp(person, KP_LKNEE, thr), _kp(person, KP_RKNEE, thr)])
    nose = _kp(person, KP_NOSE, thr)

    if hc is None and sc is not None and kc is not None:
        hc = sc + 0.63 * (kc - sc)
        flags.append("hip_from_shoulder_knee")

    if hc is None:
        flags.append("pelvis_fallback_bbox")
        upright = bh >= 0.9 * bw
        center = np.array([(x0 + x1) * 0.5, y0 + 0.52 * bh if upright else (y0 + y1) * 0.5], dtype=np.float64)
        r = ELLIPSE_SYM_RADIUS * scale
        return {
            "kind": "pelvis_ellipse",
            "center": [float(center[0]), float(center[1])],
            "semi_x": float(r),
            "semi_y": float(r),
            "angle_deg": 0.0,
            "scale": float(scale),
            "facing": "none",
            "facing_source": "none",
            "flags": flags,
            "clip_box": _clip_box_for_person(person["box"], scale, img_w, img_h),
        }

    torso_len = None
    if sc is not None and np.linalg.norm(hc - sc) > 1e-3 * scale:
        d = hc - sc
        torso_len = float(np.linalg.norm(d))
        axis_torso = d / torso_len
    elif kc is not None and np.linalg.norm(kc - hc) > 1e-3 * scale:
        d = kc - hc
        axis_torso = d / np.linalg.norm(d)
        flags.append("axis_from_knees")
    else:
        axis_torso = np.array([0.0, 1.0], dtype=np.float64)
        flags.append("axis_default")

    axis_perp = np.array([-axis_torso[1], axis_torso[0]], dtype=np.float64)
    scale_est = max(scale, torso_len / 0.30) if torso_len else scale

    cues = []
    srcs = []
    butts = [d for d in person_dets if d["label"] == "BUTTOCKS_EXPOSED" and d["score"] >= threshold]
    if butts:
        b = max(butts, key=lambda d: d["score"])
        dd = float(np.dot(hc - _det_center(b), axis_perp)) / scale_est
        if abs(dd) >= FACING_BUTT_THR:
            cues.append(float(np.sign(dd)))
            srcs.append("buttocks")
    if nose is not None and sc is not None and torso_len:
        n = float(np.dot(nose - sc, axis_perp)) / torso_len
        if abs(n) >= FACING_NOSE_THR:
            cues.append(float(np.sign(n)))
            srcs.append("nose")

    sign_dir = 0.0
    if cues:
        if len(set(cues)) == 1:
            sign_dir = cues[0]
        else:
            flags.append("facing_ambiguous")
            srcs = []
    facing_source = "+".join(srcs) if sign_dir != 0 else "none"

    down = axis_torso * ELLIPSE_DOWN * scale_est
    if sign_dir == 0.0:
        center = hc + down
        if "facing_ambiguous" in flags:
            semi_perp = max(ELLIPSE_SYM_RADIUS, ELLIPSE_SEMI_PERP + 0.03) * scale_est
            semi_torso = ELLIPSE_SYM_RADIUS * scale_est
        else:
            r = ELLIPSE_SYM_RADIUS * scale_est
            semi_perp, semi_torso = r, r
    else:
        center = hc + down + sign_dir * axis_perp * ELLIPSE_OFFSET * scale_est
        semi_perp = ELLIPSE_SEMI_PERP * scale_est
        semi_torso = ELLIPSE_SEMI_TORSO * scale_est

        if butts:
            b = max(butts, key=lambda d: d["score"])
            back_reach = abs(float(np.dot(center - _det_center(b), axis_perp)))
            if back_reach > semi_perp and back_reach <= 0.22 * scale_est:
                semi_perp = back_reach

    fwd = sign_dir * axis_perp
    if sign_dir == 0.0:
        facing = "none"
    elif fwd[0] > 0.3:
        facing = "right"
    elif fwd[0] < -0.3:
        facing = "left"
    elif fwd[1] > 0:
        facing = "down"
    else:
        facing = "up"

    return {
        "kind": "pelvis_ellipse",
        "center": [float(center[0]), float(center[1])],
        "semi_x": float(semi_perp),
        "semi_y": float(semi_torso),
        "angle_deg": float(math.degrees(math.atan2(axis_perp[1], axis_perp[0]))),
        "scale": float(scale_est),
        "facing": facing,
        "facing_source": facing_source,
        "flags": flags,
        "clip_box": _clip_box_for_person(person["box"], scale_est, img_w, img_h),
    }


def chest_span_ellipse(person, breast_det, img_shape):
    """Expand a single FEMALE_BREAST_EXPOSED detection across the chest to cover both breasts."""
    img_h, img_w = img_shape[:2]
    bx0, by0, bx1, by1 = person["box"]
    p_w = max(1.0, bx1 - bx0)
    p_h = max(1.0, by1 - by0)
    scale = max(p_w, p_h)

    dx1, dy1, dx2, dy2 = breast_det["box"]
    bw = max(1.0, dx2 - dx1)
    bh = max(1.0, dy2 - dy1)
    bc = _det_center(breast_det)

    lsh = _kp(person, KP_LSH, POSE_KP_CONF)
    rsh = _kp(person, KP_RSH, POSE_KP_CONF)
    hc = _mean_pt([_kp(person, KP_LHIP, POSE_KP_CONF), _kp(person, KP_RHIP, POSE_KP_CONF)])

    if lsh is not None and rsh is not None:
        sh_vec = rsh - lsh
        sh_w = float(np.linalg.norm(sh_vec))
        if sh_w < CHEST_MIN_SHOULDER_FRAC * scale:
            return None

        u = sh_vec / sh_w
        if u[0] < 0:
            u = -u
        sc = 0.5 * (lsh + rsh)

        if hc is not None and np.linalg.norm(hc - sc) > 1e-3 * scale:
            v = hc - sc
            v = v / float(np.linalg.norm(v))
        else:
            v = np.array([-u[1], u[0]], dtype=np.float64)
            if v[1] < 0:
                v = -v

        t_down = float(np.dot(bc - sc, v))
        lat = float(np.dot(bc - sc, u))
        mid_chest = sc + v * t_down

        half_span = min(
            CHEST_SPAN_MAX_SHOULDER_MULT * sh_w,
            max(abs(lat) + 0.55 * bw, CHEST_SPAN_MIN_SHOULDER_MULT * sh_w),
        )
        semi_y = max(bh * 0.65, sh_w * 0.16)
        angle_deg = math.degrees(math.atan2(u[1], u[0]))

        return {
            "kind": "chest_span",
            "center": [float(mid_chest[0]), float(mid_chest[1])],
            "semi_x": float(half_span),
            "semi_y": float(semi_y),
            "angle_deg": float(angle_deg),
            "scale": float(scale),
            "clip_box": _clip_box_for_person(person["box"], scale, img_w, img_h),
        }

    if bw < 0.45 * p_w:
        p_cx = (bx0 + bx1) * 0.5
        half_span = min(0.42 * p_w, max(abs(bc[0] - p_cx) + 0.55 * bw, 0.25 * p_w))
        semi_y = max(bh * 0.65, 0.09 * p_w)
        return {
            "kind": "chest_span",
            "center": [float(p_cx), float(bc[1])],
            "semi_x": float(half_span),
            "semi_y": float(semi_y),
            "angle_deg": 0.0,
            "scale": float(scale),
            "clip_box": _clip_box_for_person(person["box"], scale, img_w, img_h),
        }

    return None


def ellipse_bounding_box(reg, img_shape):
    """Return clamped [x1, y1, x2, y2] bounding box for an oriented ellipse region."""
    img_h, img_w = img_shape[:2]
    cx, cy = reg["center"]
    rx, ry = float(reg["semi_x"]), float(reg["semi_y"])
    rad = math.radians(float(reg.get("angle_deg", 0.0)))
    cos_a, sin_a = math.cos(rad), math.sin(rad)
    hx = math.hypot(rx * cos_a, ry * sin_a)
    hy = math.hypot(rx * sin_a, ry * cos_a)
    x1, y1, x2, y2 = cx - hx, cy - hy, cx + hx, cy + hy
    if reg.get("clip_box"):
        cbx1, cby1, cbx2, cby2 = reg["clip_box"]
        x1, y1 = max(x1, cbx1), max(y1, cby1)
        x2, y2 = min(x2, cbx2), min(y2, cby2)
    return [
        int(max(0, math.floor(x1))),
        int(max(0, math.floor(y1))),
        int(min(img_w, math.ceil(x2))),
        int(min(img_h, math.ceil(y2))),
    ]


def plan_safety_regions(
    detections,
    persons,
    img_shape,
    threshold,
    settings=None,
    context_detections=None,
    active_override=None,
):
    """Plan pelvis safety-net ellipses and both-breasts chest spans from active detections + persons.

    Returns (extra_regions, qc_flags).
    """
    cfg = settings or {}
    pelvis_enabled = bool(cfg.get("pelvis_safety_net", True))
    chest_enabled = bool(cfg.get("chest_span", True))
    genital_ok_score = float(cfg.get("genital_ok_score", GENITAL_OK_SCORE))

    active = (
        list(active_override)
        if active_override is not None
        else filter_active_detections(detections, persons, context_detections, threshold, settings=cfg)
    )
    if not active:
        return [], []

    assigned, orphans = assign_detections_to_persons(active, persons or [])
    extra_regions = []
    qc_flags = []
    genital_ok_thr = max(float(threshold), genital_ok_score)

    for i, person in enumerate(persons or []):
        mine = assigned.get(i, [])
        if not mine:
            continue

        if pelvis_enabled:
            has_trigger = any(d["label"] in TRIGGER_CLASS_SET for d in mine)
            has_strong_genitals = any(
                d["label"] in GENITAL_CLASS_SET and d["score"] >= genital_ok_thr for d in mine
            )
            if has_trigger and not has_strong_genitals:
                ell = pelvis_ellipse(person, mine, threshold, img_shape)
                ell["box"] = ellipse_bounding_box(ell, img_shape)
                extra_regions.append(ell)
                if "pelvis_safety_net" not in qc_flags:
                    qc_flags.append("pelvis_safety_net")
                if "facing_ambiguous" in ell["flags"] and "facing_ambiguous" not in qc_flags:
                    qc_flags.append("facing_ambiguous")

        if chest_enabled:
            for det in mine:
                if det["label"] == "FEMALE_BREAST_EXPOSED":
                    span = chest_span_ellipse(person, det, img_shape)
                    if span is not None:
                        span["box"] = ellipse_bounding_box(span, img_shape)
                        extra_regions.append(span)
                        if "chest_span" not in qc_flags:
                            qc_flags.append("chest_span")

    if orphans and "exposed_without_person" not in qc_flags:
        qc_flags.append("exposed_without_person")

    return extra_regions, qc_flags
