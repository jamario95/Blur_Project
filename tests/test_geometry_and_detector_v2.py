"""Unit tests for multi-label NudeNet, TTA flip, YOLOv8n-pose wrapper, pelvis safety net, and both-breasts span."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from blur import apply_blur
from config import POSE_MODEL_PATH, SEG_MODEL_PATH
from detector import NUDENET_CLASSES, TARGET_CLASS_SET, NudeNetDetector, PersonSegmenter, PoseDetector
from geometry import chest_span_ellipse, filter_active_detections, is_limb_false_positive, pelvis_ellipse, plan_safety_regions

pytestmark = pytest.mark.unit


def _make_person(box, hips=None, shoulders=None, nose=None, knees=None, conf=0.9):
    kpts = np.zeros((17, 3), dtype=np.float32)

    def put(idx, pt):
        if pt is not None:
            kpts[idx] = [float(pt[0]), float(pt[1]), float(conf)]

    if shoulders:
        put(5, shoulders[0])
        if len(shoulders) > 1:
            put(6, shoulders[1])
    if hips:
        put(11, hips[0])
        if len(hips) > 1:
            put(12, hips[1])
    if knees:
        put(13, knees[0])
        if len(knees) > 1:
            put(14, knees[1])
    put(0, nose)
    return {"box": list(box), "score": 0.9, "kpts": kpts.tolist()}


def _checkerboard(w=800, h=900):
    ys, xs = np.indices((h, w))
    pat = ((xs // 4 + ys // 4) % 2) * 240 + 10
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[..., 0] = pat
    img[..., 1] = 255 - pat
    img[..., 2] = 128
    return img


def test_pelvis_profile_right_and_left_cover_genital_zone():
    # Standing profile height = 800, hips at x=500, y=520
    person_r = _make_person(
        (440, 100, 560, 900),
        hips=[(500, 520)],
        shoulders=[(500, 300)],
        nose=(545, 190),
        knees=[(500, 720)],
    )
    butt_r = {"box": [390, 480, 470, 600], "score": 0.75, "label": "BUTTOCKS_EXPOSED"}
    ell_r = pelvis_ellipse(person_r, [butt_r], 0.20, (1000, 1000, 3))
    assert ell_r["facing"] == "right"
    assert ell_r["center"][0] > 500
    # Forward edge reaches past hip toward penis (> +14% of height)
    assert ell_r["center"][0] + ell_r["semi_x"] > 500 + 0.14 * 800

    # Mirror left
    person_l = _make_person(
        (440, 100, 560, 900),
        hips=[(500, 520)],
        shoulders=[(500, 300)],
        nose=(455, 190),
        knees=[(500, 720)],
    )
    butt_l = {"box": [530, 480, 610, 600], "score": 0.75, "label": "BUTTOCKS_EXPOSED"}
    ell_l = pelvis_ellipse(person_l, [butt_l], 0.20, (1000, 1000, 3))
    assert ell_l["facing"] == "left"
    assert ell_l["center"][0] < 500
    assert ell_l["center"][0] - ell_l["semi_x"] < 500 - 0.14 * 800


def test_pelvis_conflicting_cues_widens_both_sides_and_flags():
    person = _make_person(
        (440, 100, 560, 900),
        hips=[(500, 520)],
        shoulders=[(500, 300)],
        nose=(455, 190),  # nose says left
        knees=[(500, 720)],
    )
    butt = {"box": [390, 480, 470, 600], "score": 0.75, "label": "BUTTOCKS_EXPOSED"}  # buttocks say right
    ell = pelvis_ellipse(person, [butt], 0.20, (1000, 1000, 3))
    assert ell["facing"] == "none"
    assert "facing_ambiguous" in ell["flags"]
    assert ell["semi_x"] >= 0.15 * 800


def test_pelvis_suppressed_when_strong_genitals_present():
    person = _make_person((440, 100, 560, 900), hips=[(500, 520)], shoulders=[(500, 300)], nose=(545, 190))
    butt = {"box": [390, 480, 470, 600], "score": 0.80, "label": "BUTTOCKS_EXPOSED"}
    gen_strong = {"box": [505, 520, 570, 590], "score": 0.60, "label": "MALE_GENITALIA_EXPOSED"}
    gen_weak = {"box": [505, 520, 570, 590], "score": 0.22, "label": "MALE_GENITALIA_EXPOSED"}

    reg_strong, _ = plan_safety_regions([butt, gen_strong], [person], (1000, 1000, 3), 0.20)
    assert reg_strong == []

    reg_weak, flags_weak = plan_safety_regions([butt, gen_weak], [person], (1000, 1000, 3), 0.20)
    assert len(reg_weak) == 1
    assert "pelvis_safety_net" in flags_weak


def test_single_breast_expands_across_chest_to_cover_both_breasts():
    # Frontal person: shoulders at (320, 260) and (480, 260), hips at (350, 520) and (450, 520)
    person = _make_person(
        (280, 120, 520, 880),
        shoulders=[(320, 260), (480, 260)],
        hips=[(350, 520), (450, 520)],
        nose=(400, 180),
    )
    # Only LEFT side of chest (x ~ 355) detected as FEMALE_BREAST_EXPOSED
    breast_det = {"box": [335, 325, 385, 375], "score": 0.72, "label": "FEMALE_BREAST_EXPOSED"}
    span = chest_span_ellipse(person, breast_det, (900, 800, 3))
    assert span is not None
    assert span["kind"] == "chest_span"

    # Blur applied with both the single detection and chest span must destroy detail on BOTH breasts
    img = _checkerboard(800, 900)
    out = apply_blur(img, [breast_det], extra_regions=[span])

    # Opposite breast region around x=440, y=350 must be strongly blurred
    orig_opposite = img[335:365, 425:455].astype(np.float32)
    blur_opposite = out[335:365, 425:455].astype(np.float32)
    orig_grad = np.mean(np.abs(np.diff(orig_opposite, axis=1)))
    blur_grad = np.mean(np.abs(np.diff(blur_opposite, axis=1)))
    assert blur_grad < orig_grad * 0.20

    # Background far from person remains untouched
    assert np.array_equal(out[:60, :60], img[:60, :60])


def test_pure_side_profile_skips_chest_span():
    # Shoulders nearly collinear in pure 90-deg side view (width 10 vs height 800)
    person = _make_person(
        (440, 100, 560, 900),
        shoulders=[(495, 300), (505, 302)],
        hips=[(500, 520)],
    )
    breast_det = {"box": [510, 340, 550, 380], "score": 0.7, "label": "FEMALE_BREAST_EXPOSED"}
    assert chest_span_ellipse(person, breast_det, (1000, 1000, 3)) is None


def test_nudenet_multilabel_per_class_nms_and_tta_flip():
    class StubNet:
        def __init__(self):
            self.calls = 0

        def setInput(self, blob):
            self.last_blob = blob

        def forward(self):
            self.calls += 1
            pred = np.zeros((2100, 4 + len(NUDENET_CLASSES)), dtype=np.float32)
            if self.calls == 1:
                # Normal image: same anchor has BOTH buttocks (0.65) and male genitalia (0.22)
                pred[0, :4] = (100.0, 120.0, 40.0, 40.0)
                pred[0, 4 + NUDENET_CLASSES.index("BUTTOCKS_EXPOSED")] = 0.65
                pred[0, 4 + NUDENET_CLASSES.index("MALE_GENITALIA_EXPOSED")] = 0.22
            else:
                # Flipped image: breast only detected on mirrored input at cx=60 -> original x ~ 260
                pred[1, :4] = (60.0, 80.0, 30.0, 30.0)
                pred[1, 4 + NUDENET_CLASSES.index("FEMALE_BREAST_EXPOSED")] = 0.55
            return pred.T[None]

    det = NudeNetDetector(model_path=Path("/nonexistent.onnx"), tta_flip=True)
    det._net = StubNet()
    det.error = None

    results = det.detect(np.zeros((320, 320, 3), dtype=np.uint8), floor_confidence=0.10)
    labels = {r["label"] for r in results}
    assert labels == {"BUTTOCKS_EXPOSED", "MALE_GENITALIA_EXPOSED", "FEMALE_BREAST_EXPOSED"}
    breast = next(r for r in results if r["label"] == "FEMALE_BREAST_EXPOSED")
    # Flipped x=60 in 320px mirrors back to ~260 in original coords
    cx_orig = (breast["box"][0] + breast["box"][2]) * 0.5
    assert 250 <= cx_orig <= 270


def test_pose_detector_missing_model_degrades_gracefully(tmp_path):
    pose = PoseDetector(model_path=tmp_path / "missing_pose.onnx")
    assert pose.available is False
    assert pose.detect(np.zeros((640, 640, 3), dtype=np.uint8)) == []


@pytest.mark.skipif(not Path(POSE_MODEL_PATH).is_file(), reason="YOLOv8n-pose ONNX model not present")
def test_real_pose_model_inference_on_synthetic_image():
    pose = PoseDetector(model_path=POSE_MODEL_PATH)
    assert pose.available is True
    res = pose.detect(np.full((640, 640, 3), 128, dtype=np.uint8))
    assert isinstance(res, list)


def test_male_breast_never_in_target_classes_and_suppresses_false_female_breast():
    assert "MALE_BREAST_EXPOSED" not in TARGET_CLASS_SET

    # Anchor where MALE_BREAST_EXPOSED dominates FEMALE_BREAST_EXPOSED must not emit FEMALE_BREAST_EXPOSED
    class MaleChestStub:
        def setInput(self, blob):
            pass

        def forward(self):
            pred = np.zeros((2100, 4 + len(NUDENET_CLASSES)), dtype=np.float32)
            pred[0, :4] = (160.0, 140.0, 60.0, 60.0)
            pred[0, 4 + NUDENET_CLASSES.index("MALE_BREAST_EXPOSED")] = 0.72
            pred[0, 4 + NUDENET_CLASSES.index("FEMALE_BREAST_EXPOSED")] = 0.24
            return pred.T[None]

    det = NudeNetDetector(model_path=Path("/nonexistent.onnx"), tta_flip=False)
    det._net = MaleChestStub()
    det.error = None

    targets, contexts = det.detect_with_context(np.zeros((320, 320, 3), dtype=np.uint8), floor_confidence=0.05)
    assert targets == []
    assert any(c["label"] == "MALE_BREAST_EXPOSED" for c in contexts)

    # Even if FEMALE_BREAST_EXPOSED survives at 0.30, male person context (FACE_MALE) suppresses it
    person = _make_person((100, 50, 300, 500), shoulders=[(150, 140), (250, 140)], hips=[(160, 320), (240, 320)])
    fb = {"box": [155, 165, 195, 205], "score": 0.30, "label": "FEMALE_BREAST_EXPOSED"}
    ctx = [{"box": [175, 70, 225, 120], "score": 0.65, "label": "FACE_MALE"}]
    kept = filter_active_detections([fb], [person], ctx, 0.20, settings={"suppress_male_chest": True})
    assert kept == []
    # Also even if someone passes MALE_BREAST_EXPOSED into enabled_classes, it is strictly rejected
    mb = {"box": [155, 165, 195, 205], "score": 0.95, "label": "MALE_BREAST_EXPOSED"}
    assert filter_active_detections([mb], [person], [], 0.05, settings={"enabled_classes": ["MALE_BREAST_EXPOSED"]}) == []


def test_limb_false_positive_filter_suppresses_elbow_and_knee_hits():
    kpts = np.zeros((17, 3), dtype=np.float32)
    kpts[5] = [340, 220, 0.9]   # LSH
    kpts[6] = [460, 220, 0.9]   # RSH
    kpts[7] = [200, 320, 0.9]   # LELB (far out from chest)
    kpts[9] = [180, 420, 0.9]   # LWRI
    kpts[11] = [360, 480, 0.9]  # LHIP
    kpts[12] = [440, 480, 0.9]  # RHIP
    kpts[13] = [360, 700, 0.9]  # LKNEE
    person = {"box": [150, 100, 500, 880], "score": 0.9, "kpts": kpts.tolist()}

    elbow_breast = {"box": [180, 300, 225, 345], "score": 0.32, "label": "FEMALE_BREAST_EXPOSED"}
    knee_butt = {"box": [340, 680, 385, 725], "score": 0.28, "label": "BUTTOCKS_EXPOSED"}
    real_hip_butt = {"box": [350, 460, 410, 520], "score": 0.32, "label": "BUTTOCKS_EXPOSED"}

    assert is_limb_false_positive(elbow_breast, person) is True
    assert is_limb_false_positive(knee_butt, person) is True
    assert is_limb_false_positive(real_hip_butt, person) is False

    kept = filter_active_detections(
        [elbow_breast, knee_butt, real_hip_butt],
        [person],
        [],
        0.20,
        settings={"suppress_limb_fp": True},
    )
    assert kept == [real_hip_butt]


def test_person_mask_clips_auto_blur_while_manual_boxes_remain_unclipped():
    img = _checkerboard(400, 400)
    person_mask = np.zeros((400, 400), dtype=np.uint8)
    # Person occupies x in [120..280]
    person_mask[40:360, 120:280] = 255

    # Detection centered inside person at x=[120..220] extends right/left when blurred
    auto_det = {"box": [125, 150, 185, 220], "score": 0.8, "label": "BUTTOCKS_EXPOSED"}
    # Manual box drawn far outside person silhouette at x=[20..70]
    manual_box = {"box": [20, 20, 70, 70]}

    out = apply_blur(img, [auto_det], person_mask=person_mask, manual_boxes=[manual_box])
    # Far outside mask on right (x=340..390) untouched
    assert np.array_equal(out[150:220, 340:390], img[150:220, 340:390])
    # Manual box blurred despite being outside person_mask
    assert not np.array_equal(out[30:60, 30:60], img[30:60, 30:60])


def test_person_segmenter_missing_model_degrades_gracefully(tmp_path):
    seg = PersonSegmenter(model_path=tmp_path / "missing_seg.onnx")
    assert seg.available is False
    assert seg.segment_persons(np.zeros((640, 640, 3), dtype=np.uint8)) is None


@pytest.mark.skipif(not Path(SEG_MODEL_PATH).is_file(), reason="YOLOv8n-seg ONNX model not present")
def test_real_segmenter_inference_on_synthetic_image():
    seg = PersonSegmenter(model_path=SEG_MODEL_PATH)
    assert seg.available is True
    mask = seg.segment_persons(np.full((640, 640, 3), 128, dtype=np.uint8))
    assert mask is None or (mask.shape == (640, 640) and mask.dtype == np.uint8)
