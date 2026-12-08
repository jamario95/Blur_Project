"""Unit tests for NudeNet detector and sensitivity/threshold mapping."""

from pathlib import Path

import numpy as np
import pytest

from config import DEFAULT_THRESHOLD, MODEL_640_PATH, MODEL_PATH, THRESHOLD_MAX, THRESHOLD_MIN
from detector import NudeNetDetector
from service import clamp_threshold, sensitivity_to_threshold, threshold_to_sensitivity

pytestmark = pytest.mark.unit


def test_missing_model_degrades_gracefully(tmp_path):
    det = NudeNetDetector(model_path=tmp_path / "missing.onnx")
    assert det.available is False
    assert det.error is not None
    img = np.zeros((320, 320, 3), dtype=np.uint8)
    assert det.detect(img) == []


def test_threshold_and_sensitivity_mapping_and_clamping():
    assert clamp_threshold(0.0) == THRESHOLD_MIN
    assert clamp_threshold(0.99) == THRESHOLD_MAX
    assert clamp_threshold(0.25) == 0.25

    assert sensitivity_to_threshold(100) == THRESHOLD_MIN
    assert sensitivity_to_threshold(0) == THRESHOLD_MAX
    assert sensitivity_to_threshold(150) == THRESHOLD_MIN
    assert sensitivity_to_threshold(-20) == THRESHOLD_MAX

    default_sens = threshold_to_sensitivity(DEFAULT_THRESHOLD)
    assert 70 <= default_sens <= 75


@pytest.mark.skipif(not Path(MODEL_PATH).is_file(), reason="NudeNet 320n.onnx model not present")
def test_real_model_inference_on_synthetic_image():
    det = NudeNetDetector(model_path=MODEL_PATH)
    assert det.available is True
    # 800x600 synthetic image triggers both full-frame and 2x2 tiling + NMS
    img = np.full((600, 800, 3), 128, dtype=np.uint8)
    results = det.detect(img)
    assert isinstance(results, list)
    for item in results:
        assert set(item.keys()) == {"box", "score", "label"}
        assert len(item["box"]) == 4
        assert item["score"] >= 0.05


@pytest.mark.skipif(not Path(MODEL_640_PATH).is_file(), reason="NudeNet 640m.onnx model not present")
def test_real_640m_model_inference_on_synthetic_image():
    det = NudeNetDetector(model_path=MODEL_640_PATH, input_size=640)
    assert det.available is True
    img = np.full((640, 640, 3), 128, dtype=np.uint8)
    results = det.detect(img)
    assert isinstance(results, list)
