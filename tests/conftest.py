"""Shared fixtures for Blur Studio unit, API, and E2E tests."""

import re
import threading
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pytest

from main import create_server
from service import BlurSession

try:
    import playwright  # noqa: F401
except ImportError:
    collect_ignore_glob = ["test_e2e*.py"]


class FakeDetector:
    """Deterministic offline detector stub returning multi-confidence candidate boxes."""

    available = True
    error = None

    def detect_with_context(self, img_bgr, floor_confidence=0.05, persons=None, person_crops=False):
        return self.detect(img_bgr, floor_confidence=floor_confidence), []

    def detect(self, img_bgr, floor_confidence=0.05, persons=None, person_crops=False):
        h, w = img_bgr.shape[:2]
        candidates = [
            {"box": [int(w * 0.10), int(h * 0.10), int(w * 0.30), int(h * 0.35)], "score": 0.55, "label": "BUTTOCKS_EXPOSED"},
            {"box": [int(w * 0.40), int(h * 0.25), int(w * 0.58), int(h * 0.45)], "score": 0.25, "label": "FEMALE_BREAST_EXPOSED"},
            {"box": [int(w * 0.65), int(h * 0.60), int(w * 0.80), int(h * 0.80)], "score": 0.08, "label": "ANUS_EXPOSED"},
        ]
        return [c for c in candidates if c["score"] >= floor_confidence]


class FakePoseDetector:
    """Deterministic pose detector stub returning one standing person with full COCO-17 torso keypoints."""

    available = True
    error = None

    def detect(self, img_bgr):
        h, w = img_bgr.shape[:2]
        kpts = np.zeros((17, 3), dtype=np.float32)
        kpts[0] = [w * 0.50, h * 0.14, 0.9]   # nose
        kpts[5] = [w * 0.36, h * 0.25, 0.9]   # left shoulder
        kpts[6] = [w * 0.64, h * 0.25, 0.9]   # right shoulder
        kpts[7] = [w * 0.15, h * 0.48, 0.9]   # left elbow (far from boxes)
        kpts[8] = [w * 0.85, h * 0.48, 0.9]   # right elbow
        kpts[11] = [w * 0.40, h * 0.52, 0.9]  # left hip
        kpts[12] = [w * 0.60, h * 0.52, 0.9]  # right hip
        kpts[13] = [w * 0.40, h * 0.85, 0.9]  # left knee
        kpts[14] = [w * 0.60, h * 0.85, 0.9]  # right knee
        return [{
            "box": [w * 0.05, h * 0.05, w * 0.95, h * 0.95],
            "score": 0.95,
            "kpts": kpts.tolist(),
        }]


class FakeSegmenter:
    """Deterministic person segmenter stub covering the person region."""

    available = True
    error = None

    def segment_persons(self, img_bgr):
        h, w = img_bgr.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[int(h * 0.05):int(h * 0.95), int(w * 0.05):int(w * 0.95)] = 255
        return mask


def make_synthetic_image_bytes(width=640, height=480, ext=".jpg", seed=1):
    """Create synthetic textured image bytes (no talent or sensitive material)."""
    rng = np.random.default_rng(seed)
    img = np.zeros((height, width, 3), dtype=np.uint8)
    x = np.linspace(0, 255, width, dtype=np.uint8)
    y = np.linspace(0, 255, height, dtype=np.uint8)[:, None]
    img[..., 0] = x
    img[..., 1] = y
    img[..., 2] = 120
    for _ in range(12):
        cx = int(rng.integers(30, max(31, width - 30)))
        cy = int(rng.integers(30, max(31, height - 30)))
        color = tuple(int(c) for c in rng.integers(20, 240, 3))
        cv2.rectangle(img, (cx - 20, cy - 20), (cx + 20, cy + 20), color, -1)
    ok, buf = cv2.imencode(ext, img)
    assert ok
    return buf.tobytes()


class _Missing640:
    available = False
    error = "640m.onnx disabled in isolated stub test server"


@pytest.fixture
def live_server():
    """Start an isolated Blur Studio HTTP server with deterministic stubs on a free port."""
    session = BlurSession(
        detector=FakeDetector(),
        pose_detector=FakePoseDetector(),
        segmenter=FakeSegmenter(),
        detector_640=_Missing640(),
    )
    httpd = create_server(host="127.0.0.1", port=0, session=session)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{port}"

    with urllib.request.urlopen(f"{base_url}/") as resp:
        html = resp.read().decode("utf-8")
    match = re.search(r'<meta name="csrf-token" content="([^"]+)"', html)
    assert match, "CSRF token meta tag not found in index.html"
    token = match.group(1)

    yield {
        "url": base_url,
        "port": port,
        "token": token,
        "session": session,
        "httpd": httpd,
    }

    httpd.shutdown()
    httpd.server_close()
    session.close()
