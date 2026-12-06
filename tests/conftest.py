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

    def detect(self, img_bgr, floor_confidence=0.05):
        h, w = img_bgr.shape[:2]
        candidates = [
            {"box": [int(w * 0.10), int(h * 0.10), int(w * 0.30), int(h * 0.35)], "score": 0.55, "label": "BUTTOCKS_EXPOSED"},
            {"box": [int(w * 0.40), int(h * 0.25), int(w * 0.58), int(h * 0.45)], "score": 0.25, "label": "FEMALE_BREAST_EXPOSED"},
            {"box": [int(w * 0.65), int(h * 0.60), int(w * 0.80), int(h * 0.80)], "score": 0.08, "label": "ANUS_EXPOSED"},
        ]
        return [c for c in candidates if c["score"] >= floor_confidence]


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


@pytest.fixture
def live_server():
    """Start an isolated Blur Studio HTTP server with FakeDetector on a free ephemeral port."""
    session = BlurSession(detector=FakeDetector())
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
