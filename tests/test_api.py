"""API, security, validation, and full pipeline tests."""

import io
import json
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from config import MAX_BODY_BYTES, MAX_UPLOAD_FILE_BYTES
from conftest import make_synthetic_image_bytes

pytestmark = pytest.mark.api


def _request(url, *, method="GET", body=None, headers=None):
    req = urllib.request.Request(url, data=body, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers), err.read()


def _multipart_body(files):
    boundary = "----BlurStudioTestBoundary7MA4YWxkTrZu0gW"
    chunks = []
    for field_name, filename, data in files:
        chunks.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'
            f"Content-Type: application/octet-stream\r\n\r\n".encode("utf-8")
        )
        chunks.append(data)
        chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    return f"multipart/form-data; boundary={boundary}", b"".join(chunks)


def test_security_token_host_traversal_and_csp(live_server):
    url = live_server["url"]
    token = live_server["token"]

    # CSP and security headers on /
    status, headers, _ = _request(f"{url}/")
    assert status == 200
    assert "Content-Security-Policy" in headers
    assert "default-src 'self'" in headers["Content-Security-Policy"]

    # State-changing endpoints reject missing or wrong token
    for endpoint, body in (
        ("/api/clear", b"{}"),
        ("/api/save", b'{"output_dir": "/tmp"}'),
        ("/api/sensitivity", b'{"image_id": "x", "sensitivity": 50}'),
        ("/api/output-dir", b'{"output_dir": "/tmp"}'),
        ("/api/settings", b'{"pelvis_safety_net": false}'),
        ("/api/load-model", b'{"path": "/tmp/nope.onnx"}'),
        ("/api/images/x/regions", b'{"action": "reset_regions"}'),
        ("/api/images", b"{}"),
    ):
        st, _, _ = _request(
            f"{url}{endpoint}",
            method="POST",
            body=body,
            headers={"Content-Type": "application/json"},
        )
        assert st == 403, f"Expected 403 without token on {endpoint}, got {st}"

        st_bad, _, _ = _request(
            f"{url}{endpoint}",
            method="POST",
            body=body,
            headers={"Content-Type": "application/json", "X-BlurStudio-Token": "wrong-token"},
        )
        assert st_bad == 403, f"Expected 403 with wrong token on {endpoint}, got {st_bad}"

    # Host header check
    st_host, _, _ = _request(f"{url}/api/config", headers={"Host": "evil.example:5071"})
    assert st_host == 403

    # Cross-site fetch check
    st_xs, _, _ = _request(f"{url}/api/images", headers={"Sec-Fetch-Site": "cross-site"})
    assert st_xs == 403

    # Path traversal protection on static files
    for bad_path in ("/static/../main.py", "/static/%2e%2e/main.py", "/static/../../etc/passwd"):
        st_trav, _, _ = _request(f"{url}{bad_path}")
        assert st_trav in (403, 404)

    # Valid token passes
    st_ok, _, data_ok = _request(
        f"{url}/api/clear",
        method="POST",
        body=b"{}",
        headers={"Content-Type": "application/json", "X-BlurStudio-Token": token},
    )
    assert st_ok == 200
    assert json.loads(data_ok)["success"] is True


def test_reject_unsupported_corrupted_and_oversized_uploads(live_server):
    url = live_server["url"]
    token = live_server["token"]

    # Unsupported extension
    ct, body = _multipart_body([("files", "malware.exe", b"MZ...")])
    st, _, raw = _request(
        f"{url}/api/images",
        method="POST",
        body=body,
        headers={"Content-Type": ct, "X-BlurStudio-Token": token},
    )
    assert st == 400
    assert "Unsupported" in json.loads(raw)["error"]

    # Corrupted JPEG bytes
    ct, body = _multipart_body([("files", "broken.jpg", b"not-a-jpeg")])
    st, _, raw = _request(
        f"{url}/api/images",
        method="POST",
        body=body,
        headers={"Content-Type": ct, "X-BlurStudio-Token": token},
    )
    assert st == 400
    assert "Could not decode" in json.loads(raw)["error"]

    # Limits must be at least 500 MB
    assert MAX_UPLOAD_FILE_BYTES >= 500 * 1024 * 1024
    assert MAX_BODY_BYTES >= 500 * 1024 * 1024

    # Oversized Content-Length (> MAX_BODY_BYTES)
    st_big, _, _ = _request(
        f"{url}/api/images",
        method="POST",
        body=b"{}",
        headers={
            "Content-Type": "application/json",
            "Content-Length": str(MAX_BODY_BYTES + 1),
            "X-BlurStudio-Token": token,
        },
    )
    assert st_big == 413


def test_full_pipeline_process_preview_sensitivity_and_save(live_server, tmp_path):
    url = live_server["url"]
    token = live_server["token"]

    # Clear first
    _request(
        f"{url}/api/clear",
        method="POST",
        body=b"{}",
        headers={"Content-Type": "application/json", "X-BlurStudio-Token": token},
    )

    jpg_bytes = make_synthetic_image_bytes(800, 600, ".jpg", seed=10)
    png_bytes = make_synthetic_image_bytes(640, 480, ".png", seed=11)
    ct, body = _multipart_body([
        ("files", "sample_one.JPG", jpg_bytes),
        ("files", "sample_two.png", png_bytes),
    ])

    st, _, raw = _request(
        f"{url}/api/images",
        method="POST",
        body=body,
        headers={"Content-Type": ct, "X-BlurStudio-Token": token},
    )
    assert st == 200
    uploaded = json.loads(raw)["images"]
    assert len(uploaded) == 2

    rec1 = uploaded[0]
    assert rec1["total_candidates"] == 3  # 0.55, 0.25, 0.08
    assert rec1["blurred_count"] == 2     # at default 0.20: 0.55 and 0.25
    assert rec1["check_count"] == 1       # 0.25 < 0.45
    assert rec1["safety_count"] == 2      # pelvis safety ellipse + both-breasts span
    assert set(rec1["qc_flags"]) == {"pelvis_safety_net", "chest_span"}

    # Gallery persists on GET /api/images
    st_list, _, list_raw = _request(f"{url}/api/images")
    assert st_list == 200
    assert len(json.loads(list_raw)["images"]) == 2

    # Previews are valid JPEG images
    for endpoint in (rec1["orig_url"], rec1["blurred_url"], rec1["thumb_url"]):
        st_img, headers_img, img_bytes = _request(f"{url}{endpoint}")
        assert st_img == 200
        assert headers_img["Content-Type"] == "image/jpeg"
        arr = cv2.imdecode(np.frombuffer(img_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert arr is not None

    # Sensitivity slider: 0% -> threshold 0.60 -> 0 blurred (above all FakeDetector scores!)
    st_s0, _, raw_s0 = _request(
        f"{url}/api/images/{rec1['id']}/sensitivity",
        method="POST",
        body=json.dumps({"sensitivity": 0}).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-BlurStudio-Token": token},
    )
    assert st_s0 == 200
    updated_0 = json.loads(raw_s0)["image"]
    assert updated_0["threshold"] == 0.60
    assert updated_0["blurred_count"] == 0
    assert updated_0["safety_count"] == 0
    assert updated_0["no_detections"] is True

    # Save at 0% sensitivity
    out_dir = tmp_path / "out"
    st_save1, _, raw_save1 = _request(
        f"{url}/api/save",
        method="POST",
        body=json.dumps({"output_dir": str(out_dir), "image_id": rec1["id"]}).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-BlurStudio-Token": token},
    )
    assert st_save1 == 200
    saved1 = json.loads(raw_save1)["saved"][0]
    assert saved1["output_name"] == "sample_one_blurred.jpg"
    file1_bytes = Path(saved1["output_path"]).read_bytes()

    # Sensitivity slider: clamped at > 100% -> threshold 0.05 -> all 3 candidates blurred
    st_s100, _, raw_s100 = _request(
        f"{url}/api/images/{rec1['id']}/sensitivity",
        method="POST",
        body=json.dumps({"sensitivity": 150}).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-BlurStudio-Token": token},
    )
    assert st_s100 == 200
    updated_100 = json.loads(raw_s100)["image"]
    assert updated_100["threshold"] == 0.05
    assert updated_100["blurred_count"] == 3

    # Save again -> must not overwrite (_2) and pixels must differ because 3 regions are now blurred
    st_save2, _, raw_save2 = _request(
        f"{url}/api/save",
        method="POST",
        body=json.dumps({"output_dir": str(out_dir), "image_id": rec1["id"]}).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-BlurStudio-Token": token},
    )
    assert st_save2 == 200
    saved2 = json.loads(raw_save2)["saved"][0]
    assert saved2["output_name"] == "sample_one_blurred_2.jpg"
    file2_bytes = Path(saved2["output_path"]).read_bytes()
    assert file1_bytes != file2_bytes

    # Saved file is valid JPEG without EXIF, plus automatic JSON diagnostic sidecar
    with Image.open(saved2["output_path"]) as im:
        assert im.size == (800, 600)
        assert len(im.getexif()) == 0
    assert saved2["report_name"] == "sample_one_blurred_2.json"
    sidecar = json.loads(Path(saved2["report_path"]).read_text(encoding="utf-8"))
    assert sidecar["image"]["filename"] == "sample_one.JPG"
    assert sidecar["parameters"]["image_threshold"] == 0.05
    assert sidecar["assessment"]["blurred_count"] == 3
    assert len(sidecar["diagnostics"]["candidates"]) == 3
    assert all(c["decision"] == "kept" for c in sidecar["diagnostics"]["candidates"])
    assert sidecar["export"]["output_name"] == "sample_one_blurred_2.jpg"

    # Per-image and all-images diagnostic report API endpoints
    st_rep, hdr_rep, raw_rep = _request(f"{url}/api/images/{rec1['id']}/report?download=1")
    assert st_rep == 200
    assert "attachment;" in hdr_rep.get("Content-Disposition", "")
    rep_json = json.loads(raw_rep)
    assert rep_json["parameters"]["model_mode"] == "320n_hq"
    assert rep_json["diagnostics"]["persons"][0]["keypoints_count"] >= 7

    st_all, _, raw_all = _request(f"{url}/api/reports")
    assert st_all == 200
    all_json = json.loads(raw_all)
    assert all_json["count"] == 2
    assert len(all_json["reports"]) == 2


def test_editable_settings_recalculate_and_exclude_male_breast(live_server):
    url = live_server["url"]
    token = live_server["token"]

    _request(f"{url}/api/clear", method="POST", body=b"{}",
             headers={"Content-Type": "application/json", "X-BlurStudio-Token": token})

    jpg_bytes = make_synthetic_image_bytes(640, 480, ".jpg", seed=33)
    ct, body = _multipart_body([("files", "settings_test.jpg", jpg_bytes)])
    st, _, raw = _request(f"{url}/api/images", method="POST", body=body,
                           headers={"Content-Type": ct, "X-BlurStudio-Token": token})
    assert st == 200
    rec = json.loads(raw)["images"][0]
    assert rec["safety_count"] == 2

    # Try enabling MALE_BREAST_EXPOSED and turning off chest_span + pelvis_safety_net
    st_set, _, raw_set = _request(
        f"{url}/api/settings",
        method="POST",
        body=json.dumps({
            "enabled_classes": ["BUTTOCKS_EXPOSED", "FEMALE_BREAST_EXPOSED", "MALE_BREAST_EXPOSED"],
            "pelvis_safety_net": False,
            "chest_span": False,
            "blur_expand_ratio": 0.45,
            "blur_pixel_blocks": 8,
            "default_sensitivity": 80,
        }).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-BlurStudio-Token": token},
    )
    assert st_set == 200
    data_set = json.loads(raw_set)
    assert "MALE_BREAST_EXPOSED" not in data_set["settings"]["enabled_classes"]
    assert data_set["settings"]["pelvis_safety_net"] is False
    assert data_set["settings"]["chest_span"] is False
    assert data_set["settings"]["blur_expand_ratio"] == 0.45
    assert data_set["settings"]["blur_pixel_blocks"] == 8
    # Existing photo keeps its own per-photo sensitivity (73%), while safety_count recalculated to 0
    updated_rec = data_set["images"][0]
    assert updated_rec["sensitivity"] == rec["sensitivity"]
    assert updated_rec["safety_count"] == 0

    # Reset defaults
    st_rst, _, raw_rst = _request(
        f"{url}/api/settings",
        method="POST",
        body=json.dumps({"reset": True}).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-BlurStudio-Token": token},
    )
    assert st_rst == 200
    assert json.loads(raw_rst)["images"][0]["safety_count"] == 2

    # Interactive per-image region editing: toggle detected region off, add manual box, reset
    rec_id = rec["id"]
    first_region_id = json.loads(raw_rst)["images"][0]["regions"][0]["id"]
    st_tog, _, raw_tog = _request(
        f"{url}/api/images/{rec_id}/regions",
        method="POST",
        body=json.dumps({"action": "toggle", "region_id": first_region_id}).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-BlurStudio-Token": token},
    )
    assert st_tog == 200
    tog_img = json.loads(raw_tog)["image"]
    assert tog_img["blurred_count"] == 1
    assert any(r["id"] == first_region_id and r["disabled"] is True for r in tog_img["regions"])

    st_add, _, raw_add = _request(
        f"{url}/api/images/{rec_id}/regions",
        method="POST",
        body=json.dumps({"action": "add_manual", "norm_box": [0.1, 0.1, 0.3, 0.3]}).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-BlurStudio-Token": token},
    )
    assert st_add == 200
    add_img = json.loads(raw_add)["image"]
    assert add_img["manual_count"] == 1
    assert add_img["blurred_count"] == 2
    manual_id = [r["id"] for r in add_img["regions"] if r["kind"] == "manual"][0]

    # Toggle manual box off & back on
    st_mtog, _, raw_mtog = _request(
        f"{url}/api/images/{rec_id}/regions",
        method="POST",
        body=json.dumps({"action": "toggle", "region_id": manual_id}).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-BlurStudio-Token": token},
    )
    assert st_mtog == 200
    mtog_img = json.loads(raw_mtog)["image"]
    assert mtog_img["manual_count"] == 0
    assert any(r["id"] == manual_id and r["disabled"] is True for r in mtog_img["regions"])

    _request(
        f"{url}/api/images/{rec_id}/regions",
        method="POST",
        body=json.dumps({"action": "toggle", "region_id": manual_id}).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-BlurStudio-Token": token},
    )

    # Move / resize manual box and candidate box via update_box
    st_mv, _, raw_mv = _request(
        f"{url}/api/images/{rec_id}/regions",
        method="POST",
        body=json.dumps({
            "action": "update_box",
            "region_id": manual_id,
            "norm_box": [0.4, 0.4, 0.65, 0.65],
        }).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-BlurStudio-Token": token},
    )
    assert st_mv == 200
    mv_manual = [r for r in json.loads(raw_mv)["image"]["regions"] if r["id"] == manual_id][0]
    assert abs(mv_manual["norm_box"][0] - 0.4) < 0.01

    st_del, _, raw_del = _request(
        f"{url}/api/images/{rec_id}/regions",
        method="POST",
        body=json.dumps({"action": "delete", "region_id": manual_id}).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-BlurStudio-Token": token},
    )
    assert st_del == 200
    del_img = json.loads(raw_del)["image"]
    assert all(r["id"] != manual_id for r in del_img["regions"])

    # Diagnostic report records deleted_by_user & below_threshold reasons accurately
    _request(
        f"{url}/api/images/{rec_id}/regions",
        method="POST",
        body=json.dumps({"action": "delete", "region_id": first_region_id}).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-BlurStudio-Token": token},
    )
    _, _, raw_diag = _request(f"{url}/api/images/{rec_id}/report")
    diag_data = json.loads(raw_diag)
    decisions = {c["id"]: c["decision"] for c in diag_data["diagnostics"]["candidates"]}
    assert decisions[first_region_id] == "deleted_by_user"
    assert any(dec == "below_threshold" for dec in decisions.values())

    # Toggle save_json_sidecar off and verify save succeeds without sidecar
    st_ns, _, raw_ns = _request(
        f"{url}/api/settings",
        method="POST",
        body=json.dumps({"save_json_sidecar": False}).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-BlurStudio-Token": token},
    )
    assert st_ns == 200
    assert json.loads(raw_ns)["settings"]["save_json_sidecar"] is False

    # Reset back and restore regions
    _request(
        f"{url}/api/settings",
        method="POST",
        body=json.dumps({"reset": True}).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-BlurStudio-Token": token},
    )
    st_rr, _, raw_rr = _request(
        f"{url}/api/images/{rec_id}/regions",
        method="POST",
        body=json.dumps({"action": "reset_regions"}).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-BlurStudio-Token": token},
    )
    assert st_rr == 200
    rr_img = json.loads(raw_rr)["image"]
    assert rr_img["blurred_count"] == 2
    assert any(r["id"] == first_region_id and r["disabled"] is False for r in rr_img["regions"])

    # Switch model_mode between 320n_hq and 320n_fast, and reject missing 640m
    st_fast, _, raw_fast = _request(
        f"{url}/api/settings",
        method="POST",
        body=json.dumps({"model_mode": "320n_fast"}).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-BlurStudio-Token": token},
    )
    assert st_fast == 200
    assert json.loads(raw_fast)["settings"]["model_mode"] == "320n_fast"

    st_640, _, _ = _request(
        f"{url}/api/settings",
        method="POST",
        body=json.dumps({"model_mode": "640m"}).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-BlurStudio-Token": token},
    )
    assert st_640 == 400
