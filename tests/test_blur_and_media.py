"""Unit tests for blur rendering, clipping, EXIF stripping, and output naming."""

import io
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from blur import apply_blur
from media import (
    build_blurred_filename,
    decode_image_bytes,
    encode_export_jpeg,
    is_supported_filename,
    unique_output_path,
)

pytestmark = pytest.mark.unit


def _checkerboard_image(width=400, height=300):
    img = np.zeros((height, width, 3), dtype=np.uint8)
    ys, xs = np.indices((height, width))
    pattern = ((xs // 4 + ys // 4) % 2) * 240 + 10
    img[..., 0] = pattern
    img[..., 1] = 255 - pattern
    img[..., 2] = (xs * 255 // width)
    return img


def test_blur_changes_only_region_and_destroys_detail():
    img = _checkerboard_image(420, 320)
    box = [140, 100, 260, 200]
    out = apply_blur(img, [{"box": box, "score": 0.9, "label": "BUTTOCKS_EXPOSED"}])

    assert out.shape == img.shape
    assert out.dtype == np.uint8

    # Far corner outside expanded ellipse must remain bit-identical
    assert np.array_equal(out[:30, :30], img[:30, :30])
    assert np.array_equal(out[-30:, -30:], img[-30:, -30:])

    # High-frequency checkerboard inside the box must be heavily destroyed
    orig_patch = img[110:190, 150:250].astype(np.float32)
    blur_patch = out[110:190, 150:250].astype(np.float32)
    orig_grad = np.mean(np.abs(np.diff(orig_patch, axis=1)))
    blur_grad = np.mean(np.abs(np.diff(blur_patch, axis=1)))
    assert orig_grad > 30.0
    assert blur_grad < orig_grad * 0.15


def test_blur_no_boxes_returns_identical_copy():
    img = _checkerboard_image(200, 150)
    out = apply_blur(img, [])
    assert np.array_equal(out, img)
    assert out is not img


def test_blur_clips_boxes_to_image_bounds():
    img = _checkerboard_image(120, 90)
    boxes = [
        {"box": [-30, -20, 40, 35], "score": 0.8},
        {"box": [85, 60, 200, 150], "score": 0.7},
        {"box": [200, 200, 250, 250], "score": 0.6},  # completely outside -> ignored
    ]
    out = apply_blur(img, boxes)
    assert out.shape == img.shape
    assert not np.array_equal(out[0:20, 0:20], img[0:20, 0:20])
    assert not np.array_equal(out[70:90, 95:120], img[70:90, 95:120])


def test_output_filename_and_no_overwrite(tmp_path):
    assert build_blurred_filename("RGYD103__DSC1555.JPG") == "RGYD103__DSC1555_blurred.jpg"
    assert build_blurred_filename("alpha_image.png") == "alpha_image_blurred.jpg"
    assert build_blurred_filename("../evil:name?.webp") == "evil_name__blurred.jpg"

    assert is_supported_filename("photo.JPG")
    assert is_supported_filename("scan.tiff")
    assert is_supported_filename("frame.bmp")
    assert not is_supported_filename("clip.mp4")
    assert not is_supported_filename("notes.txt")

    p1 = unique_output_path(tmp_path, "shot.JPG")
    assert p1.name == "shot_blurred.jpg"
    p1.write_bytes(b"1")

    p2 = unique_output_path(tmp_path, "shot.png")
    assert p2.name == "shot_blurred_2.jpg"
    p2.write_bytes(b"2")

    p3 = unique_output_path(tmp_path, "shot.jpg")
    assert p3.name == "shot_blurred_3.jpg"


def test_export_jpeg_strips_exif_gps_keeps_icc_and_applies_orientation():
    # Create a 60x40 RGB image with Orientation=6 (90 CW -> 40x60 upright), GPS IFD, and fake ICC
    pil_img = Image.new("RGB", (60, 40), (30, 120, 210))
    exif = Image.Exif()
    exif[0x0112] = 6  # Orientation = 6
    exif[0x010F] = "TestCamera"
    exif[0x8825] = {1: "N", 2: (52.0, 13.0, 0.0)}  # GPS IFD
    icc_bytes = b"TEST_ICC_PROFILE_BYTES"

    src_buf = io.BytesIO()
    pil_img.save(src_buf, format="JPEG", exif=exif.tobytes(), icc_profile=icc_bytes)

    bgr, decoded_icc = decode_image_bytes(src_buf.getvalue())
    assert bgr is not None
    assert bgr.shape == (60, 40, 3)  # rotated upright from (40, 60) -> (60, 40)
    assert decoded_icc == icc_bytes

    exported = encode_export_jpeg(bgr, icc_profile=decoded_icc)
    with Image.open(io.BytesIO(exported)) as out_im:
        assert out_im.format == "JPEG"
        assert out_im.size == (40, 60)
        assert out_im.info.get("icc_profile") == icc_bytes
        out_exif = out_im.getexif()
        assert len(out_exif) == 0
        assert 0x8825 not in out_exif
        assert out_im.app.get("APP1") is None
