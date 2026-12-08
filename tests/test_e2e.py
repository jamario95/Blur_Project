"""End-to-end Playwright browser tests for Blur Studio UI."""

import json
from pathlib import Path

import pytest

from conftest import make_synthetic_image_bytes

pytestmark = pytest.mark.e2e


def test_e2e_upload_reload_modal_sensitivity_and_save(page, live_server, tmp_path):
    console_errors = []
    page_errors = []
    page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
    page.on("pageerror", lambda err: page_errors.append(str(err)))

    url = live_server["url"]
    page.goto(url)

    # Persistent warning banner and on-page parameters panel are visible
    assert page.locator("#review-warning-banner").is_visible()
    assert page.locator("#settings-panel").is_visible()
    assert "Male chest: Excluded" in page.locator("#settings-panel").inner_text()

    # Create synthetic images including an XSS-crafted filename
    img_a = tmp_path / "portrait_test.jpg"
    img_a.write_bytes(make_synthetic_image_bytes(720, 540, ".jpg", seed=21))
    img_xss = tmp_path / "<img src=x onerror=window.__xss=1>.png"
    img_xss.write_bytes(make_synthetic_image_bytes(600, 400, ".png", seed=22))

    # Upload via file input ("Add images") with a brief route pause to verify loading screen
    img_slow = tmp_path / "loading_check.jpg"
    img_slow.write_bytes(make_synthetic_image_bytes(480, 360, ".jpg", seed=23))

    def _slow_once(route):
        import time as _t
        _t.sleep(0.25)
        route.continue_()

    page.route("**/api/images", _slow_once, times=1)
    page.set_input_files("#file-input", [str(img_slow)])
    page.locator("#upload-loading-overlay").wait_for(state="visible", timeout=5000)
    assert "photos" in page.locator("#upload-count-text").inner_text() or "photo" in page.locator("#upload-count-text").inner_text()
    page.locator("#upload-loading-overlay").wait_for(state="hidden", timeout=10000)
    page.locator(".image-card").first.wait_for(state="visible", timeout=10000)
    page.locator(".image-card button", has_text="Remove").first.click()
    page.wait_for_function("() => document.querySelectorAll('.image-card').length === 0")

    # Upload main 2 images via file input ("Add images")
    page.set_input_files("#file-input", [str(img_a), str(img_xss)])

    # Gallery renders 2 cards, drop zone hides, and XSS did not execute
    page.locator(".image-card").nth(1).wait_for(state="visible", timeout=10000)
    assert page.locator(".image-card").count() == 2
    assert not page.locator("#drop-zone").is_visible()
    assert page.evaluate("window.__xss") is None

    # Per-card sensitivity slider affects ONLY card 1, leaving card 2 untouched
    card0_slider = page.locator(".image-card").nth(0).locator(".card-sensitivity-slider")
    card1_slider = page.locator(".image-card").nth(1).locator(".card-sensitivity-slider")
    initial_card1_val = card1_slider.input_value()
    card0_slider.fill("0")
    card0_slider.dispatch_event("change")
    page.wait_for_function(
        "() => document.querySelectorAll('.image-card')[0].querySelector('.badge-danger') !== null"
    )
    assert card1_slider.input_value() == initial_card1_val
    assert page.locator(".image-card").nth(1).locator(".badge-ok").is_visible()

    # Restore card 0 back to default 73% before modal check
    card0_slider.fill("73")
    card0_slider.dispatch_event("change")
    page.wait_for_function(
        "() => document.querySelectorAll('.image-card')[0].querySelector('.badge-ok') !== null"
    )

    # Toggle a setting directly on the page (uncheck pelvis safety net -> safety count updates)
    page.uncheck("#set-pelvis-safety")
    page.wait_for_function(
        "() => document.querySelectorAll('.image-card')[0].textContent.includes('+1 safety')"
    )
    page.check("#set-pelvis-safety")
    page.wait_for_function(
        "() => document.querySelectorAll('.image-card')[0].textContent.includes('+2 safety')"
    )

    # Reload page: gallery restores from /api/images
    page.reload()
    page.locator(".image-card").nth(1).wait_for(state="visible", timeout=10000)
    assert page.locator(".image-card").count() == 2

    # Open modal on first card and verify interactive region overlays & sidebar box list
    page.locator(".image-card .card-thumb-wrap").first.click()
    modal = page.locator("#review-modal")
    modal.wait_for(state="visible")
    assert "2 of 3 regions blurred" in page.locator("#region-count").inner_text()
    assert "safety net" in page.locator("#region-count").inner_text()
    assert page.locator("#modal-badges .badge-info").is_visible()
    assert page.locator("#region-overlay .region-box").count() >= 2
    assert page.locator("#modal-regions-sidebar").is_visible()
    assert page.locator("#regions-list .region-list-item").count() >= 2

    # Toggle blur frames OFF/ON via sidebar checkbox, header button, and 'B' key
    assert page.locator("#region-overlay").is_visible()
    assert page.locator("#btn-toggle-boxes").inner_text() == "Hide frames"
    page.uncheck("#chk-show-frames")
    assert not page.locator("#region-overlay").is_visible()
    assert page.locator("#btn-toggle-boxes").inner_text() == "Show frames"
    page.keyboard.press("b")
    assert page.locator("#region-overlay").is_visible()
    assert page.locator("#chk-show-frames").is_checked()
    assert page.locator("#btn-toggle-boxes").inner_text() == "Hide frames"

    # Uncheck first region in the sidebar -> blurred count drops from 2 to 1
    first_cb = page.locator("#regions-list .region-item-checkbox").first
    first_cb.uncheck()
    page.wait_for_function(
        "() => document.getElementById('region-count').textContent.includes('1 of 3 regions blurred')"
    )
    assert page.locator("#btn-sidebar-reset").is_visible()
    first_cb.check()
    page.wait_for_function(
        "() => document.getElementById('region-count').textContent.includes('2 of 3 regions blurred')"
    )

    # Create a manual box by dragging on the Blurred stage, nudge it, then delete it
    page.locator("#btn-sidebar-add-box").click()
    stage_box = page.locator("#modal-blurred-img").bounding_box()
    assert stage_box is not None
    page.mouse.move(stage_box["x"] + stage_box["width"] * 0.15, stage_box["y"] + stage_box["height"] * 0.15)
    page.mouse.down()
    page.mouse.move(stage_box["x"] + stage_box["width"] * 0.40, stage_box["y"] + stage_box["height"] * 0.40, steps=6)
    page.mouse.up()
    page.locator("#regions-list .region-list-item.kind-manual").wait_for(state="visible")
    assert "3 of 4 regions blurred" in page.locator("#region-count").inner_text()

    # Nudge the selected manual box right
    before_meta = page.locator("#regions-list .region-list-item.kind-manual .region-item-meta").inner_text()
    page.locator("#sidebar-nudge [data-nudge='right']").click()
    page.wait_for_function(
        "(prev) => { const el = document.querySelector('#regions-list .region-list-item.kind-manual .region-item-meta'); return el && el.textContent !== prev; }",
        arg=before_meta,
    )

    # Drag the selected region box on the photo to move it
    first_overlay_box = page.locator("#region-overlay .region-box").first.bounding_box()
    assert first_overlay_box is not None
    page.mouse.move(
        first_overlay_box["x"] + first_overlay_box["width"] * 0.5,
        first_overlay_box["y"] + first_overlay_box["height"] * 0.5,
    )
    page.mouse.down()
    page.mouse.move(
        first_overlay_box["x"] + first_overlay_box["width"] * 0.5 + 24,
        first_overlay_box["y"] + first_overlay_box["height"] * 0.5 + 16,
        steps=5,
    )
    page.mouse.up()
    assert page.locator("#btn-sidebar-reset").is_visible()

    # Delete manual box via sidebar delete button, delete first detected box, then reset
    page.locator("#regions-list .region-list-item.kind-manual .region-item-delete").click()
    page.wait_for_function(
        "() => document.querySelectorAll('#regions-list .region-list-item.kind-manual').length === 0"
    )
    page.locator("#regions-list .region-list-item .region-item-delete").first.click()
    page.wait_for_function(
        "() => document.getElementById('region-count').textContent.includes('1 of 2 regions blurred')"
    )
    assert page.locator("#btn-sidebar-reset").is_visible()
    page.locator("#btn-sidebar-reset").click()
    page.wait_for_function(
        "() => document.getElementById('region-count').textContent.includes('2 of 3 regions blurred')"
    )

    # Toggle view mode with 'V' key: side-by-side -> slider -> side-by-side
    assert page.locator("#view-side-container").is_visible()
    page.keyboard.press("v")
    assert page.locator("#view-slider-container").is_visible()
    page.keyboard.press("v")
    assert page.locator("#view-side-container").is_visible()

    # Adjust sensitivity slider to 100% (threshold 0.05 -> 3 of 3 regions) and commit ('change')
    slider = page.locator("#sensitivity-slider")
    slider.fill("100")
    slider.dispatch_event("change")
    page.wait_for_function(
        "() => document.getElementById('region-count').textContent.includes('3 of 3 regions blurred')"
    )

    # Export per-photo diagnostic JSON from modal
    with page.expect_download() as dl_info:
        page.locator("#btn-modal-export-json").click()
    dl = dl_info.value
    assert dl.suggested_filename.endswith("_report.json")
    rep_path = tmp_path / dl.suggested_filename
    dl.save_as(rep_path)
    rep_data = json.loads(rep_path.read_text(encoding="utf-8"))
    assert "parameters" in rep_data and "assessment" in rep_data and "diagnostics" in rep_data
    assert len(rep_data["diagnostics"]["candidates"]) == 3

    # Navigate next/prev with arrow keys
    page.keyboard.press("ArrowRight")
    assert "2 / 2" in page.locator("#modal-counter").inner_text()
    page.keyboard.press("ArrowLeft")
    assert "1 / 2" in page.locator("#modal-counter").inner_text()

    # Set output folder and save via 'S' shortcut
    out_dir = tmp_path / "exported"
    page.keyboard.press("Escape")
    modal.wait_for(state="hidden")

    page.fill("#output-dir-input", str(out_dir))
    page.locator(".image-card .card-thumb-wrap").first.click()
    modal.wait_for(state="visible")
    page.keyboard.press("s")

    toast = page.locator(".toast", has_text="Saved portrait_test_blurred.jpg")
    toast.wait_for(state="visible", timeout=5000)
    assert toast.locator("button", has_text="Open folder").is_visible()
    assert (out_dir / "portrait_test_blurred.jpg").is_file()
    assert (out_dir / "portrait_test_blurred.json").is_file()

    # Close modal with Escape, export all JSON, and test Save All
    page.keyboard.press("Escape")
    modal.wait_for(state="hidden")
    with page.expect_download() as dl_all_info:
        page.locator("#btn-export-all-json").click()
    dl_all = dl_all_info.value
    assert dl_all.suggested_filename == "blurstudio_reports.json"
    all_path = tmp_path / "all_reports.json"
    dl_all.save_as(all_path)
    all_data = json.loads(all_path.read_text(encoding="utf-8"))
    assert all_data["count"] == 2
    page.locator("#btn-save-all").click()
    page.locator(".toast", has_text="Saved 2 blurred photos").wait_for(state="visible", timeout=5000)
    assert len(list(out_dir.glob("*_blurred*.jpg"))) == 3

    assert not console_errors, f"Console errors: {console_errors}"
    assert not page_errors, f"Page errors: {page_errors}"
