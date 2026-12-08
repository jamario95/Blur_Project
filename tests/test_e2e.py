"""End-to-end Playwright browser tests for Blur Studio UI."""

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

    # Upload via file input ("Add images")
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

    # Open modal on first card and verify interactive region overlays
    page.locator(".image-card .card-thumb-wrap").first.click()
    modal = page.locator("#review-modal")
    modal.wait_for(state="visible")
    assert "2 of 3 regions blurred" in page.locator("#region-count").inner_text()
    assert "safety net" in page.locator("#region-count").inner_text()
    assert page.locator("#modal-badges .badge-info").is_visible()
    assert page.locator("#region-overlay .region-box").count() >= 2

    # Click first detected region box to ignore it -> blurred count drops from 2 to 1
    page.locator("#region-overlay .region-box").first.click()
    page.wait_for_function(
        "() => document.getElementById('region-count').textContent.includes('1 of 3 regions blurred')"
    )
    assert page.locator("#btn-reset-regions").is_visible()
    page.locator("#btn-reset-regions").click()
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

    # Close modal with Escape and test Save All
    page.keyboard.press("Escape")
    modal.wait_for(state="hidden")
    page.locator("#btn-save-all").click()
    page.locator(".toast", has_text="Saved 2 blurred photos").wait_for(state="visible", timeout=5000)
    assert len(list(out_dir.glob("*_blurred*.jpg"))) == 3

    assert not console_errors, f"Console errors: {console_errors}"
    assert not page_errors, f"Page errors: {page_errors}"
