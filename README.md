# Blur Studio (V1)

> **Created using Google Gemini. Internal version until verified by a human.**

Local, offline desktop web application for automated privacy blurring of sensitive regions in photos. Built with Python (`ThreadingHTTPServer` on `127.0.0.1`), OpenCV DNN (`NudeNet 320n`), Pillow, and a framework-free browser UI (HTML + CSS + ES modules).

## Features (V1 Scope)
- **Offline multi-image import**: Drag & drop or **Add images** (`JPG`, `PNG`, `WebP`, `TIFF`, `BMP`), processed 100% locally.
- **Selectable NudeNet model & quality modes**:
  - `NudeNet 320n · High Quality (+ Person Crops)` *(default)*: runs `320n.onnx` on full image + horizontal mirror TTA + 4 overlapping 2×2 tiles + zoomed two-stage person crops around every detected person.
  - `NudeNet 320n · Fast`: skips zoomed person crops for faster batches.
  - `NudeNet 640m · High Accuracy`: automatically enabled when `models/640m.onnx` is present or loaded via the **Load 640m.onnx** button in **Parameters**.
- **Pose safety net, limb filter & silhouette segmentation**:
  - `yolov8n-pose.onnx` (COCO-17 via `cv2.dnn`): drives pelvis safety-net ellipses (extending forward along profile facing direction), both-breasts chest span, male-chest suppression, and anatomical limb false-positive filtering (`arms / elbows / knees`).
  - `yolov8n-seg.onnx` (`cv2.dnn`): clips automatic blur regions to detected person silhouettes so background/adjacent areas stay clean.
- **Interactive region editing in review modal**:
  - Click any detected/safety box directly on the **Blurred** preview to ignore/restore it (e.g., an unwanted arm/elbow hit), or toggle **+ Add box** to drag-draw manual blur rectangles.
- **Strong smooth privacy blur**: Reduces and applies proportional Gaussian smoothing (matching ~1–2% interior gradient of manual reference blurs), exporting full-resolution JPEG (`quality=95`, 4:4:4 subsampling) with ICC profile preserved and EXIF/GPS stripped.
- **Full-screen review modal**: **Side-by-side** (`Original` | `Blurred`) and interactive **Compare slider** modes, keyboard navigation (`←`/`→`, `Esc`, `V` view toggle, `S` save).
- **Per-photo sensitivity slider**: Server caches all candidates `≥ 0.05`; slider maps `0–100%` (inverted to threshold `0.60–0.05`, default `0.20` / `73%`) and recalculates blur on release, displaying `N of M regions blurred`.
- **Safe batch & single export**: Native macOS folder picker, writes `<name>_blurred.jpg` without overwriting existing files (`_2`, `_3`, …), with **Open folder** toast action.
- **Visual safety cues**: Red badge on photos with `0` detections, amber `Check` badge for detections `< 0.45`, and a persistent reminder banner that every result must be reviewed by a human.

Out-of-scope features (blur profiles, manual box editing, mask export, water reflections, review queues, audit log, video/tracking) are documented in [docs/ROADMAP.md](docs/ROADMAP.md).

## Quick Start

```bash
# Run locally (creates .venv, installs pinned deps, fetches 320n.onnx, opens browser)
./run.sh

# Run full pytest suite (unit + API/security + Playwright E2E)
./run_tests.sh

# Build standalone Apple Silicon .app + release ZIP (ZIP_PATH configurable)
./build_standalone.sh
```

## Architecture

- `main.py` — HTTP server (`127.0.0.1`, port `5071` with free-port search), `Host`/`Origin`/CSRF token checks, CSP, path traversal protection, native folder picker.
- `service.py` — Session lifecycle, temporary workspace cleaned on exit, candidate caching, sensitivity filtering, full-resolution export.
- `detector.py` — NudeNet (`320n` / optional `640m`, multi-label, per-class NMS, TTA flip, 2×2 tiling, two-stage person crops) + `YOLOv8n-pose` + `YOLOv8n-seg` via `cv2.dnn`.
- `geometry.py` — Person-to-detection assignment, male-chest & limb false-positive filters, pelvis safety-net ellipse, and both-breasts chest span.
- `blur.py` — Smooth proportional privacy blur, feathered box/ellipse compositing, and silhouette mask clipping.
- `media.py` — Image decoding with upright EXIF orientation, ICC extraction, EXIF/GPS stripping, JPEG encoding, collision-free output naming.
- `config.py` — Pinned thresholds, limits, and frozen PyInstaller path resolution.
- `web/` — Static UI (`index.html`, `css/style.css`, `js/main.js`, `js/modal.js`, `js/api.js`, `favicon.svg`, offline fonts).

## Limitations & Measured Recall

Automated detection is **an assistive aid, not a guarantee**:
- **Empirical benchmark** (32 local reference originals, 29 with hand-blurred counterparts containing 59 hand-blurred regions):
  - Photos with `0` detections at default threshold (`0.20`): **4 / 32** total originals (**3 / 29** hand-blurred photos).
  - Hand-blurred photos with `≥ 1` detection at `0.20`: **26 / 29** (`89.7%`).
  - Region-level recall vs. hand-blurred regions:
    - NudeNet `320n` (multi-label + TTA) alone @ `0.20`: **32 / 59 (`54.2%`)**.
    - With pose safety net (pelvis ellipse + both-breasts span): **40 / 59 (`67.8%`)** at `0.20`, **53 / 59 (`89.8%`)** at `0.05`.
    - `320n_hq` (two-stage person crops + limb filter + pose safety net + silhouette seg, 73 diff regions `>15` px): **64 / 73 (`87.7%`)** at default `0.20` (avg `0.82 s/photo`), **67 / 73 (`91.8%`)** at `0.05`.
- **Known blind spots**: Small/distant regions, partial occlusions, unusual camera angles, **water/mirror reflections**, **video**, and **temporal object tracking** are not supported in V1. Every image must be visually inspected before distribution.

## Compliance & Legal Notes (Internal)

Before any production use or external distribution, complete internal sign-offs:
- **Technology Intake**: Required prior to production deployment.
- **Privacy Legal**: Review handling of talent imagery and safeguards around minors.
- **IP Legal**: NudeNet `320n.onnx` (`nudenet==3.4.2`) and `yolov8n-pose.onnx` / `yolov8n-seg.onnx` weights carry an **AGPL-3.0** license; future extensions (e.g., SAM or cloud APIs) also require separate license review.
- **Internal Status**: This build is for internal evaluation until verified by a human reviewer.
