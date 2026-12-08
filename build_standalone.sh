#!/usr/bin/env bash
# ==============================================================================
# Build script for Blur Studio standalone macOS application (.app + release ZIP)
# ==============================================================================

set -euo pipefail
cd "$(dirname "$0")"

ZIP_PATH="${ZIP_PATH:-$HOME/Documents/BlurStudio.zip}"

echo "================================================================="
echo "   Building Standalone Blur Studio App Package (PyInstaller) "
echo "================================================================="

if [ ! -x ".venv/bin/python" ]; then
    if ! command -v python3 &> /dev/null; then
        echo "Error: python3 is not installed in this environment."
        exit 1
    fi
    echo "Creating virtual environment (.venv)..."
    python3 -m venv .venv
fi
PY=".venv/bin/python"

REQ_HASH=$(cat requirements.txt requirements-build.txt | shasum -a 256 | cut -d' ' -f1)
if [ "$(cat .venv/.requirements-build.sha 2>/dev/null || true)" != "$REQ_HASH" ] || \
   ! "$PY" -c "import cv2, numpy, PIL, PyInstaller" &>/dev/null; then
    echo "Installing pinned runtime & build dependencies..."
    "$PY" -m pip install -q --force-reinstall --no-deps -r requirements.txt
    "$PY" -m pip install -q -r requirements.txt -r requirements-build.txt
    echo "$REQ_HASH" > .venv/.requirements-build.sha
fi

bash tools/fetch_model.sh
if [ ! -f "models/320n.onnx" ]; then
    echo "Error: models/320n.onnx is missing."
    exit 1
fi
if [ ! -f "models/yolov8n-pose.onnx" ]; then
    echo "Error: models/yolov8n-pose.onnx is missing."
    exit 1
fi
if [ ! -f "models/yolov8n-seg.onnx" ]; then
    echo "Error: models/yolov8n-seg.onnx is missing."
    exit 1
fi

EXTRA_MODELS=()
if [ -f "models/640m.onnx" ] && [ -s "models/640m.onnx" ]; then
    EXTRA_MODELS=(--add-data "models/640m.onnx:models")
fi

MIN_MACOS=$("$PY" -c "from config import MIN_MACOS; print(MIN_MACOS)")

ICON_ARGS=()
if [ -f "web/assets/BlurStudio.icns" ]; then
    ICON_ARGS=(--icon "web/assets/BlurStudio.icns")
fi

echo "Compiling BlurStudio.app..."
"$PY" -m PyInstaller \
    --name "BlurStudio" \
    "${ICON_ARGS[@]}" \
    --windowed \
    --clean \
    --noconfirm \
    --add-data "web:web" \
    --add-data "models/320n.onnx:models" \
    --add-data "models/yolov8n-pose.onnx:models" \
    --add-data "models/yolov8n-seg.onnx:models" \
    ${EXTRA_MODELS[@]+"${EXTRA_MODELS[@]}"} \
    --hidden-import "cv2" \
    --hidden-import "numpy" \
    --hidden-import "PIL.Image" \
    --hidden-import "PIL.ImageOps" \
    --hidden-import "config" \
    --hidden-import "detector" \
    --hidden-import "geometry" \
    --hidden-import "blur" \
    --hidden-import "media" \
    --hidden-import "service" \
    --osx-bundle-identifier "com.blurstudio.app" \
    main.py

APP="dist/BlurStudio.app"
"$PY" tools/check_min_macos.py "$APP"
/usr/libexec/PlistBuddy -c "Delete :LSMinimumSystemVersion" "$APP/Contents/Info.plist" 2>/dev/null || true
/usr/libexec/PlistBuddy -c "Add :LSMinimumSystemVersion string $MIN_MACOS" "$APP/Contents/Info.plist"
codesign --force --sign - "$APP"
codesign --verify --deep --strict "$APP"

echo "Updating './BlurStudio.app'..."
rm -rf "BlurStudio.app"
cp -R "$APP" "BlurStudio.app"

echo "Creating release ZIP archive at $ZIP_PATH..."
STAGE_ZIP="$(mktemp -d)"
trap 'rm -rf "$STAGE_ZIP"' EXIT
cp -R "BlurStudio.app" "$STAGE_ZIP/"
cp "Uruchom_BlurStudio.command" "$STAGE_ZIP/"
chmod +x "$STAGE_ZIP/Uruchom_BlurStudio.command"
if [ -f "README.md" ]; then
    cp "README.md" "$STAGE_ZIP/"
fi

rm -f "$ZIP_PATH"
(cd "$STAGE_ZIP" && zip -r -y -q "$ZIP_PATH" .)

rm -rf build dist

echo ""
echo "================================================================="
echo "   Build completed successfully!"
echo "   1. Standalone app: ./BlurStudio.app"
echo "   2. Release ZIP:    $ZIP_PATH"
echo "================================================================="
