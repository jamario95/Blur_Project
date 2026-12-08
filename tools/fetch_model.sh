#!/usr/bin/env bash
# Fetch NudeNet 320n.onnx (nudenet==3.4.2) and lightweight YOLOv8n-pose.onnx without keeping
# onnxruntime, PyTorch, or Ultralytics in the app's runtime environment.
set -euo pipefail

cd "$(dirname "$0")/.."
DEST_DIR="${1:-models}"
NUDE_FILE="$DEST_DIR/320n.onnx"
NUDE_640_FILE="$DEST_DIR/640m.onnx"
POSE_FILE="$DEST_DIR/yolov8n-pose.onnx"
SEG_FILE="$DEST_DIR/yolov8n-seg.onnx"

mkdir -p "$DEST_DIR"

PIP_BIN="pip3"
if [ -x ".venv/bin/pip" ]; then
    PIP_BIN=".venv/bin/pip"
fi

PY_BIN="python3"
if [ -x ".venv/bin/python" ]; then
    PY_BIN=".venv/bin/python"
fi

if [ -f "$NUDE_FILE" ] && [ -s "$NUDE_FILE" ]; then
    echo "Model already present: $NUDE_FILE"
else
    TMP_DIR="$(mktemp -d)"
    echo "Downloading nudenet==3.4.2 wheel..."
    "$PIP_BIN" download --no-deps --only-binary=:all: --dest "$TMP_DIR" "nudenet==3.4.2" >/dev/null

    WHEEL_PATH="$(find "$TMP_DIR" -maxdepth 1 -name 'nudenet-3.4.2-*.whl' | head -n 1)"
    if [ -z "$WHEEL_PATH" ]; then
        rm -rf "$TMP_DIR"
        echo "Error: failed to download nudenet==3.4.2 wheel" >&2
        exit 1
    fi

    "$PY_BIN" - "$WHEEL_PATH" "$NUDE_FILE" <<'PY'
import sys, zipfile
from pathlib import Path

wheel_path, dest_file = sys.argv[1], Path(sys.argv[2])
with zipfile.ZipFile(wheel_path, "r") as zf:
    target = next((n for n in zf.namelist() if n.endswith("nudenet/320n.onnx")), None)
    if not target:
        raise SystemExit("nudenet/320n.onnx not found inside wheel")
    dest_file.write_bytes(zf.read(target))
print(f"Extracted {target} -> {dest_file} ({dest_file.stat().st_size} bytes)")
PY
    rm -rf "$TMP_DIR"
fi

if [ -f "$POSE_FILE" ] && [ -s "$POSE_FILE" ] && [ -f "$SEG_FILE" ] && [ -s "$SEG_FILE" ]; then
    echo "Models already present: $POSE_FILE, $SEG_FILE"
else
    TMP_POSE="$(mktemp -d)"
    trap 'rm -rf "$TMP_POSE"' EXIT
    echo "Exporting lightweight yolov8n-pose.onnx and yolov8n-seg.onnx in temporary environment..."
    "$PY_BIN" -m venv "$TMP_POSE/venv"
    "$TMP_POSE/venv/bin/pip" install -q ultralytics onnx
    (
        cd "$TMP_POSE"
        if [ ! -f "$POSE_FILE" ] || [ ! -s "$POSE_FILE" ]; then
            "$TMP_POSE/venv/bin/python" -c "from ultralytics import YOLO; YOLO('yolov8n-pose.pt').export(format='onnx', imgsz=640, simplify=False)"
        fi
        if [ ! -f "$SEG_FILE" ] || [ ! -s "$SEG_FILE" ]; then
            "$TMP_POSE/venv/bin/python" -c "from ultralytics import YOLO; YOLO('yolov8n-seg.pt').export(format='onnx', imgsz=640, simplify=False)"
        fi
    )
    if [ -f "$TMP_POSE/yolov8n-pose.onnx" ]; then
        mv "$TMP_POSE/yolov8n-pose.onnx" "$POSE_FILE"
        echo "Exported -> $POSE_FILE ($(stat -f%z "$POSE_FILE") bytes)"
    fi
    if [ -f "$TMP_POSE/yolov8n-seg.onnx" ]; then
        mv "$TMP_POSE/yolov8n-seg.onnx" "$SEG_FILE"
        echo "Exported -> $SEG_FILE ($(stat -f%z "$SEG_FILE") bytes)"
    fi
fi

if [ -f "$NUDE_640_FILE" ] && [ -s "$NUDE_640_FILE" ]; then
    echo "Model already present: $NUDE_640_FILE"
else
    echo "Attempting to download optional 640m.onnx..."
    if command -v curl >/dev/null 2>&1; then
        curl -fSL -m 120 -o "$NUDE_640_FILE" "https://huggingface.co/zhangsongbo365/nudenet_onnx/resolve/main/640m.onnx" \
            || curl -fSL -m 120 -o "$NUDE_640_FILE" "https://huggingface.co/spaces/xxparthparekhxx/NudeNet-FastAPI/resolve/main/640m.onnx" \
            || { rm -f "$NUDE_640_FILE"; echo "Warning: could not fetch 640m.onnx (optional)."; }
    fi
fi
