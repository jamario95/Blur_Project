#!/usr/bin/env bash
# Fetch NudeNet 320n.onnx (nudenet==3.4.2) from PyPI wheel without installing onnxruntime.
set -euo pipefail

cd "$(dirname "$0")/.."
DEST_DIR="${1:-models}"
DEST_FILE="$DEST_DIR/320n.onnx"

if [ -f "$DEST_FILE" ] && [ -s "$DEST_FILE" ]; then
    echo "Model already present: $DEST_FILE"
    exit 0
fi

mkdir -p "$DEST_DIR"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

PIP_BIN="pip3"
if [ -x ".venv/bin/pip" ]; then
    PIP_BIN=".venv/bin/pip"
fi

echo "Downloading nudenet==3.4.2 wheel..."
"$PIP_BIN" download --no-deps --only-binary=:all: --dest "$TMP_DIR" "nudenet==3.4.2" >/dev/null

WHEEL_PATH="$(find "$TMP_DIR" -maxdepth 1 -name 'nudenet-3.4.2-*.whl' | head -n 1)"
if [ -z "$WHEEL_PATH" ]; then
    echo "Error: failed to download nudenet==3.4.2 wheel" >&2
    exit 1
fi

PY_BIN="python3"
if [ -x ".venv/bin/python" ]; then
    PY_BIN=".venv/bin/python"
fi

"$PY_BIN" - "$WHEEL_PATH" "$DEST_FILE" <<'PY'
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
