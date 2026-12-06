#!/usr/bin/env bash
# Blur Studio — local setup and launcher
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -x ".venv/bin/python" ]; then
    echo "Creating virtual environment (.venv)..."
    python3 -m venv .venv
fi

REQ_HASH=$(shasum -a 256 requirements.txt | cut -d' ' -f1)
if [ "$(cat .venv/.requirements.sha 2>/dev/null || true)" != "$REQ_HASH" ] || \
   ! ./.venv/bin/python -c "import cv2, numpy, PIL" &>/dev/null; then
    echo "Installing pinned dependencies..."
    ./.venv/bin/pip install -q --force-reinstall --no-deps -r requirements.txt
    ./.venv/bin/pip install -q -r requirements.txt
    echo "$REQ_HASH" > .venv/.requirements.sha
fi

bash tools/fetch_model.sh

exec ./.venv/bin/python main.py "$@"
