#!/usr/bin/env bash
# Blur Studio — test runner (unit + API + E2E Playwright)
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -x ".venv/bin/python" ]; then
    echo "Creating virtual environment (.venv)..."
    python3 -m venv .venv
fi

REQ_HASH=$(cat requirements.txt requirements-dev.txt | shasum -a 256 | cut -d' ' -f1)
if [ "$(cat .venv/.requirements-dev.sha 2>/dev/null || true)" != "$REQ_HASH" ] || \
   ! ./.venv/bin/python -c "import pytest, playwright, cv2" &>/dev/null; then
    echo "Installing pinned test dependencies..."
    ./.venv/bin/pip install -q --force-reinstall --no-deps -r requirements.txt
    ./.venv/bin/pip install -q -r requirements.txt -r requirements-dev.txt
    echo "$REQ_HASH" > .venv/.requirements-dev.sha
fi

if ! ./.venv/bin/python -c "
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    import os, sys; sys.exit(0 if os.path.exists(p.chromium.executable_path) else 1)
" &>/dev/null; then
    echo "Downloading Chromium for Playwright..."
    ./.venv/bin/python -m playwright install chromium
fi

exec ./.venv/bin/python -m pytest --browser chromium --tracing retain-on-failure \
    --screenshot only-on-failure --output test-results "$@"
