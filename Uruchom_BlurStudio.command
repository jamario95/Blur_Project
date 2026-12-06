#!/usr/bin/env bash
# ==============================================================================
# Blur Studio — macOS Launcher
# Clears quarantine flags, repairs permissions, and launches the application
# ==============================================================================

cd "$(dirname "$0")"

echo "=================================================="
echo "   Starting Blur Studio (macOS)..."
echo "=================================================="

xattr -cr . 2>/dev/null || true
xattr -cr "BlurStudio.app" 2>/dev/null || true
chmod +x "BlurStudio.app/Contents/MacOS/BlurStudio" 2>/dev/null || true
chmod +x "./Uruchom_BlurStudio.command" 2>/dev/null || true

ARCH=$(uname -m)
echo "• CPU Architecture: $ARCH"

if [ "$ARCH" = "arm64" ] && [ -d "BlurStudio.app" ]; then
    echo "• Launching BlurStudio.app..."
    open "BlurStudio.app"
    exit 0
fi

echo "• Launching Python interpreter..."
if [ -f ".venv/bin/python" ] && ./.venv/bin/python -c "import cv2, numpy, PIL" &>/dev/null; then
    exec ./.venv/bin/python main.py
elif command -v python3 &>/dev/null; then
    exec python3 main.py
else
    osascript -e 'display alert "Environment Required" message "BlurStudio.app is built for Apple Silicon (M1/M2/M3/M4). On Intel Macs, please install Python 3 and run ./run.sh." as critical'
    exit 1
fi
