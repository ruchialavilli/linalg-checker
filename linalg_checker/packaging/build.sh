#!/usr/bin/env bash
# Builds the DS3000 Linear Algebra Checker into a real, double-clickable,
# Dock-pinnable macOS .app using PyInstaller. Run from linalg_checker/:
#   packaging/build.sh
set -euo pipefail

cd "$(dirname "$0")/.."  # linalg_checker/

if [ ! -d .venv ]; then
  echo "No .venv found — create one first, e.g.:"
  echo "  python3 -m venv .venv && .venv/bin/pip install -r requirements.txt pyinstaller"
  exit 1
fi

.venv/bin/pyinstaller \
  --windowed \
  --name "DS3000 Linalg Checker" \
  --icon "packaging/icon.icns" \
  --add-data "../main.py:." \
  --add-data "../rref.py:." \
  --add-data "frontend:frontend" \
  --noconfirm \
  run.py

echo
echo "Built: dist/DS3000 Linalg Checker.app"
echo "Drag it into /Applications (or leave it here) and pin it to the Dock."
