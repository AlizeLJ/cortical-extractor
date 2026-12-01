#!/bin/bash
# Double-click this file (Finder) to open Cortical Extractor in your web browser.
# The first time, it installs the Python libraries in the .venv folder (a few minutes).
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  echo "First-time installation…"
  python3 -m venv .venv || { echo "Python 3 is required: https://www.python.org/downloads/"; read; exit 1; }
  .venv/bin/pip install -q --upgrade pip
  .venv/bin/pip install -q -r requirements.txt || { echo "Installation failed."; read; exit 1; }
fi
.venv/bin/shiny run --port 8765 --launch-browser app.py
