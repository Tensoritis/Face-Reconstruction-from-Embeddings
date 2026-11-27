#!/usr/bin/env bash
# Linux / macOS setup for scripts/reconstruct.py. dlib builds from source: needs cmake and a C++ compiler.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[[ -d .venv-infer ]] || python3.12 -m venv .venv-infer
.venv-infer/bin/python -m pip install --upgrade pip
.venv-infer/bin/python -m pip install -r requirements-inference.txt
echo "Ready. Try: .venv-infer/bin/python scripts/reconstruct.py path/to/photo.jpg"
