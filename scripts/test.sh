#!/usr/bin/env bash
# Run deterministic tests against the real ComfyUI API without model inference.
set -euo pipefail
project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
runtime_dir=${AUTOCAPTION_RUNTIME_DIR:-"$(dirname -- "$project_dir")/runtime"}
export COMFYUI_PATH=${COMFYUI_PATH:-"$runtime_dir/ComfyUI"}
python_bin=${AUTOCAPTION_PYTHON_BIN:-"${AUTOCAPTION_VENV:-$runtime_dir/venv}/bin/python"}
cd "$project_dir"
"$python_bin" - <<'PY'
import os
import sys

expected = os.environ.get("AUTOCAPTION_PYTHON")
actual = f"{sys.version_info.major}.{sys.version_info.minor}"
if expected and expected != actual:
    sys.exit(f"Requested Python {expected}, but the test environment uses {actual}. Select a matching AUTOCAPTION_VENV.")
print(f"Testing with Python {sys.version.split()[0]}: {sys.executable}", flush=True)
PY
"$python_bin" -m pytest "$@"
"$python_bin" -m ruff check .
if compgen -G 'tests/*.mjs' >/dev/null; then
    node --test tests/*.mjs
fi
"$python_bin" scripts/smoke_comfy.py
