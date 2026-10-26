#!/usr/bin/env bash
# Start the development server; setup and tests are in scripts/.
set -euo pipefail
project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
runtime_dir=${AUTOCAPTION_RUNTIME_DIR:-"$(dirname -- "$project_dir")/runtime"}
comfy_dir=${COMFYUI_PATH:-"$runtime_dir/ComfyUI"}
python_bin=${AUTOCAPTION_PYTHON_BIN:-"${AUTOCAPTION_VENV:-$runtime_dir/venv}/bin/python"}
cd "$comfy_dir"
exec "$python_bin" main.py --cpu --listen 127.0.0.1 --port "${COMFYUI_PORT:-8189}" "$@"
