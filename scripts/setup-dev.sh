#!/usr/bin/env bash
# Clone a real parent framework and install CPU-only development dependencies.
set -euo pipefail

project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
runtime_dir=${AUTOCAPTION_RUNTIME_DIR:-"$(dirname -- "$project_dir")/runtime"}
comfy_dir=${COMFYUI_PATH:-"$runtime_dir/ComfyUI"}
venv_dir=${AUTOCAPTION_VENV:-"$runtime_dir/venv"}
comfy_ref=${COMFYUI_REF:-v0.42.1}
export UV_CACHE_DIR=${UV_CACHE_DIR:-"$runtime_dir/uv-cache"}

command -v uv >/dev/null || { echo 'Install uv: https://docs.astral.sh/uv/getting-started/installation/' >&2; exit 1; }
mkdir -p "$runtime_dir"
if [[ ! -e "$comfy_dir/.git" ]]; then
    [[ ! -e "$comfy_dir" ]] || { echo "Refusing to replace $comfy_dir" >&2; exit 1; }
    # Fetching the requested revision also supports exact commits on fresh setups.
    git init -q "$comfy_dir"
    git -C "$comfy_dir" remote add origin https://github.com/Comfy-Org/ComfyUI.git
fi
current_ref=$(git -C "$comfy_dir" rev-parse --verify HEAD 2>/dev/null || true)
target_ref=$(git -C "$comfy_dir" rev-parse --verify "$comfy_ref^{commit}" 2>/dev/null || true)
if [[ -z "$target_ref" || "$current_ref" != "$target_ref" ]]; then
    [[ -z "$(git -C "$comfy_dir" status --porcelain)" ]] || { echo 'ComfyUI has local edits; refusing to change its revision.' >&2; exit 1; }
    git -C "$comfy_dir" fetch --depth 1 '--refmap=refs/tags/*:refs/tags/*' origin "$comfy_ref"
    git -C "$comfy_dir" checkout --detach FETCH_HEAD
fi
if [[ ! -x "$venv_dir/bin/python" ]]; then
    uv venv --python "${AUTOCAPTION_PYTHON:-3.12}" "$venv_dir"
fi
uv pip install --python "$venv_dir/bin/python" --torch-backend cpu \
    -r "$comfy_dir/requirements.txt" -r "$project_dir/pyproject.toml" \
    --extra legacy --group "$project_dir/pyproject.toml:dev"

node_link="$comfy_dir/custom_nodes/ComfyUI-AutoCaption"
if [[ -e "$node_link" || -L "$node_link" ]]; then
    [[ "$(realpath "$node_link")" == "$project_dir" ]] || { echo "Refusing to replace $node_link" >&2; exit 1; }
else
    ln -s "$project_dir" "$node_link"
fi
uv pip check --python "$venv_dir/bin/python"
"$venv_dir/bin/python" -c 'import torch; assert torch.version.cuda is None, "Development requires CPU-only torch"; print("CPU environment ready:", torch.__version__)'
git -C "$comfy_dir" log -1 --format='ComfyUI: %h %s'
