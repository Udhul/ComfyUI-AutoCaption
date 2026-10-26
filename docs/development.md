# Development

Run from the repository:

```sh
scripts/setup-dev.sh
scripts/test.sh
```

`setup-dev.sh` uses uv to clone **ComfyUI v0.42.1** into
`../runtime/ComfyUI`, create `../runtime/venv`, install CPU PyTorch, framework
requirements, this package's dependencies, the optional legacy SDK, and test
utilities. It links this repository into `ComfyUI/custom_nodes`. Repeated setup
is safe; occupied paths or framework edits are not replaced. It downloads no
model weights and performs no inference.

Overrides: `AUTOCAPTION_RUNTIME_DIR`, `COMFYUI_PATH`, `COMFYUI_REF`,
`AUTOCAPTION_VENV`, `AUTOCAPTION_PYTHON` (default 3.12), and
`AUTOCAPTION_PYTHON_BIN` for tests. To test a newer framework, set
`COMFYUI_REF` to its tag or commit and rerun setup. Keep the tested baseline
explicit when updating it. A normal user installation keeps its existing
GPU-capable ComfyUI environment; this script is for development.

## Cloud startup

Use `/workspace/ComfyUI-AutoCaption/scripts/setup-dev.sh` as the environment's
setup command. The existing `/workspace/runtime/install.sh` delegates to it, so
the current hook uses the versioned setup on subsequent runs. This repository
cannot change a managed cloud service's saved configuration through Python or
shell commands; if a new environment does not use that hook, configure the setup
command in its environment settings.

## Verification

`test.sh` runs pytest against the **real ComfyUI API**, Ruff, JavaScript tests,
and an isolated CPU ComfyUI server. The HTTP smoke workflow proves registration,
validation, text/image batching, discovery, shared parameter JSON, and repeated
LM Studio load/generate/unload with the same cached model connection, structured
requests, empty dataset pages, mixed image sizes, and source-file cache invalidation. All model
responses come from loopback fixtures. No hosted account or inference is needed.

Provider tests cover documented payload/response shapes, capability omissions,
authentication, error sanitization, timeout/no-replay behavior, and exact instance
selection. Other tests cover dataset containment/alignment, image formats,
legacy behavior, parser geometry, cache semantics, cancellation, and cleanup.
Generated artifacts and logs belong in ignored `work/`.

To launch the development UI manually: `./test-with-comfy.sh`. That starts CPU
ComfyUI on port 8189 and does not itself queue a workflow.

Actual GPU release, model quality, server-side cancellation, and every provider's
model-specific parameter combinations require validation on the intended
inference server. Fixtures establish protocol and integration behavior, not a
claim that live inference was tested.

Framework sources:
[ComfyUI V3 migration](https://docs.comfy.org/custom-nodes/v3_migration),
[list processing](https://docs.comfy.org/custom-nodes/backend/lists),
[ComfyUI source](https://github.com/Comfy-Org/ComfyUI).
