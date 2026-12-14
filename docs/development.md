# Development

Run from the repository:

```sh
scripts/setup-dev.sh
scripts/test.sh
```

`setup-dev.sh` fetches **ComfyUI v0.42.1** into
`../runtime/ComfyUI`, then uses uv to create `../runtime/venv` and install CPU PyTorch, framework
requirements, this package's dependencies, the optional legacy SDK, and test
utilities. It links this repository into `ComfyUI/custom_nodes`. Repeated setup
is safe; occupied paths or framework edits are not replaced. It downloads no
model weights and performs no inference.

Overrides: `AUTOCAPTION_RUNTIME_DIR`, `COMFYUI_PATH`, `COMFYUI_REF`,
`AUTOCAPTION_VENV`, `AUTOCAPTION_PYTHON` (default 3.12), and
`AUTOCAPTION_PYTHON_BIN` for tests. `AUTOCAPTION_PYTHON` is a major.minor version;
the test runner rejects an existing environment using a different version. Use a
separate `AUTOCAPTION_VENV` when changing Python versions. To test a newer framework, set
`COMFYUI_REF` to its tag or exact commit, for a fresh checkout or an existing
environment, and rerun setup. Keep the tested baseline
explicit when updating it. A normal user installation keeps its existing
GPU-capable ComfyUI environment; this script is for development.

Keep the HTTP-client minimum versions in `pyproject.toml` and `requirements.txt`
aligned with patched releases. The current floors include fixes for aiohttp's
[response parser](https://github.com/aio-libs/aiohttp/security/advisories/GHSA-cq5v-8q36-5273)
and [connection cleanup](https://github.com/aio-libs/aiohttp/security/advisories/GHSA-6cjc-53gc-5rqm),
and Requests' [credential handling](https://github.com/psf/requests/security/advisories/GHSA-9hjg-9r4m-mvj7).
These dependencies support the package's Python 3.10 minimum.

## Verification

`test.sh` runs pytest with real ComfyUI, Ruff, JavaScript checks and an isolated
offline CPU server. Loopback fixtures exercise discovery, queue execution,
list scheduling, empty branches and model cleanup. Keep generated files under
ignored `work/`. Setup tests need POSIX Bash and Git. Windows symlink tests need
permission to create symlinks. The [GGUF check](encoders.md#verification-and-references)
uses the external plugin with synthetic data.

To launch the development UI manually: `./test-with-comfy.sh`. That starts CPU
ComfyUI on port 8189 and does not itself queue a workflow.

Optional real-browser check (requires installed Chromium): install `playwright`
into a separate directory with `uv pip install --python ../runtime/venv/bin/python
--target work/browser-deps playwright`, then run:

```sh
PYTHONPATH=work/browser-deps ../runtime/venv/bin/python scripts/check_ui.py --chromium /path/to/chromium
```

With the CPU server running, this verifies long-text scrolling/restoration,
fixture model discovery and failure preservation, 50 expandable inputs,
disconnect/reconnect type changes, incompatible-connection rejection, and native
IMAGE/MASK previews.
It queues only synthetic image/annotation operations, never model inference.
The browser creates its own temporary session; it does not edit an open user tab.

Versioning, stable/prerelease tags, release artifacts, and experimental branches
are covered in [releases](releases.md). Branch CI verifies package contents as well
as source tests; publishing is reserved for verified version tags.

Test observable behavior against independent expected files, pixels, requests,
and outputs. Use distinct inputs to expose batch ordering mistakes. Do not build
expected results with the production helper being tested. For a strengthened
regression test, temporarily introduce the relevant fault in an isolated copy
and check that the test fails; keep those probes out of the normal suite.

Actual GPU release, model quality, server-side cancellation, and every provider's
model-specific parameter combinations require validation on the intended
inference server. Fixtures establish protocol and integration behavior, not a
claim that live inference was tested.

Framework sources:
[ComfyUI V3 migration](https://docs.comfy.org/custom-nodes/v3_migration),
[list processing](https://docs.comfy.org/custom-nodes/backend/lists),
[ComfyUI source](https://github.com/Comfy-Org/ComfyUI).
