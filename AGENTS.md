# Working on AutoCaption

Build small, reusable ComfyUI nodes. Prefer a direct function or a small data
object to registries, proxy hierarchies, automatic resource guessing, or wrappers
that only feed one specially configured downstream node. A shared model
connection feeding several generation nodes is useful reuse.

- Read [architecture](docs/architecture.md) for boundaries and cache/resource
  rules; [providers](docs/providers.md) for the verified API contracts; and
  [development](docs/development.md) for setup and checks. Keep each fact in its
  owning document instead of copying it between plans, comments, and guides.
- Use the real installed ComfyUI `comfy_api.latest` V3 API and one
  `ComfyExtension`. Consult current official documentation and framework source
  before changing protocol/schema behavior. Do not make substitute framework
  stubs pass as integration tests.
- Use standard IMAGE, MASK, STRING, BOOLEAN, and native CLIP/CONDITIONING values.
  The model connection is the one justified custom type; reusable generation
  settings are JSON text. Reuse native formatting, encoding, and generation
  nodes where they already serve the purpose; see [encoder contracts](docs/encoders.md).
- Keep existing functional node IDs, socket/widget order, and batch behavior
  compatible. Place superseded nodes in `autocaption/legacy`. Fix legacy bugs
  with focused regression tests; preserve optional swap/unload controls.
- No LLM or diffusion inference, model downloads, paid API requests, or live
  provider load/unload during cloud development. Use deterministic local HTTP
  fixtures, real CPU ComfyUI execution, and generated tiny test tensors/files.
  Test actual list scheduling and empty branches, not just direct node calls.
- Memory controls are opt-in. Do not infer shared GPUs from hostnames, evict
  unrelated server models, or invent remote RAM/VRAM guarantees. Cancellation
  must propagate; credentials, prompts, and image payloads must stay out of logs.
- No network access from imports or node schemas. Only loopback adapters may
  auto-refresh on the canvas. LAN and external discovery require a click.
  Resolve secrets from named server environment variables, never workflow
  widgets. Preserve saved IDs when discovery fails.
- Keep code and docs concise. Remove dead scaffolding, stale plans, redundant
  fingerprints, and unused dependencies. Make ordinary refactors when they
  clarify the requested behavior; avoid unrelated churn and speculative knobs.
- Use `uv` and follow the checks and test-quality rules in [development](docs/development.md). Test failure
  paths and actual integration boundaries. Prefer one real workflow over duplicate unit
  checks. Keep focused regressions for costly failures or uncertain behavior.
- Work on a branch and make coherent commits. Keep runtime artifacts under
  ignored `work/`; never commit credentials, caches, generated models, or the
  parent framework. Report what was verified and what still requires real
  provider/GPU validation.
- Follow [releases](docs/releases.md) for tags, prereleases, and experimental work.
  Release artifacts must match the tested commit; never move a published tag.
