# ComfyUI AutoCaption

Reusable captioning, prompt refinement, and dataset nodes for **LM Studio,
OpenAI, Anthropic, Ollama, and OpenAI-compatible servers**, using ComfyUI's V3 API.

Connect **Model Connection → Generate / Caption → Show Text**. One connection
can feed several generation nodes with different prompts and settings. Image
input is optional. Send generated text to native text encoders for text-to-image
or image-editing workflows. Provider models run on their server; native encoder
loaders use ComfyUI's own model management.

## Install

Clone into `ComfyUI/custom_nodes/ComfyUI-AutoCaption` and install
`requirements.txt` with **ComfyUI's Python environment**. Restart ComfyUI.
Use a [versioned release](https://github.com/Udhul/ComfyUI-AutoCaption/releases)
for a reproducible installation; alpha, beta, and release-candidate tags are previews.
ComfyUI **0.42.1** is the tested baseline. Only old LM Studio nodes need
the optional SDK: install `lmstudio>=1,<2` in the same environment.

For a complete CPU development environment, run `scripts/setup-dev.sh`.
See [development](docs/development.md) for the parent framework and tests.

## Use

1. Choose a provider in **Model Connection**. For LM Studio on this computer,
   leave the server URL blank. Local models appear automatically. Use **Refresh
   models** for other servers or **Advanced → manual model ID**.
2. Connect **Generate / Caption**, enter a prompt and optionally connect an image.
   Leave seed fixed at `-1` for server defaults. Change the seed or prompt for a new job.
3. Drag from **Generation Settings** on Generate onto empty canvas to add
   temperature, reasoning, output format and [other controls](docs/providers.md).
4. Drag from `result`, `thinking` or `status` to add **Preview as Text** or
   **AutoCaption Show Text**. Connect `result` to a dataset saver or another
   STRING input. Each `status` entry contains JSON for one item.

**Check the destination badge before queuing a workflow.** External requests
require an explicit server URL and **Allow external requests**. A red **ONLINE**
badge warns that the server can receive prompts and images. ComfyUI `--offline`
blocks external access even if a workflow enables it. See [network policy and
credentials](docs/providers.md#network-policy).

| Nodes | Purpose |
| --- | --- |
| Model Connection; Generate / Caption; Generation Settings | Reusable provider/model selection, batched text/vision generation, optional shared controls |
| Unload Model | Explicit resource boundary after generated text |
| Load Dataset; Save Dataset | Image/caption sidecars, deterministic pages, preserved filenames and dimensions |
| Draw Annotations | Model-generated boxes, polygons, points, or masks → IMAGE, MASK, and JSON text |
| Text List; Extract JSON Value | Prompt batches and strict structured-output extraction into ordinary text |
| Text Adder / Replacer / Joiner; Text Condition | Reusable text transformations and standard BOOLEAN predicates |
| Batch Creator (Expanding); Matching Indices; Select List/Batch Item; Show Text; Print Text | Standard-value batching, aligned subset selection, preview, debugging |
| Load Sharded Text Encoder | Reuse compatible local Hugging Face safetensors shards as a native CLIP without creating another model file |

Generate handles individual images, reference groups, or all inputs together.
Prompts and generation controls can vary per item. The [workflow examples](examples/)
include dataset captioning, draft/critique/refinement, text-to-image, image-to-image,
and Qwen image-edit conditioning. Existing GGUF files can also feed compatible
native encoders through ComfyUI-GGUF; see [encoder compatibility](docs/encoders.md).

## Memory and failures

On a shared GPU, set **ComfyUI before LLM → Unload all ComfyUI models** and
**Unload LLM after batch** on Model Connection. Both are opt-in. To keep the
LLM loaded across several stages, leave automatic unloading off and pass the
last result through **Unload Model**. See [memory options](docs/providers.md#residency-and-failures).

`on_error=stop` surfaces an actionable error. `continue` preserves batch
alignment with `fallback_text` and an explicit failed status. Use the
[successful-row workflow](examples/dataset_successful.api.json) to exclude failed
captions while retaining image/filename pairing. Unsupported settings are skipped by default.
Inspect `status` for warnings or turn off **Skip unsupported settings** under Advanced.

## Guides

- [Nodes, batches, datasets, and annotations](docs/workflows.md)
- [Provider contracts and advanced settings](docs/providers.md)
- [Shared model files, GGUF, and native diffusion encoders](docs/encoders.md)
- [Architecture, caching, and resource ownership](docs/architecture.md)
- [Development and no-inference verification](docs/development.md)
- [Stable releases, previews, and experiments](docs/releases.md)
- [Migration from existing workflows](docs/migration.md)
- [API workflow examples](examples/)

Existing functional node IDs remain available. Superseded captioning, fixed
batch, and split annotation nodes live in **autocaption/legacy**.
