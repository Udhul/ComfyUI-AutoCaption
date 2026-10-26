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
ComfyUI **0.42.1 or newer** is the tested baseline. Only old LM Studio nodes need
the optional SDK: install `lmstudio>=1,<2` in the same environment.

For a complete CPU development environment, run `scripts/setup-dev.sh`.
See [development](docs/development.md) for the parent framework and tests.

## Use

1. Add **Model Connection**, choose a provider, and set its base URL if needed.
   Click **Refresh models**, or enter a model ID in `model_override`.
2. Hosted credentials belong in the ComfyUI server environment. `api_key_env`
   takes a variable **name**, never a secret. See [provider setup](docs/providers.md#credentials).
3. Connect to **Generate / Caption**. Set a prompt, optionally connect images,
   and optionally connect **Generation Settings** to `parameters`.
4. Connect `result` to **Show Text**, a dataset saver, or any STRING consumer.
   `thinking` is separate; `status` contains per-item JSON diagnostics and usage.

Provider defaults are used unless a control is set. A setting unsupported by a
known provider is omitted with a status note; provider-specific advanced JSON
remains explicit. See the [API and parameter matrix](docs/providers.md).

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

`release_comfy_models` frees local ComfyUI models before generation.
`unload_after_execution` releases the selected LM Studio/Ollama instance after
the whole batch. Both are **off by default**. Set `lifecycle=managed` when load
configuration must be applied. Hosted APIs have no model unload operation.

`on_error=stop` surfaces an actionable error. `continue` preserves batch
alignment with `fallback_text` and an explicit failed status. Use the
[successful-row workflow](examples/dataset_successful.api.json) to exclude failed
captions while retaining image/filename pairing. Requests are never replayed
automatically; a disconnected server may still finish its work.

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
