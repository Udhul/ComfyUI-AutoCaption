# ComfyUI AutoCaption

Caption images, turn rough ideas into prompts, or label a folder of images
inside ComfyUI. Connect once to **LM Studio, Ollama, OpenAI, Anthropic** or an
**OpenAI-compatible server** and reuse the model across your workflow.

[Install](#install) · [First caption](#your-first-caption) · [Example workflows](examples/) · [Provider settings](docs/providers.md)

![A local LM Studio model, Load Image and optional Generation Settings feed Generate / Caption. Three Preview as Text nodes display the caption, reasoning and status.](docs/caption-workflow.png)

*The screenshot shows advanced controls expanded. For your first caption,
you only need the model, an image, Generate / Caption and one text preview.*

## Install

1. Download a [release](https://github.com/Udhul/ComfyUI-AutoCaption/releases)
   and extract the source archive into `ComfyUI/custom_nodes/ComfyUI-AutoCaption`.
   Check that `__init__.py` is directly inside that folder.
2. Install the dependencies with **the Python that runs ComfyUI**. From the
   ComfyUI folder with its environment active, run

   ```sh
   python -m pip install -r custom_nodes/ComfyUI-AutoCaption/requirements.txt
   ```

   For Windows portable, run this from the portable folder instead

   ```bat
   .\python_embeded\python.exe -m pip install -r ComfyUI\custom_nodes\ComfyUI-AutoCaption\requirements.txt
   ```

3. Restart ComfyUI, refresh the browser and search for **AutoCaption**.

ComfyUI **0.42.1** is the tested baseline. Only the legacy LM Studio nodes
need the optional `lmstudio>=1,<2` SDK. See [existing workflows](docs/migration.md).

## Your first caption

1. Start the local server in LM Studio with a vision model available.
   Add **Model Connection**, leave **server URL** blank and select the model.
   If the list is empty, check that the server is running and click **Refresh models**.
2. Add **Generate / Caption**. Connect **Model Connection** to `model` and
   **Load Image** to `image`. Choose an image and enter a prompt such as
   *Describe this image in one paragraph.*
3. Drag from `result` onto empty canvas, choose **Preview as Text** or
   **AutoCaption Show Text**, then run the workflow.

You can also [load the caption example](examples/caption.api.json) in ComfyUI.
Replace the placeholder model ID and choose your image before running it.

**For text-only prompts**, leave `image` disconnected. Try *Turn this idea into
a short image prompt with lighting and composition details: a cabin after rain.*
Connect `result` to the text input of a native text encoder to use it for generation.

## Privacy and connections

Check the badge on **Model Connection** before running an imported workflow.
**Local** means the server runs on the ComfyUI machine. **LAN** means a private
network address. A red **ONLINE** badge means prompts and images can leave your
network. The badge identifies the first server, which may forward requests.

Only local adapters on loopback refresh automatically. External requests require
a full server URL and **Allow external requests**. AutoCaption blocks external
requests when ComfyUI runs with `--offline`, even if a workflow enables them.
ComfyUI treats `--disable-api-nodes` as a deprecated alias for `--offline`.

To disable only ComfyUI's paid partner nodes while keeping your own external
provider available, use `--disable-partner-nodes` alone.

Use an environment variable name for credentials. Never paste an API key into
a workflow. See [provider URLs and credentials](docs/providers.md#credentials).

## Customize the workflow

| Goal | What to do |
| --- | --- |
| Adjust sampling, reasoning or output format | Drag from **Generation Settings** on Generate onto empty canvas. Open **Show advanced** for more controls. |
| Get a fresh result | Change the prompt or seed. A fixed `-1` uses provider defaults. |
| Inspect a response | Preview `thinking` for reasoning if the model returns it, or `status` for per-item JSON with warnings and errors. |
| Extract structured data | Choose `json_schema` in Generation Settings, enter a schema and connect `result` to **Extract JSON Value**. |
| Caption a folder | Connect **Load Dataset** and **Save Dataset** as in the [dataset example](examples/dataset.api.json). |
| Work with multiple images | [Group reference images](examples/reference_groups.api.json) or [refine a prompt for image editing](examples/image_edit_refinement.api.json). |

## Shared GPUs and troubleshooting

On a shared GPU, set **ComfyUI before LLM → Unload all ComfyUI models** and
**Unload LLM after batch** on Model Connection. Both are opt-in. To keep the
LLM loaded across several stages, leave automatic unloading off and pass the
last result through **Unload Model**. See [memory options](docs/providers.md#residency-and-failures).

`on_error=stop` surfaces an actionable error. `continue` preserves batch
alignment with `fallback_text` and an explicit failed status. Use the
[successful-row workflow](examples/dataset_successful.api.json) to exclude failed
captions while retaining image/filename pairing. AutoCaption skips unsupported optional settings by default.
Inspect `status` for warnings or turn off **Skip unsupported settings** under Advanced.

## Further reading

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
