# API workflow examples

These files use ComfyUI's API prompt format. Load them in ComfyUI, or submit the
JSON object as the `prompt` field to `/prompt` after editing its inputs.

- `caption.api.json`: one image, a caption, and explicit status display. Put
  `example.png` in ComfyUI's input directory and replace `your-model-id`.
- `dataset.api.json`: a page of images from `input/dataset`, captions and PNGs
  saved beneath `output/captioned-dataset`. Replace the model ID, keep counts
  aligned, and advance `batch_index` for subsequent pages. Existing output pairs
  are skipped. It stops on generation errors and unloads the model after the batch.
- `annotations.api.json`: draws an example box on a plain generated canvas.
  No model, credentials, or inference is required.

The captioning examples use LM Studio on localhost. Choose another provider and
its URL/credential environment variable in Model Connection as needed; see
[provider setup](../docs/providers.md). Memory policies are described in
[workflows](../docs/workflows.md), including machines where ComfyUI and the
provider share a GPU.
