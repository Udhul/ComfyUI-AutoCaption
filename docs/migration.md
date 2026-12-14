# Existing workflows

Existing IDs, widget order and links remain usable. RC4's `AutoCaptionInference`
and `AutoCaptionGenerationSettings` now appear under `autocaption/legacy`.
External connections, including legacy ones, require [explicit opt-in](providers.md#network-policy).

- To upgrade, use **Model Connection → Generate / Caption** (`AutoCaptionGenerate`).
  Keep prompt, seed and batch mode on Generate. Set memory options on the
  connection. Move temperature and the prompt template to **Generation Settings**
  (`AutoCaptionSettings`). Both generations of settings output JSON text.
- For LM Studio Captioner, transfer the host and port as a server URL. The old
  node keeps its v0 REST API and optional SDK. New workflows use REST v1.
- Use **Batch Creator (Expanding)** in place of fixed 2/10-input variants. Negative
  image selection now returns a one-image batch, including index `-1`.
  Select List/Batch Item also honors a linked index list; previous versions used
  only its first value. Its default out-of-range behavior remains selecting the
  last item. Use strict bounds for aligned dataset columns.
  Batch creators and selectors now preserve list-valued socket objects such as
  CONDITIONING instead of unpacking their internals. MASK frame selection keeps
  its batch dimension, like IMAGE selection. Use Text List for a STRING list;
  an extra nested list is not a generic execution-list wrapper.
- Use **Draw Annotations** directly on generated JSON/text in place of the
  single-consumer parse/render custom connection. Legacy parsing/rendering also
  receives the annotation bug fixes.
- `per_input` and `grouped` keep their pairing meanings. Use new `per_batch` to
  keep each IMAGE tensor as a reference group. Modern generation and text
  transformations now honor per-item controls instead of silently taking the
  first value. Empty source lists quietly skip downstream work, including native
  text encoders. See [workflow rules](workflows.md) before supplying control lists.

Show Text keeps saved text and manual node sizing, with one scrollable preview
for long batches. Node schemas no longer contact a model server. Saved model IDs
stay usable offline; refresh or type a replacement when the server changes.

Legacy cancellation waits for its bounded synchronous request to finish before
unloading. Both transports skip automatic unloading after network/timeout/gateway
failures or malformed JSON when server completion is uncertain. The modern async
transport cancels its request promptly; a remote server can still finish after
its connection closes.
