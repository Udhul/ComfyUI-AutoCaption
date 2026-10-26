# Existing workflows

Existing functional node IDs and socket/widget order are retained. LM Studio
Captioner, the two fixed-size batch creators, and the split annotation parser /
renderer are now under `autocaption/legacy`; existing workflow links still load.
The old Inference node was a placeholder. Its ID and original first output remain,
but it now consumes the working Model Connection and returns real provider text.

For new workflows:

- Replace LM Studio Captioner with **Model Connection → Generate / Caption**.
  Transfer the model ID, host/port as a base URL, prompt, temperature/seed, and
  batch mode. Set each memory toggle deliberately: modern defaults are off.
- The legacy node uses the v0 REST generation API and optional LM Studio SDK for
  lifecycle operations. It retains its configured host/port, reasoning cleanup,
  repeat-last pairing, and grouped requests. Its explicit refresh button uses
  v0 model discovery. Modern LM Studio uses native REST v1 instead of the SDK.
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
