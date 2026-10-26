# Workflows

## Generation and batches

**Model Connection → Generate / Caption → Show Text** is enough for text or
vision. Connect a ComfyUI IMAGE to Generate for captions. One connection can feed
many generators with different prompts, settings, and image inputs.

`per_input` creates one request per text/image pair and repeats the last item
from the shorter list. A two-image tensor and one prompt produce two captions.
`grouped` joins prompts with blank lines and sends all images in one request.
An absent image input is text-only. A connected empty image/prompt list produces
empty outputs without contacting a provider. Known text-only models reject image inputs
instead of silently ignoring them.

`system_prompt` is separate from the user prompt. `prompt_template` substitutes
only the literal `{prompt}`; other braces, including JSON examples, remain intact.
For reusable prompt construction, connect Text Adder or other STRING nodes.
Generation Settings is optional; [provider controls](providers.md) documents its
JSON contract. Generate's explicit temperature/seed override matching JSON fields.

The three outputs are aligned STRING lists: final result, separate thinking
when returned by the provider, and JSON status. Status contains `ok`, `index`,
warnings and usage on success, or an error on failure. Continue mode preserves
positions; when a timed-out request may still be running, the remaining batch is
marked skipped rather than issuing more requests.

Use Unload Model after a generated text dependency for an explicit release
boundary. Its text output lets downstream work depend on completion of cleanup.
Do not place an unload branch beside a generation branch unless graph links
establish the desired order. Multiple loaded instances of the same model are
ambiguous for manual unloading: select an exact instance ID or use the generator's
`unload_after_execution`, which knows the instance it used.

## Datasets

Load Dataset reads a relative folder beneath ComfyUI's input directory. It sorts
filenames deterministically, optionally scans subfolders, skips images with an
existing sidecar if requested, and selects `batch_size` / `batch_index`. Every
IMAGE list entry is a one-image BHWC tensor, preserving different dimensions.
Filename and existing-caption STRING lists stay aligned. An empty page is empty
output; source image/sidecar metadata invalidates the loader cache when files change.

Sidecars share the image stem:

| Format | One caption's file contents |
| --- | --- |
| `txt` | Plain UTF-8 text |
| `json` | `{"caption":"text"}`; loader also accepts a JSON string |
| `csv` | Header `caption` and exactly one data row |

Connect images to Generate, then generated results and original filenames to
Save Dataset. Output folders are relative to ComfyUI's output directory. Save
Dataset requires exact counts: it never guesses image/caption pairings. Optional
images are exported as PNG with matching sidecars; without images, only captions
are written. Existing pairs are skipped unless overwrite is explicitly enabled.
Paths may contain subfolders but cannot escape the selected ComfyUI root.

Files are written atomically individually. Input/path/content validation occurs
before writing; filesystem failures may still leave earlier completed files.
An entire multi-file dataset is not a transaction. Inspect saver status for
saved/skipped results, and inspect generation status before saving fallback captions.

## Annotations

Draw Annotations accepts IMAGE and JSON or fenced JSON text. Examples:

```json
{"objects":[{"label":"cat","bbox":[0.1,0.2,0.7,0.9]}]}
```

```json
[{"polygon":[[10,10],[50,10],[30,40]],"label":"region"},
 {"point":[30,25],"label":"center"}]
```

Outputs are rendered IMAGE, MASK, and normalized annotation metadata as JSON
STRING lists. Each annotation entry pairs with its image; the shorter list
repeats its last entry. Different image sizes remain separate list entries.
Choose explicit `xywh` for COCO-style boxes: numerical values alone cannot always
distinguish width/height from opposite corners. Automatic coordinates treat
values in `[0,1]` as normalized. Raster masks require an explicit `mask` key;
rectangular arrays of box coordinates are not assumed to be masks.

## Text utilities

Text Adder/Replacer operate on text lists; Text Joiner combines them. Text
Condition emits a standard BOOLEAN for contains/equality/prefix/regex matching
and connects to existing routing nodes. Batch Creator (Expanding) combines
same-type values without resizing images. Select List/Batch Item supports
negative indices and returns a one-image batch for IMAGE selection.
