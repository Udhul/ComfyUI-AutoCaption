# Workflows

## Generation and batches

Each socket value travels inside ComfyUI's outer execution list. The value's
own structure is a separate contract:

| Socket | One value | Generic batch/selector behavior |
| --- | --- | --- |
| STRING, BOOLEAN, INT, FLOAT | Python scalar of the declared type | Preserve each value and order |
| IMAGE | Floating tensor `[B,H,W,C]` | A single tensor selects frames with the batch axis retained; multiple entries select whole tensors |
| MASK | Floating tensor `[B,H,W]` | Same selection rule as IMAGE |
| CONDITIONING | List of tensor/metadata pairs | Preserve the complete list, including multiple conditioning regions |
| LATENT | Dictionary containing `samples` and optional metadata | Preserve the dictionary; use native Latent From Batch for its samples |
| CLIP / model connection | Native CLIP object / AutoCaption connection handle | Preserve the object; Generate accepts exactly one connection |

An empty list-valued socket object is not an empty execution list. Text-specific
nodes normalize nested text; generic nodes must not flatten arbitrary objects.

**Model Connection → Generate / Caption → Show Text** is enough for text or
vision. Connect a ComfyUI IMAGE to Generate for captions. One connection can feed
many generators with different prompts, settings, and image inputs.

| Mode | Request grouping |
| --- | --- |
| `per_input` | One request per individual image/prompt pair. A two-image tensor and one prompt produce two captions. |
| `per_batch` | Each IMAGE tensor stays one reference group. A list of two tensors containing two and three images produces two requests. |
| `grouped` | Joins all prompts with blank lines and sends all images in one request. |

Prompts, image items/groups, temperature, seed, system prompts, templates, and
settings JSON repeat their last value when another list is longer. One prompt
plus three settings therefore produces three variations. `fallback_text` follows
the resulting items but never creates extra requests. Grouped mode accepts one
value for each control. Model connection, mode, error policy, and memory toggles
must be single values per node.

Consecutive variations of the same image group reuse its PNG preparation within
that execution. Only one prepared group is retained; there is no persistent image cache.

An absent image input is text-only. A connected empty image/prompt/control list
quietly skips downstream work with ComfyUI's native execution blocker, without
contacting a provider or invoking a text encoder. An empty group among nonempty
reference groups is an item error; continue mode preserves its position. Known
text-only models reject image inputs instead of silently ignoring them.

`system_prompt` is separate from the user prompt. `prompt_template` substitutes
only the literal `{prompt}`; other braces, including JSON examples, remain intact.
For reusable prompt construction, use native **Format Text** (`StringFormat`) or
Text Adder. Format Text uses named inputs such as `{a}`; escape literal JSON braces
as `{{` and `}}` there. Generate's template has only the `{prompt}` substitution.
Generation Settings is optional; [provider controls](providers.md) documents its
JSON contract. Generate's explicit temperature/seed override matching JSON fields.
Only `-1` selects the default sampling value. Invalid controls and ambiguous JSON
fail before provider or memory operations; they are not silently treated as defaults.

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

## Prompt refinement and image generation

For text-to-image, connect **Text List → Generate / Caption → native text encode**.
Use the native encoder and positive/negative conditioning appropriate to the
diffusion model. A list of prompts runs downstream nodes once per prompt; a
latent's batch size independently controls the number of images per prompt.

For refinement, chain explicit draft, critique, and revision Generate nodes,
sharing one Model Connection. Native Format Text combines the original request
with earlier results. JSON Schema can request named fields such as `positive`
and `negative`; **Extract JSON Value** exposes each field as STRING for an encoder.
These stages can use different system prompts, models, and controls. Inspect
each stage in Show Text. Extend the acyclic graph with more stages when useful.

For image-to-image or instructed edits, supply both the caption/refined instruction
and the original image to the model's native workflow. Ordinary img2img encodes
the original through VAE Encode; Qwen edit nodes also consume reference images
at their image-aware text encoder. Text alone cannot preserve the source image.
Use native Rebatch Images/Latents with batch size one when each prompt must pair
with one image, rather than an entire source tensor. The [advanced examples](../examples/)
show full text-to-image/img2img graphs and a Qwen edit-conditioning fragment.

To reuse existing model files, see [native encoders and GGUF](encoders.md).
The correct native CLIP may also feed ComfyUI's Generate Text, sharing one local
model for refinement and conditioning when that architecture supports generation.

## Datasets

Load Dataset reads one relative folder beneath ComfyUI's input directory. It sorts
filenames deterministically, optionally scans subfolders, skips images with an
existing sidecar if requested, and selects `batch_size` / `batch_index`. Every
IMAGE list entry is a one-image BHWC tensor, preserving different dimensions.
Filename and existing-caption STRING lists stay aligned. `batch_index` also accepts
an INT list: pages are combined in the requested order and empty pages are skipped.
An entirely empty selection quietly skips downstream work. Use one value for each
other loader policy; different folders need separate loaders to keep filename
origins unambiguous. Source image/sidecar metadata invalidates the loader cache
when files change. Set the page's after-generation control to increment for
successive pages on repeated queue runs, or choose pages manually.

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
The saver uses one output folder, sidecar format, and overwrite policy per node.
Repeated page selections produce repeated filenames; the saver rejects collisions
instead of silently overwriting or deduplicating them.

Files are written atomically individually. Input/path/content validation, including
file-versus-directory conflicts, occurs before writing; filesystem failures may
still leave earlier completed files.
An entire multi-file dataset is not a transaction. Inspect saver status for
saved/skipped results, and inspect generation status before saving fallback captions.

To save only successful captions, extract `/ok` from Generate's status with
Extract JSON Value, compare it to `true` with Text Condition, and connect that
BOOLEAN list to **Matching Indices**. Reuse its INT output with selectors for
captions, filenames, and images, setting each selector's `out_of_range=error`.
One shared selection preserves row alignment, including failed middle items.
If nothing matches, downstream saving quietly skips. The
[successful-row example](../examples/dataset_successful.api.json) includes this
whole graph. The same pattern filters arbitrary text criteria or other BOOLEAN
decisions without a dataset-specific custom type.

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
repeats its last entry. Bounding-box format and coordinate-mode lists follow the
same rule. Different image sizes remain separate list entries.
Choose explicit `xywh` for COCO-style boxes: numerical values alone cannot always
distinguish width/height from opposite corners. Automatic coordinates treat
values in `[0,1]` as normalized. Raster masks require an explicit `mask` key;
rectangular arrays of box coordinates are not assumed to be masks.
Polygons are clipped by the image canvas without moving their vertices; metadata
retains the scaled geometry, which may extend beyond the canvas.

## Text utilities

Text List parses lines, blank-line-separated paragraphs, or a JSON array of
strings. Empty entries are skipped by default; JSON preserves other whitespace.
Text Adder/Replacer broadcast text and transformation inputs using repeat-last
alignment; Text Joiner combines the resulting list with one shared separator.

Extract JSON Value uses an RFC 6901 pointer: `/positive`, `/prompts/0`, or an
empty pointer for the entire value. Strings are unquoted; other values stay JSON.
Keys containing `/` or `~` use `~1` or `~0`. A complete standalone JSON code fence
is accepted. Missing paths can return an explicit default and `found=false`;
malformed or ambiguous JSON remains an error rather than becoming a prompt.

Text Condition emits a standard BOOLEAN for contains/equality/prefix/regex
matching and connects to existing routing nodes. Batch Creator (Expanding)
combines same-type values without resizing images. Its native expandable inputs
grow from 1 to 50 connections. Select List/Batch Item supports negative indices
and retains the batch axis for IMAGE and MASK selection.
It accepts ordered index lists, including repeated indices. By default an
out-of-range index selects the last item for existing workflows; choose `error`
when selecting aligned data. A single IMAGE tensor is selected by frame; a list
of tensors is selected by list entry, preserving each reference group.

ComfyUI's execution list is separate from a socket value that happens to be a
list. Batch creators and selectors preserve whole CONDITIONING values (including
all token/metadata pairs), LATENT dictionaries, and custom list-valued objects.
They do not unpack those objects. Use native Latent From Batch to select samples
inside a LATENT. Text-only nodes intentionally normalize nested text lists.

Show Text uses one scrollable, read-only preview, retains the full text, and
preserves manual sizing and saved captions. Model lists refresh only on request;
failed or stale responses retain the saved selection. For image outputs use
native Preview Image; convert a MASK with native Convert Mask to Image first.
