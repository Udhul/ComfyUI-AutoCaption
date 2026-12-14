# API workflow examples

These files use ComfyUI's API prompt format. Load them in ComfyUI, or submit the
JSON object as the `prompt` field to `/prompt` after editing its inputs. Model and
image filenames are placeholders. Choose your actual files before queueing.

| Example | Workflow |
| --- | --- |
| `caption.api.json` | One image → caption and status display. Put `example.png` in the input directory. |
| `dataset.api.json` | Page of `input/dataset` images → captions and PNGs under `output/captioned-dataset`. Advance `batch_index` to process another page. |
| `dataset_successful.api.json` | Continue through individual caption errors, select successful rows with one shared index list, and save their aligned captions, filenames, and images. |
| `prompt_refinement_to_image.api.json` | Prompt list → draft → critique → structured refinement → positive/negative text encoding → sampling, VAE decoding, and image saving. |
| `image_edit_refinement.api.json` | Source image → caption → requested-change prompt → image-to-image sampling. The original image also reaches VAE Encode. |
| `reference_groups.api.json` | Two images in one reference group and three in another → one description per group using `per_batch`. |
| `qwen_edit_conditioning.api.json` | Two reference images → refined instruction → native Qwen Image Edit Plus positive/negative conditioning. Attach these outputs to an existing compatible Qwen sampler workflow. |
| `native_shared_encoder.api.json` | One existing Qwen3-4B sharded snapshot → one shared native CLIP → native Generate Text → native CLIP Text Encode. Attach conditioning to a compatible Z-Image workflow. |
| `annotations.api.json` | Draw an example box on a plain canvas; no inference or model required. |

The full text-to-image and image-to-image examples use a standard SD 1.5-style
checkpoint, 512-pixel latent, and native ComfyUI CLIP/KSampler/VAE nodes. Adjust
resolution, sampler settings, and loader/encoding nodes for your chosen model.
Each refined prompt receives a one-image latent; increasing that latent's batch
size generates that many images **per prompt**. For image batches, use native
Rebatch Images/Latents with batch size one when each prompt must pair with one
source image rather than the entire tensor batch.

The refinement example makes three explicit LLM calls per idea: draft, critique,
and revision. This is an ordinary acyclic graph whose stages can be inspected,
replaced, or extended. It is not an autonomous loop or an automatic quality guarantee.
The image-edit example generates a target description; exact preservation and
editing quality depend on the diffusion model, source-image conditioning, and
denoising settings. The Qwen fragment retains both original reference images at
the native image-aware encoder boundary instead of replacing them with text alone.
Its unconnected conditioning nodes do not execute until you connect a consumer.

The shared-encoder fragment uses a compatible, unquantized Qwen3-4B safetensors
snapshot registered under `text_encoders`, with `encoder_type=lumina2` for
Z-Image. Both native generation and conditioning receive the same CLIP object;
no external server or second model loader is involved. This requires a checkpoint
with native generation support, including its language-model head. The example
does not make arbitrary LLMs compatible with diffusion encoders. Its conditioning
node also needs a downstream consumer before it executes.

Reference groups use native Batch Images to form BHWC tensors; that node aligns
image dimensions within each group. For a single request with differently sized
references, use AutoCaption's list batch creator with `inference_mode=grouped`.

The successful-dataset example reads each generation status's `ok` value, converts
it to BOOLEAN with Text Condition, and obtains a shared INT list from Matching
Indices. All three selectors use strict bounds to preserve alignment. Failed rows
are excluded; if none succeed, saving is quietly skipped while status remains
visible. Success here means the provider returned final text, not that caption
quality has been verified. Inspect warnings and captions before using the dataset.

The captioning examples default to LM Studio on localhost. Replace its model ID,
or choose another provider and credential environment variable; see
[provider setup](../docs/providers.md). Hosted providers ignore unload controls.
For a shared local GPU, enable the Generate nodes' explicit ComfyUI-release option
when necessary. Only the final generation stage unloads the server model in the
refinement examples. See [workflow rules](../docs/workflows.md) and
[encoder compatibility](../docs/encoders.md) before substituting text encoders.

All six advanced graphs are checked against the real ComfyUI schemas using a
fixture model-file catalog. Scheduler/encoder handoffs use argument-recording
CLIP/VAE fixtures; provider requests use loopback fixtures. No model weights,
LLM inference, or diffusion inference were used to validate these examples.
