# Prompt refinement and diffusion encoders

AutoCaption's provider nodes produce **text**. Connect their `result` output to
ComfyUI's text encoder for the chosen diffusion model. A caption or edit
instruction can guide image generation, but it does not replace that encoder or
the reference-image path in an image-editing workflow.

## Reuse existing model files

A separate ComfyUI-converted copy is not always necessary:

| Existing file | Loading route | Boundary |
| --- | --- | --- |
| A supported single-file safetensors encoder | Native **Load CLIP** | Native architecture, tensor names, tokenizer, and diffusion profile must match |
| A supported, unquantized Hugging Face safetensors checkpoint split into shards | **Load Sharded Text Encoder** (`AutoCaptionShardedTextEncoderLoader`) | Select its `.safetensors.index.json`; all referenced shards must be available locally |
| A supported ordinary llama.cpp GGUF | **CLIPLoader (GGUF)** from [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) | The plugin must support the architecture and quantization; select the correct native encoder type |
| GPTQ, AWQ, EXL2, MLX, or an unrecognized architecture | Its own compatible native loader, if available | This package does not convert these formats or make them interchangeable |

Copy the structure in
[`extra_model_paths.yaml.example`](../examples/extra_model_paths.yaml.example)
into ComfyUI's `extra_model_paths.yaml`, point it at the existing model tree, and
restart ComfyUI. Alternatively pass an edited configuration with
`--extra-model-paths-config`. No model files are copied or downloaded. For a
Hugging Face cache, register the parent repository/cache tree containing both
`snapshots` and `blobs`, so shard symlink targets remain within that tree.

The sharded loader accepts ordinary BF16/FP16/FP32 weights. It rejects quantized
shard formats and checks index paths, shard existence, and tensor accounting.
Before allocating the encoder, it uses ComfyUI's native model on PyTorch's
metadata-only `meta` device to reject missing or incorrectly shaped weights.
It requires the complete native encoder definition, including projection weights;
partial encoder exports that omit those parameters need their dedicated loader.
The actual load returns the standard CLIP object, preserving ComfyUI's model
management and native encode nodes. It merges shards in memory at load time;
it does not create another model file. Structural validation cannot establish
a checkpoint's training provenance, numerical equivalence, or image quality.
Keep the snapshot unchanged during loading: changed shards are rejected, and
replacing a file invalidates the cache even when its size and modification time
are preserved.

ComfyUI-GGUF already maps supported llama.cpp tensor names to native ComfyUI
encoders; duplicating that loader here would create another compatibility layer.
Its Qwen2.5-VL route also needs the matching vision projector (`mmproj`) beside
the text GGUF for image-aware encoding. Its current matching logic uses filenames;
avoid missing or ambiguous projector files. Support varies by architecture and
plugin revision—Qwen3-VL support is not implied by Qwen2.5-VL support.

Sharing a file saves disk space. LM Studio and ComfyUI are separate processes,
so loading it in both can still allocate two sets of RAM/VRAM. Use the explicit
memory controls described in [workflows](workflows.md), or use one native CLIP
object for both operations where the framework supports it.

## Share one native encoder for refinement and conditioning

ComfyUI v0.42.1 includes **Generate Text** (`TextGenerate`), which accepts a CLIP
object. A supported Qwen3-4B checkpoint can feed both native Generate Text and
native CLIP Text Encode:

```text
Native / sharded / GGUF encoder loader ── CLIP ── Generate Text ── STRING ─┐
                                 └───── CLIP ── CLIP Text Encode ◄─────┘
                                                          │
                                                     CONDITIONING
```

The [shared-encoder example](../examples/native_shared_encoder.api.json) shows
this wiring with the sharded loader and the Z-Image profile. Attach its conditioning
output to your compatible sampling workflow; the example does not include a sampler.

For Qwen3-4B, select `lumina2` for the Z-Image profile or `flux2` for Flux2 Klein.
These diffusion models use the Qwen3 encoder differently; one matching model
file does not imply one interchangeable conditioning configuration. The graph
dependency makes text refinement finish before encoding its result. Both nodes
share the same CLIP object and ComfyUI memory manager. The separate `qwen_image`
profile selects Qwen2.5-VL-7B for original Qwen-Image, or Qwen3-VL-8B for
Qwen-Image 2.1, according to the checkpoint architecture.

Native text generation needs the checkpoint's generation weights and a supported
chat tokenizer. Qwen3-4B ties its output weights to its token embedding table;
other families can require a separate LM head omitted from encoder-only files.
Do not infer generation support merely from a CLIP socket. In particular, the
original Qwen2.5-VL image-encoder path is not a promise that native Generate Text
supports its image input correctly. Qwen-Image 2.1 uses the newer Qwen3-VL path,
which handles that image input; native generation still needs the full matching
checkpoint, including its LM head and vision weights. These are source-level
contracts, not inference validation. Provider-backed AutoCaption remains the
general captioning route.

## Why “any LLM as an encoder” is not a general adapter

Diffusion conditioning consists of token-level hidden states and associated
masks/metadata, rather than a generated description or one retrieval vector.
Examples from the tested ComfyUI source:

| Diffusion family | Native encoder contract |
| --- | --- |
| Original Qwen-Image / Qwen-Image-Edit | Qwen2.5-VL-7B final token states, width 3584; model-specific template trimming and attention masks; editing also uses vision states and reference-image conditioning |
| Qwen-Image 2.1 | Qwen3-VL-8B hidden layer `-1`, width 4096, without final RMS normalization; trims the system turn; image tokens become `image_slots` for reference latents, or remain as vision states when no VAE is supplied |
| Z-Image | Qwen3-4B hidden layer `-2`, width 2560, without final hidden-state normalization |
| Flux2 Klein | Qwen3-4B or 8B layers `[9,18,27]`, concatenated to width 7680 or 12288; a different template and padding policy |
| Flux2 with Mistral encoder | Mistral3-24B layers `[10,20,30]`, concatenated to width 15360, with its own tokenizer/template |

The same dimensionality does not establish equivalence. Checkpoint weights,
layer selection, tokenization, normalization, masking, and image processing all
matter. A community fine-tune can be loadable while changing the representation
distribution the diffusion model learned. Such substitutions need quality
validation on the intended model; this package does not certify them.

OpenAI-compatible embeddings APIs, including LM Studio's documented endpoint,
do not expose this contract. llama.cpp's nonstandard `/embeddings` endpoint with
`--pooling none` can return unnormalized per-token vectors, which is closer, but
it does not provide a general documented contract for the intermediate layer
taps and vision processing above. A future remote encoder would need an exact
model-specific protocol and numerical equivalence tests. AutoCaption therefore
does not label arbitrary API embeddings as CONDITIONING.

## Verification and references

Development validates loader/index handling, native model structures on the
`meta` device, and native node boundaries without model weights or inference.
Actual encoder numerical equivalence, quantization quality, and GPU residency
require testing on the intended models.

The optional GGUF check imports an existing ComfyUI-GGUF checkout, creates a tiny
incomplete Qwen3 fixture, and verifies shared file discovery, tensor-name mapping,
native architecture recognition, and Q8_0 decoding. It never constructs an
encoder. Tested with ComfyUI-GGUF commit
`6ea2651e7df66d7585f6ffee804b20e92fb38b8a` and `gguf==0.19.0`:

```sh
UV_CACHE_DIR=../runtime/uv-cache uv pip install --python ../runtime/venv/bin/python gguf==0.19.0
../runtime/venv/bin/python scripts/check_gguf.py --gguf-path /path/to/ComfyUI-GGUF
```

Run [development setup](development.md) first; supply `--comfy-path` or
`COMFYUI_PATH` if the framework is elsewhere. The check itself performs no network
requests and is separate from the standard test suite. It proves the loader
boundary, not full GGUF model compatibility or encoder-output equivalence.

Sources checked on 2026-10-26:

- ComfyUI v0.42.1: [native loader and CLIP lifecycle](https://github.com/Comfy-Org/ComfyUI/blob/v0.42.1/comfy/sd.py),
  [Generate Text](https://github.com/Comfy-Org/ComfyUI/blob/v0.42.1/comfy_extras/nodes_textgen.py),
  [model search paths](https://github.com/Comfy-Org/ComfyUI/blob/v0.42.1/extra_model_paths.yaml.example).
- Encoder definitions: [Z-Image](https://github.com/Comfy-Org/ComfyUI/blob/v0.42.1/comfy/text_encoders/z_image.py),
  [Flux2/Klein](https://github.com/Comfy-Org/ComfyUI/blob/v0.42.1/comfy/text_encoders/flux.py),
  [Qwen-Image](https://github.com/Comfy-Org/ComfyUI/blob/v0.42.1/comfy/text_encoders/qwen_image.py),
  [Qwen-Image 2.1](https://github.com/Comfy-Org/ComfyUI/blob/v0.42.1/comfy/text_encoders/qwen_image21.py),
  [Qwen3-VL](https://github.com/Comfy-Org/ComfyUI/blob/v0.42.1/comfy/text_encoders/qwen3vl.py),
  [native Qwen image-edit nodes](https://github.com/Comfy-Org/ComfyUI/blob/v0.42.1/comfy_extras/nodes_qwen.py).
- [Qwen3-4B's official configuration](https://huggingface.co/Qwen/Qwen3-4B/blob/main/config.json)
  documents its tied embeddings; [Diffusers Qwen-Image](https://github.com/huggingface/diffusers/blob/main/src/diffusers/pipelines/qwenimage/pipeline_qwenimage.py)
  shows token-state extraction and masking.
- [ComfyUI-GGUF loaders](https://github.com/city96/ComfyUI-GGUF/blob/6ea2651e7df66d7585f6ffee804b20e92fb38b8a/loader.py),
  [llama.cpp server embeddings](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md#post-embeddings-non-openai-compatible-embeddings-api),
  [LM Studio embeddings](https://lmstudio.ai/docs/developer/openai-compat/embeddings).
