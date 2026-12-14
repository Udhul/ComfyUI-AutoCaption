"""One text/vision generation node, with predictable batching and explicit failures."""

import json
import logging

from comfy_api.latest import io
from comfy import model_management
from comfy.utils import ProgressBar
from comfy_execution.graph_utils import ExecutionBlocker

from ..core.images import image_data_url, image_items, image_batches
from ..core.model import ModelHandle, model_session
from ..core.providers import ProviderError, generation_route, parse_parameters
from .model import MODEL

logger = logging.getLogger(__name__)


def scalar(value, default=None):
    """Unwrap a constant widget in ComfyUI's list-input execution mode."""
    if isinstance(value, (list, tuple)):
        if len(value) > 1:
            raise ValueError("Use one model, inference mode, error policy, and memory policy per Generate node.")
        return value[0] if value else default
    return value if value is not None else default


def text_items(value):
    """Flatten text lists without converting None into a prompt."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [text for item in value for text in text_items(item)]
    return [str(value)]


def repeat_last(values, index, default=None):
    """Use ComfyUI's repeat-last rule without indexing an absent optional input."""
    return values[min(index, len(values) - 1)] if values else default


def request_groups(prompts, images, mode):
    """Pair prompts with individual images or intact image groups, or combine all."""
    if mode == "grouped":
        return [("\n\n".join(prompts), images)]
    if mode not in {"per_input", "per_batch"}:
        raise ValueError("Inference mode must be per_input, per_batch, or grouped.")
    groups = images if mode == "per_batch" else [[image] for image in images]
    return [(repeat_last(prompts, i, ""), repeat_last(groups, i, []))
            for i in range(max(len(prompts), len(groups), 1))]


class Generate(io.ComfyNode):
    """Generate one result per input, using a model connection shared across nodes."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="AutoCaptionGenerate", display_name="Generate / Caption", category="autocaption",
            description="Generate prompts or caption images. Connect Generation Settings to control sampling, prompt templates and JSON output.",
            search_aliases=["AutoCaption", "LLM", "vision"],
            inputs=[
                MODEL.Input("model_proxy", display_name="model", tooltip="Connect Model Connection to select the server, model and VRAM policy. Check its destination badge before running."),
                io.String.Input("prompt", multiline=True, default="Describe this image in one paragraph.",
                                tooltip="Your task or question. Connect text from a previous step for prompt refinement."),
                io.Int.Input("seed", default=-1, min=-1, max=0xFFFFFFFF, control_after_generate=io.ControlAfterGenerate.fixed,
                             tooltip="Keep -1 fixed for the provider default. Set a seed or randomize to vary jobs. LM Studio seeded requests cannot set reasoning."),
                io.Image.Input("image", optional=True, tooltip="Optional reference images for a vision model. Leave unconnected for text generation."),
                io.String.Input("parameters", display_name="Generation Settings", optional=True, force_input=True,
                                tooltip="Drag to empty canvas to add Generation Settings. You can also connect a STRING containing JSON settings."),
                io.String.Input("system_prompt", default="", multiline=True, optional=True, placeholder="Optional System Prompt",
                                tooltip="Give the model a role, style or rules that apply to every prompt in this batch."),
                io.Combo.Input("inference_mode", display_name="batch mode", options=["per_input", "per_batch", "grouped"],
                               default="per_input", optional=True, advanced=True,
                               tooltip="Per input pairs each image and prompt. Per batch keeps each image tensor together. Grouped sends one request."),
                io.Combo.Input("on_error", display_name="on error", options=["stop", "continue"], default="stop", optional=True, advanced=True,
                               tooltip="Stop the job on failure, or continue with fallback text and a failed status for that item."),
                io.String.Input("fallback_text", display_name="fallback text", default="", optional=True, advanced=True,
                                tooltip="Replacement for failed items when continuing a batch."),
            ],
            outputs=[io.String.Output("result", is_output_list=True, tooltip="Final text or structured JSON for each item. Connect to Show Text or a text encoder."),
                     io.String.Output("thinking", is_output_list=True, tooltip="Separate reasoning text when the model returns it. Empty if unavailable."),
                     io.String.Output("status", is_output_list=True, tooltip="Per-item JSON with success, skipped settings, errors and token usage. Connect Show Text to inspect.")],
            is_input_list=True, not_idempotent=True,
        )

    @classmethod
    async def execute(cls, model_proxy, prompt, seed=-1, image=None, parameters="", system_prompt="",
                      inference_mode="per_input", on_error="stop", fallback_text=""):
        return await generate(model_proxy, prompt, seed, image, parameters, system_prompt,
                              inference_mode, on_error, fallback_text)


async def generate(model_proxy, prompt, seed, image, parameters, system_prompt, inference_mode, on_error,
                   fallback_text, *, temperature=-1, prompt_template="{prompt}", release_comfy_models=False,
                   unload_after_execution=False):
    handle = scalar(model_proxy)
    if not isinstance(handle, ModelHandle):
        raise ValueError("Connect a Model Connection node to model_proxy.")
    prompts = text_items(prompt)
    inference_mode = scalar(inference_mode, "per_input")
    images = image_batches(image) if inference_mode == "per_batch" else image_items(image)
    controls = {
        "parameters": parameters, "temperature": temperature, "seed": seed,
        "system_prompt": system_prompt, "prompt_template": prompt_template,
        "fallback_text": fallback_text,
    }
    defaults = {"parameters": "", "temperature": -1, "seed": -1, "system_prompt": "",
                "prompt_template": "{prompt}", "fallback_text": ""}
    controls = {name: [defaults[name] if item is None else item for item in
                       (value if isinstance(value, (list, tuple)) else [value])]
                for name, value in controls.items()}
    # A silent blocker composes with ordinary nodes whose other inputs are nonempty.
    if ((image is not None and not images) or (prompt is not None and not prompts)
            or any(not values for values in controls.values())):
        return io.NodeOutput(*([ExecutionBlocker(None)] for _ in range(3)))
    if inference_mode == "per_batch" and images and not any(images):
        return io.NodeOutput(*([ExecutionBlocker(None)] for _ in range(3)))
    if inference_mode == "grouped" and any(len(values) > 1 for values in controls.values()):
        raise ValueError("Grouped mode makes one request: use one value per generation control, or per_batch for variations.")
    for name in ("system_prompt", "prompt_template", "fallback_text"):
        if any(not isinstance(value, str) for value in controls[name]):
            raise ValueError(f"{name} must contain text values.")
    groups = request_groups(prompts, images, inference_mode)
    count = max(len(groups), *(len(values) for name, values in controls.items() if name != "fallback_text"))
    groups = [repeat_last(groups, index) for index in range(count)]
    parameter_sets = []
    for index in range(count):
        overrides = {key: repeat_last(controls[key], index) for key in ("temperature", "seed")}
        params = parse_parameters(repeat_last(controls["parameters"], index),
                                  **{key: value for key, value in overrides.items() if value != -1})
        template = repeat_last(controls["prompt_template"], index)
        if template == "{prompt}":
            template = params.pop("prompt_template", template)
        elif "prompt_template" in params:
            raise ValueError("Set the prompt template on either Generate or Generation Settings.")
        text, group = groups[index]
        rendered = template.replace("{prompt}", text)
        groups[index] = (rendered, group)
        generation_route(handle.config.provider, params)
        parameter_sets.append(params)
    mode = scalar(on_error, "stop")
    if mode not in {"stop", "continue"}:
        raise ValueError("on_error must be stop or continue.")
    if mode == "stop" and any(not text.strip() and not group for text, group in groups):
        raise ValueError("Provide a nonempty prompt or an image.")
    release, unload = scalar(release_comfy_models, False), scalar(unload_after_execution, False)
    if not isinstance(release, bool) or not isinstance(unload, bool):
        raise ValueError("Memory controls must be boolean values.")

    def fallback(index):
        return repeat_last(controls["fallback_text"], index, "")

    results, thinking, statuses = [], [], []
    progress = ProgressBar(len(groups))
    session = None
    previous_images, encoded = None, []
    try:
        async with model_session(handle, release, unload) as session:
            for index, (rendered, images) in enumerate(groups):
                model_management.throw_exception_if_processing_interrupted()
                try:
                    if inference_mode == "per_batch" and image is not None and not images:
                        raise ValueError("An image reference group is empty; remove it or supply images for this item.")
                    if not rendered.strip() and not images:
                        raise ValueError("Provide a nonempty prompt or an image.")
                    if images is not previous_images:
                        # Keep only the previous group's encoded images. Prompt
                        # variations reuse them without an unbounded image cache.
                        encoded = []
                        previous_images = None
                        for item in images:
                            model_management.throw_exception_if_processing_interrupted()
                            encoded.append(image_data_url(item))
                        previous_images = images
                    response = await session.request(session.provider.generate(
                        session.model_id, rendered, repeat_last(controls["system_prompt"], index, ""),
                        encoded, parameter_sets[index]))
                    if response.model_id:
                        session.model_id = response.model_id
                        session.used = True
                    results.append(response.text)
                    thinking.append(response.thinking)
                    statuses.append({"ok": True, "index": index, "warnings": response.warnings, "usage": response.usage})
                except (ProviderError, ValueError) as exc:
                    session.uncertain = getattr(exc, "request_may_be_running", False)
                    if mode == "stop":
                        raise
                    results.append(fallback(index))
                    thinking.append("")
                    statuses.append({"ok": False, "index": index, "error": str(exc), "warnings": []})
                    if session.uncertain:
                        # Reissuing while a timed-out server may still be running can duplicate work.
                        for remaining in range(index + 1, len(groups)):
                            results.append(fallback(remaining))
                            thinking.append("")
                            statuses.append({"ok": False, "index": remaining,
                                             "error": "Skipped because the previous request's server completion is unknown.", "warnings": []})
                        break
                progress.update_absolute(index + 1)
    except ProviderError as exc:
        if mode == "stop":
            raise
        # Connection/loading failures apply to all entries, preserving dataset alignment.
        while len(results) < len(groups):
            index = len(results)
            results.append(fallback(index))
            thinking.append("")
            statuses.append({"ok": False, "index": index, "error": str(exc), "warnings": []})
    if session:
        for status in statuses:
            status["warnings"].extend(session.warnings)
    for note in dict.fromkeys(note for status in statuses for note in status["warnings"]):
        logger.warning("AutoCaption: %s", note)
    return io.NodeOutput(results, thinking, [json.dumps(status, ensure_ascii=False) for status in statuses])


class Inference(io.ComfyNode):
    """Preserve positional widgets and inputs of AutoCaptionInference."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="AutoCaptionInference", display_name="Generate / Caption (legacy)", category="autocaption/legacy",
            description="Generate text or captions. Per-input handles each image; per-batch keeps each IMAGE tensor as a reference group; grouped sends everything together. Prompts and generation controls support repeat-last lists.",
            inputs=[
                MODEL.Input("model_proxy"),
                io.String.Input("prompt", multiline=True, default="Describe this image in one paragraph."),
                io.Float.Input("temperature", default=-1, min=-1, max=2, step=0.05, tooltip="-1 uses settings JSON or provider default."),
                io.Int.Input("seed", default=-1, min=-1, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True,
                             tooltip="-1 uses settings JSON or provider default. Unsupported providers omit seed with a status note."),
                io.Image.Input("image", optional=True),
                io.String.Input("system_prompt", default="", multiline=True, optional=True),
                io.String.Input("prompt_template", default="{prompt}", multiline=True, optional=True,
                                tooltip="Only the literal {prompt} is replaced. JSON braces and other text stay unchanged."),
                io.String.Input("parameters", default="", multiline=True, optional=True, advanced=True,
                                tooltip="Optional Generation Settings output or JSON object. See provider documentation for supported controls."),
                io.Combo.Input("inference_mode", options=["per_input", "per_batch", "grouped"], default="per_input", optional=True),
                io.Boolean.Input("release_comfy_models", default=False, optional=True,
                                 tooltip="Explicitly free local ComfyUI models before generation. Useful when the server shares this GPU."),
                io.Boolean.Input("unload_after_execution", default=False, optional=True,
                                 tooltip="Unload this LM Studio/Ollama model after the whole batch. Hosted providers have no unload API."),
                io.Combo.Input("on_error", options=["stop", "continue"], default="stop", optional=True),
                io.String.Input("fallback_text", default="", optional=True, advanced=True),
            ],
            outputs=[io.String.Output("result", is_output_list=True),
                     io.String.Output("thinking", is_output_list=True),
                     io.String.Output("status", is_output_list=True)],
            is_input_list=True,
            not_idempotent=True,
        )

    @classmethod
    async def execute(cls, model_proxy, prompt, temperature=-1, seed=-1, image=None, system_prompt="",
                      prompt_template="{prompt}", parameters="", inference_mode="per_input",
                      release_comfy_models=False, unload_after_execution=False, on_error="stop", fallback_text=""):
        return await generate(model_proxy, prompt, seed, image, parameters, system_prompt, inference_mode,
                              on_error, fallback_text, temperature=temperature, prompt_template=prompt_template,
                              release_comfy_models=release_comfy_models, unload_after_execution=unload_after_execution)
