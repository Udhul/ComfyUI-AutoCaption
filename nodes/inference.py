"""One text/vision generation node, with predictable batching and explicit failures."""

import json
import logging

from comfy_api.latest import io
from comfy import model_management
from comfy.utils import ProgressBar

from ..core.images import image_data_url, image_items
from ..core.model import ModelHandle, interruptible, model_session
from ..core.providers import ProviderError, parse_parameters
from .model import MODEL

logger = logging.getLogger(__name__)


def scalar(value, default=None):
    """Unwrap a constant widget in ComfyUI's list-input execution mode."""
    if isinstance(value, (list, tuple)):
        if len(value) > 1:
            raise ValueError("Only prompt and image accept batches; share one model and one set of controls per Generate node.")
        return value[0] if value else default
    return value if value is not None else default


def text_items(value):
    """Flatten text lists without converting None into a prompt."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [text for item in value for text in text_items(item)]
    return [str(value)]


def request_groups(prompts, images, mode):
    """Pair repeat-last text/images, or combine all items into one request."""
    if mode == "grouped":
        return [("\n\n".join(prompts), images)]
    if mode != "per_input":
        raise ValueError("Inference mode must be per_input or grouped.")
    return [(prompts[min(i, len(prompts) - 1)] if prompts else "",
             [images[min(i, len(images) - 1)]] if images else [])
            for i in range(max(len(prompts), len(images), 1))]


class Inference(io.ComfyNode):
    """Generate one result per input, using a model connection shared across nodes."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="AutoCaptionInference", display_name="Generate / Caption", category="autocaption",
            description="Text-only or vision generation. Per-input repeats the shorter input's last item; grouped sends all inputs together. Errors can stop or return an explicit status per item.",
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
                io.Combo.Input("inference_mode", options=["per_input", "grouped"], default="per_input", optional=True),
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
        )

    @classmethod
    async def execute(cls, model_proxy, prompt, temperature=-1, seed=-1, image=None, system_prompt="",
                      prompt_template="{prompt}", parameters="", inference_mode="per_input",
                      release_comfy_models=False, unload_after_execution=False, on_error="stop", fallback_text=""):
        handle = scalar(model_proxy)
        if not isinstance(handle, ModelHandle):
            raise ValueError("Connect a Model Connection node to model_proxy.")
        params = parse_parameters(scalar(parameters, ""))
        for key, value in (("temperature", scalar(temperature, -1)), ("seed", scalar(seed, -1))):
            if value >= 0:
                params[key] = value
        params = parse_parameters(params)
        system = scalar(system_prompt, "")
        template = scalar(prompt_template, "{prompt}")
        prompts, images = text_items(prompt), image_items(image)
        # A connected empty dataset page is zero work, not a text-only request.
        if (image is not None and not images) or (prompt is not None and not prompts):
            return io.NodeOutput([], [], [])
        groups = request_groups(prompts, images, scalar(inference_mode, "per_input"))
        mode = scalar(on_error, "stop")
        if mode not in {"stop", "continue"}:
            raise ValueError("on_error must be stop or continue.")
        fallback = scalar(fallback_text, "")
        results, thinking, statuses = [], [], []
        progress = ProgressBar(len(groups))
        session = None
        try:
            async with model_session(handle, scalar(release_comfy_models, False), scalar(unload_after_execution, False)) as session:
                for index, (text, images) in enumerate(groups):
                    model_management.throw_exception_if_processing_interrupted()
                    try:
                        rendered = template.replace("{prompt}", text)
                        if not rendered.strip() and not images:
                            raise ValueError("Provide a nonempty prompt or an image.")
                        encoded = [image_data_url(item) for item in images]
                        response = await interruptible(session.provider.generate(session.model_id, rendered, system, encoded, params))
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
                        results.append(fallback)
                        thinking.append("")
                        statuses.append({"ok": False, "index": index, "error": str(exc), "warnings": []})
                        if session.uncertain:
                            # Reissuing while a timed-out server may still be running can duplicate work.
                            for remaining in range(index + 1, len(groups)):
                                results.append(fallback)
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
                results.append(fallback)
                thinking.append("")
                statuses.append({"ok": False, "index": index, "error": str(exc), "warnings": []})
        if session:
            for status in statuses:
                status["warnings"].extend(session.warnings)
        for note in dict.fromkeys(note for status in statuses for note in status["warnings"]):
            logger.warning("AutoCaption: %s", note)
        return io.NodeOutput(results, thinking, [json.dumps(status, ensure_ascii=False) for status in statuses])
