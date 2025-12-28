import base64
import configparser
import logging
import os
from contextlib import contextmanager
from io import BytesIO
from random import randint
import atexit

import numpy as np
from PIL import Image
import comfy.model_management as model_management
import requests

from comfy_api.latest import io

logger = logging.getLogger(__name__)

CONFIG_PATH = os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "lms_config.ini")

@contextmanager
def silence_lms_logs(level=logging.CRITICAL):
    previous_level = logging.root.manager.disable
    try:
        logging.disable(level)
        yield
    finally:
        logging.disable(previous_level)


def _get_base_url(host: str, port: int | str) -> str:
    return f"http://{host}:{port}/api/v0"


@atexit.register
def _log_shutdown():
    logger.info("LM Studio client shutdown.")


def get_config_port() -> int:
    """Read the port from the ini file, default to 1234 if not found."""
    config = configparser.ConfigParser()
    if os.path.exists(CONFIG_PATH):
        try:
            config.read(CONFIG_PATH)
            return config.getint("LMStudio", "port", fallback=1234)
        except Exception:
            return 1234
    return 1234


def save_config_port(port: int) -> None:
    """Save the current port to the ini file."""
    config = configparser.ConfigParser()
    if not config.has_section("LMStudio"):
        config.add_section("LMStudio")
    config.set("LMStudio", "port", str(port))
    try:
        with open(CONFIG_PATH, "w") as configfile:
            config.write(configfile)
    except Exception as exc:
        logger.warning("LMS: Error saving config: %s", exc)


NO_CONNECTION_OPTION = "Start LM Studio Server & Refresh"
NO_VL_MODELS_OPTION = "No Vision Language Models Found"
OFFLOAD_OPTIONS = ["true", "false", "auto"]
INFERENCE_MODES = ["per_image", "grouped"]


def get_available_vl_models(host: str = "127.0.0.1", port: str | int = 1234) -> list[str]:
    """Get available models with type/state info."""
    try:
        base_url = _get_base_url(host, port)
        response = requests.get(f"{base_url}/models", timeout=5)
        response.raise_for_status()
        payload = response.json()
        models = payload.get("data", payload if isinstance(payload, list) else [])
        options = []
        for model in models:
            model_id = model.get("id")
            if not model_id:
                continue
            model_type = model.get("type") or model.get("model_type")
            state = model.get("state")
            options.append(_format_model_option(model_id, model_type, state))
        if not options:
            return [NO_VL_MODELS_OPTION]
        return options
    except Exception as exc:
        logger.error("LM Studio connection error on port %s: %s", port, exc)
        return [NO_CONNECTION_OPTION]


class LMStudioCaptioner(io.ComfyNode):
    """Captions images using Vision-Language Models (VLM) via LM Studio."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        current_port = get_config_port()
        models = get_available_vl_models(port=current_port)
        default_model = models[-1] if models else ""
        return io.Schema(
            node_id="AutoCaptionLMStudioCaptioner",
            display_name="Image Captioner (Legacy)",
            category="autocaption/legacy",
            description=(
                "Captions images using Vision-Language Models (VLM) via LM Studio. "
                "Supports text-only prompts, per-image batching, or grouped image inference."
            ),
            inputs=[
                io.Image.Input(
                    "IMAGE",
                    tooltip="The input image(s) to be analyzed by the vision-language model.",
                    optional=True,
                ),
                io.Combo.Input(
                    "model_name",
                    options=models,
                    default=default_model,
                    tooltip=(
                        "Select the Vision-Language (VL) model currently loaded or available in LM Studio."
                    ),
                ),
                io.String.Input(
                    "message",
                    multiline=True,
                    default=(
                        "Describe this image in one paragraph. Output the description raw text only. "
                        "Nothing else."
                    ),
                    tooltip=(
                        "The message to the model: Prompt, instructions or question to ask the model about the image."
                    ),
                ),
                io.Float.Input(
                    "temperature",
                    default=0.7,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    display_mode=io.NumberDisplay.number,
                    tooltip=(
                        "Controls randomness: Lowering results in less random completions. "
                        "As the temperature approaches zero, the model will become deterministic and repetitive."
                    ),
                ),
                io.Int.Input(
                    "seed",
                    default=-1,
                    min=-1,
                    max=0xFFFFFFFFFFFFFFFF,
                    tooltip="The seed for the random number generator. Set to -1 for random.",
                ),
                io.Int.Input(
                    "port",
                    default=current_port,
                    min=1,
                    max=65535,
                    tooltip="The local port where the LM Studio server is running (default is 1234).",
                ),
                io.String.Input(
                    "host",
                    default="127.0.0.1",
                    tooltip="The host where the LM Studio server is running.",
                ),
                io.Boolean.Input(
                    "unload_model",
                    default=False,
                    tooltip=(
                        "Unload the LM Studio model after the request completes to free VRAM. "
                        "Attempts REST unload and falls back to the LM Studio SDK on localhost."
                    ),
                ),
                io.Combo.Input(
                    "inference_mode",
                    options=INFERENCE_MODES,
                    default="per_image",
                    tooltip=(
                        "Choose how to dispatch requests: per_image runs once per image; "
                        "grouped sends all images in a single request."
                    ),
                ),
                io.Combo.Input(
                    "offload_models",
                    options=OFFLOAD_OPTIONS,
                    default="true",
                    tooltip=(
                        "Controls whether to offload ComfyUI models from VRAM during LM Studio inference. "
                        "Auto uses ComfyUI memory info to decide."
                    ),
                ),
            ],
            outputs=[
                io.String.Output("captions"),
            ],
            not_idempotent=True,
        )

    @staticmethod
    def tensor_to_pil(image_tensor):
        i = 255.0 * image_tensor.cpu().numpy()
        i = np.clip(i, 0, 255).astype(np.uint8)
        return Image.fromarray(i)

    @classmethod
    def validate_inputs(cls, **kwargs):
        model_name, model_type = _extract_model_metadata(kwargs.get("model_name"))
        port = kwargs.get("port")
        host = (kwargs.get("host") or "").strip()
        message = kwargs.get("message") or ""
        image = kwargs.get("IMAGE")
        if not host:
            return "Host must be provided."
        if model_name in [NO_VL_MODELS_OPTION, NO_CONNECTION_OPTION, ""]:
            return (
                f"LM Studio integration not ready on port {port}. "
                "Check if LM Studio is running and has VL models downloaded."
            )
        if model_type == "llm" and image is not None:
            return "Selected model does not support images. Remove image input or choose a VLM."
        if not message.strip() and image is None:
            return "Provide at least one image or a non-empty message."
        return True

    @classmethod
    def execute(
        cls,
        model_name,
        message,
        temperature,
        seed,
        port,
        host,
        unload_model,
        inference_mode,
        offload_models,
        IMAGE=None,
    ) -> io.NodeOutput:
        save_config_port(port)

        model_name, model_type = _extract_model_metadata(model_name)

        offloaded = False
        if offload_models == "true":
            logger.info(
                "LMS: Offloading ComfyUI models from VRAM to RAM to make space for VL model."
            )
            model_management.unload_all_models()
            offloaded = True

        results = []
        base_url = _get_base_url(host, port)
        images = cls._normalize_images(IMAGE)

        with silence_lms_logs():
            try:
                if seed == -1:
                    seed = randint(0, 1_000_000_000)

                image_groups = cls._build_image_groups(
                    images,
                    inference_mode=inference_mode,
                )

                for group_index, image_group in enumerate(image_groups):
                    try:
                        if model_type == "llm" and image_group:
                            raise ValueError(
                                "Selected model does not support images. "
                                "Remove image input or choose a VLM."
                            )
                        messages = cls._build_messages(message, image_group)
                        payload = {
                            "model": model_name,
                            "messages": messages,
                            "temperature": temperature,
                        }
                        response = cls._post_chat_completion(
                            base_url,
                            payload,
                            retry_on_oom=(offload_models == "auto" and not offloaded),
                            on_retry=lambda: cls._offload_models_once(),
                        )
                        if isinstance(response, dict) and response.get("_offloaded"):
                            offloaded = True
                            response = response["response"]
                        data = response.json()
                        content = (
                            data.get("choices", [{}])[0]
                            .get("message", {})
                            .get("content")
                        )
                        if content:
                            results.append(str(content))
                        else:
                            results.append("Error: Model returned empty content")
                    except Exception as exc:
                        logger.error("LMS: Error processing request %s: %s", group_index, exc)
                        results.append(f"Error: {exc}")

            except Exception as exc:
                logger.error("LMS: Fatal error in process_images: %s", exc)
                raise RuntimeError(f"LM Studio Error: {exc}")
            finally:
                if unload_model:
                    cls._unload_model(host, port, model_name)

        if not results:
            raise RuntimeError("LMS: Process finished but returned no results. Check LM Studio logs.")

        return io.NodeOutput(results)

    @classmethod
    def _build_messages(cls, message: str, image_group):
        text = (message or "").strip()
        if not image_group:
            return [{"role": "user", "content": text}]
        content = []
        if text:
            content.append({"type": "text", "text": text})
        for image_tensor in image_group:
            data_uri = cls._tensor_to_data_uri(image_tensor)
            content.append({"type": "image_url", "image_url": {"url": data_uri}})
        return [{"role": "user", "content": content}]

    @classmethod
    def _tensor_to_data_uri(cls, image_tensor) -> str:
        pil_img = cls.tensor_to_pil(image_tensor)
        buffer = BytesIO()
        pil_img.save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
        return f"data:image/png;base64,{encoded}"

    @classmethod
    def _normalize_images(cls, image):
        if image is None:
            return []
        if isinstance(image, list):
            images = []
            for item in image:
                images.extend(cls._normalize_images(item))
            return images
        if hasattr(image, "shape") and len(image.shape) == 4:
            return [image[i] for i in range(image.shape[0])]
        return [image]

    @classmethod
    def _build_image_groups(cls, images, inference_mode: str):
        if not images:
            return [[]]
        if inference_mode == "per_image":
            return [[image] for image in images]
        return [images]

    @classmethod
    def _unload_model(cls, host: str, port: int, model_name: str) -> None:
        if host not in {"127.0.0.1", "localhost"}:
            logger.info("LMS: Skipping unload for remote host.")
            return
        try:
            from lmstudio import Client
        except Exception as exc:
            logger.warning("LMS: SDK unavailable for unload fallback: %s", exc)
            return
        try:
            client = Client(api_host=f"{host}:{port}")
            client.llm.model(model_name).unload()
            logger.info("LMS: Unloaded model %s via SDK fallback.", model_name)
        except Exception as exc:
            logger.warning("LMS: SDK unload fallback failed for %s: %s", model_name, exc)

    @classmethod
    def _should_offload_models(cls, mode: str) -> bool:
        if mode == "false":
            return False
        if mode == "true":
            return True
        return False

    @classmethod
    def _offload_models_once(cls) -> None:
        logger.info(
            "LMS: Auto offload triggered after memory error. Offloading ComfyUI models."
        )
        model_management.unload_all_models()

    @classmethod
    def _post_chat_completion(
        cls,
        base_url: str,
        payload: dict,
        retry_on_oom: bool,
        on_retry,
    ):
        try:
            response = requests.post(
                f"{base_url}/chat/completions",
                json=payload,
                timeout=120,
            )
            response.raise_for_status()
            return response
        except requests.HTTPError as exc:
            if retry_on_oom and cls._is_memory_error(exc.response):
                on_retry()
                retry_response = requests.post(
                    f"{base_url}/chat/completions",
                    json=payload,
                    timeout=120,
                )
                retry_response.raise_for_status()
                return {"response": retry_response, "_offloaded": True}
            raise

    @staticmethod
    def _is_memory_error(response) -> bool:
        if response is None:
            return False
        try:
            data = response.json()
            message = str(data.get("error") or data.get("message") or data)
        except Exception:
            message = response.text
        message = (message or "").lower()
        return any(
            marker in message
            for marker in ("out of memory", "oom", "insufficient", "memory")
        )
        free_memory_fn = getattr(model_management, "get_free_memory", None)
        total_memory_fn = getattr(model_management, "get_total_memory", None)
        if callable(free_memory_fn):
            try:
                free_mem = free_memory_fn()
                total_mem = total_memory_fn() if callable(total_memory_fn) else None
                if total_mem:
                    return free_mem < total_mem * 0.2
                return free_mem < 2 * 1024**3
            except Exception:
                return True
        return True


def _format_model_option(model_id: str, model_type: str | None, state: str | None) -> str:
    model_type = model_type or "unknown"
    prefix = "* " if state == "loaded" else ""
    return f"{prefix}{model_id} [{model_type}]"


def _extract_model_metadata(option: str | None) -> tuple[str, str | None]:
    if not option:
        return "", None
    if option in [NO_VL_MODELS_OPTION, NO_CONNECTION_OPTION]:
        return option, None
    cleaned = option[2:] if option.startswith("* ") else option
    base, _, meta = cleaned.partition(" [")
    model_type = None
    if meta:
        meta = meta.rstrip("]")
        parts = [part.strip() for part in meta.split(",")]
        if parts:
            model_type = parts[0] or None
    return base, model_type
