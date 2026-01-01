import base64
import configparser
import logging
import os
import threading
import hashlib
from contextlib import contextmanager
from io import BytesIO
from random import randint
import atexit

import numpy as np
from PIL import Image
import comfy.model_management as model_management
import comfy.utils as comfy_utils
import requests

from comfy_api.latest import io

logger = logging.getLogger(__name__)

CONFIG_PATH = os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "lms_config.ini")
_LMS_CLIENT_INSTANCE = None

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


def get_lms_client(host: str, port: int):
    global _LMS_CLIENT_INSTANCE
    if _LMS_CLIENT_INSTANCE is None:
        from lmstudio import Client
        with silence_lms_logs():
            _LMS_CLIENT_INSTANCE = Client(api_host=f"{host}:{port}")
    return _LMS_CLIENT_INSTANCE


def cleanup_lms_client():
    """Close the global LM Studio client on shutdown."""
    global _LMS_CLIENT_INSTANCE
    if _LMS_CLIENT_INSTANCE is None:
        return
    try:
        with silence_lms_logs():
            _LMS_CLIENT_INSTANCE.close()
    except Exception:
        pass
    _LMS_CLIENT_INSTANCE = None


atexit.register(cleanup_lms_client)


def get_config_settings() -> dict:
    """Read LM Studio settings from the ini file."""
    config = configparser.ConfigParser()
    if os.path.exists(CONFIG_PATH):
        try:
            config.read(CONFIG_PATH)
        except Exception:
            return {"host": "127.0.0.1", "port": 1234}
    section = config["LMStudio"] if config.has_section("LMStudio") else {}
    host = section.get("host", "127.0.0.1")
    port = section.get("port", 1234)
    return {"host": host, "port": port}


def save_config_settings(host: str, port: int) -> None:
    """Save the current host and port to the ini file."""
    config = configparser.ConfigParser()
    if not config.has_section("LMStudio"):
        config.add_section("LMStudio")
    config.set("LMStudio", "host", str(host))
    config.set("LMStudio", "port", str(port))
    try:
        with open(CONFIG_PATH, "w") as configfile:
            config.write(configfile)
    except Exception as exc:
        logger.warning("LMS: Error saving config: %s", exc)


NO_CONNECTION_OPTION = "Start LM Studio Server & Refresh"
NO_MODELS_OPTION = "No LLM or VLM Models Found"
INFERENCE_MODES = ["per_input", "grouped"]


def get_available_models(host: str = "127.0.0.1", port: str | int = 1234) -> list[str]:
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
            model_type = (model.get("type") or model.get("model_type") or "").lower()
            if model_type not in {"llm", "vlm"}:
                continue
            state = model.get("state")
            options.append(_format_model_option(model_id, model_type, state))
        if not options:
            return [NO_MODELS_OPTION]
        return options
    except Exception as exc:
        logger.error("LM Studio connection error on port %s: %s", port, exc)
        return [NO_CONNECTION_OPTION]

def _coerce_scalar(value):
    if isinstance(value, (list, tuple)):
        if not value:
            return None
        return value[0]
    return value


def _coerce_input_types(value):
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


class LMStudioCaptioner(io.ComfyNode):
    """Captions images using (Vision) Language Models (VLM/LLM) via LM Studio."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        settings = get_config_settings()
        current_host = settings["host"]
        current_port = settings["port"]
        models = get_available_models(host=current_host, port=current_port)
        default_model = models[-1] if models else ""
        return io.Schema(
            node_id="AutoCaptionLMStudioCaptioner",
            display_name="LMStudio Captioner (Legacy)",
            category="autocaption",
            description=(
                "Captions images using (Vision) Language Models (VLM/LLM) via LM Studio. "
                "Supports text-only prompts, per-image batching, or grouped image inference."
                "Requires at least one message or image as input."
            ),
            inputs=[
                io.Image.Input(
                    "IMAGE",
                    tooltip="(Optional) The input image(s) to be analyzed by the vision-language model.",
                    optional=True,
                ),
                io.Combo.Input(
                    "model_name",
                    options=models,
                    default=default_model,
                    display_name="Model",
                    tooltip="Select a model available in LM Studio.",
                ),
                io.String.Input(
                    "message",
                    multiline=True,
                    display_name="Text Prompt",
                    default=(
                        "Describe this image in one paragraph. Output the description raw text only. "
                        "Nothing else."
                    ),
                    tooltip=(
                        "(Optional) The message to the model: Prompt, instructions or question to ask the model."
                    ),
                ),
                io.Combo.Input(
                    "inference_mode",
                    options=INFERENCE_MODES,
                    default="per_input",
                    display_name="Inference Mode",
                    tooltip=(
                        "Choose how to dispatch requests:"
                        "'per_input' pairs items and repeats the last image/text when counts differ; "
                        "'grouped' sends all images with concatenated text in a single request."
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
                        "Controls randomness: As the temperature approaches zero, the model becomes more deterministic and repetitive."
                        "- Lowering will make the model better at instruction following."
                        "- Raising will make the model more creative."
                    ),
                ),
                io.Int.Input(
                    "seed",
                    default=0,
                    min=0,
                    max=0xFFFFFFFFFFFFFFFF,
                    tooltip="The seed for the random number generator.",
                ),
                io.String.Input(
                    "host",
                    default=current_host,
                    tooltip="The host where the LM Studio server is running.",
                ),
                io.Int.Input(
                    "port",
                    default=current_port,
                    min=1,
                    max=65535,
                    tooltip="The local port where the LM Studio server is running (default is 1234).",
                ),
                io.Boolean.Input(
                    "offload_models",
                    default=True,
                    display_name="Offload ComfyUI Models Before",
                    tooltip="Offload ComfyUI models from VRAM before LM Studio inference.",
                ),
                io.Boolean.Input(
                    "unload_model",
                    default=True,
                    display_name="Offload LM Studio Model After",
                    tooltip="Offload the LM Studio model after the request completes to free VRAM.",
                ),
            ],
            outputs=[
                io.String.Output("captions", is_output_list=True),
            ],
            hidden=[io.Hidden.unique_id],
            is_input_list=True,
        )

    @staticmethod
    def tensor_to_pil(image_tensor):
        i = 255.0 * image_tensor.cpu().numpy()
        i = np.clip(i, 0, 255).astype(np.uint8)
        return Image.fromarray(i)

    @classmethod
    def validate_inputs(
        cls,
        message=None,
        IMAGE=None,
        model_name=None,
        host=None,
        port=None,
        input_types=None,
        **kwargs,
    ):
        input_types = _coerce_input_types(input_types)
        model_value = _coerce_scalar(model_name)
        model_name, model_type = _extract_model_metadata(model_value)
        host_value = _coerce_scalar(host)
        host = (host_value or "").strip()
        port = _coerce_scalar(port)
        image = IMAGE
        
        # Check if message is linked:
        # 1. input_types is a dict/list containing "message"
        # 2. OR message is None (implies it was not passed as a widget value)
        is_message_linked = (message is None)
        if not is_message_linked and input_types:
            if isinstance(input_types, dict):
                is_message_linked = "message" in input_types
            elif isinstance(input_types, list):
                is_message_linked = any(
                    isinstance(entry, dict) and "message" in entry for entry in input_types
                ) or ("message" in input_types)

        if not host:
            return "Host must be provided."
        if model_name in [NO_MODELS_OPTION, NO_CONNECTION_OPTION, ""]:
            return (
                f"LM Studio integration not ready on port {port}. "
                "Check if LM Studio is running and has models downloaded."
            )
        if model_type == "llm" and image is not None:
            return "Selected model does not support images. Remove image input or choose a VLM."
        
        # If message is linked, we assume validity (it will be checked at runtime if empty)
        if is_message_linked:
            return True

        normalized_messages = cls._normalize_messages(message)
        if image is None and not any(text.strip() for text in normalized_messages):
            return "Provide at least one non-empty message or an image."
        return True

    @classmethod
    def execute(
        cls,
        model_name,
        message,
        temperature,
        seed,
        host,
        port,
        unload_model,
        offload_models,
        inference_mode,
        unique_id=None,
        IMAGE=None,
    ) -> io.NodeOutput:
        host = _coerce_scalar(host)
        host = (host or "").strip()
        port = _coerce_scalar(port)
        temperature = _coerce_scalar(temperature)
        seed = _coerce_scalar(seed)
        unload_model = _coerce_scalar(unload_model)
        offload_models = _coerce_scalar(offload_models)
        inference_mode = _coerce_scalar(inference_mode)
        save_config_settings(host, port)

        model_value = _coerce_scalar(model_name)
        model_name, model_type = _extract_model_metadata(model_value)
        if model_type == "llm" and IMAGE is not None:
            raise RuntimeError(
                "Selected model does not support images. Remove image input or choose a VLM."
            )

        if offload_models:
            logger.info(
                "LMS: Offloading ComfyUI models from VRAM to RAM to make space for LM Studio model."
            )
            model_management.unload_all_models()

        results = []
        base_url = _get_base_url(host, port)
        images = cls._normalize_images(IMAGE)
        messages = cls._normalize_messages(message)
        
        # Runtime check for content
        if not images and not any(text.strip() for text in messages):
            raise RuntimeError("Provide at least one non-empty message or an image.")
            
        keep_model_in_ram = True # Keep lms model in system RAM when offloading from VRAM
        request_groups = cls._build_request_groups(
            images,
            messages,
            inference_mode=inference_mode,
        )
        progress = comfy_utils.ProgressBar(len(request_groups), node_id=unique_id)

        with silence_lms_logs():
            try:
                if model_management.processing_interrupted():
                    logger.info("LMS: Processing interrupted by user.")
                    return io.NodeOutput(block_execution="Execution interrupted.")

                for group_index, (text, image_group) in enumerate(request_groups):
                    try:
                        if model_management.processing_interrupted():
                            logger.info("LMS: Processing interrupted by user.")
                            return io.NodeOutput(block_execution="Execution interrupted.")
                        messages_payload = cls._build_messages(text, image_group)
                        payload = {
                            "model": model_name,
                            "messages": messages_payload,
                            "temperature": temperature,
                            "seed": seed,
                            "keepModelInMemory": keep_model_in_ram
                        }
                        response = cls._post_with_interrupt(
                            f"{base_url}/chat/completions",
                            payload,
                        )
                        if response is None:
                            logger.info("LMS: Processing interrupted by user.")
                            raise model_management.InterruptProcessingException()
                        response.raise_for_status()
                        data = response.json()
                        content = (
                            data.get("choices", [{}])[0]
                            .get("message", {})
                            .get("content")
                        )
                        if model_management.processing_interrupted():
                            logger.info("LMS: Processing interrupted by user.")
                            raise model_management.InterruptProcessingException()
                        if not content:
                            raise RuntimeError("Model returned empty content.")
                        results.append(str(content))
                        progress.update_absolute(group_index + 1)
                    except model_management.InterruptProcessingException:
                        raise
                    except Exception as exc:
                        logger.error("LMS: Error processing request %s: %s", group_index, exc)
                        raise RuntimeError(f"LM Studio Error: {exc}") from exc

            except model_management.InterruptProcessingException:
                raise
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
    def _post_with_interrupt(cls, url: str, payload: dict):
        result = {"response": None, "error": None}

        def run_request():
            try:
                result["response"] = requests.post(
                    url,
                    json=payload,
                    timeout=120,
                )
            except Exception as exc:
                result["error"] = exc

        thread = threading.Thread(target=run_request, daemon=True)
        thread.start()

        while thread.is_alive():
            if model_management.processing_interrupted():
                return None
            thread.join(0.1)

        if result["error"]:
            raise result["error"]
        return result["response"]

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
            if len(image) == 1 and isinstance(image[0], list):
                image = image[0]
            elif len(image) == 1 and hasattr(image[0], "shape") and len(image[0].shape) == 4:
                image = image[0]
            else:
                images = []
                for item in image:
                    images.extend(cls._normalize_images(item))
                return images
        if hasattr(image, "shape") and len(image.shape) == 4:
            return [image[i] for i in range(image.shape[0])]
        return [image]

    @classmethod
    def _normalize_messages(cls, message):
        if message is None:
            return []
        if isinstance(message, (list, tuple)):
            messages = []
            for item in message:
                if item is None:
                    continue
                messages.extend(cls._normalize_messages(item))
            return messages
        return [str(message)]

    @staticmethod
    def _hash_value(digest, value) -> None:
        if isinstance(value, (list, tuple)):
            digest.update(f"list:{len(value)}".encode())
            for item in value:
                LMStudioCaptioner._hash_value(digest, item)
            return
        if isinstance(value, (bytes, bytearray)):
            digest.update(value)
            return
        if hasattr(value, "detach") and hasattr(value, "cpu") and hasattr(value, "numpy"):
            array = value.detach().cpu().numpy()
            digest.update(str(array.shape).encode())
            digest.update(str(array.dtype).encode())
            digest.update(array.tobytes())
            return
        digest.update(str(value).encode())

    @classmethod
    def fingerprint_inputs(cls, **kwargs) -> str:
        digest = hashlib.sha256()
        model_value = _coerce_scalar(kwargs.get("model_name"))
        model_name, model_type = _extract_model_metadata(model_value)
        cls._hash_value(digest, model_name)
        cls._hash_value(digest, model_type)
        cls._hash_value(digest, cls._normalize_messages(kwargs.get("message")))
        cls._hash_value(digest, cls._normalize_images(kwargs.get("IMAGE")))
        cls._hash_value(digest, _coerce_scalar(kwargs.get("temperature")))
        cls._hash_value(digest, _coerce_scalar(kwargs.get("seed")))
        cls._hash_value(digest, _coerce_scalar(kwargs.get("host")))
        cls._hash_value(digest, _coerce_scalar(kwargs.get("port")))
        cls._hash_value(digest, _coerce_scalar(kwargs.get("unload_model")))
        cls._hash_value(digest, _coerce_scalar(kwargs.get("offload_models")))
        cls._hash_value(digest, _coerce_scalar(kwargs.get("inference_mode")))
        return digest.hexdigest()

    @classmethod
    def _build_request_groups(cls, images, messages, inference_mode: str):
        if inference_mode == "grouped":
            grouped_text = "\n\n".join(text for text in messages if text.strip())
            return [(grouped_text, images)]
        image_count = len(images)
        message_count = len(messages)
        total = max(image_count, message_count, 1)
        groups = []
        for idx in range(total):
            if message_count:
                text = messages[idx] if idx < message_count else messages[-1]
            else:
                text = ""
            if image_count:
                image = images[idx] if idx < image_count else images[-1]
                image_group = [image]
            else:
                image_group = []
            groups.append((text, image_group))
        return groups

    @classmethod
    def _unload_model(cls, host: str, port: int, model_name: str) -> None:
        if host not in {"127.0.0.1", "localhost"}:
            logger.info("LMS: Skipping unload for remote host.")
            return
        try:
            client = get_lms_client(host, port)
            with silence_lms_logs():
                client.llm.model(model_name).unload()
            logger.info("LMS: Unloaded model %s via SDK fallback.", model_name)
        except Exception as exc:
            logger.warning("LMS: SDK unload fallback failed for %s: %s", model_name, exc)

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
        return f"{model_id} [{model_type}]"


def _extract_model_metadata(option: str | None) -> tuple[str, str | None]:
    if not option:
        return "", None
    if option in [NO_MODELS_OPTION, NO_CONNECTION_OPTION]:
        return option, None
    base, _, meta = option.partition(" [")
    model_type = None
    if meta:
        meta = meta.rstrip("]")
        parts = [part.strip() for part in meta.split(",")]
        if parts:
            model_type = parts[0] or None
    return base, model_type
