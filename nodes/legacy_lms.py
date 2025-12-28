import configparser
import logging
import os
import uuid
from contextlib import contextmanager
from random import randint
import atexit

import numpy as np
from PIL import Image
import folder_paths
import comfy.model_management as model_management
from lmstudio import Client, Chat, prepare_image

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


def get_lms_client(port):
    global _LMS_CLIENT_INSTANCE
    if _LMS_CLIENT_INSTANCE is None:
        logger.info("LMS: Creating singleton client on port %s", port)
        with silence_lms_logs():
            _LMS_CLIENT_INSTANCE = Client(api_host=f"127.0.0.1:{port}")
    return _LMS_CLIENT_INSTANCE


def cleanup_lms_client():
    """Close the global LM Studio client on shutdown."""
    global _LMS_CLIENT_INSTANCE
    if _LMS_CLIENT_INSTANCE is not None:
        try:
            with silence_lms_logs():
                _LMS_CLIENT_INSTANCE.close()
        except Exception:
            pass
        _LMS_CLIENT_INSTANCE = None
    logger.info("LM Studio Client Closed")


atexit.register(cleanup_lms_client)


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


def get_available_vl_models(port: str | int = 1234) -> list[str]:
    """Get available vision language models. Return list of strings."""
    try:
        client = get_lms_client(port)
        with silence_lms_logs():
            available_models = client.list_downloaded_models()
        vl_model_names = []

        for model in available_models:
            if hasattr(model, "info") and getattr(model.info, "vision", False):
                try:
                    vl_model_names.append(model.info.model_key)
                except Exception:
                    continue

        if not vl_model_names:
            return [NO_VL_MODELS_OPTION]
        return vl_model_names
    except Exception as exc:
        logger.error("LM Studio SDK Connection Error on port %s: %s", port, exc)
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
                    "image",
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
                io.Combo.Input(
                    "inference_mode",
                    options=INFERENCE_MODES,
                    default="per_image",
                    tooltip=(
                        "Choose how to dispatch requests: per_image runs once per image; "
                        "grouped sends multiple images in a single request."
                    ),
                ),
                io.Int.Input(
                    "images_per_request",
                    default=0,
                    min=0,
                    max=128,
                    tooltip=(
                        "When inference_mode is grouped, controls how many images are sent per request. "
                        "Use 0 to send all images in one request."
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
        model_name = kwargs.get("model_name")
        port = kwargs.get("port")
        message = kwargs.get("message") or ""
        image = kwargs.get("image")
        if model_name in [NO_VL_MODELS_OPTION, NO_CONNECTION_OPTION, ""]:
            return (
                f"LM Studio integration not ready on port {port}. "
                "Check if LM Studio is running and has VL models downloaded."
            )
        if kwargs.get("images_per_request", 0) < 0:
            return "images_per_request must be 0 or greater."
        if not message.strip() and image is None:
            return "Provide at least one image or a non-empty message."
        return True

    @classmethod
    def execute(
        cls,
        image,
        model_name,
        message,
        temperature,
        seed,
        port,
        inference_mode,
        images_per_request,
        offload_models,
    ) -> io.NodeOutput:
        save_config_port(port)

        if cls._should_offload_models(offload_models):
            logger.info(
                "LMS: Offloading ComfyUI models from VRAM to RAM to make space for VL model."
            )
            model_management.unload_all_models()

        results = []
        model = None
        client = get_lms_client(port)
        temp_dir = folder_paths.get_temp_directory()
        images = cls._normalize_images(image)

        with silence_lms_logs():
            try:
                if seed == -1:
                    seed = randint(0, 1_000_000_000)

                keep_model_in_ram = True
                model_config = {
                    "seed": seed,
                    "keepModelInMemory": keep_model_in_ram,
                }

                model = client.llm.model(model_name, config=model_config)

                image_groups = cls._build_image_groups(
                    images,
                    inference_mode=inference_mode,
                    images_per_request=images_per_request,
                )

                for group_index, image_group in enumerate(image_groups):
                    temp_file_paths = []
                    try:
                        image_handles = []
                        for image_tensor in image_group:
                            pil_img = cls.tensor_to_pil(image_tensor)
                            file_name = f"lms_vlm_temp_{uuid.uuid4()}.png"
                            temp_file_path = os.path.join(temp_dir, file_name)
                            pil_img.save(temp_file_path, format="PNG")
                            temp_file_paths.append(temp_file_path)
                            image_handles.append(prepare_image(temp_file_path))

                        chat = Chat()
                        if image_handles:
                            chat.add_user_message(message, images=image_handles)
                        else:
                            chat.add_user_message(message)

                        prediction_config = {"temperature": temperature}
                        response = model.respond(chat, config=prediction_config)

                        if response and hasattr(response, "content"):
                            results.append(str(response.content))
                        else:
                            results.append("Error: Model returned empty content")
                    except Exception as exc:
                        logger.error("LMS: Error processing request %s: %s", group_index, exc)
                        results.append(f"Error: {exc}")
                    finally:
                        for temp_file_path in temp_file_paths:
                            if temp_file_path and os.path.exists(temp_file_path):
                                try:
                                    os.remove(temp_file_path)
                                except Exception as exc:
                                    logger.warning("LMS: Could not remove temp file: %s", exc)

            except Exception as exc:
                logger.error("LMS: Fatal error in process_images: %s", exc)
                raise RuntimeError(f"LM Studio Error: {exc}")
            finally:
                if model is not None:
                    try:
                        logger.info("LMS: Unloading %s from VRAM...", model_name)
                        model.unload()
                    except Exception as exc:
                        logger.warning("LMS: Failed to unload model: %s", exc)

        if not results:
            raise RuntimeError("LMS: Process finished but returned no results. Check LM Studio logs.")

        return io.NodeOutput(results)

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
    def _build_image_groups(cls, images, inference_mode: str, images_per_request: int):
        if not images:
            return [[]]
        if inference_mode == "per_image":
            return [[image] for image in images]
        if images_per_request <= 0:
            return [images]
        return [
            images[i : i + images_per_request]
            for i in range(0, len(images), images_per_request)
        ]

    @classmethod
    def _should_offload_models(cls, mode: str) -> bool:
        if mode == "false":
            return False
        if mode == "true":
            return True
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
