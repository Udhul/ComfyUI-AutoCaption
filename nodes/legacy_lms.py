import numpy as np
from PIL import Image
import os
import folder_paths
import uuid
import hashlib
import configparser
import json
import logging
from contextlib import contextmanager
from random import randint
import atexit

import comfy.model_management as model_management
from lmstudio import Client, Chat, prepare_image

logger = logging.getLogger(__name__)

# Setup config path in the same directory as the script
# Using the module's directory instead of the original location
CONFIG_PATH = os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "config", "lms_config.ini")

# Global variable to reuse the client across the session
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
        logger.info(f"LMS: Creating singleton client on port {port}")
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
        except:
            pass
        _LMS_CLIENT_INSTANCE = None
    logger.info("LM Studio Client Closed")

# Register the cleanup function to run when ComfyUI exits
atexit.register(cleanup_lms_client)

def get_config_port():
    """Read the port from the ini file, default to 1234 if not found."""
    config = configparser.ConfigParser()
    if os.path.exists(CONFIG_PATH):
        try:
            config.read(CONFIG_PATH)
            return config.getint("LMStudio", "port", fallback=1234)
        except Exception:
            return 1234
    return 1234

def save_config_port(port):
    """Save the current port to the ini file."""
    config = configparser.ConfigParser()
    if not config.has_section("LMStudio"):
        config.add_section("LMStudio")
    config.set("LMStudio", "port", str(port))
    try:
        with open(CONFIG_PATH, "w") as configfile:
            config.write(configfile)
    except Exception as e:
        logger.warning(f"LMS: Error saving config: {e}")

NO_CONNECTION_OPTION = "Start LM Studio Server & Refresh"
NO_VL_MODELS_OPTION = "No Vision Language Models Found"

def get_available_vl_models(port:str | int = 1234) -> list[str]:
    """Get available vision language models. Return list of strings"""
    try:
        # Use api client, allowing hot refresh if lm studio server connection
        client = get_lms_client(port)
        with silence_lms_logs():
            available_models = client.list_downloaded_models()
        vl_model_names = []
        
        for model in available_models:
            # Find VL models
            if hasattr(model, 'info') and getattr(model.info, 'vision', False):
                # Populate list of model keys
                try:
                    vl_model_names.append(model.info.model_key)
                except:
                    continue
        
        if not vl_model_names:
            return [NO_VL_MODELS_OPTION]
        return vl_model_names
    except Exception as e:
        logger.error(f"LM Studio SDK Connection Error on port {port}: {e}")
        return [NO_CONNECTION_OPTION]


class LMStudioCaptioner:
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(cls):
        # Read the port from the persistent config file for the UI refresh
        current_port = get_config_port()
        models = get_available_vl_models(port=current_port)
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "The input image(s) to be analyzed by the vision-language model."}),
                "model_name": (models, {"default": models[-1] if models else "", "tooltip": "Select the Vision-Language (VL) model currently loaded or available in LM Studio."}),
                "message": ("STRING", {
                    "multiline": True, 
                    "default": "Describe this image in one paragraph. Output the description raw text only. Nothing else.",
                    "tooltip": "The message to the model: Prompt, instructions or question to ask the model about the image."
                }),
                "temperature": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 1.0, "step": 0.01, "display": "number", "tooltip": "Controls randomness: Lowering results in less random completions. As the temperature approaches zero, the model will become deterministic and repetitive."}),
                "seed": ("INT", {"default": -1, "min": -1, "max": 0xffffffffffffffff, "tooltip": "The seed for the random number generator. Set to -1 for random."}),
                "port": ("INT", {"default": current_port, "min": 1, "max": 65535, "tooltip": "The local port where the LM Studio server is running (default is 1234)."}),
            },
        }

    DESCRIPTION = "Captions images using Vision-Language Models (VLM) via LM Studio. Processes batches of images and returns a list of text descriptions."
    RETURN_TYPES = ("STRING",)
    OUTPUT_IS_LIST = (True,)
    FUNCTION = "process_images"
    CATEGORY = "autocaption/legacy"
    RETURN_NAMES = ("captions",)
    OUTPUT_TOOLTIPS = ("A list of generated text descriptions for each processed image.",)

    def tensor_to_pil(self, image_tensor):
        """Convert ComfyUI [H, W, C] tensor to PIL Image."""
        # ComfyUI tensors is normally [B, H, W, C] - process one layer at a time
        i = 255. * image_tensor.cpu().numpy()
        i = np.clip(i, 0, 255).astype(np.uint8)
        return Image.fromarray(i)

    def process_images(self, image, model_name, message, temperature, seed, port):
        # Save the current port to the ini config for future refreshes
        save_config_port(port)
        
        # Validate model-choice
        if model_name in [NO_VL_MODELS_OPTION, NO_CONNECTION_OPTION, ""]:
            raise ValueError(f"LM Studio integration not ready on port {port}. Check if LM Studio is running and has VL models downloaded.")

        # 1. Force offload ComfyUI models from VRAM to RAM
        logger.info("LMS: Offloading ComfyUI models from VRAM to RAM to make space for VL model.")
        model_management.unload_all_models()

        results = []
        model = None
        client = get_lms_client(port) # Reuse existing client or create a new one
        temp_dir = folder_paths.get_temp_directory() # Get ComfyUI temp directory for giving images to lm studio
        
        # Silence the crappy, overly verbose lmstudio logs
        with silence_lms_logs():
            try:
                # Prepare model config
                batch_size = image.shape[0]
                if seed == -1:
                    seed = randint(0, 1_000_000_000)

                # Set keep_model_in_ram as a flag here (can be made a widget later)
                # This ensures the model stays in System RAM for fast reloading, but unloads from VRAM.
                keep_model_in_ram = True 
                
                # TODO: We may want to be able to control which device the model is loaded to. Look into this class:
                # class LlmLoadModelConfig(LMStudioStruct["LlmLoadModelConfigDict"], kw_only=True):
                #     gpu: GpuSetting | None = None
                # ->
                # class GpuSetting(LMStudioStruct["GpuSettingDict"], kw_only=True):
                #     ratio: LlmLlamaAccelerationOffloadRatio | None = None
                #     main_gpu: int | None = field(name="mainGpu", default=None)
                #     split_strategy: LlmSplitStrategy | None = field(name="splitStrategy", default=None)
                #     disabled_gpus: Sequence[int] | None = field(name="disabledGpus", default=None)
                model_config = {
                    "seed": seed,
                    "keepModelInMemory": keep_model_in_ram
                }

                # Load model with params
                model = client.llm.model(model_name, config=model_config)

                # Batch processing (image tensor is [B, H, W, C])
                for i in range(batch_size):
                    temp_file_path = None
                    try:
                        pil_img = self.tensor_to_pil(image[i])
                        
                        # Generate a unique filename in ComfyUI temp folder
                        file_name = f"lms_vlm_temp_{uuid.uuid4()}.png"
                        temp_file_path = os.path.join(temp_dir, file_name)
                        
                        # Save image to temp path
                        pil_img.save(temp_file_path, format='PNG')
                        
                        # Prepare image for sdk using the absolute file path
                        image_handle = prepare_image(temp_file_path)
                        
                        # Start fresh chat and add message with image handle
                        chat = Chat()
                        chat.add_user_message(message, images=[image_handle])
                        
                        # Prepare config with temperature and seed
                        prediction_config = {"temperature": temperature}
                        
                        # Send chat object to model with config
                        response = model.respond(chat, config=prediction_config)
                        
                        # Ensure we actually got content back before appending
                        if response and hasattr(response, 'content'):
                            results.append(str(response.content))
                        else:
                            results.append("Error: Model returned empty content")

                    except Exception as e:
                        logger.error(f"LMS: Error processing image {i}: {e}")
                        results.append(f"Error: {str(e)}")
                    finally:
                        # Cleanup temporary file immediately after use
                        if temp_file_path and os.path.exists(temp_file_path):
                            try:
                                os.remove(temp_file_path)
                            except Exception as e:
                                logger.warning(f"LMS: Could not remove temp file: {e}")

            except Exception as e:
                # Catch outer errors (connection, model loading) and log them
                logger.error(f"LMS: Fatal error in process_images: {e}")
                raise RuntimeError(f"LM Studio Error: {e}")

            finally:
                # Release VRAM immediately TODO: We may want to control whether to unload with a widget setting.
                if model is not None:
                    try:
                        logger.info(f"LMS: Unloading {model_name} from VRAM...")
                        model.unload()
                    except Exception as e:
                        logger.warning(f"LMS: Failed to unload model: {e}")

        # Ensure we return a valid list even if something went wrong internally
        if not results:
            raise RuntimeError("LMS: Process finished but returned no results. Check LM Studio logs.")

        return (results,)
