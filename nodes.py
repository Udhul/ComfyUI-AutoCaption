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
CONFIG_PATH = os.path.join(os.path.dirname(os.path.realpath(__file__)), "lms_config.ini")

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
    CATEGORY = "image/captioning"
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

class PrintText:
    """
    Utility node that prints text strings to console (for debugging).
    Prints each string in light blue color.
    """
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {"forceInput": True, "tooltip": "The text or list of strings to be printed to the console."}),
            },
            "optional": {
                "prefix": ("STRING", {"default": "DEBUG", "tooltip": "An optional label to display before the printed text for easier identification."}),
            },
        }

    DESCRIPTION = "Prints text strings to the system console with light blue coloring. Supports both single strings and lists (which are formatted as JSON)."
    RETURN_TYPES = ()
    INPUT_IS_LIST = True
    FUNCTION = "print_text"
    CATEGORY = "utils/debug"
    OUTPUT_NODE = True

    def print_text(self, text = None, prefix=["DEBUG"]):
        if text is None:
            return ()
        # Get the actual prefix string (usually the first item in the list)
        actual_prefix = prefix[0] if isinstance(prefix, list) else prefix
        # Unpack single item list
        if len(text) == 1:
            output_content = text[0]

        # If multiple items, format it as JSON
        else:
            try:
                output_content = json.dumps(text, indent=2, ensure_ascii=False)
            except (TypeError, ValueError):
                output_content = str(text)

        # Print with light blue colora and custom prefix
        print(f"\033[94m{actual_prefix}{output_content}\033[0m")
        return ()

# Helper to allow any type connection
class AnyType(str):
    def __ne__(self, __value: object) -> bool:
        return False

any_type = AnyType("*")

class IterableIndexSelector:
    """
    Helper node to pick a specific index from a list or forward single values.
    """
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "input_data": (any_type, {
                    "forceInput": True, 
                    "tooltip": "The list or collection of items you want to pick from."
                }),
                "index": ("INT", {
                    "default": 0, 
                    "min": -1000000, 
                    "max": 1000000, 
                    "tooltip": "The index to select. 0 is the first item, -1 is the last item."
                }),
            },
        }
    
    DESCRIPTION = "A utility node that extracts a single element from a list or batch based on the provided index. Supports negative indexing and handles out-of-bounds errors by returning the last available item."
    INPUT_IS_LIST = True
    RETURN_TYPES = (any_type,)
    FUNCTION = "select_index"
    CATEGORY = "utils/logic"
    OUTPUT_TOOLTIPS = ("The specific item extracted from the input data at the chosen index.",)

    def select_index(self, input_data, index):
        # 1. ComfyUI wraps all inputs in lists when INPUT_IS_LIST is True.
        # Index is usually [0] if it comes from a widget.
        real_index = index[0] if isinstance(index, list) else index

        # 2. Extract the actual data. 
        # If input_data is a list containing our list (nested list from batch nodes):
        if isinstance(input_data, list) and len(input_data) > 0:
            # If the first element is itself a list, it's likely the list we want to index into
            if isinstance(input_data[0], list):
                work_list = input_data[0]
            else:
                work_list = input_data
            
            try:
                # Return isolated value (not wrapped in a list for downstream nodes)
                return (work_list[real_index],)
            except IndexError:
                logger.error(f"Selector Error: Index {real_index} out of range (Length: {len(work_list)}). Returning last item.")
                return (work_list[-1],)
        
        # Fallback: if not a list, return as is
        return (input_data,)



class ShowText:
    def __init__(self):
        """Formatting handled by the frontend (js/show_text.js)"""
        pass

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {
                    "forceInput": True, 
                    "tooltip": "The input text or list of strings to be displayed and indexed."
                }),
                "index": ("INT", {
                    "default": 0, 
                    "min": -100000000, 
                    "max": 100000000, 
                    "tooltip": "The index of the item. Positive numbers are clamped to the end. Negative numbers use reverse indexing (clamped to start if out of range)."
                }),
            },
        }

    DESCRIPTION = "Displays text inside the node. Formats lists with indices and visual separators in the UI."
    INPUT_IS_LIST = True
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("selected_text",)
    OUTPUT_TOOLTIPS = ("The specific text string at the chosen index.",)
    FUNCTION = "display_text"
    CATEGORY = "utils/debug"
    OUTPUT_NODE = True

    def display_text(self, text, index):
        # text is a list of lists due to INPUT_IS_LIST=True. 
        # We flatten the input to get the actual list of strings.
        flat_text = [item for sublist in text for item in (sublist if isinstance(sublist, list) else [sublist])]
        
        # Get the index value (it arrives as a list of one integer)
        idx = index[0] if isinstance(index, list) else index
        
        selected_text = ""
        num_items = len(flat_text)

        if num_items > 0:
            if idx >= 0:
                # Clamp positive index to the last available element
                clamped_idx = min(idx, num_items - 1)
                selected_text = flat_text[clamped_idx]
            else:
                # Handle negative indexing
                if idx < -num_items:
                    # If out of negative range, clamp to the first element
                    selected_text = flat_text[0]
                else:
                    # Use standard Python reverse indexing
                    selected_text = flat_text[idx]
        else:
            selected_text = "Error: Input list is empty."

        # Send the raw list to the frontend and return the selected string to output
        return {"ui": {"text": text}, "result": (selected_text,)}
    
    @classmethod
    def IS_CHANGED(cls, text, index):
        # Hash the string representation of the text to track changes
        try:
            return hashlib.md5((str(text) + str(index)).encode()).hexdigest()
        except:
            return ""

