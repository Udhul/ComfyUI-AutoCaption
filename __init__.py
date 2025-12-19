# custom_nodes/comfyui_image_caption_lms/__init__.py
from .nodes import LMStudioCaptioner, PrintText, IterableIndexSelector, ShowText


WEB_DIRECTORY = "./js"

NODE_CLASS_MAPPINGS = {
    "LMStudioCaptioner": LMStudioCaptioner,
    "PrintText": PrintText,
    "IterableIndexSelector": IterableIndexSelector,
    "ShowText": ShowText
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LMStudioCaptioner": "Image Captioner (LM Studio)",
    "PrintText": "Print Text (Console)",
    "IterableIndexSelector": "Select List Index",
    "ShowText": "Show Text"
}

__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS', 'WEB_DIRECTORY']

