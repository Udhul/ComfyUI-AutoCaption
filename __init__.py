# Main package initialization
from .nodes.text_utils import TextAdder, TextReplacer
from .nodes.display_nodes import ShowText
from .nodes.inference import Inference
from .nodes.legacy_lms import LMStudioCaptioner

WEB_DIRECTORY = "./js"

NODE_CLASS_MAPPINGS = {
    "AutoCaptionTextAdder": TextAdder,
    "AutoCaptionTextReplacer": TextReplacer,
    "AutoCaptionShowText": ShowText,
    "AutoCaptionInference": Inference,
    "AutoCaptionLMStudioCaptioner": LMStudioCaptioner
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AutoCaptionTextAdder": "Text Adder",
    "AutoCaptionTextReplacer": "Text Replacer",
    "AutoCaptionShowText": "Show Text",
    "AutoCaptionInference": "Inference",
    "AutoCaptionLMStudioCaptioner": "Image Captioner (Legacy)"
}

__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS', 'WEB_DIRECTORY']
