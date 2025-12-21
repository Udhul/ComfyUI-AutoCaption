# Main package initialization
from .nodes.text_utils import TextAdder, TextReplacer, ShowText
from .nodes.inference import Inference
from .nodes.legacy_lms import LMStudioCaptioner
from .nodes.utils import PrintText, ListItemSelector

WEB_DIRECTORY = "./js"

NODE_CLASS_MAPPINGS = {
    "AutoCaptionTextAdder": TextAdder,
    "AutoCaptionTextReplacer": TextReplacer,
    "AutoCaptionShowText": ShowText,
    "AutoCaptionInference": Inference,
    "AutoCaptionLMStudioCaptioner": LMStudioCaptioner,
    "AutoCaptionPrintText": PrintText,
    "AutoCaptionListItemSelector": ListItemSelector
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AutoCaptionTextAdder": "Text Adder",
    "AutoCaptionTextReplacer": "Text Replacer",
    "AutoCaptionShowText": "Show Text",
    "AutoCaptionInference": "Inference",
    "AutoCaptionLMStudioCaptioner": "Image Captioner (Legacy)",
    "AutoCaptionPrintText": "Print Text (Console Debug)",
    "AutoCaptionListItemSelector": "Select List Item"
}

__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS', 'WEB_DIRECTORY']
