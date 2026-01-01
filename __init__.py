from comfy_api.latest import ComfyExtension, io

from .nodes.text_utils import TextAdder, TextJoiner, TextReplacer, ShowText
from .nodes.inference import Inference
from .nodes.legacy_lms import LMStudioCaptioner
from .nodes.utils import (
    PrintText,
    ListItemSelector,
    BatchCreator,
    BatchCreatorLarge,
    BatchCreatorExpanding,
)
from .nodes.structured_render import ParseAnnotationText, RenderAnnotations

WEB_DIRECTORY = "./js"


class AutoCaptionExtension(ComfyExtension):
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [
            TextAdder,
            TextJoiner,
            TextReplacer,
            ShowText,
            Inference,
            LMStudioCaptioner,
            PrintText,
            ListItemSelector,
            BatchCreator,
            BatchCreatorLarge,
            BatchCreatorExpanding,
            ParseAnnotationText,
            RenderAnnotations
        ]


async def comfy_entrypoint() -> ComfyExtension:
    return AutoCaptionExtension()


__all__ = ["WEB_DIRECTORY", "AutoCaptionExtension", "comfy_entrypoint"]
