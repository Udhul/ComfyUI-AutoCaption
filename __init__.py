"""ComfyUI AutoCaption: provider-backed text, vision and dataset tools."""

from comfy_api.latest import ComfyExtension, io

from .nodes.model import ModelLoader, UnloadModel
from .nodes.parameters import GenerationSettings, Settings
from .nodes.inference import Generate, Inference
from .nodes.dataset import LoadDataset, SaveDataset
from .nodes.logic import TextCondition
from .nodes.structured_text import JSONExtract, TextList
from .nodes.encoders import ShardedTextEncoderLoader
from .nodes.text_utils import TextAdder, TextJoiner, TextReplacer, ShowText
from .nodes.legacy.lms import LMStudioCaptioner
from .nodes.utils import PrintText, ListItemSelector, MatchingIndices, BatchCreator, BatchCreatorLarge, BatchCreatorExpanding
from .nodes.structured_render import ParseAnnotationText, RenderAnnotations, DrawAnnotations

WEB_DIRECTORY = "./js"


class AutoCaptionExtension(ComfyExtension):
    """Register modern nodes and workflow-compatible legacy nodes together."""

    async def on_load(self):
        from .core.discovery import register_routes
        register_routes()

    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [ModelLoader, Settings, Generate, UnloadModel, LoadDataset, SaveDataset,
                TextCondition, JSONExtract, TextList, ShardedTextEncoderLoader, DrawAnnotations, TextAdder, TextJoiner, TextReplacer, ShowText,
                PrintText, ListItemSelector, MatchingIndices, BatchCreatorExpanding,
                Inference, GenerationSettings, LMStudioCaptioner, BatchCreator, BatchCreatorLarge, ParseAnnotationText, RenderAnnotations]


async def comfy_entrypoint() -> ComfyExtension:
    """ComfyUI's V3 extension entry point."""
    return AutoCaptionExtension()


__all__ = ["comfy_entrypoint", "WEB_DIRECTORY"]
