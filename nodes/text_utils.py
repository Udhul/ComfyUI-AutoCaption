from comfy_api.latest import io
from comfy_execution.graph_utils import ExecutionBlocker


def _normalize_list(value):
    """Flatten text lists while preserving order and ignoring absent inputs."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [text for item in value for text in _normalize_list(item)]
    return [str(value)]


def _scalar(value, default=""):
    """Read one join separator without silently discarding linked values."""
    if isinstance(value, (list, tuple)):
        if len(value) > 1:
            raise ValueError("Text Joiner accepts one separator for the whole text list.")
        return value[0] if value else default
    return default if value is None else value


def _broadcast_text_inputs(*values):
    """Repeat the final item of shorter lists, matching ComfyUI list scheduling."""
    inputs = [_normalize_list(value) for value in values]
    if not all(inputs):
        return []
    return [tuple(items[min(index, len(items) - 1)] for items in inputs)
            for index in range(max(map(len, inputs)))]


class TextAdder(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="AutoCaptionTextAdder",
            display_name="Text Adder",
            category="autocaption/text & utils",
            description="Joins prefix, text and suffix exactly as entered, including line breaks. Batched inputs pair by index and repeat their final item when shorter.",
            inputs=[
                io.String.Input("prefix", multiline=True, default="", placeholder="Prefix"),
                io.String.Input("text", multiline=True, default="", placeholder="Text"),
                io.String.Input("postfix", display_name="suffix", multiline=True, default="", placeholder="Suffix"),
            ],
            outputs=[
                io.String.Output("result", is_output_list=True),
            ],
            is_input_list=True,
        )

    @classmethod
    def execute(cls, text, prefix, postfix) -> io.NodeOutput:
        result = [f"{before}{item}{after}" for item, before, after in
                  _broadcast_text_inputs(text, prefix, postfix)]
        return io.NodeOutput(result or [ExecutionBlocker(None)])


class TextReplacer(io.ComfyNode):
    """Separate text replacer node"""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="AutoCaptionTextReplacer",
            display_name="Text Replacer",
            category="autocaption/text & utils",
            description="Find and replace text. Batched text, find, and replace values pair by index and repeat the final item when shorter.",
            inputs=[
                io.String.Input("text"),
                io.String.Input("find", multiline=True, default=""),
                io.String.Input("replace", multiline=True, default=""),
            ],
            outputs=[
                io.String.Output("result", is_output_list=True),
            ],
            is_input_list=True,
        )

    @classmethod
    def execute(cls, text, find, replace) -> io.NodeOutput:
        result = [item.replace(find_value, replacement) for item, find_value, replacement in
                  _broadcast_text_inputs(text, find, replace)]
        return io.NodeOutput(result or [ExecutionBlocker(None)])


class ShowText(io.ComfyNode):
    """
    Displays text inside the node. 
    Formats lists with indices and visual separators in the UI. 
    Persists state and handles resizing intelligently.
    """

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="AutoCaptionShowText",
            display_name="Show Text",
            category="autocaption/text & utils",
            description=(
                "Displays generated captions or any batch of text. Useful with captioning nodes "
                "to review all outputs before selecting a specific item."
            ),
            inputs=[
                io.String.Input(
                    "text",
                    tooltip="Text or list of strings to display (e.g., the output(s) from a captioning node).",
                ),
            ],
            outputs=[], # No logical outputs, purely visual
            is_input_list=True,
            is_output_node=True,
        )

    @classmethod
    def execute(cls, text) -> io.NodeOutput:
        return io.NodeOutput(ui={"text": _normalize_list(text)})


class TextJoiner(io.ComfyNode):
    """Join a list of text strings into one string."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="AutoCaptionTextJoiner",
            display_name="Text Joiner",
            category="autocaption/text & utils",
            description="Joins multiple text strings into a single string.",
            inputs=[
                io.String.Input("texts", tooltip="The list of text strings to join."),
                io.String.Input(
                    "separator",
                    multiline=True,
                    default="",
                    tooltip="Separator string to place between each item.",
                ),
            ],
            outputs=[
                io.String.Output("text"),
            ],
            is_input_list=True,
        )

    @classmethod
    def execute(cls, texts, separator) -> io.NodeOutput:
        sep_value = _scalar(separator)
        joined = sep_value.join(_normalize_list(texts))
        return io.NodeOutput(joined)
