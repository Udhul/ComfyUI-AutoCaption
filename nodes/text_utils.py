import hashlib
from comfy_api.latest import io


def _normalize_list(value):
    if isinstance(value, list) and len(value) == 1:
        inner = value[0]
        if isinstance(inner, (list, tuple)):
            return inner
    return value if isinstance(value, list) else [value]


def _hash_inputs(*values) -> str:
    digest = hashlib.md5()
    for value in values:
        digest.update(str(value).encode())
    return digest.hexdigest()


class TextAdder(io.ComfyNode):
    """Unified text manipulation node with prefix/postfix only"""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="AutoCaptionTextAdder",
            display_name="Text Adder",
            category="autocaption/text & utils",
            description="Adds prefix and postfix text.",
            inputs=[
                io.String.Input("text"),
                io.String.Input("prefix", multiline=True, default=""),
                io.String.Input("postfix", multiline=True, default=""),
            ],
            outputs=[
                io.String.Output("result", is_output_list=True),
            ],
            is_input_list=True,
        )

    @classmethod
    def execute(cls, text, prefix, postfix) -> io.NodeOutput:
        prefix_value = prefix[0] if isinstance(prefix, list) else prefix
        postfix_value = postfix[0] if isinstance(postfix, list) else postfix
        items = _normalize_list(text)
        result = [f"{prefix_value}{item}{postfix_value}" for item in items]
        return io.NodeOutput(result)

    @classmethod
    def fingerprint_inputs(cls, **kwargs) -> str:
        return _hash_inputs(kwargs.get("text"), kwargs.get("prefix"), kwargs.get("postfix"))


class TextReplacer(io.ComfyNode):
    """Separate text replacer node"""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="AutoCaptionTextReplacer",
            display_name="Text Replacer",
            category="autocaption/text & utils",
            description="Find and replace text inside strings.",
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
        find_value = find[0] if isinstance(find, list) else find
        replace_value = replace[0] if isinstance(replace, list) else replace
        items = _normalize_list(text)
        result = [item.replace(find_value, replace_value) for item in items]
        return io.NodeOutput(result)

    @classmethod
    def fingerprint_inputs(cls, **kwargs) -> str:
        return _hash_inputs(kwargs.get("text"), kwargs.get("find"), kwargs.get("replace"))


class ShowText(io.ComfyNode):
    """Displays text inside the node. Formats lists with indices and visual separators in the UI."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="AutoCaptionShowText",
            display_name="Show & Select Text",
            category="autocaption/text & utils",
            description="Displays text inside the node with index selection.",
            inputs=[
                io.String.Input(
                    "text",
                    tooltip="The input text or list of strings to be displayed and indexed.",
                ),
                io.Int.Input(
                    "index",
                    default=0,
                    min=-100000000,
                    max=100000000,
                    tooltip=(
                        "The index of the item. Positive numbers are clamped to the end. "
                        "Negative numbers use reverse indexing (clamped to start if out of range)."
                    ),
                ),
            ],
            outputs=[
                io.String.Output("selected_text"),
            ],
            is_input_list=True,
            is_output_node=True,
        )

    @classmethod
    def execute(cls, text, index) -> io.NodeOutput:
        text_items = []
        for item in _normalize_list(text):
            if isinstance(item, list):
                text_items.extend(item)
            else:
                text_items.append(item)

        idx_value = index[0] if isinstance(index, list) else index
        selected_text = ""
        if text_items:
            if idx_value >= 0:
                clamped_idx = min(idx_value, len(text_items) - 1)
                selected_text = text_items[clamped_idx]
            else:
                if idx_value < -len(text_items):
                    selected_text = text_items[0]
                else:
                    selected_text = text_items[idx_value]

        return io.NodeOutput(selected_text, ui={"text": text_items})

    @classmethod
    def fingerprint_inputs(cls, **kwargs) -> str:
        return _hash_inputs(kwargs.get("text"), kwargs.get("index"))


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
        sep_value = separator[0] if isinstance(separator, list) else separator
        items = []
        for item in _normalize_list(texts):
            if isinstance(item, list):
                items.extend(item)
            else:
                items.append(item)
        joined = sep_value.join(items)
        return io.NodeOutput(joined)

    @classmethod
    def fingerprint_inputs(cls, **kwargs) -> str:
        return _hash_inputs(kwargs.get("texts"), kwargs.get("separator"))
