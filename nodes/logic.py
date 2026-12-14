"""Text predicates usable with ComfyUI's boolean routing nodes."""

import re

from comfy_api.latest import io


class TextCondition(io.ComfyNode):
    """Test generated or existing text without bundling a custom branch executor."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="AutoCaptionTextCondition", display_name="Text Condition", category="autocaption/text",
            inputs=[io.String.Input("text", multiline=True),
                    io.String.Input("pattern", default=""),
                    io.Combo.Input("operation", options=["contains", "equals", "starts_with", "regex"], default="contains"),
                    io.Boolean.Input("case_sensitive", default=False)],
            outputs=[io.Boolean.Output("matches")],
        )

    @classmethod
    def execute(cls, text, pattern, operation="contains", case_sensitive=False):
        if operation == "regex":
            try:
                result = re.search(pattern, text, 0 if case_sensitive else re.IGNORECASE) is not None
            except re.error as exc:
                raise ValueError(f"Invalid regular expression: {exc}.") from None
        else:
            haystack, needle = (text, pattern) if case_sensitive else (text.casefold(), pattern.casefold())
            if operation == "contains":
                result = needle in haystack
            elif operation == "equals":
                result = haystack == needle
            elif operation == "starts_with":
                result = haystack.startswith(needle)
            else:
                raise ValueError("Unknown text condition operation.")
        return io.NodeOutput(result)
