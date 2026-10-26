"""Standard text-list sources and explicit extraction of structured model output."""

import json
import math
import re

from comfy_api.latest import io
from comfy_execution.graph_utils import ExecutionBlocker


_MISSING = object()


def _json_object(pairs):
    """Reject duplicate members instead of silently selecting an ambiguous value."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("JSON objects must not contain duplicate keys.")
        result[key] = value
    return result


def _json_number(value):
    """Keep JSON numeric values finite and safely serializable across node outputs."""
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("JSON numbers must be finite.")
    return number


def _invalid_json_constant(value):
    """JSON does not define NaN or infinity tokens."""
    raise ValueError("JSON numbers must be finite.")


def parse_json_text(text):
    """Parse strict JSON or one complete Markdown JSON fence, never prose fragments."""
    if not isinstance(text, str):
        raise ValueError("JSON input must be text.")
    content = text.strip()
    if content.startswith("```"):
        fence = re.fullmatch(r"```(?:json)?[ \t]*\r?\n([\s\S]*?)\r?\n```", content, re.IGNORECASE)
        if fence is None:
            raise ValueError("JSON input must be JSON or a complete standalone JSON code fence.")
        content = fence.group(1)
    try:
        return json.loads(content, object_pairs_hook=_json_object,
                          parse_float=_json_number, parse_constant=_invalid_json_constant)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}.") from None
    except RecursionError:
        raise ValueError("JSON input is nested too deeply.") from None


def json_pointer(value, pointer):
    """Resolve an RFC 6901 pointer without guessing dot paths or evaluating code."""
    if not isinstance(pointer, str) or (pointer and not pointer.startswith("/")):
        raise ValueError("JSON Pointer must be empty for the whole value or start with '/'.")
    if re.search(r"~(?![01])", pointer):
        raise ValueError("JSON Pointer escapes must be ~0 for '~' or ~1 for '/'.")
    if not pointer:
        return value
    for token in pointer[1:].split("/"):
        token = token.replace("~1", "/").replace("~0", "~")
        if isinstance(value, dict):
            value = value.get(token, _MISSING)
        elif isinstance(value, list) and re.fullmatch(r"0|[1-9][0-9]*", token):
            # Very large indices cannot match; avoid converting unbounded digit strings.
            if len(token) > len(str(len(value))):
                return _MISSING
            index = int(token)
            value = value[index] if index < len(value) else _MISSING
        else:
            return _MISSING
        if value is _MISSING:
            return _MISSING
    return value


class JSONExtract(io.ComfyNode):
    """Extract a JSON value as text for prompt encoders and ordinary text nodes."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="AutoCaptionJSONExtract", display_name="Extract JSON Value", category="autocaption/text",
            description="Select a value with an RFC 6901 JSON Pointer, such as /positive or /prompts/0. Strings are unquoted; other values remain JSON. Malformed JSON is an error.",
            inputs=[
                io.String.Input("text", multiline=True),
                io.String.Input("pointer", default="/prompt", tooltip="Empty selects the whole JSON value. Escape '/' in a key as '~1' and '~' as '~0'."),
                io.Combo.Input("on_missing", options=["error", "default"], default="error"),
                io.String.Input("default_value", default="", multiline=True),
            ],
            outputs=[io.String.Output("value"), io.Boolean.Output("found")],
        )

    @classmethod
    def execute(cls, text, pointer="/prompt", on_missing="error", default_value=""):
        """Return the selected value or an explicit missing-value fallback."""
        if on_missing not in {"error", "default"}:
            raise ValueError("on_missing must be error or default.")
        value = json_pointer(parse_json_text(text), pointer)
        if value is _MISSING:
            if on_missing == "default":
                return io.NodeOutput(default_value, False)
            raise ValueError("JSON Pointer did not match a value. Check the path or choose a default for missing values.")
        output = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        return io.NodeOutput(output, True)


class TextList(io.ComfyNode):
    """Turn a single multiline text input into a batch of ordinary STRING values."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="AutoCaptionTextList", display_name="Text List", category="autocaption/text",
            description="Create a prompt batch from lines, blank-line-separated paragraphs, or a JSON string array. An empty list quietly skips downstream work.",
            inputs=[
                io.String.Input("text", multiline=True, default=""),
                io.Combo.Input("format", options=["lines", "paragraphs", "json"], default="lines"),
                io.Boolean.Input("skip_empty", default=True, tooltip="Drop empty or whitespace-only entries. JSON strings otherwise preserve their exact whitespace."),
            ],
            outputs=[io.String.Output("texts", is_output_list=True)],
            is_input_list=True,
        )

    @classmethod
    def execute(cls, text, format="lines", skip_empty=True):
        """Parse all sources before blocking, so empty items cannot hide valid siblings."""
        inputs = [value if isinstance(value, (list, tuple)) else [value]
                  for value in (text, format, skip_empty)]
        if not all(inputs):
            return io.NodeOutput([ExecutionBlocker(None)])
        results = []
        for index in range(max(map(len, inputs))):
            source, mode, skip = [items[min(index, len(items) - 1)] for items in inputs]
            if not isinstance(source, str):
                raise ValueError("Text List sources must be strings.")
            if mode == "json":
                values = parse_json_text(source)
                if not isinstance(values, list) or any(not isinstance(item, str) for item in values):
                    raise ValueError("Text List JSON must be an array of strings.")
            elif mode in {"lines", "paragraphs"}:
                normalized = source.replace("\r\n", "\n").replace("\r", "\n")
                values = normalized.split("\n") if mode == "lines" else re.split(r"\n[ \t]*\n", normalized)
                values = [item.strip() for item in values]
            else:
                raise ValueError("Text List format must be lines, paragraphs, or json.")
            results.extend(item for item in values if not skip or item.strip())
        return io.NodeOutput(results or [ExecutionBlocker(None)])
