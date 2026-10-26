"""Optional reusable generation settings expressed as ordinary JSON text."""

import json

from comfy_api.latest import io

from ..core.providers import parse_parameters


class GenerationSettings(io.ComfyNode):
    """Build parameter JSON reusable across models and generation nodes."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="AutoCaptionGenerationSettings", display_name="Generation Settings", category="autocaption",
            description="Optional shared settings. Negative values and zero max_tokens mean provider default. JSON can also come from any text node.",
            inputs=[
                io.Float.Input("temperature", default=-1, min=-1, max=2, step=0.05),
                io.Float.Input("top_p", default=-1, min=-1, max=1, step=0.01),
                io.Int.Input("top_k", default=-1, min=-1, max=100000),
                io.Int.Input("max_tokens", default=0, min=0, max=1000000),
                io.Int.Input("seed", default=-1, min=-1, max=0xFFFFFFFFFFFFFFFF),
                io.Combo.Input("reasoning", options=["default", "off", "on", "none", "minimal", "low", "medium", "high", "xhigh", "max"], default="default"),
                io.Int.Input("thinking_budget", default=0, min=0, max=1000000, advanced=True),
                io.String.Input("json_schema", default="", multiline=True, advanced=True),
                io.String.Input("advanced", default="{}", multiline=True, advanced=True, tooltip="Provider-specific request fields. Reserved routing/message fields cannot be overridden."),
            ], outputs=[io.String.Output("parameters")],
        )

    @classmethod
    def execute(cls, temperature=-1, top_p=-1, top_k=-1, max_tokens=0, seed=-1,
                reasoning="default", thinking_budget=0, json_schema="", advanced="{}"):
        values = {key: value for key, value in {"temperature": temperature, "top_p": top_p,
                  "top_k": top_k, "seed": seed}.items() if value >= 0}
        if max_tokens:
            values["max_tokens"] = max_tokens
        if reasoning != "default":
            values["reasoning"] = reasoning
        if thinking_budget:
            values["thinking_budget"] = thinking_budget
        for key, raw in (("json_schema", json_schema), ("advanced", advanced)):
            if raw.strip():
                try:
                    values[key] = json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{key} must be a JSON object: {exc.msg}.") from None
        return io.NodeOutput(json.dumps(parse_parameters(values), ensure_ascii=False))
