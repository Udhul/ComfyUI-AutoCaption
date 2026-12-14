"""Optional reusable generation settings expressed as ordinary JSON text."""

import json

from comfy_api.latest import io

from ..core.json_utils import parse_json
from ..core.providers import REASONING, parse_parameters


class GenerationSettings(io.ComfyNode):
    """Build parameter JSON reusable across models and generation nodes."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="AutoCaptionGenerationSettings", display_name="Generation Settings (legacy)", category="autocaption/legacy",
            description="Optional shared settings. -1 sampling values and zero token/budget values use provider defaults. JSON can also come from any text node.",
            inputs=[
                io.Float.Input("temperature", default=-1, min=-1, max=2, step=0.05),
                io.Float.Input("top_p", default=-1, min=-1, max=1, step=0.01),
                io.Int.Input("top_k", default=-1, min=-1, max=100000),
                io.Int.Input("max_tokens", default=0, min=0, max=1000000),
                io.Int.Input("seed", default=-1, min=-1, max=0xFFFFFFFFFFFFFFFF),
                io.Combo.Input("reasoning", options=REASONING, default="default"),
                io.Int.Input("thinking_budget", default=0, min=0, max=1000000, advanced=True),
                io.String.Input("json_schema", default="", multiline=True, advanced=True),
                io.String.Input("advanced", default="{}", multiline=True, advanced=True, tooltip="Provider-specific request fields. Reserved routing/message fields cannot be overridden."),
            ], outputs=[io.String.Output("parameters")],
        )

    @classmethod
    def execute(cls, temperature=-1, top_p=-1, top_k=-1, max_tokens=0, seed=-1,
                reasoning="default", thinking_budget=0, json_schema="", advanced="{}"):
        values = {key: value for key, value in {"temperature": temperature, "top_p": top_p,
                  "top_k": top_k, "seed": seed}.items() if value != -1}
        if max_tokens != 0:
            values["max_tokens"] = max_tokens
        if reasoning != "default":
            values["reasoning"] = reasoning
        if thinking_budget != 0:
            values["thinking_budget"] = thinking_budget
        return settings_output(values, json_schema, advanced)


def settings_output(values, json_schema, advanced):
    for key, raw in (("json_schema", json_schema), ("advanced", advanced)):
        if isinstance(raw, str) and not raw.strip():
            continue
        try:
            values[key] = parse_json(raw)
        except ValueError as exc:
            raise ValueError(f"{key}: {exc}") from None
        if not isinstance(values[key], dict):
            raise ValueError(f"{key} must be a JSON object.")
    return io.NodeOutput(json.dumps(parse_parameters(values), ensure_ascii=False))


CAPTION_SCHEMA = """{
  "type": "object",
  "properties": {"caption": {"type": "string"}},
  "required": ["caption"],
  "additionalProperties": false
}"""


class Settings(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="AutoCaptionSettings", display_name="Generation Settings", category="autocaption",
            description="Reuse these settings across Generate nodes. Unset values use the server defaults.",
            search_aliases=["parameters", "sampling", "AutoCaption"],
            inputs=[
                io.Int.Input("max_tokens", optional=True, display_name="max output tokens", default=0, min=0, max=1000000,
                             tooltip="0 uses the server default. Allow room for both reasoning and the final answer."),
                io.Combo.Input("reasoning", optional=True, options=[mode for mode in REASONING if mode != "none"], default="default",
                               tooltip="Choose a mode supported by your model. LM Studio lists available modes on refresh. Default sends no override."),
                io.Float.Input("temperature", optional=True, default=-1, min=-1, max=2, step=0.05,
                               tooltip="-1 uses the provider default. LM Studio native chat accepts 0 to 1."),
                io.Float.Input("top_p", optional=True, display_name="top p", default=-1, min=-1, max=1, step=0.01, tooltip="-1 uses the provider default."),
                io.Int.Input("top_k", optional=True, display_name="top k", default=-1, min=-1, max=100000, tooltip="-1 uses the provider default."),
                io.DynamicCombo.Input("output", optional=True, display_name="response format", options=[
                    io.DynamicCombo.Option("text", []),
                    io.DynamicCombo.Option("json_schema", [
                        io.String.Input("schema", multiline=True, default=CAPTION_SCHEMA, dynamic_prompts=False,
                                        tooltip="Edit this JSON Schema directly. Use Extract JSON Value with /caption to read the example field."),
                    ]),
                ]),
                io.Float.Input("min_p", optional=True, display_name="min p", default=-1, min=-1, max=1, step=0.01, advanced=True,
                               tooltip="-1 uses the provider default. LM Studio needs native chat."),
                io.Float.Input("repeat_penalty", optional=True, display_name="repeat penalty", default=-1, min=-1, max=10, step=0.01, advanced=True,
                               tooltip="-1 uses the provider default. 1 disables the penalty."),
                io.Float.Input("presence_penalty", optional=True, display_name="presence penalty", default=-3, min=-3, max=2, step=0.1, advanced=True,
                               tooltip="-3 uses the provider default. Set a value from -2 to 2."),
                io.Float.Input("frequency_penalty", optional=True, display_name="frequency penalty", default=-3, min=-3, max=2, step=0.1, advanced=True,
                               tooltip="-3 uses the provider default. Set a value from -2 to 2."),
                io.Int.Input("thinking_budget", optional=True, display_name="thinking budget (Anthropic)", default=0, min=0, max=1000000,
                             advanced=True, tooltip="0 disables the override. Manual thinking requires at least 1024 and less than max output tokens."),
                io.String.Input("prompt_template", optional=True, default="{prompt}", multiline=True, advanced=True, dynamic_prompts=False,
                                tooltip="Wrap each prompt in reusable instructions. Only {prompt} is replaced."),
                io.String.Input("stop", optional=True, multiline=True, default="", advanced=True, dynamic_prompts=False,
                                placeholder="Optional stop sequences, one per line"),
                io.String.Input("advanced", optional=True, display_name="provider JSON", default="", multiline=True, advanced=True,
                                dynamic_prompts=False, placeholder='Ollama example: {"options":{"num_ctx":8192}}',
                                tooltip="Extra request fields for your provider. Leave blank for defaults. Do not duplicate settings above."),
            ], outputs=[io.String.Output("parameters")],
        )

    @classmethod
    def execute(cls, max_tokens=0, reasoning="default", temperature=-1, top_p=-1, top_k=-1,
                output=None, min_p=-1, repeat_penalty=-1, presence_penalty=-3, frequency_penalty=-3,
                thinking_budget=0, prompt_template="{prompt}", stop="", advanced=""):
        values = {key: value for key, value, unset in (
            ("max_tokens", max_tokens, 0), ("reasoning", reasoning, "default"),
            ("temperature", temperature, -1), ("top_p", top_p, -1), ("top_k", top_k, -1),
            ("min_p", min_p, -1), ("repeat_penalty", repeat_penalty, -1),
            ("presence_penalty", presence_penalty, -3), ("frequency_penalty", frequency_penalty, -3),
            ("thinking_budget", thinking_budget, 0), ("prompt_template", prompt_template, "{prompt}"),
        ) if value != unset}
        if stop:
            values["stop"] = [line for line in stop.splitlines() if line]
        schema = ""
        if output and output["output"] == "json_schema":
            schema = output.get("schema", "")
            if not schema.strip():
                raise ValueError("Provide a JSON Schema or choose text as the response format.")
        return settings_output(values, schema, advanced)
