"""Reusable model configuration and explicit resource control nodes."""

from comfy_api.latest import io

from ..core.json_utils import parse_json
from ..core.model import ModelHandle, unload_handle
from ..core.providers import ModelConfig

MODEL = io.Custom("MODEL_PROXY")
PROVIDERS = ["lmstudio", "openai", "openai_compatible", "anthropic", "ollama"]
MODEL_PLACEHOLDER = "(enter model ID)"


class ModelLoader(io.ComfyNode):
    """Create a cached model connection that can feed many generation nodes."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="AutoCaptionModelLoader", display_name="Model Connection", category="autocaption",
            description="Choose a backend and model. Connect to any number of Generate nodes. Models load on use, not when this configuration is cached.",
            inputs=[
                io.Combo.Input("provider", options=PROVIDERS, default="lmstudio"),
                io.String.Input("base_url", default="", tooltip="Blank uses the provider default. Include any reverse-proxy prefix; /v1 or native API suffix is optional."),
                io.Combo.Input("model", options=[MODEL_PLACEHOLDER], default=MODEL_PLACEHOLDER),
                io.String.Input("model_override", default="", tooltip="Manual model ID; overrides the dropdown and works when discovery is unavailable."),
                io.String.Input("api_key_env", default="", tooltip="Environment variable NAME, never the API key. Blank uses the provider's default variable."),
                io.Boolean.Input("vision_only", default=False, tooltip="Filter model discovery. Models with unknown capabilities remain available."),
                io.Combo.Input("lifecycle", options=["server_default", "managed"], default="server_default", tooltip="Managed explicitly loads LM Studio/Ollama before generation. Hosted APIs ignore this."),
                io.String.Input("load_options", default="{}", multiline=True, advanced=True, tooltip="Native load settings as JSON. Used only with managed lifecycle."),
                io.Int.Input("timeout", default=120, min=1, max=3600, advanced=True),
            ],
            outputs=[MODEL.Output("model_proxy")],
        )

    @classmethod
    def validate_inputs(cls, model):
        """Model choices are fetched per node; server schema cannot enumerate them."""
        return True

    @classmethod
    def execute(cls, provider, base_url, model, model_override="", api_key_env="", vision_only=False,
                lifecycle="server_default", load_options="{}", timeout=120):
        if not isinstance(model, str) or not isinstance(model_override, str):
            raise ValueError("Model selections must be text IDs.")
        selected = (model_override or model).strip()
        if not selected or selected == MODEL_PLACEHOLDER:
            raise ValueError("Refresh models or enter a model ID in model_override.")
        try:
            options = parse_json("{}" if load_options == "" else load_options)
        except ValueError as exc:
            raise ValueError(f"Load options: {exc}") from None
        if not isinstance(options, dict):
            raise ValueError("Load options must be a JSON object.")
        if options and lifecycle != "managed":
            raise ValueError("Choose managed lifecycle to apply load_options, or clear them.")
        config = ModelConfig(provider=provider, base_url=base_url, model=selected, api_key_env=api_key_env,
                             timeout=timeout, lifecycle=lifecycle, load_options=options)
        return io.NodeOutput(ModelHandle(config))


class UnloadModel(io.ComfyNode):
    """Release a selected server model after upstream text has completed."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="AutoCaptionUnloadModel", display_name="Unload Model", category="autocaption",
            description="Connect generated text to wait for generation before unloading. Only the selected model is affected. Hosted providers are a no-op.",
            inputs=[MODEL.Input("model_proxy"), io.String.Input("text", force_input=True)],
            outputs=[io.String.Output("text", is_output_list=True), io.String.Output("status")],
            is_input_list=True, is_output_node=True,
        )

    @classmethod
    async def execute(cls, model_proxy, text):
        if isinstance(model_proxy, (list, tuple)):
            if len(model_proxy) != 1:
                raise ValueError("Connect exactly one Model Connection to each Unload Model node.")
            model_proxy = model_proxy[0]
        if not isinstance(model_proxy, ModelHandle):
            raise ValueError("Connect a Model Connection to Unload Model.")
        handle = model_proxy
        status = await unload_handle(handle)
        return io.NodeOutput(text if isinstance(text, list) else [text], status)

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        """Explicit lifecycle actions must run when queued even if text is cached."""
        return float("nan")
