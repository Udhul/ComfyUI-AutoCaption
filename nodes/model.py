"""Reusable model configuration and explicit resource control nodes."""

from comfy_api.latest import io

from ..core.http import offline
from ..core.json_utils import parse_json
from ..core.model import ModelHandle, unload_handle
from ..core.providers import DEFAULT_KEY_ENVS, ModelConfig

MODEL = io.Custom("MODEL_PROXY")
MODEL_PLACEHOLDER = "(enter model ID)"
MEMORY_POLICIES = {
    "Keep models loaded": "keep",
    "Unload all ComfyUI models": "offload ComfyUI models",
    "Set free VRAM target": "free target VRAM",
}


def external_access_input():
    return io.Boolean.Input(
        "allow_external", display_name="allow external requests", default=False, optional=True, socketless=True,
        extra_dict={"autocaption_offline": offline()},
        tooltip="External servers receive prompts and images. Requires an explicit URL and online ComfyUI. Hostnames other than localhost count as external.",
    )


class ModelLoader(io.ComfyNode):
    """Create a cached model connection that can feed many generation nodes."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="AutoCaptionModelLoader", display_name="Model Connection", category="autocaption",
            description="Choose a backend and model. Connect to any number of Generate nodes. Models load on use, not when this configuration is cached.",
            inputs=[
                io.Combo.Input("provider", options=list(DEFAULT_KEY_ENVS), default="lmstudio",
                               tooltip="Select the server API. Loopback model lists refresh automatically. Other servers require Refresh models."),
                io.String.Input("base_url", display_name="server URL", default="", tooltip="Leave blank or enter localhost or 127.0.0.1 for the local default port. Include a custom port if needed, e.g. localhost:8080. Other servers require a full HTTP(S) URL."),
                io.Combo.Input("model", options=[MODEL_PLACEHOLDER], default=MODEL_PLACEHOLDER,
                               tooltip="Choose a model from this server or enter its ID under Advanced. Refresh preserves a saved selection."),
                io.String.Input("model_override", display_name="manual model ID", advanced=True, default="", tooltip="Manual model ID; overrides the dropdown and works when discovery is unavailable."),
                io.String.Input("api_key_env", display_name="API key variable", advanced=True, default="", tooltip="Server environment variable name, never a secret. External custom endpoints require an explicit name for authentication."),
                io.Boolean.Input("vision_only", display_name="vision only", advanced=True, default=False, tooltip="Filter model discovery. Models with unknown capabilities remain available."),
                io.Combo.Input("lifecycle", advanced=True, options=["server_default", "managed"], default="server_default", tooltip="Managed explicitly loads LM Studio/Ollama before generation. Hosted APIs ignore this."),
                io.String.Input("load_options", default="", multiline=True, advanced=True, dynamic_prompts=False,
                                placeholder='Managed load options, e.g. {"context_length":8192}',
                                tooltip="Provider-specific load settings. Used only with managed lifecycle."),
                io.Int.Input("timeout", display_name="timeout (s)", default=120, min=1, max=3600, advanced=True,
                             tooltip="Maximum seconds per provider request. Increase for slow loads or longer reasoning."),
                io.DynamicCombo.Input("comfy_memory", display_name="ComfyUI before LLM", optional=True,
                                      tooltip="Keep loaded uses no memory action. Unload all frees space for a shared GPU. A free VRAM target asks ComfyUI to offload only as needed. Models reload on demand.",
                                      options=[
                    io.DynamicCombo.Option(label, [
                        io.Float.Input("free_gib", display_name="free VRAM goal (GiB)", default=4, min=0.25, max=1024, step=0.25,
                                       tooltip="Total free VRAM desired before the LLM runs, in GiB. If enough is free already, ComfyUI can leave models loaded. Best effort."),
                    ] if label in ("Set free VRAM target", "free target VRAM") else [])
                    for label in (*MEMORY_POLICIES, *MEMORY_POLICIES.values())
                ]),
                io.Boolean.Input("unload_after_execution", display_name="Unload LLM after batch", default=False, optional=True,
                                 tooltip="Enable to give VRAM back to ComfyUI after generation. Applies to the selected LM Studio or Ollama instance. Leave off to reuse it between stages."),
                external_access_input(),
            ],
            outputs=[MODEL.Output("model_proxy", display_name="model", tooltip="Share this connection across Generate nodes. The LLM loads when used.")],
        )

    @classmethod
    def validate_inputs(cls, model):
        """Model choices are fetched per node; server schema cannot enumerate them."""
        return True

    @classmethod
    def execute(cls, provider, base_url, model, model_override="", api_key_env="", vision_only=False,
                lifecycle="server_default", load_options="{}", timeout=120, comfy_memory=None, unload_after_execution=False,
                allow_external=False):
        if not isinstance(model, str) or not isinstance(model_override, str):
            raise ValueError("Model selections must be text IDs.")
        selected = model_override.strip() or model.strip()
        if not selected or selected == MODEL_PLACEHOLDER:
            raise ValueError("Refresh models or enter a manual model ID under Advanced.")
        try:
            options = parse_json("{}" if load_options == "" else load_options)
        except ValueError as exc:
            raise ValueError(f"Load options: {exc}") from None
        if not isinstance(options, dict):
            raise ValueError("Load options must be a JSON object.")
        if options and lifecycle != "managed":
            raise ValueError("Choose managed lifecycle to apply load_options, or clear them.")
        config = ModelConfig(provider=provider, base_url=base_url, model=selected, api_key_env=api_key_env,
                             timeout=timeout, lifecycle=lifecycle, load_options=options, allow_external=allow_external)
        memory = comfy_memory or {"comfy_memory": "Keep models loaded"}
        policy = MEMORY_POLICIES.get(memory["comfy_memory"], memory["comfy_memory"])
        if policy not in MEMORY_POLICIES.values():
            raise ValueError("Choose a supported ComfyUI memory policy.")
        target = 0
        if policy == "free target VRAM":
            target = memory.get("free_gib")
            if type(target) not in (int, float) or not 0.25 <= target <= 1024:
                raise ValueError("Target free VRAM must be between 0.25 and 1024 GiB.")
        if not isinstance(unload_after_execution, bool):
            raise ValueError("Unload LLM after batch must be a boolean.")
        return io.NodeOutput(ModelHandle(config, release_comfy=policy == "offload ComfyUI models",
                                         target_free_bytes=int(target * 1024**3), unload_after=unload_after_execution))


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
