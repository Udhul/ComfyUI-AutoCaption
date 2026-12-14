"""Use existing sharded model files with ComfyUI's standard CLIP consumers."""

from comfy_api.latest import io

from ..core.encoders import list_indexes, load_sharded_encoder, source_fingerprint

NO_INDEX = "(no safetensors index found)"


class ShardedTextEncoderLoader(io.ComfyNode):
    """Load one native-supported encoder from its existing safetensors index."""

    @classmethod
    def define_schema(cls):
        from comfy.sd import CLIPType

        return io.Schema(
            node_id="AutoCaptionShardedTextEncoderLoader",
            display_name="Load Sharded Text Encoder",
            category="autocaption/encoders",
            description="Reuse an existing unquantized BF16/FP16/FP32 Hugging Face safetensors snapshot without consolidating files. The checkpoint, native tokenizer and encoder type must match the diffusion model.",
            inputs=[
                io.Combo.Input("index", options=list_indexes() or [NO_INDEX], tooltip="Index beneath a configured text_encoders directory. Use extra_model_paths.yaml to share existing model folders."),
                io.Combo.Input("encoder_type", options=[item.name.lower() for item in CLIPType], default="stable_diffusion", tooltip="Use the same model family/type as the native ComfyUI CLIP loader."),
                io.Combo.Input("device", options=["default", "cpu"], default="default", advanced=True),
            ],
            outputs=[io.Clip.Output("clip")],
        )

    @classmethod
    def execute(cls, index, encoder_type, device="default"):
        return io.NodeOutput(load_sharded_encoder(index, encoder_type, device))

    @classmethod
    def fingerprint_inputs(cls, index, **kwargs):
        return source_fingerprint(index)
