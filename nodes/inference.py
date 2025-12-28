from comfy_api.latest import io


class Inference(io.ComfyNode):
    """Universal inference node for any LLM/VLM backend"""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="AutoCaptionInference",
            display_name="Inference",
            category="autocaption/inference",
            description="Universal inference node for any LLM/VLM backend.",
            inputs=[
                io.Custom("MODEL_PROXY").Input("model_proxy"),
                io.String.Input(
                    "prompt",
                    multiline=True,
                    default="Describe this image in one paragraph.",
                ),
                io.Float.Input(
                    "temperature",
                    default=0.7,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                ),
                io.Int.Input(
                    "seed",
                    default=-1,
                    min=-1,
                    max=0xFFFFFFFFFFFFFFFF,
                ),
                io.Image.Input("image", optional=True),
            ],
            outputs=[
                io.String.Output("result"),
            ],
        )

    @classmethod
    def execute(cls, model_proxy, prompt, temperature, seed, image=None) -> io.NodeOutput:
        _ = (model_proxy, prompt, temperature, seed, image)
        return io.NodeOutput(["Inference result would go here"])
