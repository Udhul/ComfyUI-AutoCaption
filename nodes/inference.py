class Inference:
    """Universal inference node for any LLM/VLM backend"""
    
    def __init__(self):
        pass
        
    @classmethod  
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_proxy": ("MODEL_PROXY", {}),
                "prompt": ("STRING", {"multiline": True, "default": "Describe this image in one paragraph."}),
                "temperature": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 1.0, "step": 0.01}),
                "seed": ("INT", {"default": -1, "min": -1, "max": 0xffffffffffffffff})
            },
            "optional": {
                "image": ("IMAGE", {})  # Optional image input
            }
        }

    RETURN_TYPES = ("STRING",)
    OUTPUT_IS_LIST = (True,)
    FUNCTION = "run_inference"
    CATEGORY = "autocaption/inference"

    def run_inference(self, model_proxy, prompt, temperature, seed, image=None):
        # Implementation to be added in later phases
        return (["Inference result would go here"],)
