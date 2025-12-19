import hashlib

class ShowText:
    """Display node with index selection"""
    
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {"forceInput": True}),
                "index": ("INT", {"default": 0, "min": -100000000, "max": 100000000}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("selected_text",)
    OUTPUT_TOOLTIPS = ("The specific text string at the chosen index.",)
    FUNCTION = "display_text"
    CATEGORY = "autocaption/debug"
    OUTPUT_NODE = True

    def display_text(self, text, index):
        # Handle nested lists properly
        flat_text = [item for sublist in text for item in (sublist if isinstance(sublist, list) else [sublist])]
        
        idx = index[0] if isinstance(index, list) else index
        
        selected_text = ""
        num_items = len(flat_text)

        if num_items > 0:
            if idx >= 0:
                clamped_idx = min(idx, num_items - 1)
                selected_text = flat_text[clamped_idx]
            else:
                if idx < -num_items:
                    selected_text = flat_text[0]
                else:
                    selected_text = flat_text[idx]
        else:
            selected_text = "Error: Input list is empty."

        return {"ui": {"text": text}, "result": (selected_text,)}
    
    @classmethod
    def IS_CHANGED(cls, text, index):
        try:
            return hashlib.md5((str(text) + str(index)).encode()).hexdigest()
        except:
            return ""
