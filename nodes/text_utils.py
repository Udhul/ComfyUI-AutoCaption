import hashlib

class BaseTextNode:
    """Base class for all text manipulation nodes"""
    
    @classmethod  
    def IS_CHANGED(cls, *args, **kwargs):
        input_str = str(args) + str(kwargs.values()) # TODO VERIFY AND FIX node state. got this before. WARNING: BaseTextNode.IS_CHANGED() got an unexpected keyword argument 'prefix'
        return hashlib.md5(input_str.encode()).hexdigest()

class TextAdder(BaseTextNode):
    """Unified text manipulation node with prefix/postfix only"""
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {"forceInput": True}),
                "prefix": ("STRING", {"multiline": True, "default": ""}),
                "postfix": ("STRING", {"multiline": True, "default": ""})
            }
        }

    RETURN_TYPES = ("STRING",)
    OUTPUT_IS_LIST = (True,)
    FUNCTION = "manipulate_text"
    CATEGORY = "autocaption/text"

    def manipulate_text(self, text, prefix, postfix):
        if not isinstance(text, list):
            text = [text]

        result = []
        for txt in text:
            # Apply prefix and postfix 
            full_txt = f"{prefix}{txt}{postfix}"
            result.append(full_txt)
        return (result,)

class TextReplacer(BaseTextNode):
    """Separate text replacer node"""
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {"forceInput": True}),
                "find": ("STRING", {"multiline": True, "default": ""}),
                "replace": ("STRING", {"multiline": True, "default": ""})
            }
        }

    RETURN_TYPES = ("STRING",)
    OUTPUT_IS_LIST = (True,)
    FUNCTION = "replace_text"
    CATEGORY = "autocaption/text"

    def replace_text(self, text, find, replace):
        if not isinstance(text, list):
            text = [text]

        result = []
        for item in text:
            replaced = item.replace(find, replace)
            result.append(replaced)

        return (result,)

class ShowText:
    def __init__(self):
        """Formatting handled by the frontend (js/show_text.js)"""
        pass

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {
                    "forceInput": True, 
                    "tooltip": "The input text or list of strings to be displayed and indexed."
                }),
                "index": ("INT", {
                    "default": 0, 
                    "min": -100000000, 
                    "max": 100000000, 
                    "tooltip": "The index of the item. Positive numbers are clamped to the end. Negative numbers use reverse indexing (clamped to start if out of range)."
                }),
            },
        }

    DESCRIPTION = "Displays text inside the node. Formats lists with indices and visual separators in the UI."
    INPUT_IS_LIST = True
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("selected_text",)
    OUTPUT_TOOLTIPS = ("The specific text string at the chosen index.",)
    FUNCTION = "display_text"
    CATEGORY = "autocaption/text"
    OUTPUT_NODE = True

    def display_text(self, text, index):
        # text is a list of lists due to INPUT_IS_LIST=True. 
        # We flatten the input to get the actual list of strings.
        flat_text = [item for sublist in text for item in (sublist if isinstance(sublist, list) else [sublist])]
        
        # Get the index value (it arrives as a list of one integer)
        idx = index[0] if isinstance(index, list) else index
        
        selected_text = ""
        num_items = len(flat_text)

        if num_items > 0:
            if idx >= 0:
                # Clamp positive index to the last available element
                clamped_idx = min(idx, num_items - 1)
                selected_text = flat_text[clamped_idx]
            else:
                # Handle negative indexing
                if idx < -num_items:
                    # If out of negative range, clamp to the first element
                    selected_text = flat_text[0]
                else:
                    # Use standard Python reverse indexing
                    selected_text = flat_text[idx]
        # else:
        #     # Empty input case - should create corresponding boxes and forward original value on selection
        #     # No special error handling needed beyond what's already in place
        #     pass

        # Send the raw list to the frontend and return the selected string to output
        return {"ui": {"text": text}, "result": (selected_text,)}
    
    @classmethod
    def IS_CHANGED(cls, text, index):
        # Hash the string representation of the text to track changes
        try:
            return hashlib.md5((str(text) + str(index)).encode()).hexdigest()
        except:
            return ""
