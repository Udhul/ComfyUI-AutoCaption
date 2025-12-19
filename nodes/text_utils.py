import hashlib

class BaseTextNode:
    """Base class for all text manipulation nodes"""
    
    @classmethod  
    def IS_CHANGED(cls, *args):
        input_str = str(args)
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
