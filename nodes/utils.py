import json
import logging

logger = logging.getLogger(__name__)

class PrintText:
    """
    Utility node that prints text strings to console (for debugging).
    Prints each string in light blue color.
    """
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {"forceInput": True, "tooltip": "The text or list of strings to be printed to the console."}),
            },
            "optional": {
                "prefix": ("STRING", {"default": "DEBUG", "tooltip": "An optional label to display before the printed text for easier identification."}),
            },
        }

    DESCRIPTION = "Prints text strings to the system console with light blue coloring. Supports both single strings and lists (which are formatted as JSON)."
    RETURN_TYPES = ()
    INPUT_IS_LIST = True
    FUNCTION = "print_text"
    CATEGORY = "autocaption/debug"
    OUTPUT_NODE = True

    def print_text(self, text = None, prefix=["DEBUG"]):
        if text is None:
            return ()
        # Get the actual prefix string (usually the first item in the list)
        actual_prefix = prefix[0] if isinstance(prefix, list) else prefix
        # Unpack single item list
        if len(text) == 1:
            output_content = text[0]

        # If multiple items, format it as JSON
        else:
            try:
                output_content = json.dumps(text, indent=2, ensure_ascii=False)
            except (TypeError, ValueError):
                output_content = str(text)

        # Print with light blue colora and custom prefix
        print(f"\033[94m{actual_prefix}{output_content}\033[0m")
        return ()

# Helper to allow any type connection
class AnyType(str):
    def __ne__(self, __value: object) -> bool:
        return False

any_type = AnyType("*")

class ListItemSelector:
    """
    Helper node to pick a specific item by index from a list, to forward single values.
    """
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "input_data": (any_type, {
                    "forceInput": True, 
                    "tooltip": "The list or collection of items you want to pick from."
                }),
                "index": ("INT", {
                    "default": 0, 
                    "min": -1000000, 
                    "max": 1000000, 
                    "tooltip": "The index to select. 0 is the first item, -1 is the last item."
                }),
            },
        }
    
    DESCRIPTION = "A utility node that extracts a single element from a list or batch based on the provided index. Supports negative indexing and handles out-of-bounds errors by returning the last available item."
    INPUT_IS_LIST = True
    RETURN_TYPES = (any_type,)
    FUNCTION = "select_index"
    CATEGORY = "autocaption/logic"
    OUTPUT_TOOLTIPS = ("The specific item extracted from the input data at the chosen index.",)

    def select_index(self, input_data, index):
        # 1. ComfyUI wraps all inputs in lists when INPUT_IS_LIST is True.
        # Index is usually [0] if it comes from a widget.
        real_index = index[0] if isinstance(index, list) else index

        # 2. Extract the actual data. 
        # If input_data is a list containing our list (nested list from batch nodes):
        if isinstance(input_data, list) and len(input_data) > 0:
            # If the first element is itself a list, it's likely the list we want to index into
            if isinstance(input_data[0], list):
                work_list = input_data[0]
            else:
                work_list = input_data
            
            try:
                # Return isolated value (not wrapped in a list for downstream nodes)
                return (work_list[real_index],)
            except IndexError:
                logger.error(f"Selector Error: Index {real_index} out of range (Length: {len(work_list)}). Returning last item.")
                return (work_list[-1],)
        
        # Fallback: if not a list, return as is
        return (input_data,)
