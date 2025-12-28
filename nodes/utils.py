import json
import logging

from comfy_api.latest import io

logger = logging.getLogger(__name__)

any_type = io.Custom("*")


class PrintText(io.ComfyNode):
    """Utility node that prints text strings to console (for debugging)."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="AutoCaptionPrintText",
            display_name="Print Text (Console Debug)",
            category="autocaption/debug",
            description=(
                "Prints text strings to the system console with light blue coloring. "
                "Supports both single strings and lists (which are formatted as JSON)."
            ),
            inputs=[
                io.String.Input(
                    "text",
                    force_input=True,
                    tooltip="The text or list of strings to be printed to the console.",
                ),
                io.String.Input(
                    "prefix",
                    default="DEBUG",
                    optional=True,
                    tooltip=(
                        "An optional label to display before the printed text for easier identification."
                    ),
                ),
            ],
            outputs=[],
            is_input_list=True,
            is_output_node=True,
        )

    @classmethod
    def execute(cls, text, prefix="DEBUG") -> io.NodeOutput:
        actual_prefix = prefix[0] if isinstance(prefix, list) else prefix
        items = text if isinstance(text, list) else [text]

        if len(items) == 1:
            output_content = items[0]
        else:
            try:
                output_content = json.dumps(items, indent=2, ensure_ascii=False)
            except (TypeError, ValueError):
                output_content = str(items)

        print(f"\033[94m{actual_prefix}{output_content}\033[0m")
        return io.NodeOutput()


class ListItemSelector(io.ComfyNode):
    """Helper node to pick a specific item by index from a list, to forward single values."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="AutoCaptionListItemSelector",
            display_name="Select List Item",
            category="autocaption/logic",
            description=(
                "Extracts a single element from a list or batch based on the provided index. "
                "Supports negative indexing and handles out-of-bounds errors by returning the last available item."
            ),
            inputs=[
                any_type.Input(
                    "input_data",
                    force_input=True,
                    tooltip="The list or collection of items you want to pick from.",
                ),
                io.Int.Input(
                    "index",
                    default=0,
                    min=-1000000,
                    max=1000000,
                    tooltip="The index to select. 0 is the first item, -1 is the last item.",
                ),
            ],
            outputs=[
                any_type.Output("selected_item"),
            ],
            is_input_list=True,
        )

    @classmethod
    def execute(cls, input_data, index) -> io.NodeOutput:
        real_index = index[0] if isinstance(index, list) else index

        if isinstance(input_data, list) and input_data:
            work_list = input_data[0] if isinstance(input_data[0], list) else input_data
            try:
                return io.NodeOutput(work_list[real_index])
            except IndexError:
                logger.error(
                    "Selector Error: Index %s out of range (Length: %s). Returning last item.",
                    real_index,
                    len(work_list),
                )
                return io.NodeOutput(work_list[-1])

        return io.NodeOutput(input_data)
