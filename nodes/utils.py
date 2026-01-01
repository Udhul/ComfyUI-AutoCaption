import json
import logging

from comfy_api.latest import io

logger = logging.getLogger(__name__)

any_type = io.Custom("*")
match_any_template = io.MatchType.Template("batch_input", allowed_types=io.AnyType)


def _flatten_batch_inputs(*inputs):
    flattened = []
    for item in inputs:
        if item is None:
            continue
        if isinstance(item, list):
            flattened.extend(item)
        else:
            flattened.append(item)
    return flattened


def _ensure_uniform_type(items, node_name):
    first_type = None
    for item in items:
        if item is None:
            continue
        item_type = type(item)
        if first_type is None:
            first_type = item_type
            continue
        if item_type is not first_type:
            raise ValueError(
                f"{node_name} expects all batch items to share the same type. "
                f"Got {first_type.__name__} and {item_type.__name__}."
            )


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
            category="autocaption/text & utils",
            description=(
                "Extracts a single element from a list or batch based on the provided index. "
                "Supports negative indexing and handles out-of-bounds errors by returning the last available item."
            ),
            inputs=[
                any_type.Input(
                    "input_data",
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


class BatchCreator(io.ComfyNode):
    """Batches two inputs into a single list without resizing or cropping."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="AutoCaptionBatchCreator",
            display_name="Batch Creator (2)",
            category="autocaption/text & utils",
            description=(
                "Creates a batch (list) from two inputs while preserving the original data, "
                "including image dimensions."
            ),
            inputs=[
                io.MatchType.Input(
                    "input_1",
                    match_any_template,
                    tooltip="First item to include in the batch.",
                ),
                io.MatchType.Input(
                    "input_2",
                    match_any_template,
                    optional=True,
                    tooltip="Second item to include in the batch.",
                ),
            ],
            outputs=[
                io.MatchType.Output(
                    match_any_template,
                    id="batch",
                    is_output_list=True,
                    tooltip="Batched list of inputs.",
                ),
            ],
            is_input_list=True,
        )

    @classmethod
    def execute(cls, input_1, input_2=None) -> io.NodeOutput:
        items = _flatten_batch_inputs(input_1, input_2)
        _ensure_uniform_type(items, "Batch Creator (2)")
        return io.NodeOutput(items)


class BatchCreatorLarge(io.ComfyNode):
    """Batches up to 10 inputs into a single list without resizing or cropping."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        inputs = [
            io.MatchType.Input(
                "input_1",
                match_any_template,
                tooltip="First item to include in the batch.",
            )
        ]
        for index in range(2, 11):
            inputs.append(
                io.MatchType.Input(
                    f"input_{index}",
                    match_any_template,
                    optional=True,
                    tooltip=f"Item {index} to include in the batch.",
                )
            )

        return io.Schema(
            node_id="AutoCaptionBatchCreatorLarge",
            display_name="Batch Creator (10)",
            category="autocaption/text & utils",
            description=(
                "Creates a batch (list) from up to 10 inputs while preserving the original data, "
                "including image dimensions."
            ),
            inputs=inputs,
            outputs=[
                io.MatchType.Output(
                    match_any_template,
                    id="batch",
                    is_output_list=True,
                    tooltip="Batched list of inputs.",
                ),
            ],
            is_input_list=True,
        )

    @classmethod
    def execute(cls, input_1, **kwargs) -> io.NodeOutput:
        ordered_inputs = [input_1]
        for index in range(2, 11):
            ordered_inputs.append(kwargs.get(f"input_{index}"))
        items = _flatten_batch_inputs(*ordered_inputs)
        _ensure_uniform_type(items, "Batch Creator (10)")
        return io.NodeOutput(items)


class BatchCreatorExpanding(io.ComfyNode):
    """Batches a dynamic number of inputs into a single list without resizing or cropping."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        autogrow_template = io.Autogrow.TemplatePrefix(
            io.MatchType.Input("input", match_any_template),
            prefix="input",
            min=1,
            max=50,
        )
        return io.Schema(
            node_id="AutoCaptionBatchCreatorExpanding",
            display_name="Batch Creator (Expanding)",
            category="autocaption/text & utils",
            description=(
                "Creates a batch (list) from a dynamic number of inputs while preserving the original data, "
                "including image dimensions."
            ),
            inputs=[
                io.Autogrow.Input(
                    "inputs",
                    template=autogrow_template,
                ),
            ],
            outputs=[
                io.MatchType.Output(
                    match_any_template,
                    id="batch",
                    is_output_list=True,
                    tooltip="Batched list of inputs.",
                ),
            ],
            is_input_list=True,
        )

    @classmethod
    def execute(cls, inputs: io.Autogrow.Type) -> io.NodeOutput:
        items = _flatten_batch_inputs(*list(inputs.values()))
        _ensure_uniform_type(items, "Batch Creator (Expanding)")
        return io.NodeOutput(items)
