import json
import logging

from comfy_api.latest import io
from .cache_utils import hash_inputs

logger = logging.getLogger(__name__)

match_any_template = io.MatchType.Template("batch_input", allowed_types=io.AnyType) # For fixed size batch nodes
selector_template = io.MatchType.Template("selector_input", allowed_types=io.AnyType)
any_type = io.Custom("*") # For expanding batch node

def _unwrap_single_list(value):
    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], (list, tuple)):
        return value[0]
    return value


def _unwrap_nested_batch(value):
    if isinstance(value, list) and len(value) == 1:
        inner = value[0]
        if isinstance(inner, list):
            return inner
        if hasattr(inner, "shape") and len(inner.shape) == 4:
            return inner
    return value


def _flatten_batch_inputs(*inputs):
    flattened = []
    for item in inputs:
        if item is None:
            continue
        item = _unwrap_single_list(item)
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
        normalized_text = _unwrap_single_list(text)
        items = normalized_text if isinstance(normalized_text, list) else [normalized_text]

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
            display_name="Select List/Batch Item by Index",
            category="autocaption/text & utils",
            description=(
                "Selects a single item from a list or batch by index. "
                "Use alongside Show Text to decide which item to pass forward, or with any batch input. "
                "Supports negative indexing and returns the last item if out of range."
            ),
            inputs=[
                io.MatchType.Input(
                    "input_data",
                    selector_template,
                    tooltip=(
                        "The list or batch to pick from. Works with text, images, or any other batch type."
                    ),
                ),
                io.Int.Input(
                    "index",
                    default=0,
                    min=-1000000,
                    max=1000000,
                    tooltip=(
                        "Index to select. 0 is first, -1 is last. "
                        "Pair with Show Text to choose the item to pass on."
                    ),
                ),
            ],
            outputs=[
                io.MatchType.Output(
                    selector_template,
                    id="selected_item",
                ),
            ],
            is_input_list=True,
        )

    @classmethod
    def execute(cls, input_data, index) -> io.NodeOutput:
        real_index = index[0] if isinstance(index, list) else index

        if isinstance(input_data, list) and input_data:
            candidate = _unwrap_nested_batch(_unwrap_single_list(input_data))
            if isinstance(candidate, (list, tuple)):
                work_list = candidate
                try:
                    return io.NodeOutput(work_list[real_index])
                except IndexError:
                    logger.error(
                        "Selector Error: Index %s out of range (Length: %s). Returning last item.",
                        real_index,
                        len(work_list),
                    )
                    return io.NodeOutput(work_list[-1])
            if hasattr(candidate, "shape") and len(candidate.shape) == 4:
                batch_size = candidate.shape[0]
                index = real_index if -batch_size <= real_index < batch_size else -1
                if index != real_index:
                    logger.error(
                        "Selector Error: Index %s out of range (Length: %s). Returning last item.",
                        real_index,
                        batch_size,
                    )
                return io.NodeOutput(candidate[index:index + 1])
            return io.NodeOutput(candidate)

        return io.NodeOutput(input_data)

    @classmethod
    def fingerprint_inputs(cls, **kwargs) -> str:
        return hash_inputs(kwargs.get("input_data"), kwargs.get("index"))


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

    @classmethod
    def fingerprint_inputs(cls, **kwargs) -> str:
        return hash_inputs(kwargs.get("input_1"), kwargs.get("input_2"))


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

    @classmethod
    def fingerprint_inputs(cls, **kwargs) -> str:
        ordered_inputs = [kwargs.get("input_1")]
        for index in range(2, 11):
            ordered_inputs.append(kwargs.get(f"input_{index}"))
        return hash_inputs(ordered_inputs)


class BatchCreatorExpanding(io.ComfyNode):
    """Batches a dynamic number of inputs into a single list without resizing or cropping."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        autogrow_template = io.Autogrow.TemplatePrefix(
            any_type.Input("input"),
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
                any_type.Output(
                    "batch",
                    is_output_list=True,
                    tooltip="Batched list of inputs.",
                ),
            ],
        )

    @classmethod
    def execute(cls, inputs: io.Autogrow.Type) -> io.NodeOutput:
        ordered_inputs = [inputs[key] for key in sorted(inputs.keys())]
        items = _flatten_batch_inputs(*ordered_inputs)
        _ensure_uniform_type(items, "Batch Creator (Expanding)")
        return io.NodeOutput(items)

    @classmethod
    def fingerprint_inputs(cls, **kwargs) -> str:
        return hash_inputs(kwargs.get("inputs"))
