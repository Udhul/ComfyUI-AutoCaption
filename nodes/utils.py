import json
import torch

from comfy_api.latest import io
from comfy_execution.graph_utils import ExecutionBlocker

match_any_template = io.MatchType.Template("batch_input", allowed_types=io.AnyType) # For fixed size batch nodes
selector_template = io.MatchType.Template("selector_input", allowed_types=io.AnyType)
batch_template = io.MatchType.Template("expanding_batch", allowed_types=io.AnyType)

def _unwrap_single_list(value):
    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], (list, tuple)):
        return value[0]
    return value


def _unwrap_nested_batch(value):
    if isinstance(value, list) and len(value) == 1:
        inner = value[0]
        if isinstance(inner, torch.Tensor) and inner.ndim in (3, 4):
            return inner
    return value


def _flatten_batch_inputs(*inputs):
    flattened = []
    for item in inputs:
        if item is None:
            continue
        # Only unwrap ComfyUI's execution list. CONDITIONING and custom list
        # values inside it are complete socket objects, not another batch.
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
    """Select execution-list items or tensor frames, preserving socket objects."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="AutoCaptionListItemSelector",
            display_name="Select List/Batch Item by Index",
            category="autocaption/text & utils",
            description=(
                "Selects items from a list or batch using one index or an index list. "
                "Use alongside Show Text to decide which item to pass forward, or with any batch input. "
                "Supports negative indexing; choose strict bounds when aligning dataset columns."
            ),
            inputs=[
                io.MatchType.Input(
                    "input_data",
                    selector_template,
                    tooltip=(
                        "Execution list or IMAGE/MASK tensor batch. CONDITIONING lists and LATENT dictionaries stay whole; use native latent selection to pick latent samples."
                    ),
                ),
                io.Int.Input(
                    "index",
                    default=0,
                    min=-1000000,
                    max=1000000,
                    tooltip=(
                        "Index or linked index list. 0 is first, -1 is last. "
                        "Pair with Show Text to choose the item to pass on."
                    ),
                ),
                io.Combo.Input(
                    "out_of_range", options=["last", "error"], default="last", optional=True, advanced=True,
                    tooltip="Last preserves existing workflows. Error rejects an index outside the source; use it for aligned dataset selections.",
                ),
            ],
            outputs=[
                io.MatchType.Output(
                    selector_template,
                    id="selected_item",
                    is_output_list=True,
                ),
            ],
            is_input_list=True,
        )

    @classmethod
    def execute(cls, input_data, index, out_of_range="last") -> io.NodeOutput:
        """Keep index order and repetition, including linked lists of indices."""
        indices = index if isinstance(index, (list, tuple)) else [index]
        if any(isinstance(value, bool) or not isinstance(value, int) for value in indices):
            raise ValueError("Selection indices must be integers.")
        policy = out_of_range
        if isinstance(policy, (list, tuple)):
            if len(policy) != 1:
                raise ValueError("Selection requires one out-of-range policy per node.")
            policy = policy[0]
        if not isinstance(policy, str) or policy not in ("last", "error"):
            raise ValueError("Selection out_of_range must be last or error.")
        if not indices:
            return io.NodeOutput([ExecutionBlocker(None)])
        candidate = _unwrap_nested_batch(input_data)
        if isinstance(candidate, torch.Tensor) and candidate.ndim in (3, 4):
            count = candidate.shape[0]
            if count == 0:
                raise ValueError("Cannot select an item from an empty tensor batch.")
            if policy == "error" and any(not -count <= value < count for value in indices):
                raise ValueError(f"Selection index is outside the tensor batch of {count} items.")
            selected = [(value if -count <= value < count else -1) % count for value in indices]
            return io.NodeOutput([candidate[value:value + 1] for value in selected])
        if isinstance(candidate, (list, tuple)):
            if not candidate:
                raise ValueError("Cannot select an item from an empty list.")
            if policy == "error" and any(not -len(candidate) <= value < len(candidate) for value in indices):
                raise ValueError(f"Selection index is outside the list of {len(candidate)} items.")
            selected = [value if -len(candidate) <= value < len(candidate) else -1 for value in indices]
            return io.NodeOutput([candidate[value] for value in selected])
        if policy == "error" and any(value not in (0, -1) for value in indices):
            raise ValueError("Selection index is outside the single input item.")
        return io.NodeOutput([candidate for _ in indices])


class MatchingIndices(io.ComfyNode):
    """Reuse one set of boolean decisions across aligned lists and image batches."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="AutoCaptionMatchingIndices", display_name="Matching Indices", category="autocaption/text & utils",
            description="Return the positions of true values in a BOOLEAN list. Reuse these indices with strict selectors to keep aligned captions, filenames, and images. No matches quietly skips downstream work.",
            inputs=[io.Boolean.Input("matches", force_input=True)],
            outputs=[io.Int.Output("indices", is_output_list=True)],
            is_input_list=True,
        )

    @classmethod
    def execute(cls, matches) -> io.NodeOutput:
        values = matches if isinstance(matches, (list, tuple)) else [matches]
        if any(not isinstance(value, bool) for value in values):
            raise ValueError("Matching Indices requires BOOLEAN values; text such as 'false' is not a boolean.")
        indices = [index for index, value in enumerate(values) if value]
        return io.NodeOutput(indices or [ExecutionBlocker(None)])


class BatchCreator(io.ComfyNode):
    """Batches two inputs into a single list without resizing or cropping."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="AutoCaptionBatchCreator",
            display_name="Batch Creator (2)",
            category="autocaption/legacy",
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
        return io.NodeOutput(items or [ExecutionBlocker(None)])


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
            category="autocaption/legacy",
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
        return io.NodeOutput(items or [ExecutionBlocker(None)])


class BatchCreatorExpanding(io.ComfyNode):
    """Collect ordered, same-type inputs without resizing or cropping images."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        autogrow_template = io.Autogrow.TemplatePrefix(
            io.MatchType.Input("input", batch_template),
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
                    batch_template,
                    id="batch",
                    is_output_list=True,
                    tooltip="Batched list of inputs.",
                ),
            ],
            is_input_list=True,
        )

    @classmethod
    def execute(cls, inputs: io.Autogrow.Type) -> io.NodeOutput:
        ordered_inputs = [inputs[key] for key in sorted(inputs, key=lambda key: int(key.removeprefix("input")))]
        items = _flatten_batch_inputs(*ordered_inputs)
        _ensure_uniform_type(items, "Batch Creator (Expanding)")
        return io.NodeOutput(items or [ExecutionBlocker(None)])
