"""Empty batch sources must compose with real ComfyUI consumers."""

import pytest

from comfy_execution.graph_utils import ExecutionBlocker
from autocaption.nodes.utils import BatchCreator, BatchCreatorLarge, BatchCreatorExpanding


@pytest.mark.parametrize("node,inputs", [
    (BatchCreator, {"input_1": []}),
    (BatchCreatorLarge, {"input_1": []}),
    (BatchCreatorExpanding, {"inputs": {"input0": []}}),
])
async def test_empty_batch_silently_skips_native_encoder_with_nonempty_model(node, inputs):
    import execution
    import nodes as comfy_nodes

    result = node.execute(**inputs).result[0]
    encoded = await execution._async_map_node_over_list(
        "test", "encode", comfy_nodes.CLIPTextEncode(),
        {"clip": [object()], "text": result}, "encode",
    )
    assert len(encoded) == 1 and isinstance(encoded[0], ExecutionBlocker)
    assert encoded[0].message is None


def test_empty_batch_inputs_do_not_hide_valid_siblings():
    result = BatchCreatorExpanding.execute({"input0": [], "input1": ["first", "second"], "input2": []})
    assert result.result[0] == ["first", "second"]
