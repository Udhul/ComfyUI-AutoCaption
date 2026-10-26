"""Empty batch sources must compose with real ComfyUI consumers."""

import pytest
import torch

from comfy_execution.graph_utils import ExecutionBlocker
from autocaption.nodes.utils import BatchCreator, BatchCreatorLarge, BatchCreatorExpanding, ListItemSelector, MatchingIndices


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


async def test_index_lists_preserve_text_image_pairing_through_real_scheduler():
    import execution

    async def select(values, indices):
        returns = await execution._async_map_node_over_list(
            "test", "select", ListItemSelector,
            {"input_data": values, "index": indices}, ListItemSelector.FUNCTION,
        )
        outputs, _, _ = execution.get_output_from_returns(returns, ListItemSelector)
        return outputs[0]

    pixels = torch.arange(3, dtype=torch.float32).reshape(3, 1, 1, 1).expand(3, 2, 4, 3)
    indices = [-1, 0, 1, 1, 99]
    names = await select(["first", "second", "third"], indices)
    images = await select([pixels], indices)
    assert names == ["third", "first", "second", "second", "third"]
    assert [float(image[0, 0, 0, 0]) for image in images] == [2, 0, 1, 1, 2]
    assert all(image.shape == (1, 2, 4, 3) for image in images)
    assert await select(["first", "second"], [0]) == ["first"]


def test_selector_preserves_image_groups_when_given_multiple_tensor_entries():
    groups = [torch.zeros(2, 3, 4, 3), torch.ones(3, 5, 6, 3)]
    selected = ListItemSelector.execute(groups, [-1, 0]).result[0]
    assert selected[0] is groups[1]
    assert selected[1] is groups[0]


@pytest.mark.parametrize("indices", [[0, 1.5], [True], ["0"]])
def test_selector_rejects_invalid_indices_instead_of_dropping_them(indices):
    with pytest.raises(ValueError, match="integers"):
        ListItemSelector.execute(["first", "second"], indices)


def test_empty_index_list_quietly_skips_downstream_work():
    selected = ListItemSelector.execute(["first"], []).result[0]
    assert len(selected) == 1 and isinstance(selected[0], ExecutionBlocker)


@pytest.mark.parametrize("source,index", [
    (["first", "second"], [0, 2]),
    ([torch.zeros(2, 3, 4, 3)], [-3]),
    ("single", [1]),
])
def test_strict_selector_rejects_mismatched_source_lengths(source, index):
    with pytest.raises(ValueError, match="outside"):
        ListItemSelector.execute(source, index, "error")


def test_matching_indices_rejects_truthy_strings_and_preserves_positions():
    assert MatchingIndices.execute([False, True, False, True]).result[0] == [1, 3]
    with pytest.raises(ValueError, match="BOOLEAN"):
        MatchingIndices.execute([True, "false"])


async def test_no_matching_indices_block_selection_and_native_encoding():
    import execution
    import nodes as comfy_nodes

    matched = await execution._async_map_node_over_list(
        "test", "matching", MatchingIndices, {"matches": [False, False]}, MatchingIndices.FUNCTION,
    )
    indices, _, _ = execution.get_output_from_returns(matched, MatchingIndices)
    selected = await execution._async_map_node_over_list(
        "test", "select", ListItemSelector,
        {"input_data": ["rejected one", "rejected two"], "index": indices[0]}, ListItemSelector.FUNCTION,
    )
    captions, _, _ = execution.get_output_from_returns(selected, ListItemSelector)
    encoded = await execution._async_map_node_over_list(
        "test", "encode", comfy_nodes.CLIPTextEncode(),
        {"clip": [object()], "text": captions[0]}, "encode",
    )
    assert len(encoded) == 1 and isinstance(encoded[0], ExecutionBlocker)
