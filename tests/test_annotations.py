"""Regression coverage for real annotation parsing, rendering, and ComfyUI batches."""

import json

import pytest
import torch
from PIL import Image

from autocaption.nodes.structured_render import (
    DataParserLogic,
    DrawAnnotations,
    ParseAnnotationText,
    RenderAnnotations,
    RendererLogic,
)


def test_json_array_keeps_all_objects_and_quoted_braces():
    records = DataParserLogic.parse(
        '[{"bbox":[1,2,5,6],"label":"cat }"},{"bbox":[8,9,12,13],"label":"dog"}]',
        "xyxy", "absolute",
    )
    assert [record["label"] for record in records] == ["cat }", "dog"]
    assert records[1]["points"] == [8, 9, 12, 13]


@pytest.mark.parametrize("text", [
    '```json\n[{"bbox":[1,2,5,6]}]\n```',
    'Here is the result: [{"bbox":[1,2,5,6]}] done.',
    "[{'bbox': [1,2,5,6]}]",
])
def test_document_wrappers_and_python_literals(text):
    assert DataParserLogic.parse(text, "xyxy", "absolute")[0]["points"] == [1, 2, 5, 6]


def test_json_lines_and_list_of_boxes_are_distinct_annotations():
    lines = '{"bbox":[1,2,5,6]}\n{"bbox":[8,9,12,13]}'
    assert len(DataParserLogic.parse(lines, "xyxy", "absolute")) == 2
    records = DataParserLogic.parse("[[1,2,5,6],[8,9,12,13]]", "xyxy", "absolute")
    assert [record["type"] for record in records] == ["bbox", "bbox"]


def test_coco_category_zero_and_uppercase_coordinate_keys():
    data = {
        "annotations": [{"X": 2, "Y": 3, "W": 4, "H": 5, "category_id": 0}],
        "categories": [{"id": 0, "name": "cat"}],
    }
    records = DataParserLogic.parse(json.dumps(data), "auto", "absolute")
    assert records[0]["label"] == "cat"
    assert records[0]["points"] == [2, 3, 6, 8]


@pytest.mark.parametrize("data", [
    {"bbox": [1, 2, float("nan"), 4]},
    {"bbox": [1, 2, float("inf"), 4]},
    {"bbox": [5, 6, 1, 2]},
    {"x": "invalid", "y": 2, "w": 3, "h": 4},
    {"mask": [[1, 0], [1]]},
])
def test_invalid_geometry_is_ignored(data):
    assert DataParserLogic.parse(data, "xyxy", "absolute") == []


def test_explicit_mask_and_polygon_produce_binary_union_mask():
    records = DataParserLogic.parse([
        {"mask": [[1, 0], [0, 0]]},
        {"polygon": [[1, 1], [6, 1], [1, 6]]},
    ], "xyxy", "absolute")
    image, mask, metadata = RendererLogic.render(Image.new("RGB", (8, 8)), records)
    assert image.size == (8, 8)
    expected = bytes(255 if (x < 4 and y < 4) or (x >= 1 and y >= 1 and x + y <= 7) else 0
                     for y in range(8) for x in range(8))
    assert mask.tobytes() == expected
    assert [item["type"] for item in metadata] == ["mask", "polygon"]


def test_format_and_coordinate_controls_change_exact_mask_pixels():
    source = torch.zeros(1, 8, 8, 3)
    xyxy = DrawAnnotations.execute(source, "[2,2,4,4]", "xyxy", "absolute")
    xywh = DrawAnnotations.execute(source, "[2,2,4,4]", "xywh", "absolute")
    normalized = DrawAnnotations.execute(source, "[0.25,0.25,0.5,0.5]", "xyxy", "normalized")
    expected_xyxy, expected_xywh = torch.zeros(1, 8, 8), torch.zeros(1, 8, 8)
    expected_xyxy[:, 2:5, 2:5] = 1
    expected_xywh[:, 2:7, 2:7] = 1
    assert torch.equal(xyxy[1][0], expected_xyxy)
    assert torch.equal(xywh[1][0], expected_xywh)
    assert torch.equal(xyxy[1][0], normalized[1][0])
    assert xyxy[0][0].shape == (1, 8, 8, 3)
    assert xyxy[1][0].shape == (1, 8, 8)
    assert source.count_nonzero() == 0


def test_legacy_comfy_wrapper_keeps_annotations_paired_with_images():
    source = torch.zeros(3, 16, 16, 3)
    parsed = ParseAnnotationText.execute(
        ["[1,1,3,3]", "[10,10,12,12]"], ["xyxy"], ["absolute"]
    )[0]
    # A non-list DATA output is wrapped once when scheduled as an input list.
    images, masks, metadata = RenderAnnotations.execute([source], [parsed]).result
    assert images.shape == (3, 16, 16, 3)
    assert masks.shape == (3, 16, 16)
    assert masks[0, 2, 2] == 1 and masks[0, 11, 11] == 0
    assert masks[1, 2, 2] == 0 and masks[1, 11, 11] == 1
    assert torch.equal(masks[1], masks[2])
    assert [len(records) for records in metadata] == [1, 1, 1]


def test_draw_preserves_mixed_sizes_and_repeats_last_image():
    frames = [torch.zeros(1, 8, 8, 3), torch.zeros(1, 16, 12, 3)]
    images, masks, metadata = DrawAnnotations.execute(
        frames, ["[1,1,3,3]", "[4,4,6,6]", "[7,7,9,9]"], ["xyxy"], ["absolute"]
    ).result
    assert [tuple(image.shape) for image in images] == [(1, 8, 8, 3), (1, 16, 12, 3), (1, 16, 12, 3)]
    assert masks[2][0, 8, 8] == 1
    assert len(metadata) == 3
    assert json.loads(metadata[2])[0]["coords"] == [7, 7, 9, 9]


def test_empty_or_unrecognized_text_passes_image_with_empty_mask():
    source = torch.zeros(1, 8, 8, 3)
    source[:, :, :, 0] = 1
    images, masks, metadata = DrawAnnotations.execute(source, "No objects.").result
    assert torch.equal(images[0], source)
    assert masks[0].sum() == 0
    assert metadata == ["[]"]


def test_malformed_legacy_data_does_not_crash_renderer():
    items = [
        {"type": "bbox", "points": [5, 5, 1, 1]},
        {"type": "bbox", "points": [1, 1, float("nan"), 5]},
        {"type": "polygon", "points": [1, 2, 3]},
        {"type": "mask", "points": [[1], [1, 0]]},
    ]
    _, mask, metadata = RendererLogic.render(Image.new("RGB", (8, 8)), items)
    assert mask.getbbox() is None
    assert metadata == []


def test_node_schemas_keep_legacy_contract_and_offer_standard_outputs():
    parser = ParseAnnotationText.define_schema()
    renderer = RenderAnnotations.define_schema()
    modern = DrawAnnotations.define_schema()
    assert parser.node_id == "AutoCaptionParseAnnotationText"
    assert renderer.node_id == "AutoCaptionRenderAnnotations"
    assert parser.category == renderer.category == "autocaption/legacy"
    assert modern.node_id == "AutoCaptionDrawAnnotations"
    assert all(output.is_output_list for output in modern.outputs)


def test_named_nested_geometry_and_parallel_labels():
    records = DataParserLogic.parse({"label": "cat", "bbox": {"x1": 1, "y1": 2, "x2": 5, "y2": 6}})
    assert records[0]["points"] == [1, 2, 5, 6]
    assert records[0]["label"] == "cat"
    records = DataParserLogic.parse({"point": {"x": 3, "y": 4}})
    assert records[0]["type"] == "point"
    records = DataParserLogic.parse({"labels": ["cat", "dog"], "bboxes": [[1, 2, 5, 6], [8, 9, 12, 13]]})
    assert [record["label"] for record in records] == ["cat", "dog"]


@pytest.mark.parametrize("text, mode", [
    ("[0.99,0.1,1,0.9]", "normalized"),
    ("[9.8,1,20,9]", "absolute"),
])
def test_fractional_edge_boxes_remain_visible_after_clipping(text, mode):
    images, masks, metadata = DrawAnnotations.execute(
        torch.zeros(1, 10, 10, 3), text, "xyxy", mode
    ).result
    assert images[0].shape == (1, 10, 10, 3)
    assert masks[0][0, 5, 9] == 1
    assert masks[0][0, 5, 8] == 0
    assert json.loads(metadata[0])[0]["coords"] == [9, 1, 9, 9]


def test_empty_annotation_dataset_returns_empty_lists():
    from autocaption.nodes.structured_render import DrawAnnotations
    from comfy_execution.graph_utils import ExecutionBlocker
    assert all(isinstance(output[0], ExecutionBlocker) and output[0].message is None
               for output in DrawAnnotations.execute([], ['[]']).result)


def test_polygons_clip_at_the_canvas_without_moving_vertices():
    outside = {"polygon": [[-8, 2], [-2, 2], [-2, 6]]}
    _, mask, metadata = RendererLogic.render(Image.new("RGB", (8, 8)), DataParserLogic.parse(outside, coord_mode_hint="absolute"))
    assert mask.getbbox() is None and metadata == []
    crossing = {"polygon": [[-8, 2], [4, 2], [4, 10]]}
    _, mask, metadata = RendererLogic.render(Image.new("RGB", (8, 8)), DataParserLogic.parse(crossing, coord_mode_hint="absolute"))
    # The sloping edge stays left of the canvas through its bottom row.
    # Clamping vertices before drawing instead produces a different triangle.
    expected = bytes(255 if y >= 2 and x <= 4 else 0 for y in range(8) for x in range(8))
    assert mask.tobytes() == expected
    assert metadata[0]["coords"] == [(-8, 2), (4, 2), (4, 10)]


def test_annotation_controls_broadcast_independently_of_text():
    rendered = DrawAnnotations.execute(torch.zeros(1, 8, 8, 3), "[2,2,4,4]", ["xyxy", "xywh"], "absolute")
    assert [mask.sum().item() for mask in rendered.result[1]] == [9, 25]
    parsed = ParseAnnotationText.execute("[2,2,4,4]", ["xyxy", "xywh"], "absolute").result[0]
    assert [group[0]["points"] for group in parsed] == [[2, 2, 4, 4], [2, 2, 6, 6]]


def test_empty_annotation_text_list_blocks_instead_of_rendering_unannotated_images():
    from comfy_execution.graph_utils import ExecutionBlocker
    result = DrawAnnotations.execute(torch.zeros(2, 8, 8, 3), []).result
    assert all(isinstance(output[0], ExecutionBlocker) for output in result)


def test_annotation_batch_can_be_cancelled_between_frames(monkeypatch):
    from autocaption.nodes import structured_render
    from comfy.model_management import InterruptProcessingException
    frames = []
    original = RendererLogic.render

    def render(image, items):
        output = original(image, items)
        frames.append(image)
        return output

    def interrupt():
        if frames:
            raise InterruptProcessingException()

    monkeypatch.setattr(RendererLogic, "render", render)
    monkeypatch.setattr(structured_render, "throw_exception_if_processing_interrupted", interrupt)
    with pytest.raises(InterruptProcessingException):
        DrawAnnotations.execute(torch.zeros(3, 8, 8, 3), "[]")
    assert len(frames) == 1
