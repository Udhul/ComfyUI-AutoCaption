"""Regression coverage for real annotation parsing, rendering, and ComfyUI batches."""


import torch
from PIL import Image

from autocaption.nodes.structured_render import (
    DataParserLogic,
    DrawAnnotations,
    ParseAnnotationText,
    RenderAnnotations,
    RendererLogic,
)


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
