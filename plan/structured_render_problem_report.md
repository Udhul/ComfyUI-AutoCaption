# Structured Output Renderer — Problem Report

## Purpose
This document captures the current issues with the StructuredOutputRenderer node so an external consultant can take over troubleshooting and implementation. It consolidates the intended goal, observed behaviors, and reproducible inputs/outputs without proposing solutions.

## Intended Goal
- The node should accept an IMAGE batch and structured text outputs (from LMStudio Captioner or similar), parse the text into structured data, and render annotations (bboxes, polygons, masks, points, labels) on the images.
- The node should work with list-based outputs and dict-based schemas (e.g., COCO-style) and support normalized or absolute coordinates.
- The BBox Format and Coordinate Mode widgets should influence rendering.

## Current Behavior Summary
- Parsing produces correct DATA output, but rendered images frequently show no annotations.
- Rendering works intermittently for list-based inputs but fails for dict-based inputs.
- When rendering does occur for list-based inputs, bboxes are misplaced or duplicated.
- Widget changes (BBox Format / Coordinate Mode) do not affect rendered output.

## Reproducible Examples

### Example A: COCO-style dict (no render)
**Input text (raw):**
```
{
'annotations': [
{
'bbox_2d': [284, 79, 869, 651],
'category_id': 1,
'id': 1
}
],
'categories': [
{
'id': 1,
'name': 'cat'
}
]
}
```

**Parsed DATA output (from node):**
```
[{'annotations': [{'bbox_2d': [284, 79, 869, 651], 'category_id': 1, 'id': 1}], 'categories': [{'id': 1, 'name': 'cat'}]}]
```

**Observed issue:**
- Image output shows no annotation drawn at all.

---

### Example B: COCO-style dict list (no render)
**Input text (raw):**
```
[{"image_id": 1, "annotations": [{"bbox_2d": [0.38, 0.15, 0.01, 0.46], "category_id": 1, "id": 1}], "categories": [{"id": 1, "name": "cat"}]}]
```

**Parsed DATA output (from node):**
```
[{'image_id': 1, 'annotations': [{'bbox_2d': [0.38, 0.15, 0.01, 0.46], 'category_id': 1, 'id': 1}], 'categories': [{'id': 1, 'name': 'cat'}]}]
```

**Observed issue:**
- No annotations drawn on the output image.
- BBox Format / Coordinate Mode widgets appear to have no effect.

---

### Example C: Simple list of boxes (renders incorrectly)
**Input text (raw):**
```
[[0.43, 0.15, 0.68, 0.4]]
```

**Parsed DATA output (from node):**
```
[[0.43, 0.15, 0.68, 0.4]]
```

**Observed issue:**
- Two bboxes are drawn instead of one.
- The boxes are misplaced relative to expected coordinates.
- Changing BBox Format / Coordinate Mode does not change results.

---

### Example D: Earlier behavior (rendering failure with list input)
**Observed issue (historical):**
- Output images were distorted (grayscale, rotated, interlaced, stretched into thin slices).
- Preview node showed hundreds of thin slices instead of expected batch size.
- This was addressed by adjusting output list handling and tensor conversions, but rendering correctness issues persist.

## Environment & Node Setup
- Input pipeline: image batch → LMStudio Captioner (Legacy) → text output → StructuredOutputRenderer.
- Expected batch behavior: images and text outputs should be paired by index.
- Current DATA output indicates parsing is successful; rendering is not consistent with parsed data.

## Key Problems to Address
1. Dict-based annotations parse correctly but never render.
2. List-based annotations render inconsistently (misplaced, duplicated).
3. BBox Format / Coordinate Mode UI inputs appear to have no effect.
4. Rendering failures persist despite correct parsed DATA output.

## Notes
- The parser behavior seems acceptable: structured DATA output matches expectations for the provided text inputs.
- The rendering stage does not correctly consume parsed structures.
