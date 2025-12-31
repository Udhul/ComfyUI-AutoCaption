# Structured Output Examples & Handling

This document lists example LLM/VLM outputs and how the StructuredOutputRenderer node should interpret them.

1) **Simple bbox list**
   - Prompt: "Find the main object and return its bbox as [[x1,y1,x2,y2]] only."
   - Input: `[[10, 20, 100, 200]]`
   - Handling: One bbox, infer `xyxy` (absolute).

2) **Simple bbox list (normalized)**
   - Prompt: "Return normalized bboxes in [[x1,y1,x2,y2]] format (0-1 range)."
   - Input: `[[0.1, 0.2, 0.5, 0.6]]`
   - Handling: One bbox, normalized to image size.

3) **COCO bbox (xywh)**
   - Prompt: "Output a COCO-style annotation with bbox as [x,y,width,height]."
   - Input: `{"bbox": [34, 50, 120, 80]}`
   - Handling: Interpret as `xywh` when `bbox_format=auto` and values look like width/height.

4) **COCO annotations list**
   - Prompt: "Return COCO-style annotations and categories for detected objects."
   - Input: `{"annotations": [{"bbox": [30, 40, 80, 60], "category_id": 1}], "categories": [{"id": 1, "name": "person"}]}`
   - Handling: One bbox, label from `categories`.

5) **Explicit xyxy dict**
   - Prompt: "Return bbox as a dict with x1,y1,x2,y2."
   - Input: `{"bbox": {"x1": 10, "y1": 20, "x2": 50, "y2": 70}}`
   - Handling: Interpret as `xyxy`.

6) **LTRB absolute**
   - Prompt: "Return the box using left/top/right/bottom keys."
   - Input: `{"box": {"left": 5, "top": 10, "right": 120, "bottom": 90}}`
   - Handling: Interpret as `ltrb`.

7) **Edge padding format**
   - Prompt: "Return [left, top, right_pad, bottom_pad] distances."
   - Input: `{"bbox": [5, 10, 20, 30]}` with `bbox_format=edge_padding`
   - Handling: Right/bottom are distances from edges.

8) **Polygon list**
   - Prompt: "Outline the object with polygon points as [[x,y],...]."
   - Input: `{"polygon": [[10, 10], [50, 10], [50, 60], [10, 60]]}`
   - Handling: Draw polygon with fill.

9) **Polygon flat list**
   - Prompt: "Return segmentation as a flat list of x,y coordinates."
   - Input: `{"segmentation": [10, 10, 50, 10, 50, 60, 10, 60]}`
   - Handling: Convert to point pairs.

10) **COCO segmentation list**
    - Prompt: "Return COCO segmentation as list(s) of flat coordinate arrays."
    - Input: `{"segmentation": [[10, 10, 50, 10, 50, 60, 10, 60]]}`
    - Handling: One polygon from the inner list.

11) **Multiple objects with labels**
    - Prompt: "Return labels and their bboxes as parallel arrays."
    - Input: `{"labels": ["cat", "dog"], "bboxes": [[10, 20, 60, 80], [70, 40, 120, 90]]}`
    - Handling: Pair labels with bboxes by index.

12) **Point annotations**
    - Prompt: "Return keypoints normalized in [x,y] pairs."
    - Input: `{"points": [[0.5, 0.5], [0.7, 0.2]]}` with `coord_mode=normalized`
    - Handling: Render keypoints.

13) **Single point dict**
    - Prompt: "Return a single point as {x, y} in pixels."
    - Input: `{"point": {"x": 100, "y": 200}}`
    - Handling: Render point in pixels.

14) **JSON code fence**
    - Prompt: "Respond with JSON only, inside a code fence."
    - Input: "```json\n{\"bbox\": [10, 20, 40, 60]}\n```"
    - Handling: Strip fences, parse JSON.

15) **Python literal code fence**
    - Prompt: "Return a Python literal list of dicts inside a code fence."
    - Input: "```python\n[{'bbox': [10, 20, 40, 60]}]\n```"
    - Handling: Strip fences, parse literal.

16) **JSONL format**
    - Prompt: "Emit one JSON object per line for each detection."
    - Input: "{\"bbox\": [10, 10, 20, 20]}\n{\"bbox\": [30, 30, 40, 40]}"
    - Handling: Parse each line and render two boxes.

17) **Mixed dict/list**
    - Prompt: "Return a list of objects with label and bbox."
    - Input: `[{"label": "person", "bbox": [10, 10, 40, 80]}, {"label": "bike", "bbox": [50, 20, 90, 60]}]`
    - Handling: Two labeled bboxes.

18) **Nested object lists**
    - Prompt: "Return objects inside an 'objects' array with name and box."
    - Input: `{"objects": [{"name": "cup", "box": [5, 5, 20, 30]}]}`
    - Handling: Traverse nested lists, draw bbox.

19) **Mask array**
    - Prompt: "Return a binary mask as a 2D array."
    - Input: `{"mask": [[0,1,1],[0,1,0],[0,0,0]]}`
    - Handling: Resize mask to image and overlay.

20) **Normalized bbox with explicit mode**
    - Prompt: "Return bbox normalized to [0..1] values."
    - Input: `{"bbox": [0.1, 0.2, 0.4, 0.6]}` with `coord_mode=normalized`
    - Handling: Scale to image dimensions.

21) **Alternate label key**
    - Prompt: "Return class name using the 'class' key."
    - Input: `{"class": "car", "bbox": [10, 20, 50, 60]}`
    - Handling: Use `class` as label.

22) **Category id with label_map**
    - Prompt: "Return category_id and a label_map of id->name."
    - Input: `{"label_map": {"1": "person"}, "annotations": [{"category_id": 1, "bbox": [10, 20, 50, 60]}]}`
    - Handling: Use label_map to label bbox.

23) **List of boxes without wrapper**
    - Prompt: "Only output a list of bboxes, no keys."
    - Input: `[[10, 10, 30, 30], [40, 40, 60, 60]]`
    - Handling: Render both boxes.

24) **Nested polygons list**
    - Prompt: "Return a nested list of polygon points."
    - Input: `[[[10, 10], [40, 10], [40, 40], [10, 40]]]`
    - Handling: Render polygon.

25) **Extra text around JSON**
    - Prompt: "Answer with a brief sentence and include a JSON object."
    - Input: "Here you go: {\"bbox\": [10, 20, 40, 60]}"
    - Handling: Extract balanced JSON snippet and render.
