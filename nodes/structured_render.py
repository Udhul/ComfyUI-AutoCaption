import ast
import json
import logging
from dataclasses import dataclass
from typing import Any, Iterable
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from comfy_api.latest import io

logger = logging.getLogger(__name__)

any_type = io.Custom("*")


@dataclass
class Shape:
    kind: str
    coords: Any
    label: str | None = None
    bbox_format_hint: str | None = None


_BBOX_KEYS = {"bbox", "bboxes", "bbox_2d", "bbox2d", "box", "boxes", "rect", "rects"}
_POLYGON_KEYS = {
    "polygon",
    "polygons",
    "segmentation",
    "segmentations",
    "seg",
    "segs",
}
_MASK_KEYS = {"mask", "masks"}
_POINT_KEYS = {"point", "points", "keypoint", "keypoints"}
_LABEL_KEYS = {"label", "labels", "class", "classes", "name", "names", "text", "category"}

BBOX_FORMATS = ["auto", "xyxy", "xywh", "ltrb", "edge_padding"]
COORD_MODES = ["auto", "absolute", "normalized"]


class StructuredOutputRenderer(io.ComfyNode):
    """Render structured LM outputs onto images for quick visualization."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="AutoCaptionStructuredOutputRenderer",
            display_name="Render Structured Output",
            category="autocaption",
            description=(
                "Parse structured text outputs (lists, dicts, nested lists) and render bboxes, "
                "polygons, masks, and labels on top of images."
            ),
            inputs=[
                io.Image.Input(
                    "IMAGE",
                    tooltip="Input image batch to annotate.",
                ),
                io.String.Input(
                    "text",
                    multiline=True,
                    tooltip="Structured data text or list of texts to interpret.",
                ),
                io.Combo.Input(
                    "bbox_format",
                    options=BBOX_FORMATS,
                    default="auto",
                    display_name="BBox Format",
                    tooltip=(
                        "Interpretation for 4-value boxes. auto attempts to infer; "
                        "xyxy is [x1,y1,x2,y2], xywh is [x,y,width,height], "
                        "ltrb is [left,top,right,bottom], edge_padding is [left,top,right,bottom] "
                        "where right/bottom are distances from the image edges."
                    ),
                ),
                io.Combo.Input(
                    "coord_mode",
                    options=COORD_MODES,
                    default="auto",
                    display_name="Coordinate Mode",
                    tooltip="How to interpret numeric coordinates: auto, absolute pixels, or normalized 0-1.",
                ),
            ],
            outputs=[
                io.Image.Output("image_out", display_name="IMAGE"),
                any_type.Output("data_out", display_name="DATA"),
            ],
            is_input_list=True,
        )

    @classmethod
    def execute(cls, IMAGE, text, bbox_format, coord_mode) -> io.NodeOutput:
        images = cls._normalize_images(IMAGE)
        texts = cls._normalize_texts(text)
        bbox_format = bbox_format[0] if isinstance(bbox_format, list) else bbox_format
        coord_mode = coord_mode[0] if isinstance(coord_mode, list) else coord_mode
        
        if not images:
            # If no images, just parse text to data
            parsed = [cls._parse_structured(item) for item in texts]
            return io.NodeOutput([], parsed)

        total = max(len(images), len(texts) or 0)
        if total == 0:
            return io.NodeOutput([], [])

        output_images = []
        output_data = []
        for idx in range(total):
            image_tensor = images[min(idx, len(images) - 1)]
            text_item = texts[min(idx, len(texts) - 1)] if texts else ""
            parsed = cls._parse_structured(text_item)
            rendered = cls._render_overlays(
                image_tensor,
                parsed,
                bbox_format=bbox_format,
                coord_mode=coord_mode,
            )
            output_images.append(rendered)
            output_data.append(parsed)
        return io.NodeOutput(output_images, output_data)

    @staticmethod
    def _normalize_images(image) -> list:
        if image is None:
            return []
        if isinstance(image, list):
            images = []
            for item in image:
                images.extend(StructuredOutputRenderer._normalize_images(item))
            return images
        if hasattr(image, "shape") and len(image.shape) == 4:
            return [image[i] for i in range(image.shape[0])]
        return [image]

    @staticmethod
    def _normalize_texts(texts) -> list:
        if texts is None:
            return []
        if isinstance(texts, list):
            if len(texts) == 1 and isinstance(texts[0], list):
                return texts[0]
            return texts
        return [texts]

    @staticmethod
    def _parse_structured(text: Any) -> Any:
        if text is None:
            return None
        if isinstance(text, (dict, list)):
            return text
        raw = str(text).strip()
        if not raw:
            return None
        raw = StructuredOutputRenderer._strip_code_fences(raw)
        jsonl = StructuredOutputRenderer._parse_json_lines(raw)
        if jsonl is not None:
            return jsonl
        for parser in (json.loads, ast.literal_eval):
            try:
                return parser(raw)
            except Exception:
                continue
        snippet = StructuredOutputRenderer._extract_balanced(raw)
        if snippet:
            for parser in (json.loads, ast.literal_eval):
                try:
                    return parser(snippet)
                except Exception:
                    continue
        logger.warning("Structured render: Could not parse text payload.")
        return raw

    @staticmethod
    def _strip_code_fences(text: str) -> str:
        match = re.search(r"```(?:json|python|yaml)?\\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()
        return text

    @staticmethod
    def _parse_json_lines(text: str) -> list | None:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if len(lines) <= 1:
            return None
        parsed = []
        for line in lines:
            if not line or line[0] not in "[{":
                return None
            try:
                parsed.append(json.loads(line))
            except Exception:
                try:
                    parsed.append(ast.literal_eval(line))
                except Exception:
                    return None
        return parsed

    @staticmethod
    def _extract_balanced(text: str) -> str | None:
        start = None
        stack = []
        in_string = False
        escape = False
        for idx, char in enumerate(text):
            if escape:
                escape = False
                continue
            if char == "\\":
                escape = True
                continue
            if char in {"\"", "'"}:
                in_string = not in_string
            if in_string:
                continue
            if char in "[{":
                if start is None:
                    start = idx
                stack.append(char)
            elif char in "]}":
                if not stack:
                    continue
                opening = stack.pop()
                if (opening == "[" and char != "]") or (opening == "{" and char != "}"):
                    return None
                if not stack and start is not None:
                    return text[start : idx + 1]
        return None

    @classmethod
    def _render_overlays(cls, image_tensor, parsed: Any, bbox_format: str, coord_mode: str):
        shapes = []
        label_map = cls._build_label_map(parsed)
        cls._collect_shapes(parsed, shapes, label_map, None)
        if not shapes:
            return image_tensor
        base_image = cls._tensor_to_pil(image_tensor).convert("RGBA")
        overlay = Image.new("RGBA", base_image.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        font = ImageFont.load_default()

        colors = [
            (255, 99, 71, 180),
            (30, 144, 255, 180),
            (50, 205, 50, 180),
            (255, 215, 0, 180),
            (186, 85, 211, 180),
        ]
        width, height = base_image.size

        for idx, shape in enumerate(shapes):
            color = colors[idx % len(colors)]
            outline = color[:3] + (255,)
            fill = color[:3] + (80,)
            label = shape.label
            if shape.kind == "bbox":
                coords = cls._normalize_coords(
                    shape.coords,
                    width,
                    height,
                    coord_mode=coord_mode,
                    bbox_format=bbox_format,
                    format_hint=shape.bbox_format_hint,
                )
                if coords is None:
                    continue
                coords = cls._clamp_box(coords, width, height)
                if coords is None:
                    continue
                draw.rectangle(coords, outline=outline, fill=fill, width=2)
                if label:
                    cls._draw_label(draw, coords[0], coords[1], label, font, outline)
            elif shape.kind == "polygon":
                points = cls._normalize_points(shape.coords, width, height, coord_mode=coord_mode)
                if len(points) >= 3:
                    draw.polygon(points, outline=outline, fill=color)
                    if label:
                        cls._draw_label(draw, points[0][0], points[0][1], label, font, outline)
            elif shape.kind == "point":
                x, y = cls._normalize_point(shape.coords, width, height, coord_mode=coord_mode)
                radius = 4
                draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color, outline=outline)
                if label:
                    cls._draw_label(draw, x, y, label, font, outline)
            elif shape.kind == "mask":
                mask = cls._normalize_mask(shape.coords, width, height)
                if mask is not None:
                    mask_img = Image.fromarray((mask * 255).astype(np.uint8), mode="L")
                    mask_overlay = Image.new("RGBA", base_image.size, color)
                    overlay.paste(mask_overlay, (0, 0), mask_img)
                    if label:
                        cls._draw_label(draw, 4, 4 + (idx * 12), label, font, outline)

        composed = Image.alpha_composite(base_image, overlay).convert("RGB")
        tensor = cls._pil_to_tensor(composed)
        return tensor.to(device=image_tensor.device, dtype=image_tensor.dtype)

    @staticmethod
    def _draw_label(draw: ImageDraw.ImageDraw, x: float, y: float, label: str, font, color):
        text = str(label)
        # Use textbbox if available (Pillow >= 10), fallback to textsize
        try:
            left, top, right, bottom = draw.textbbox((x, y), text, font=font)
            text_width = right - left
            text_height = bottom - top
        except AttributeError:
            text_width, text_height = draw.textsize(text, font=font)
            
        padding = 2
        # Ensure label draws inside image if close to top
        if y - text_height - padding * 2 < 0:
            y_pos = y
        else:
            y_pos = y - text_height - padding * 2
            
        draw.rectangle(
            (x, y_pos, x + text_width + padding * 2, y_pos + text_height + padding * 2),
            fill=(0, 0, 0, 160),
        )
        draw.text((x + padding, y_pos + padding), text, fill=color, font=font)

    @classmethod
    def _collect_shapes(
        cls,
        data: Any,
        shapes: list[Shape],
        label_map: dict[int, str],
        inherited_label: Any,
    ):
        stack = [(data, inherited_label)]
        metadata_keys = _LABEL_KEYS | _BBOX_KEYS | _POLYGON_KEYS | _MASK_KEYS | _POINT_KEYS | {
            "annotations",
            "categories",
            "label_map",
        }
        while stack:
            current, label = stack.pop()
            if current is None:
                continue
            if isinstance(current, dict):
                current_label = cls._extract_label(current, label, label_map)
                annotations = current.get("annotations")
                if isinstance(annotations, list):
                    for item in annotations:
                        stack.append((item, current_label))
                
                # Check specific keys and handle them
                for key in _BBOX_KEYS:
                    if key in current:
                        cls._append_bbox_shapes(current[key], current_label, shapes, key)
                for key in _POLYGON_KEYS:
                    if key in current:
                        cls._append_polygon_shapes(current[key], current_label, shapes)
                for key in _MASK_KEYS:
                    if key in current:
                        cls._append_mask_shapes(current[key], current_label, shapes)
                for key in _POINT_KEYS:
                    if key in current:
                        cls._append_point_shapes(current[key], current_label, shapes)
                
                # Iterate generic keys, skipping those we just handled via metadata_keys
                for key, value in current.items():
                    if key in metadata_keys:
                        continue
                    stack.append((value, current_label))
                continue
            
            if isinstance(current, list):
                # If the list itself represents a single shape (e.g., [x,y,w,h]), add it and stop
                if cls._is_bbox(current):
                    cls._append_bbox_shapes(current, label, shapes)
                    continue
                if cls._is_polygon(current):
                    cls._append_polygon_shapes(current, label, shapes)
                    continue
                if cls._is_point(current):
                    cls._append_point_shapes(current, label, shapes)
                    continue
                if cls._is_mask(current):
                    cls._append_mask_shapes(current, label, shapes)
                    continue
                
                # Otherwise, it's a list of items to process
                for item in current:
                    stack.append((item, label))
                continue

    @classmethod
    def _append_bbox_shapes(cls, data: Any, label: Any, shapes: list[Shape], key_hint: str | None = None):
        if cls._is_bbox(data):
            shapes.append(Shape("bbox", data, cls._label_for_index(label, 0), key_hint))
            return
        if isinstance(data, list):
            for idx, item in enumerate(data):
                if cls._is_bbox(item):
                    shapes.append(Shape("bbox", item, cls._label_for_index(label, idx), key_hint))
        if isinstance(data, dict):
            shapes.append(Shape("bbox", data, cls._label_for_index(label, 0), key_hint))

    @classmethod
    def _append_polygon_shapes(cls, data: Any, label: Any, shapes: list[Shape]):
        if cls._is_polygon(data):
            shapes.append(Shape("polygon", data, cls._label_for_index(label, 0)))
            return
        if isinstance(data, list):
            for idx, item in enumerate(data):
                if cls._is_polygon(item):
                    shapes.append(Shape("polygon", item, cls._label_for_index(label, idx)))
        if isinstance(data, dict):
            shapes.append(Shape("polygon", data, cls._label_for_index(label, 0)))

    @classmethod
    def _append_mask_shapes(cls, data: Any, label: Any, shapes: list[Shape]):
        if cls._is_mask(data):
            shapes.append(Shape("mask", data, cls._label_for_index(label, 0)))
            return
        if isinstance(data, list):
            for idx, item in enumerate(data):
                if cls._is_mask(item):
                    shapes.append(Shape("mask", item, cls._label_for_index(label, idx)))
        if isinstance(data, dict):
            shapes.append(Shape("mask", data, cls._label_for_index(label, 0)))

    @classmethod
    def _append_point_shapes(cls, data: Any, label: Any, shapes: list[Shape]):
        if cls._is_point(data):
            shapes.append(Shape("point", data, cls._label_for_index(label, 0)))
            return
        if isinstance(data, list):
            for idx, item in enumerate(data):
                if cls._is_point(item):
                    shapes.append(Shape("point", item, cls._label_for_index(label, idx)))
        if isinstance(data, dict):
            shapes.append(Shape("point", data, cls._label_for_index(label, 0)))

    @staticmethod
    def _label_for_index(label: Any, index: int) -> str | None:
        if isinstance(label, list) and label:
            return str(label[min(index, len(label) - 1)])
        if label is None:
            return None
        return str(label)

    @staticmethod
    def _is_number(value: Any) -> bool:
        return isinstance(value, (int, float)) and not isinstance(value, bool)

    @classmethod
    def _build_label_map(cls, data: Any) -> dict[int, str]:
        if isinstance(data, list):
            label_map: dict[int, str] = {}
            for item in data:
                label_map.update(cls._build_label_map(item))
            return label_map
        if not isinstance(data, dict):
            return {}
        categories = data.get("categories") or data.get("category")
        if isinstance(categories, dict):
            categories = categories.values()
        if not isinstance(categories, list):
            categories = []
        label_map: dict[int, str] = {}
        for item in categories:
            if isinstance(item, dict):
                category_id = item.get("id") or item.get("category_id")
                name = item.get("name") or item.get("label")
                if name:
                    try:
                        label_map[int(category_id)] = str(name)
                    except (TypeError, ValueError):
                        continue
        explicit_map = data.get("label_map")
        if isinstance(explicit_map, dict):
            for key, value in explicit_map.items():
                if value:
                    try:
                        label_map[int(key)] = str(value)
                    except (TypeError, ValueError):
                        continue
        return label_map

    @classmethod
    def _extract_label(cls, data: dict, inherited_label: Any, label_map: dict[int, str]):
        for key in _LABEL_KEYS:
            if key in data:
                return data[key]
        category_id = data.get("category_id")
        try:
            category_id_int = int(category_id)
        except (TypeError, ValueError):
            category_id_int = None
        if category_id_int is not None and category_id_int in label_map:
            return label_map[category_id_int]
        return inherited_label

    @classmethod
    def _is_bbox(cls, data: Any) -> bool:
        if isinstance(data, list) and len(data) == 4 and all(cls._is_number(value) for value in data):
            return True
        if isinstance(data, dict):
            keys = {key.lower() for key in data.keys()}
            return bool({"x", "y", "w", "h"} <= keys or {"x1", "y1", "x2", "y2"} <= keys)
        return False

    @classmethod
    def _is_point(cls, data: Any) -> bool:
        if isinstance(data, list) and len(data) == 2 and all(cls._is_number(value) for value in data):
            return True
        if isinstance(data, dict):
            keys = {key.lower() for key in data.keys()}
            return bool({"x", "y"} <= keys)
        return False

    @classmethod
    def _is_polygon(cls, data: Any) -> bool:
        if not isinstance(data, list):
            return False
        if len(data) >= 3 and all(cls._is_point(point) for point in data):
            return True
        if len(data) >= 6 and len(data) % 2 == 0 and all(cls._is_number(value) for value in data):
            return True
        return False

    @classmethod
    def _is_mask(cls, data: Any) -> bool:
        if not isinstance(data, list) or not data:
            return False
        if not all(isinstance(row, list) for row in data):
            return False
        width = len(data[0])
        return width > 0 and all(len(row) == width for row in data)

    @staticmethod
    def _tensor_to_pil(image_tensor) -> Image.Image:
        array = image_tensor.detach().cpu().numpy()
        if array.ndim == 3 and array.shape[0] in {1, 3, 4} and array.shape[2] not in {1, 3, 4}:
            array = np.moveaxis(array, 0, -1)
        if array.dtype != np.uint8:
            array = np.clip(array * 255.0, 0, 255).astype(np.uint8)
        if array.ndim == 2:
            return Image.fromarray(array, mode="L")
        return Image.fromarray(array)

    @staticmethod
    def _pil_to_tensor(image: Image.Image):
        array = np.asarray(image).astype(np.float32) / 255.0
        if array.ndim == 2:
            array = array[..., None]
        return torch.from_numpy(array)

    @staticmethod
    def _normalize_coords(
        coords: Any,
        width: int | tuple[int, int],
        height: int | None = None,
        coord_mode: str = "auto",
        bbox_format: str = "auto",
        format_hint: str | None = None,
    ) -> tuple[float, float, float, float] | None:
        """
        Normalize coordinates. 
        Note: Removed 'cls' argument because this is a @staticmethod.
        """
        if height is None and isinstance(width, tuple):
            width, height = width
        if height is None:
            return None
        
        format_hint = bbox_format if bbox_format != "auto" else (format_hint or "auto")
        values: list[float] | None = None
        if isinstance(coords, dict):
            keys = {key.lower() for key in coords.keys()}
            if {"x", "y", "w", "h"} <= keys:
                format_hint = "xywh" if bbox_format == "auto" else bbox_format
                values = [coords["x"], coords["y"], coords["w"], coords["h"]]
            elif {"x1", "y1", "x2", "y2"} <= keys:
                format_hint = "xyxy" if bbox_format == "auto" else bbox_format
                values = [coords["x1"], coords["y1"], coords["x2"], coords["y2"]]
            elif {"left", "top", "right", "bottom"} <= keys:
                format_hint = "ltrb" if bbox_format == "auto" else bbox_format
                values = [coords["left"], coords["top"], coords["right"], coords["bottom"]]
        elif isinstance(coords, Iterable):
            values = list(coords)
        if values is None and isinstance(coords, str):
            return None

        if values is None or len(values) != 4:
            return None
        try:
            values = [float(value) for value in values]
        except (TypeError, ValueError):
            return None

        mode = coord_mode
        if mode == "auto":
            # Heuristic: if all values are <= 1.0 (and not all zero), assume normalized
            is_norm = all(0.0 <= value <= 1.0 for value in values)
            mode = "normalized" if is_norm else "absolute"

        if mode == "normalized":
            values = [
                values[0] * width,
                values[1] * height,
                values[2] * width,
                values[3] * height,
            ]

        inferred_format = format_hint
        if inferred_format == "auto":
            x1, y1, v2, v3 = values
            # If coordinates are normalized, we often can't distinguish xyxy from xywh easily 
            # without checking order, but generally xywh implies v2, v3 are widths.
            
            # Simple heuristic for absolute coords:
            if v2 > x1 and v3 > y1 and (v2 <= width and v3 <= height):
                # values look like absolute X2, Y2
                inferred_format = "xyxy"
            elif v2 <= width and v3 <= height:
                # v2, v3 fit in image dimensions, could be W/H
                if x1 + v2 <= width and y1 + v3 <= height:
                     inferred_format = "xywh"
                else:
                     inferred_format = "xyxy"
            else:
                inferred_format = "xyxy"

        x1 = y1 = x2 = y2 = 0.0
        if inferred_format == "xyxy":
            x1, y1, x2, y2 = values
        elif inferred_format == "xywh":
            x1, y1, w, h = values
            x2, y2 = x1 + w, y1 + h
        elif inferred_format == "ltrb":
            x1, y1, x2, y2 = values
        elif inferred_format == "edge_padding":
            left, top, right, bottom = values
            x1, y1 = left, top
            x2, y2 = width - right, height - bottom
        
        # Ensure x1 < x2, y1 < y2
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1
            
        return float(x1), float(y1), float(x2), float(y2)

    @staticmethod
    def _normalize_point(point: Any, width: int, height: int, coord_mode: str):
        if isinstance(point, dict):
            x, y = point.get("x"), point.get("y")
        else:
            x, y = point
        if x is None or y is None:
            return 0.0, 0.0
        
        if coord_mode == "normalized":
             return x * width, y * height
        
        if coord_mode == "auto" and 0 <= x <= 1 and 0 <= y <= 1:
            return x * width, y * height
            
        return x, y

    @classmethod
    def _normalize_points(cls, points: Any, width: int, height: int, coord_mode: str):
        if not isinstance(points, list):
            return []
        if points and all(cls._is_number(value) for value in points):
            point_pairs = list(zip(points[0::2], points[1::2]))
        else:
            point_pairs = points
        return [cls._normalize_point(point, width, height, coord_mode) for point in point_pairs]

    @classmethod
    def _normalize_mask(cls, data: Any, width: int, height: int) -> np.ndarray | None:
        if not cls._is_mask(data):
            return None
        mask = np.array(data, dtype=np.float32)
        mask = np.clip(mask, 0, 1)
        if mask.shape[0] != height or mask.shape[1] != width:
            mask_img = Image.fromarray((mask * 255).astype(np.uint8), mode="L")
            mask_img = mask_img.resize((width, height), resample=Image.NEAREST)
            mask = np.asarray(mask_img).astype(np.float32) / 255.0
        return mask

    @staticmethod
    def _clamp_box(coords: Iterable[float], width: int, height: int) -> tuple[int, int, int, int] | None:
        try:
            x1, y1, x2, y2 = coords
        except (TypeError, ValueError):
            return None
        if width < 2 or height < 2:
            return None
        x1 = int(round(x1))
        y1 = int(round(y1))
        x2 = int(round(x2))
        y2 = int(round(y2))
        x1 = max(0, min(x1, width - 2))
        y1 = max(0, min(y1, height - 2))
        x2 = max(x1 + 1, min(x2, width - 1))
        y2 = max(y1 + 1, min(y2, height - 1))
        return x1, y1, x2, y2
