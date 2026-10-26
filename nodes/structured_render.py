"""Parse model annotations and render standard ComfyUI images and masks."""

import ast
import json
import math
import re

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from comfy.model_management import throw_exception_if_processing_interrupted
from comfy_api.latest import io
from comfy_execution.graph_utils import ExecutionBlocker

BBOX_FORMATS = ["auto", "xyxy", "xywh", "ltrb", "edge_padding"]
COORD_MODES = ["auto", "absolute", "normalized"]
LABEL_KEYS = ("label", "name", "class", "category", "text", "caption", "labels", "names")
BBOX_KEYS = ("bbox", "bbox_2d", "box", "rect", "boxes", "bboxes", "rects")
POLYGON_KEYS = ("polygon", "segmentation", "poly", "polygons")
POINT_KEYS = ("point", "keypoint", "points", "keypoints")
MASK_KEYS = ("mask", "masks")


class DataParserLogic:
    """Read JSON, JSON Lines, or Python literals into validated annotation records."""

    @staticmethod
    def parse(raw_text, bbox_fmt_hint="auto", coord_mode_hint="auto"):
        """Return annotations; unsupported or malformed geometry is ignored."""
        if bbox_fmt_hint not in BBOX_FORMATS or coord_mode_hint not in COORD_MODES:
            raise ValueError("Choose a supported bounding-box format and coordinate mode.")
        structure = DataParserLogic._text_to_structure(raw_text)
        raw_items = []
        labels = DataParserLogic._extract_label_map(structure)
        DataParserLogic._find_renderables(structure, raw_items, labels)
        result = []
        for item in raw_items:
            throw_exception_if_processing_interrupted()
            standardized = DataParserLogic._standardize_item(item, bbox_fmt_hint, coord_mode_hint)
            if standardized is not None:
                result.append(standardized)
        return result

    @staticmethod
    def _text_to_structure(text):
        """Decode whole documents before searching for JSON embedded in prose."""
        if isinstance(text, (dict, list)):
            return text
        if not isinstance(text, str):
            return None
        raw = text.strip()
        match = re.search(r"```(?:json|python)?\s*(.*?)```", raw, re.DOTALL | re.IGNORECASE)
        if match:
            raw = match.group(1).strip()
        for decoder in (json.loads, ast.literal_eval):
            try:
                return decoder(raw)
            except (ValueError, SyntaxError, TypeError, RecursionError):
                pass
        lines = [line.strip() for line in raw.splitlines() if line.strip()]
        if len(lines) > 1:
            try:
                return [json.loads(line) for line in lines]
            except (ValueError, RecursionError):
                pass
        decoder = json.JSONDecoder()
        for match in re.finditer(r"[\[{]", raw):
            try:
                return decoder.raw_decode(raw, match.start())[0]
            except (ValueError, RecursionError):
                continue
        return None

    @staticmethod
    def _extract_label_map(data):
        """Read COCO category identifiers, including zero, and simple label maps."""
        result = {}
        containers = data if isinstance(data, list) else [data]
        for container in containers:
            if not isinstance(container, dict):
                continue
            categories = container.get("categories", container.get("label_map", container.get("category", {})))
            if isinstance(categories, dict):
                categories = [value if isinstance(value, dict) else {"id": key, "name": value} for key, value in categories.items()]
            if not isinstance(categories, list):
                continue
            for category in categories:
                if not isinstance(category, dict):
                    continue
                identifier = category.get("id", category.get("category_id"))
                label = category.get("name", category.get("label"))
                if identifier is not None and label is not None:
                    try:
                        result[int(identifier)] = str(label)
                    except (TypeError, ValueError, OverflowError):
                        pass
        return result

    @staticmethod
    def _find_renderables(data, items, label_map, parent_label=None):
        """Collect geometry without interpreting unlabelled lists of boxes as masks."""
        if isinstance(data, dict):
            data = {str(key).lower(): value for key, value in data.items()}
            label = DataParserLogic._resolve_label(data, label_map, parent_label)
            label_key = next((key for key in LABEL_KEYS if isinstance(data.get(key), list)), None)
            box_key = next((key for key in BBOX_KEYS if isinstance(data.get(key), list)), None)
            if label_key and box_key and len(data[label_key]) == len(data[box_key]):
                for box, name in zip(data[box_key], data[label_key]):
                    if DataParserLogic._is_bbox_like(box):
                        items.append({"type": "bbox", "values": box, "label": str(name)})
                return
            geometry = DataParserLogic._dict_to_item(data, label_map, label)
            if geometry:
                items.extend(geometry if isinstance(geometry, list) else [geometry])
                return
            for key, value in data.items():
                if key not in {"categories", "label_map", *BBOX_KEYS, *POINT_KEYS, *POLYGON_KEYS, *MASK_KEYS}:
                    DataParserLogic._find_renderables(value, items, label_map, label)
        elif isinstance(data, list):
            geometry = DataParserLogic._list_to_item(data)
            if geometry:
                geometry["label"] = parent_label
                items.append(geometry)
            else:
                for value in data:
                    DataParserLogic._find_renderables(value, items, label_map, parent_label)

    @staticmethod
    def _resolve_label(data, label_map, fallback):
        """Resolve deterministic label precedence without treating arrays as labels."""
        for key in LABEL_KEYS:
            value = data.get(key)
            if value is not None and not isinstance(value, (dict, list)):
                return str(value)
        if "category_id" in data:
            try:
                return label_map.get(int(data["category_id"]), fallback)
            except (TypeError, ValueError, OverflowError):
                pass
        return fallback

    @staticmethod
    def _dict_to_item(data, label_map, parent_label):
        """Recognize named geometry; explicit coordinate names determine box format."""
        data = {str(key).lower(): value for key, value in data.items()}
        label = DataParserLogic._resolve_label(data, label_map, parent_label)
        coordinate_formats = (
            (("x", "y", "w", "h"), "xywh"),
            (("x1", "y1", "x2", "y2"), "xyxy"),
            (("left", "top", "right", "bottom"), "ltrb"),
        )
        for keys, fmt in coordinate_formats:
            if all(key in data for key in keys):
                return {"type": "bbox", "values": [data[key] for key in keys], "label": label, "source_format": fmt}
        if "x" in data and "y" in data:
            return {"type": "point", "values": [data["x"], data["y"]], "label": label}
        for key in BBOX_KEYS:
            value = data.get(key)
            if isinstance(value, dict):
                return DataParserLogic._dict_to_item(value, label_map, label)
            if DataParserLogic._is_bbox_like(value):
                return {"type": "bbox", "values": value, "label": label}
            if isinstance(value, list) and value and all(DataParserLogic._is_bbox_like(box) for box in value):
                return [{"type": "bbox", "values": box, "label": label} for box in value]
        for key in POINT_KEYS:
            value = data.get(key)
            if isinstance(value, dict):
                return DataParserLogic._dict_to_item(value, label_map, label)
            if DataParserLogic._is_point_like(value):
                return {"type": "point", "values": value, "label": label}
            if isinstance(value, list) and value and all(DataParserLogic._is_point_like(point) for point in value):
                return [{"type": "point", "values": point, "label": label} for point in value]
        for key in POLYGON_KEYS:
            value = data.get(key)
            if DataParserLogic._is_polygon_like(value):
                return {"type": "polygon", "values": value, "label": label}
            if isinstance(value, list) and value and all(DataParserLogic._is_polygon_like(poly) for poly in value):
                return [{"type": "polygon", "values": poly, "label": label} for poly in value]
        for key in MASK_KEYS:
            value = data.get(key)
            if DataParserLogic._is_mask_like(value):
                return {"type": "mask", "values": value, "label": label}
        return None

    @staticmethod
    def _list_to_item(data):
        """Infer bare boxes, points, and polygons; masks require an explicit mask key."""
        if DataParserLogic._is_bbox_like(data):
            return {"type": "bbox", "values": data}
        if DataParserLogic._is_point_like(data):
            return {"type": "point", "values": data}
        if DataParserLogic._is_polygon_like(data):
            return {"type": "polygon", "values": data}
        return None

    @staticmethod
    def _flatten(value):
        """Yield coordinate scalars from nested lists."""
        if isinstance(value, (list, tuple)):
            for item in value:
                yield from DataParserLogic._flatten(item)
        else:
            yield value

    @staticmethod
    def _is_numeric(value):
        """Accept finite numbers and numeric strings, excluding booleans."""
        try:
            return not isinstance(value, bool) and math.isfinite(float(value))
        except (TypeError, ValueError, OverflowError):
            return False

    @staticmethod
    def _is_bbox_like(value):
        """Check for four coordinate values."""
        return isinstance(value, list) and len(value) == 4 and all(DataParserLogic._is_numeric(x) for x in value)

    @staticmethod
    def _is_point_like(value):
        """Check for an x/y pair."""
        return isinstance(value, list) and len(value) == 2 and all(DataParserLogic._is_numeric(x) for x in value)

    @staticmethod
    def _is_polygon_like(value):
        """Recognize flat or paired polygon coordinates, including COCO nesting."""
        if not isinstance(value, list) or not value:
            return False
        if all(DataParserLogic._is_numeric(x) for x in value):
            return len(value) >= 6 and len(value) % 2 == 0
        if all(DataParserLogic._is_point_like(x) for x in value):
            return len(value) >= 3
        return len(value) == 1 and DataParserLogic._is_polygon_like(value[0])

    @staticmethod
    def _is_mask_like(value):
        """Require a finite rectangular two-dimensional numeric mask."""
        try:
            array = np.asarray(value, dtype=float)
            return array.ndim == 2 and array.size > 0 and bool(np.isfinite(array).all())
        except (TypeError, ValueError, OverflowError):
            return False

    @staticmethod
    def _standardize_item(item, fmt_hint, mode_hint):
        """Convert supported geometry to the legacy annotation record contract."""
        kind = item.get("type")
        raw = item.get("values")
        if kind == "mask":
            if not DataParserLogic._is_mask_like(raw):
                return None
            return {"type": kind, "points": raw, "mode": "absolute", "label": item.get("label"), "format": None}
        flat = list(DataParserLogic._flatten(raw))
        if not flat or not all(DataParserLogic._is_numeric(value) for value in flat):
            return None
        values = [float(value) for value in flat]
        mode = mode_hint
        if mode == "auto":
            mode = "normalized" if all(0 <= value <= 1 for value in values) else "absolute"
        fmt = None
        if kind == "bbox":
            if len(values) != 4:
                return None
            fmt = item.get("source_format") or fmt_hint
            if fmt == "auto":
                fmt = "xywh" if values[2] < values[0] or values[3] < values[1] else "xyxy"
            if fmt == "xywh":
                values[2] += values[0]
                values[3] += values[1]
            if fmt != "edge_padding":
                if values[2] <= values[0] or values[3] <= values[1] or not all(math.isfinite(x) for x in values):
                    return None
                fmt = "xyxy"
        elif kind == "polygon":
            if len(values) < 6 or len(values) % 2:
                return None
        elif kind == "point":
            if len(values) != 2:
                return None
        else:
            return None
        return {"type": kind, "points": values, "mode": mode, "label": item.get("label"), "format": fmt}


class RendererLogic:
    """Draw validated geometry and the union mask without modifying the source image."""

    COLORS = [(255, 99, 71), (30, 144, 255), (50, 205, 50), (255, 215, 0), (238, 130, 238)]

    @staticmethod
    def render(image, items):
        """Return an RGB image, grayscale mask, and rendered geometry metadata."""
        image = image.convert("RGB").copy()
        width, height = image.size
        draw = ImageDraw.Draw(image, "RGBA")
        font = ImageFont.load_default()
        mask = Image.new("L", image.size, 0)
        mask_draw = ImageDraw.Draw(mask)
        metadata = []
        for index, item in enumerate(items):
            throw_exception_if_processing_interrupted()
            if not isinstance(item, dict):
                continue
            kind = item.get("type")
            label = item.get("label")
            color = RendererLogic.COLORS[index % len(RendererLogic.COLORS)]
            outline, fill = color + (255,), color + (60,)
            if kind == "mask":
                overlay_mask = RendererLogic._proc_mask(item.get("points"), width, height)
                if overlay_mask is not None:
                    overlay = Image.new("RGBA", image.size)
                    ImageDraw.Draw(overlay).bitmap((0, 0), overlay_mask, fill=fill)
                    image = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")
                    draw = ImageDraw.Draw(image, "RGBA")
                    mask.paste(255, (0, 0), overlay_mask)
                    metadata.append({"type": kind, "label": label})
                continue
            points = RendererLogic._scale_points(item.get("points"), width, height, item.get("mode", "absolute"))
            if not points:
                continue
            if kind == "bbox" and len(points) == 4:
                x1, y1, x2, y2 = points
                if item.get("format") == "edge_padding":
                    x2, y2 = width - x2, height - y2
                if x2 <= x1 or y2 <= y1 or x2 < 0 or y2 < 0 or x1 >= width or y1 >= height:
                    continue
                points = [min(width - 1, max(0, x1)), min(height - 1, max(0, y1)), min(width - 1, x2), min(height - 1, y2)]
                draw.rectangle(points, outline=outline, fill=fill, width=3)
                mask_draw.rectangle(points, fill=255)
            elif kind == "polygon" and len(points) >= 6 and len(points) % 2 == 0:
                points = list(zip(points[::2], points[1::2]))
                if (max(x for x, _ in points) < 0 or min(x for x, _ in points) >= width
                        or max(y for _, y in points) < 0 or min(y for _, y in points) >= height):
                    continue
                # Pillow clips the shape to the canvas. Clamping vertices first
                # changes its edges and can turn an outside polygon into a border.
                draw.polygon(points, outline=outline, fill=fill)
                mask_draw.polygon(points, fill=255)
            elif kind == "point" and len(points) == 2:
                x, y = points
                if not (0 <= x < width and 0 <= y < height):
                    continue
                bounds = (x - 5, y - 5, x + 5, y + 5)
                draw.ellipse(bounds, outline=outline, fill=fill)
                mask_draw.ellipse(bounds, fill=255)
            else:
                continue
            metadata.append({"type": kind, "coords": points, "label": label})
            if label:
                x, y = points[0] if kind == "polygon" else points[:2]
                RendererLogic._draw_label(draw, max(0, min(width - 1, x)), max(0, min(height - 1, y)), label, font)
        return image, mask, metadata

    @staticmethod
    def _scale_points(points, width, height, mode):
        """Scale only finite flat coordinates; malformed legacy DATA is skipped."""
        if not isinstance(points, (list, tuple)) or not all(DataParserLogic._is_numeric(value) for value in points):
            return []
        scaled = [float(value) * ((width if index % 2 == 0 else height) if mode == "normalized" else 1) for index, value in enumerate(points)]
        return scaled if all(math.isfinite(value) for value in scaled) else []

    @staticmethod
    def _proc_mask(data, width, height):
        """Resize an explicit numeric mask with nearest-neighbor sampling."""
        if not DataParserLogic._is_mask_like(data):
            return None
        array = (np.asarray(data, dtype=float) > 0).astype(np.uint8) * 255
        return Image.fromarray(array).resize((width, height), Image.Resampling.NEAREST)

    @staticmethod
    def _draw_label(draw, x, y, text, font):
        """Draw a readable label anchored beside its geometry."""
        text = str(text)
        bounds = draw.textbbox((x, y), text, font=font)
        text_width, text_height = bounds[2] - bounds[0], bounds[3] - bounds[1]
        label_y = y - text_height - 6 if y > text_height + 6 else y + 4
        draw.rectangle((x, label_y, x + text_width + 8, label_y + text_height + 4), fill=(0, 0, 0, 180))
        draw.text((x + 4, label_y + 2), text, fill=(255, 255, 255), font=font)


def _as_list(value):
    """Wrap a scalar while preserving a ComfyUI input list."""
    return value if isinstance(value, (list, tuple)) else [value]


def _repeat_last(values, index, default=None):
    """Mirror ComfyUI's repeat-last list scheduling."""
    return values[min(index, len(values) - 1)] if values else default


def _parse_groups(text, formats, modes):
    """Broadcast annotation documents and coordinate controls using repeat-last."""
    texts, formats, modes = map(_as_list, (text, formats, modes))
    if not texts or not formats or not modes:
        return []
    return [DataParserLogic.parse(_repeat_last(texts, i), _repeat_last(formats, i), _repeat_last(modes, i))
            for i in range(max(len(texts), len(formats), len(modes)))]


def _image_list(value):
    """Split nested IMAGE inputs into validated HWC frames without copying tensors."""
    if isinstance(value, (list, tuple)):
        return [frame for item in value for frame in _image_list(item)]
    if not isinstance(value, torch.Tensor):
        raise ValueError("Annotations require a ComfyUI IMAGE tensor.")
    if value.ndim == 4:
        return [frame for item in value for frame in _image_list(item)]
    if value.ndim != 3 or value.shape[-1] not in (1, 3, 4) or min(value.shape[:2]) == 0:
        raise ValueError("Annotations require non-empty HWC or BHWC images with 1, 3, or 4 channels.")
    return [value]


def _annotation_batches(value):
    """Unwrap legacy DATA scheduling wrappers while retaining per-image groups."""
    if isinstance(value, dict):
        return [[value]]
    if not isinstance(value, list):
        return [[]]
    if not value or all(isinstance(item, dict) for item in value):
        return [value]
    return [group for item in value for group in _annotation_batches(item)]


def _render_batch(image_input, annotation_groups):
    """Render aligned lists, repeating the final image or annotation group as needed."""
    frames = _image_list(image_input)
    if not frames:
        raise ValueError("Annotations require at least one image.")
    outputs, masks, metadata = [], [], []
    for index in range(max(len(frames), len(annotation_groups))):
        throw_exception_if_processing_interrupted()
        frame = _repeat_last(frames, index)
        array = torch.nan_to_num(frame.detach().cpu().float(), nan=0).clamp(0, 1).numpy()
        array = (array * 255).round().astype(np.uint8)
        if array.shape[-1] == 1:
            array = array[..., 0]
        image, mask, records = RendererLogic.render(Image.fromarray(array), _repeat_last(annotation_groups, index, []))
        outputs.append(torch.from_numpy(np.asarray(image).copy()).float().div(255).unsqueeze(0))
        masks.append(torch.from_numpy(np.asarray(mask).copy()).float().div(255).unsqueeze(0))
        metadata.append(records)
    return outputs, masks, metadata


class ParseAnnotationText(io.ComfyNode):
    """Compatibility parser for workflows connected to the legacy DATA renderer."""

    @classmethod
    def define_schema(cls):
        """Keep the saved legacy sockets and widget order."""
        return io.Schema(
            node_id="AutoCaptionParseAnnotationText",
            display_name="Parse Annotation Text (Legacy)",
            category="autocaption/legacy",
            description="Compatibility parser. New workflows can use Draw Annotations directly.",
            inputs=[
                io.String.Input("text_input", display_name="text", multiline=True),
                io.Combo.Input("bbox_format", options=BBOX_FORMATS, default="auto"),
                io.Combo.Input("coord_mode", options=COORD_MODES, default="auto"),
            ],
            outputs=[io.Custom("DATA").Output("annotations")],
            is_input_list=True,
        )

    @classmethod
    def execute(cls, text_input, bbox_format, coord_mode):
        """Return one annotation group per text document in the legacy DATA value."""
        return io.NodeOutput(_parse_groups(text_input, bbox_format, coord_mode))


class RenderAnnotations(io.ComfyNode):
    """Compatibility renderer for legacy per-image annotation DATA."""

    @classmethod
    def define_schema(cls):
        """Keep the saved legacy sockets and output ordering."""
        return io.Schema(
            node_id="AutoCaptionRenderAnnotations",
            display_name="Render Annotations (Legacy)",
            category="autocaption/legacy",
            description="Draw legacy DATA annotations. Use Draw Annotations for standard text input.",
            inputs=[io.Image.Input("image_in", display_name="IMAGE"), io.Custom("DATA").Input("annotations")],
            outputs=[io.Image.Output("image_out", display_name="IMAGE"), io.Mask.Output("mask_out", display_name="MASK"), io.Custom("DATA").Output("processed_data")],
            is_input_list=True,
        )

    @classmethod
    def execute(cls, image_in, annotations):
        """Render distinct groups in order, returning the legacy tensor batch outputs."""
        images, masks, metadata = _render_batch(image_in, _annotation_batches(annotations))
        if len({tuple(image.shape[1:]) for image in images}) > 1:
            raise ValueError("Legacy Render Annotations needs equal image sizes. Use Draw Annotations for mixed sizes.")
        return io.NodeOutput(torch.cat(images), torch.cat(masks), metadata)


class DrawAnnotations(io.ComfyNode):
    """Draw structured text onto images without a package-specific intermediate node."""

    @classmethod
    def define_schema(cls):
        """Expose standard image, mask, and JSON text lists for other ComfyUI nodes."""
        return io.Schema(
            node_id="AutoCaptionDrawAnnotations",
            display_name="Draw Annotations",
            category="autocaption/image",
            description="Draw boxes, polygons, points, or explicit masks from JSON text. Pairs images and text by index, repeating the final item. Image dimensions are preserved.",
            inputs=[
                io.Image.Input("image"),
                io.String.Input("text", multiline=True, default="[]"),
                io.Combo.Input("bbox_format", options=BBOX_FORMATS, default="auto", tooltip="For ambiguous arrays, auto assumes xyxy unless the final coordinates precede the first. Choose xywh for COCO boxes."),
                io.Combo.Input("coord_mode", options=COORD_MODES, default="auto", tooltip="Auto treats values from 0 to 1 as normalized; choose absolute for pixel coordinates in this range."),
            ],
            outputs=[io.Image.Output("image", is_output_list=True), io.Mask.Output("mask", is_output_list=True), io.String.Output("annotations", is_output_list=True)],
            is_input_list=True,
        )

    @classmethod
    def execute(cls, image, text, bbox_format="auto", coord_mode="auto"):
        """Render each text/image pair and return standard image, mask, and JSON lists."""
        frames = _image_list(image)
        groups = _parse_groups(text, bbox_format, coord_mode)
        if not frames or not groups:
            return io.NodeOutput(*([ExecutionBlocker(None)] for _ in range(3)))
        images, masks, metadata = _render_batch(frames, groups)
        return io.NodeOutput(images, masks, [json.dumps(records, ensure_ascii=False) for records in metadata])
