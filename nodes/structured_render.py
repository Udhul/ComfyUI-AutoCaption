import json
import ast
import logging
import re
from dataclasses import dataclass
from typing import Any, List, Dict, Tuple, Optional

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

# This dependency is not standard in ComfyUI, but required for the node.
# It should be installed in the ComfyUI environment.
# pip install comfy-api-client
from comfy_api.latest import io 

logger = logging.getLogger(__name__)

# --- Constants ---
BBOX_FORMATS = ["auto", "xyxy", "xywh", "ltrb", "edge_padding"]
COORD_MODES = ["auto", "absolute", "normalized"]
LABEL_KEYS = {"label", "name", "class", "category", "text"}
BBOX_KEYS = {"bbox", "bbox_2d", "box", "rect"}
POLYGON_KEYS = {"polygon", "segmentation", "poly", "points"}
POINT_KEYS = {"point", "keypoint"}
MASK_KEYS = {"mask"}

# --- Dataclasses for Intermediate Representation ---
@dataclass
class RenderItem:
    """A single renderable entity (box, polygon, etc.) extracted from text."""
    type: str
    values: List[Any]
    label: Optional[str] = None
    source_format: Optional[str] = None

# --- Core Logic: Parsing ---
class DataParser:
    """Turns arbitrary text/JSON/Dict/List into a flat list of RenderItems."""
    @staticmethod
    def parse(raw_input: Any) -> List[RenderItem]:
        data = DataParser._text_to_structure(raw_input)
        if not data:
            return []
        
        items: List[RenderItem] = []
        label_map = DataParser._extract_label_map(data)
        DataParser._find_renderables(data, items, label_map)
        
        return items

    @staticmethod
    def _text_to_structure(text: Any) -> Any:
        if isinstance(text, (dict, list)):
            return text
        if not isinstance(text, str):
            return None
        
        raw = text.strip()
        # 1. Strip code fences (e.g., ```json ... ```)
        match = re.search(r"```(?:json|python|yaml)?\s*(.*?)```", raw, re.DOTALL | re.IGNORECASE)
        if match:
            raw = match.group(1).strip()

        # 2. Try parsing as JSON-Lines (one JSON object per line)
        lines = [line.strip() for line in raw.splitlines() if line.strip()]
        if len(lines) > 1:
            try:
                parsed_lines = [json.loads(line) for line in lines]
                return parsed_lines
            except Exception:
                pass # Fallback to other methods

        # 3. Extract first balanced bracket snippet (handles surrounding text)
        start_char, end_char = None, None
        if '{' in raw: start_char, end_char = '{', '}'
        elif '[' in raw: start_char, end_char = '[', ']'
        
        if start_char:
            start_idx = raw.find(start_char)
            stack = 1
            for i in range(start_idx + 1, len(raw)):
                if raw[i] == start_char: stack += 1
                elif raw[i] == end_char: stack -= 1
                if stack == 0:
                    snippet = raw[start_idx : i + 1]
                    raw = snippet
                    break
        
        # 4. Attempt parsing snippet as JSON, then Python literal
        try:
            return json.loads(raw)
        except Exception:
            try:
                return ast.literal_eval(raw)
            except Exception:
                logger.warning("Structured render: Could not parse text payload.")
                return None

    @staticmethod
    def _extract_label_map(data: Any) -> Dict[int, str]:
        """Builds a map of id -> label from COCO-like 'categories' or 'label_map'."""
        mapping = {}
        if not isinstance(data, (dict, list)):
            return mapping
        
        data_list = [data] if isinstance(data, dict) else data
        
        for container in data_list:
            if not isinstance(container, dict): continue
            
            source = container.get("categories") or container.get("category") or container.get("label_map")
            if not source: continue

            if isinstance(source, dict): source = list(source.values())
            if isinstance(source, list):
                for cat in source:
                    if isinstance(cat, dict):
                        cid = cat.get("id") or cat.get("category_id")
                        name = cat.get("name") or cat.get("label")
                        if cid is not None and name:
                            try: mapping[int(cid)] = str(name)
                            except: pass
        return mapping

    @staticmethod
    def _find_renderables(data: Any, items: List[RenderItem], label_map: Dict, parent_label: Optional[str] = None):
        """Recursively traverses data to find and create RenderItems."""
        if not data:
            return

        # Case 1: Data is a dictionary
        if isinstance(data, dict):
            # Check for parallel arrays (e.g., "labels": [...], "bboxes": [...])
            labels = next((data[k] for k in LABEL_KEYS if k in data and isinstance(data[k], list)), None)
            bboxes = next((data[k] for k in BBOX_KEYS if k in data and isinstance(data[k], list)), None)
            if labels and bboxes and len(labels) == len(bboxes):
                for i, bbox_val in enumerate(bboxes):
                    if DataParser._is_bbox_like(bbox_val):
                        items.append(RenderItem("bbox", bbox_val, label=labels[i]))
                return # Assume this structure is self-contained

            # Check if dict is a single annotation
            item = DataParser._dict_to_item(data, label_map, parent_label)
            if item:
                items.append(item)
                return

            # Otherwise, recurse into values
            current_label = DataParser._get_label(data, label_map, parent_label)
            for value in data.values():
                DataParser._find_renderables(value, items, label_map, current_label)
        
        # Case 2: Data is a list
        elif isinstance(data, list):
            # Check if list is a renderable item itself (e.g., [[x,y],[x,y]])
            item = DataParser._list_to_item(data)
            if item:
                if parent_label: item.label = parent_label
                items.append(item)
                return

            # Otherwise, iterate through list items
            for element in data:
                DataParser._find_renderables(element, items, label_map, parent_label)

    @staticmethod
    def _get_label(data: Dict, label_map: Dict, fallback: Optional[str]) -> Optional[str]:
        for key in LABEL_KEYS:
            if key in data: return str(data[key])
        if "category_id" in data:
            try: return label_map.get(int(data["category_id"]), fallback)
            except: pass
        return fallback

    @staticmethod
    def _dict_to_item(data: Dict, label_map: Dict, parent_label: Optional[str]) -> Optional[RenderItem]:
        label = DataParser._get_label(data, label_map, parent_label)
        
        # Priority: Check for explicit coordinate keys
        keys = set(k.lower() for k in data.keys())
        if {"x", "y", "w", "h"}.issubset(keys):
            return RenderItem("bbox", [data[k] for k in ["x","y","w","h"]], label, "xywh")
        if {"x1", "y1", "x2", "y2"}.issubset(keys):
            return RenderItem("bbox", [data[k] for k in ["x1","y1","x2","y2"]], label, "xyxy")
        if {"left", "top", "right", "bottom"}.issubset(keys):
            return RenderItem("bbox", [data[k] for k in ["left","top","right","bottom"]], label, "ltrb")
        if {"x", "y"}.issubset(keys):
            return RenderItem("point", [data["x"], data["y"]], label)

        # Check for container keys
        for key in BBOX_KEYS:
            if key in data and DataParser._is_bbox_like(data[key]):
                return RenderItem("bbox", data[key], label)
        for key in POLYGON_KEYS:
            if key in data and DataParser._is_polygon_like(data[key]):
                return RenderItem("polygon", data[key], label)
        for key in MASK_KEYS:
            if key in data and DataParser._is_mask_like(data[key]):
                return RenderItem("mask", data[key], label)
        return None

    @staticmethod
    def _list_to_item(data: List) -> Optional[RenderItem]:
        if DataParser._is_bbox_like(data): return RenderItem("bbox", data)
        if DataParser._is_polygon_like(data): return RenderItem("polygon", data)
        if DataParser._is_point_like(data): return RenderItem("point", data)
        if DataParser._is_mask_like(data): return RenderItem("mask", data)
        return None

    # --- Type Guards ---
    @staticmethod
    def _is_numeric(v): return isinstance(v, (int, float))
    
    @staticmethod
    def _is_bbox_like(data):
        return isinstance(data, list) and len(data) == 4 and all(DataParser._is_numeric(v) for v in data)
        
    @staticmethod
    def _is_point_like(data):
        return isinstance(data, list) and len(data) == 2 and all(DataParser._is_numeric(v) for v in data)

    @staticmethod
    def _is_polygon_like(data):
        if not isinstance(data, list) or not data: return False
        # Case 1: Flat list of numbers [x,y,x,y,...]
        if all(DataParser._is_numeric(v) for v in data):
            return len(data) >= 6 and len(data) % 2 == 0
        # Case 2: Nested list of points [[x,y],[x,y],...]
        if all(DataParser._is_point_like(p) for p in data):
            return len(data) >= 3
        # Case 3: COCO-style nested list of flat lists [[[x,y,x,y,...]]]
        if len(data) == 1 and isinstance(data[0], list):
             return DataParser._is_polygon_like(data[0])
        return False

    @staticmethod
    def _is_mask_like(data):
        if not isinstance(data, list) or not data or not isinstance(data[0], list): return False
        row_len = len(data[0])
        return row_len > 0 and all(isinstance(row, list) and len(row) == row_len for row in data)

# --- Core Logic: Normalization & Rendering ---
class Renderer:
    """Applies coordinate math and draws on PIL images."""
    COLORS = [(255, 99, 71), (30, 144, 255), (50, 205, 50), (255, 215, 0), (238, 130, 238)]

    @staticmethod
    def draw_on_image(img: Image.Image, items: List[RenderItem], fmt: str, mode: str) -> Tuple[Image.Image, List[Dict]]:
        draw = ImageDraw.Draw(img, "RGBA")
        font = ImageFont.load_default()
        w, h = img.size
        output_data = []

        for i, item in enumerate(items):
            color = Renderer.COLORS[i % len(Renderer.COLORS)]
            
            if item.type == "bbox":
                coords = Renderer.normalize_bbox(item, w, h, fmt, mode)
                if coords:
                    x1, y1, x2, y2 = coords
                    draw.rectangle((x1, y1, x2, y2), outline=color+(255,), fill=color+(60,), width=3)
                    if item.label: Renderer.draw_label(draw, x1, y1, item.label, font, color)
                    output_data.append({"type": "bbox", "coords": coords, "label": item.label})

            elif item.type == "polygon":
                points = Renderer.normalize_polygon(item.values, w, h, mode)
                if points:
                    draw.polygon(points, outline=color+(255,), fill=color+(60,))
                    if item.label: Renderer.draw_label(draw, points[0][0], points[0][1], item.label, font, color)
                    output_data.append({"type": "polygon", "coords": points, "label": item.label})
            
            elif item.type == "mask":
                mask_img = Renderer.normalize_mask(item.values, w, h)
                if mask_img:
                    overlay = Image.new('RGBA', img.size, color + (0,))
                    draw_overlay = ImageDraw.Draw(overlay)
                    draw_overlay.bitmap((0, 0), mask_img, fill=color + (128,))
                    img = Image.alpha_composite(img.convert('RGBA'), overlay).convert('RGB')
                    # Redraw for labels on top
                    draw = ImageDraw.Draw(img, "RGBA")
                    if item.label: Renderer.draw_label(draw, 10, 10 + i * 20, item.label, font, color)
                    output_data.append({"type": "mask", "label": item.label})

        return img, output_data

    @staticmethod
    def normalize_bbox(item: RenderItem, w: int, h: int, g_fmt: str, g_mode: str) -> Optional[List[float]]:
        vals = [float(v) for v in item.values]
        
        mode = g_mode
        if mode == 'auto':
            mode = 'normalized' if all(0.0 <= v <= 1.0 for v in vals) else 'absolute'
        
        if mode == 'normalized':
            vals = [vals[0]*w, vals[1]*h, vals[2]*w, vals[3]*h]
            
        fmt = item.source_format or g_fmt
        if fmt == 'auto':
            fmt = 'xyxy' if vals[2] > vals[0] and vals[3] > vals[1] else 'xywh'
            
        x1, y1, x2, y2 = 0.0, 0.0, 0.0, 0.0
        if fmt == 'xywh': x1,y1,x2,y2 = vals[0], vals[1], vals[0]+vals[2], vals[1]+vals[3]
        elif fmt == 'ltrb' or fmt == 'xyxy': x1,y1,x2,y2 = vals[0], vals[1], vals[2], vals[3]
        elif fmt == 'edge_padding': x1,y1,x2,y2 = vals[0], vals[1], w-vals[2], h-vals[3]
            
        if x2 <= x1 or y2 <= y1: return None
        return [max(0, x1), max(0, y1), min(w, x2), min(h, y2)]
    
    @staticmethod
    def normalize_polygon(values: List, w: int, h: int, g_mode: str) -> Optional[List[Tuple[float, float]]]:
        # Flatten list if nested
        if values and isinstance(values[0], list):
            # Handles [[x,y],...] and [[[x,y,...]]]
            if len(values) == 1 and isinstance(values[0][0], list):
                flat_vals = [item for sublist in values[0] for item in sublist]
            else:
                flat_vals = [coord for point in values for coord in point]
        else:
            flat_vals = values
            
        if len(flat_vals) < 6 or len(flat_vals) % 2 != 0: return None
        
        points = [(float(flat_vals[i]), float(flat_vals[i+1])) for i in range(0, len(flat_vals), 2)]
        
        mode = g_mode
        if mode == 'auto':
            is_norm = all(0.0 <= c <= 1.0 for p in points for c in p)
            mode = 'normalized' if is_norm else 'absolute'
            
        if mode == 'normalized':
            return [(p[0] * w, p[1] * h) for p in points]
        return points

    @staticmethod
    def normalize_mask(values: List[List], w: int, h: int) -> Optional[Image.Image]:
        try:
            mask_arr = (np.array(values) > 0).astype(np.uint8) * 255
            mask_img = Image.fromarray(mask_arr, mode='L')
            if mask_img.size != (w, h):
                mask_img = mask_img.resize((w, h), Image.NEAREST)
            return mask_img
        except Exception:
            return None

    @staticmethod
    def draw_label(draw, x, y, text, font, color):
        if hasattr(draw, "textbbox"):
            box = draw.textbbox((x, y), text, font=font)
            tw, th = box[2] - box[0], box[3] - box[1]
        else:
            tw, th = draw.textsize(text, font=font)
            
        y_pos = y - th - 8 if y - th - 8 > 0 else y + 4
        draw.rectangle((x, y_pos, x + tw + 8, y_pos + th + 8), fill=(0,0,0,180))
        draw.text((x + 4, y_pos + 4), text, fill=(255,255,255), font=font)

# --- ComfyUI Node Definition ---
class StructuredOutputRenderer(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="AutoCaptionStructuredOutputRenderer",
            display_name="Render Structured Output (Advanced)",
            category="autocaption",
            description="Robustly renders bboxes, polygons, and masks from various structured text formats.",
            inputs=[
                io.Image.Input("IMAGE"),
                io.String.Input("text", multiline=True),
                io.Combo.Input("bbox_format", options=BBOX_FORMATS, default="auto"),
                io.Combo.Input("coord_mode", options=COORD_MODES, default="auto"),
            ],
            outputs=[io.Image.Output("image_out"), io.Custom("DATA").Output("data_out")],
            is_input_list=True 
        )

    @classmethod
    def execute(cls, IMAGE, text, bbox_format, coord_mode) -> io.NodeOutput:
        fmt = bbox_format[0]
        mode = coord_mode[0]
        
        all_tensors = [t for batch in IMAGE for t in (batch if batch.dim() == 4 else batch.unsqueeze(0))]
        raw_texts = text
        
        out_tensors, out_data = [], []

        if not all_tensors:
            return io.NodeOutput(torch.empty(0), [])

        for i, tensor in enumerate(all_tensors):
            txt = raw_texts[min(i, len(raw_texts) - 1)]
            
            items = DataParser.parse(txt)
            
            arr = (tensor.cpu().numpy() * 255).astype(np.uint8)
            pil_img = Image.fromarray(arr).convert("RGB")
            
            res_img, meta_data = Renderer.draw_on_image(pil_img, items, fmt, mode)
            
            out_data.append(meta_data)
            res_arr = np.array(res_img).astype(np.float32) / 255.0
            out_tensors.append(torch.from_numpy(res_arr))
            
        return io.NodeOutput(torch.stack(out_tensors), out_data)
