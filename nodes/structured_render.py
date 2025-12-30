import json
import ast
import logging
import re
from typing import Any, List, Dict, Tuple, Optional, Union
from dataclasses import dataclass, asdict

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

# comfy_api_client dependency
from comfy_api.latest import io 

logger = logging.getLogger(__name__)

# --- Constants ---
BBOX_FORMATS = ["auto", "xyxy", "xywh", "ltrb", "edge_padding"]
COORD_MODES = ["auto", "absolute", "normalized"]
LABEL_KEYS = {"label", "name", "class", "category", "text", "caption"}
BBOX_KEYS = {"bbox", "bbox_2d", "box", "rect", "boxes", "rects"}
POLYGON_KEYS = {"polygon", "segmentation", "poly", "points", "polygons"}
POINT_KEYS = {"point", "keypoint", "points", "keypoints"}
MASK_KEYS = {"mask", "masks"}

# --- Data Structures ---

@dataclass
class RenderItem:
    """A standardized intermediate representation of an annotation."""
    type: str          # 'bbox', 'polygon', 'point', 'mask'
    values: List[Any]  # The raw coordinates or mask data
    label: Optional[str] = None
    source_format: Optional[str] = None # Hint for bbox format (e.g., 'xywh')

# --- Logic: Parsing (Node 1) ---

class DataParserLogic:
    """Core logic for extracting annotation data from text."""
    
    @staticmethod
    def parse(raw_text: str) -> List[Dict[str, Any]]:
        """Parses a single text string into a list of RenderItem dicts."""
        structure = DataParserLogic._text_to_structure(raw_text)
        if not structure:
            return []
        
        items: List[RenderItem] = []
        label_map = DataParserLogic._extract_label_map(structure)
        DataParserLogic._find_renderables(structure, items, label_map)
        
        # Convert dataclasses to simple dicts for passing between nodes
        return [asdict(item) for item in items]

    @staticmethod
    def _text_to_structure(text: Any) -> Any:
        """Robustly converts string input to Python objects (Dict/List)."""
        if isinstance(text, (dict, list)):
            return text
        if not isinstance(text, str):
            return None
        
        raw = text.strip()
        
        # 1. Strip code fences
        match = re.search(r"```(?:json|python|yaml)?\s*(.*?)```", raw, re.DOTALL | re.IGNORECASE)
        if match:
            raw = match.group(1).strip()

        # 2. Try JSON-Lines
        lines = [line.strip() for line in raw.splitlines() if line.strip()]
        if len(lines) > 1:
            try:
                # If multiple lines parse as valid json, treat as list of objects
                return [json.loads(line) for line in lines]
            except Exception:
                pass 

        # 3. Extract JSON/List snippet from surrounding text
        start_char, end_char = None, None
        if '{' in raw: start_char, end_char = '{', '}'
        elif '[' in raw: start_char, end_char = '[', ']'
        
        if start_char:
            start_idx = raw.find(start_char)
            stack = 0
            for i in range(start_idx, len(raw)):
                if raw[i] == start_char: stack += 1
                elif raw[i] == end_char: stack -= 1
                if stack == 0:
                    raw = raw[start_idx : i + 1]
                    break
        
        # 4. Parse
        try:
            return json.loads(raw)
        except Exception:
            try:
                return ast.literal_eval(raw)
            except Exception:
                return None

    @staticmethod
    def _extract_label_map(data: Any) -> Dict[int, str]:
        mapping = {}
        if not isinstance(data, (dict, list)): return mapping
        
        # Normalize to list of containers to search
        containers = [data] if isinstance(data, dict) else data
        
        for c in containers:
            if not isinstance(c, dict): continue
            
            # Look for category definitions
            cats = c.get("categories") or c.get("category") or c.get("label_map")
            if not cats: continue
            
            if isinstance(cats, dict): 
                # e.g. {"1": "dog", "2": "cat"}
                if all(isinstance(k, (str, int)) and isinstance(v, str) for k,v in cats.items()):
                    for k,v in cats.items():
                        try: mapping[int(k)] = v
                        except: pass
                    continue
                # e.g. {"items": [...]} 
                cats = list(cats.values())
                
            if isinstance(cats, list):
                for cat in cats:
                    if isinstance(cat, dict):
                        cid = cat.get("id") or cat.get("category_id")
                        name = cat.get("name") or cat.get("label")
                        if cid is not None and name:
                            try: mapping[int(cid)] = str(name)
                            except: pass
        return mapping

    @staticmethod
    def _find_renderables(data: Any, items: List[RenderItem], label_map: Dict, parent_label: Optional[str] = None):
        if not data: return

        # --- Dict Handling ---
        if isinstance(data, dict):
            # 1. Check for Parallel Arrays (e.g., {"boxes": [...], "labels": [...]})
            # This is common in some detection outputs
            list_keys = [k for k in data.keys() if isinstance(data[k], list)]
            
            labels_key = next((k for k in list_keys if k in LABEL_KEYS), None)
            bboxes_key = next((k for k in list_keys if k in BBOX_KEYS), None)
            
            if labels_key and bboxes_key:
                labels = data[labels_key]
                bboxes = data[bboxes_key]
                if len(labels) == len(bboxes):
                    for i, box in enumerate(bboxes):
                        if DataParserLogic._is_bbox_like(box):
                            items.append(RenderItem("bbox", box, str(labels[i])))
                    return # Assume handled

            # 2. Check if Dict is a Single Item
            single_item = DataParserLogic._dict_to_item(data, label_map, parent_label)
            if single_item:
                items.append(single_item)
                return

            # 3. Recurse
            current_label = DataParserLogic._resolve_label(data, label_map, parent_label)
            for v in data.values():
                DataParserLogic._find_renderables(v, items, label_map, current_label)

        # --- List Handling ---
        elif isinstance(data, list):
            # 1. Check if List is a Single Item (e.g. [x,y,w,h])
            single_item = DataParserLogic._list_to_item(data)
            if single_item:
                if parent_label: single_item.label = parent_label
                items.append(single_item)
                return

            # 2. Recurse
            for v in data:
                DataParserLogic._find_renderables(v, items, label_map, parent_label)

    @staticmethod
    def _resolve_label(data: Dict, label_map: Dict, fallback: Optional[str]) -> Optional[str]:
        for k in LABEL_KEYS:
            if k in data: return str(data[k])
        if "category_id" in data:
            try: return label_map.get(int(data["category_id"]), fallback)
            except: pass
        return fallback

    @staticmethod
    def _dict_to_item(data: Dict, label_map: Dict, parent_label: Optional[str]) -> Optional[RenderItem]:
        lbl = DataParserLogic._resolve_label(data, label_map, parent_label)
        keys = set(k.lower() for k in data.keys())
        
        # Explicit Coordinate Keys
        if {"x", "y", "w", "h"} <= keys:
            return RenderItem("bbox", [data[k] for k in "xywh"], lbl, "xywh")
        if {"x1", "y1", "x2", "y2"} <= keys:
            return RenderItem("bbox", [data[k] for k in ["x1","y1","x2","y2"]], lbl, "xyxy")
        if {"left", "top", "right", "bottom"} <= keys:
            return RenderItem("bbox", [data[k] for k in ["left","top","right","bottom"]], lbl, "ltrb")
        if {"x", "y"} <= keys:
            return RenderItem("point", [data["x"], data["y"]], lbl)

        # Wrapper Keys
        for k in BBOX_KEYS:
            if k in data and DataParserLogic._is_bbox_like(data[k]):
                return RenderItem("bbox", data[k], lbl)
        for k in POLYGON_KEYS:
            if k in data and DataParserLogic._is_polygon_like(data[k]):
                return RenderItem("polygon", data[k], lbl)
        for k in MASK_KEYS:
            if k in data and DataParserLogic._is_mask_like(data[k]):
                return RenderItem("mask", data[k], lbl)
        
        return None

    @staticmethod
    def _list_to_item(data: List) -> Optional[RenderItem]:
        if DataParserLogic._is_bbox_like(data): return RenderItem("bbox", data)
        if DataParserLogic._is_point_like(data): return RenderItem("point", data)
        # Check polygon before mask to avoid confusion, though logic separates them
        if DataParserLogic._is_polygon_like(data): return RenderItem("polygon", data) 
        if DataParserLogic._is_mask_like(data): return RenderItem("mask", data)
        return None

    @staticmethod
    def _is_numeric(x): return isinstance(x, (int, float))

    @staticmethod
    def _is_bbox_like(d):
        return isinstance(d, list) and len(d) == 4 and all(DataParserLogic._is_numeric(x) for x in d)

    @staticmethod
    def _is_point_like(d):
        return isinstance(d, list) and len(d) == 2 and all(DataParserLogic._is_numeric(x) for x in d)

    @staticmethod
    def _is_polygon_like(d):
        if not isinstance(d, list) or not d: return False
        # Flat list [x,y,x,y...]
        if all(DataParserLogic._is_numeric(x) for x in d):
            return len(d) >= 6 and len(d) % 2 == 0
        # List of points [[x,y], [x,y]...]
        if all(DataParserLogic._is_point_like(x) for x in d):
            return len(d) >= 3
        # Nested flat list [[x,y,x,y...]] (COCO style)
        if len(d) == 1 and isinstance(d[0], list):
            return DataParserLogic._is_polygon_like(d[0])
        return False

    @staticmethod
    def _is_mask_like(d):
        # 2D array of numbers
        if not isinstance(d, list) or not d: return False
        if not isinstance(d[0], list): return False
        row_len = len(d[0])
        return row_len > 0 and all(isinstance(row, list) and len(row) == row_len for row in d)

# --- Logic: Rendering (Node 2) ---

class RendererLogic:
    """Core logic for drawing normalized annotations on images."""
    
    COLORS = [
        (255, 99, 71),   # Tomato
        (30, 144, 255),  # DodgerBlue
        (50, 205, 50),   # LimeGreen
        (255, 215, 0),   # Gold
        (238, 130, 238), # Violet
        (255, 165, 0),   # Orange
        (0, 255, 255),   # Cyan
    ]

    @staticmethod
    def render(image: Image.Image, items: List[Dict], fmt: str, mode: str) -> Tuple[Image.Image, List[Dict]]:
        draw = ImageDraw.Draw(image, "RGBA")
        try:
            font = ImageFont.load_default()
        except:
            font = None
            
        w, h = image.size
        processed_meta = []
        
        for i, item_dict in enumerate(items):
            # Defensive check: if item_dict is somehow a list, skip or log
            if not isinstance(item_dict, dict):
                continue
                
            # Rehydrate dict to simple object access
            item_type = item_dict.get('type')
            values = item_dict.get('values')
            label = item_dict.get('label')
            src_fmt = item_dict.get('source_format')

            color = RendererLogic.COLORS[i % len(RendererLogic.COLORS)]
            outline = color + (255,)
            fill = color + (60,)
            
            if item_type == 'bbox':
                coords = RendererLogic._norm_bbox(values, w, h, fmt, mode, src_fmt)
                if coords:
                    draw.rectangle(coords, outline=outline, fill=fill, width=3)
                    if label: RendererLogic._draw_label(draw, coords[0], coords[1], label, font, color)
                    processed_meta.append({"type": "bbox", "coords": coords, "label": label})
            
            elif item_type == 'polygon':
                pts = RendererLogic._norm_poly(values, w, h, mode)
                if pts:
                    draw.polygon(pts, outline=outline, fill=fill)
                    if label: RendererLogic._draw_label(draw, pts[0][0], pts[0][1], label, font, color)
                    processed_meta.append({"type": "polygon", "coords": pts, "label": label})

            elif item_type == 'point':
                pt = RendererLogic._norm_point(values, w, h, mode)
                if pt:
                    r = 5
                    draw.ellipse((pt[0]-r, pt[1]-r, pt[0]+r, pt[1]+r), outline=outline, fill=fill)
                    if label: RendererLogic._draw_label(draw, pt[0], pt[1], label, font, color)
                    processed_meta.append({"type": "point", "coords": pt, "label": label})
            
            elif item_type == 'mask':
                mask_img = RendererLogic._norm_mask(values, w, h)
                if mask_img:
                    overlay = Image.new('RGBA', image.size, color + (0,))
                    ov_draw = ImageDraw.Draw(overlay)
                    ov_draw.bitmap((0,0), mask_img, fill=fill)
                    image = Image.alpha_composite(image.convert('RGBA'), overlay).convert('RGB')
                    # Get new draw context for labels
                    draw = ImageDraw.Draw(image, "RGBA")
                    if label: RendererLogic._draw_label(draw, 10, 10 + (i*25), label, font, color)
                    processed_meta.append({"type": "mask", "label": label})

        return image, processed_meta

    @staticmethod
    def _draw_label(draw, x, y, text, font, color):
        text = str(text)
        if hasattr(draw, "textbbox"):
            bb = draw.textbbox((x,y), text, font=font)
            tw, th = bb[2]-bb[0], bb[3]-bb[1]
        else:
            tw, th = draw.textsize(text, font=font)
        
        # Position label above box if possible, else inside/below
        y_pos = y - th - 6
        if y_pos < 0: y_pos = y + 4
        
        draw.rectangle((x, y_pos, x+tw+8, y_pos+th+4), fill=(0,0,0,180))
        draw.text((x+4, y_pos+2), text, fill=(255,255,255), font=font)

    @staticmethod
    def _norm_bbox(vals, w, h, g_fmt, g_mode, src_fmt):
        if not vals or len(vals) != 4: return None
        v = [float(x) for x in vals]
        
        mode = g_mode
        if mode == 'auto':
            # Heuristic: if all <= 1.0 (and not all 0), assume normalized
            mode = 'normalized' if all(0.0 <= x <= 1.0 for x in v) and any(x>0 for x in v) else 'absolute'
        
        if mode == 'normalized':
            v = [v[0]*w, v[1]*h, v[2]*w, v[3]*h]

        fmt = src_fmt or g_fmt
        if fmt == 'auto':
            # If x2 > x1 and y2 > y1, likely xyxy. If x2 < x1, likely xywh (width).
            # But standard checks:
            fmt = 'xyxy' if (v[2] > v[0] and v[3] > v[1]) else 'xywh'
        
        x1, y1, x2, y2 = 0, 0, 0, 0
        if fmt == 'xywh': x1, y1, x2, y2 = v[0], v[1], v[0]+v[2], v[1]+v[3]
        elif fmt == 'xyxy': x1, y1, x2, y2 = v[0], v[1], v[2], v[3]
        elif fmt == 'ltrb': x1, y1, x2, y2 = v[0], v[1], v[2], v[3]
        elif fmt == 'edge_padding': x1, y1, x2, y2 = v[0], v[1], w-v[2], h-v[3]

        return (x1, y1, x2, y2)

    @staticmethod
    def _norm_poly(vals, w, h, g_mode):
        # Flatten
        if not vals: return None
        flat = []
        if isinstance(vals[0], list):
            # [[x,y]...] or [[[x,y...]]]
            if isinstance(vals[0][0], list):
                flat = [c for p in vals[0] for c in p]
            else:
                flat = [c for p in vals for c in p]
        else:
            flat = vals
            
        pts = [(float(flat[i]), float(flat[i+1])) for i in range(0, len(flat), 2)]
        
        mode = g_mode
        if mode == 'auto':
             mode = 'normalized' if all(0<=c<=1 for p in pts for c in p) else 'absolute'
        
        if mode == 'normalized':
            return [(p[0]*w, p[1]*h) for p in pts]
        return pts

    @staticmethod
    def _norm_point(vals, w, h, g_mode):
        v = [float(vals[0]), float(vals[1])]
        mode = g_mode
        if mode == 'auto':
            mode = 'normalized' if (0<=v[0]<=1 and 0<=v[1]<=1) else 'absolute'
        if mode == 'normalized':
            return (v[0]*w, v[1]*h)
        return tuple(v)

    @staticmethod
    def _norm_mask(vals, w, h):
        try:
            arr = (np.array(vals) > 0).astype(np.uint8) * 255
            img = Image.fromarray(arr, mode='L')
            if img.size != (w, h):
                img = img.resize((w, h), Image.NEAREST)
            return img
        except:
            return None

# --- ComfyUI Nodes ---

class ParseAnnotationText(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="AutoCaptionParseAnnotationText",
            display_name="Parse Annotation Text",
            category="autocaption",
            description="Extracts structured annotation data (bboxes, polygons, etc) from text.",
            inputs=[
                # Renamed ID to 'text_input' to be safe, display_name remains 'text'
                io.String.Input("text_input", display_name="text", multiline=True, tooltip="JSON, Dict, or List input")
            ],
            outputs=[
                io.Custom("DATA").Output("annotations", tooltip="Parsed annotation data")
            ],
            is_input_list=True # Takes list of strings, returns list of DATA
        )

    @classmethod
    def execute(cls, text_input) -> io.NodeOutput:
        # Argument name matches input ID: text_input
        # Input is a list of strings due to is_input_list=True
        results = []
        raw_texts = text_input if isinstance(text_input, list) else [text_input]
        
        for t in raw_texts:
            parsed = DataParserLogic.parse(t)
            results.append(parsed)
            
        return io.NodeOutput(results)

class RenderAnnotations(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="AutoCaptionRenderAnnotations",
            display_name="Render Annotations",
            category="autocaption",
            description="Draws annotations (bboxes, masks) onto images.",
            inputs=[
                # Uniqueness fix: Input ID is "image_in", display name "IMAGE"
                io.Image.Input("image_in", display_name="IMAGE"),
                io.Custom("DATA").Input("annotations", tooltip="Output from Parse Annotation Text"),
                io.Combo.Input("bbox_format", options=BBOX_FORMATS, default="auto"),
                io.Combo.Input("coord_mode", options=COORD_MODES, default="auto"),
            ],
            outputs=[
                # Uniqueness fix: Output ID is "image_out", display name "IMAGE"
                io.Image.Output("image_out", display_name="IMAGE"),
                io.Custom("DATA").Output("processed_data", tooltip="Data with coordinates resolved to pixels")
            ],
            is_input_list=True # Handle batches manually
        )

    @classmethod
    def execute(cls, image_in, annotations, bbox_format, coord_mode) -> io.NodeOutput:
        # Arguments match Input IDs
        fmt = bbox_format[0]
        mode = coord_mode[0]
        
        # Flatten image batch
        all_tensors = []
        if isinstance(image_in, list):
            for item in image_in:
                if item.ndim == 4:
                    all_tensors.extend([item[i] for i in range(item.shape[0])])
                else:
                    all_tensors.append(item)
        elif isinstance(image_in, torch.Tensor):
            if image_in.ndim == 4:
                all_tensors = [image_in[i] for i in range(image_in.shape[0])]
            else:
                all_tensors = [image_in]
        
        data_batch = annotations if isinstance(annotations, list) else [annotations]
        
        out_tensors = []
        out_meta = []
        
        if not all_tensors:
             return io.NodeOutput(torch.empty(0), [])

        count = len(all_tensors)
        
        for i in range(count):
            raw_items = data_batch[i % len(data_batch)] if data_batch else []
            
            # Robust flattening / validation logic to prevent "list has no attribute get" error
            valid_items = []
            if isinstance(raw_items, list):
                for x in raw_items:
                    if isinstance(x, dict):
                        valid_items.append(x)
                    elif isinstance(x, list):
                        # Handle case where input was nested deeper than expected
                        # e.g. [[Dict], [Dict]] -> [Dict, Dict]
                        for sub in x:
                            if isinstance(sub, dict):
                                valid_items.append(sub)
            
            # Prepare image
            tensor = all_tensors[i]
            arr = (tensor.cpu().numpy() * 255).astype(np.uint8)
            pil_img = Image.fromarray(arr).convert("RGB")
            
            # Render
            res_img, meta = RendererLogic.render(pil_img, valid_items, fmt, mode)
            
            # Save
            out_meta.append(meta)
            res_arr = np.array(res_img).astype(np.float32) / 255.0
            out_tensors.append(torch.from_numpy(res_arr))
            
        final_tensor = torch.stack(out_tensors) if out_tensors else torch.empty(0)
        return io.NodeOutput(final_tensor, out_meta)
