import json
import ast
import re
from typing import Any, List, Dict, Tuple, Optional, Union
from dataclasses import dataclass, asdict

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from comfy_api.latest import io

# --- Constants ---
BBOX_FORMATS = ["auto", "xyxy", "xywh", "ltrb", "edge_padding"]
COORD_MODES = ["auto", "absolute", "normalized"]
LABEL_KEYS = {"label", "name", "class", "category", "text", "caption"}
BBOX_KEYS = {"bbox", "bbox_2d", "box", "rect", "boxes", "rects"}
POLYGON_KEYS = {"polygon", "segmentation", "poly", "polygons"}
POINT_KEYS = {"point", "keypoint", "points", "keypoints"}
MASK_KEYS = {"mask", "masks"}

# --- Data Structures ---

@dataclass
class StandardizedItem:
    """
    Strict schema for data passed between Parse and Render nodes.
    """
    type: str           # 'bbox', 'polygon', 'point', 'mask'
    points: List[float] # Standardized coordinates or mask data
    mode: str           # 'normalized' or 'absolute'
    label: Optional[str] = None
    format: Optional[str] = None # 'xyxy', 'edge_padding', or None

# --- Logic: Parsing (Node 1) ---

class DataParserLogic:
    """Core logic for extracting and standardizing annotation data."""
    
    @staticmethod
    def parse(raw_text: str, bbox_fmt_hint: str, coord_mode_hint: str) -> List[Dict[str, Any]]:
        structure = DataParserLogic._text_to_structure(raw_text)
        if not structure:
            return []
        
        raw_items = []
        label_map = DataParserLogic._extract_label_map(structure)
        DataParserLogic._find_renderables(structure, raw_items, label_map)
        
        standardized = []
        for item in raw_items:
            std = DataParserLogic._standardize_item(item, bbox_fmt_hint, coord_mode_hint)
            if std:
                standardized.append(asdict(std))
        
        return standardized

    @staticmethod
    def _standardize_item(item: Dict, fmt_hint: str, mode_hint: str) -> Optional[StandardizedItem]:
        itype = item.get('type')
        vals_raw = item.get('values')
        label = item.get('label')
        src_fmt = item.get('source_format')

        # 1. Cast values to float list
        vals = []
        if itype == 'mask':
            # Masks are 2D arrays, kept as is (or flattened? Renderer expects 2D/flat)
            # For simplicity in standardization, let's keep them raw if it's a mask
            vals = vals_raw
        else:
            try:
                # Flatten nested lists (like polygons [[x,y],[x,y]]) to flat [x,y,x,y]
                flat_list = list(DataParserLogic._flatten(vals_raw))
                vals = [float(x) for x in flat_list]
            except (ValueError, TypeError):
                return None

        if not vals and itype != 'mask':
            return None

        # 2. Determine Mode
        mode = mode_hint
        if mode == 'auto' and itype != 'mask':
            # Heuristic: if all values are <= 1.0 (and not all 0.0), assume normalized
            # Exception: negative values usually imply edge padding or absolute coords off-screen
            if vals and all(0.0 <= x <= 1.0 for x in vals) and any(x > 0.0 for x in vals):
                mode = 'normalized'
            else:
                mode = 'absolute'

        # 3. Standardize Geometry
        if itype == 'bbox':
            if len(vals) != 4: 
                return None
            
            fmt = src_fmt or fmt_hint
            if fmt == 'auto':
                # xyxy vs xywh heuristic
                # If width/height are the inputs, x2/y2 usually > x1/y1
                # But if x1=10, w=5 -> x2=15.
                # If x1=10, x2=15 -> same numbers.
                # Stronger heuristic:
                # If 3rd val < 1st val, it MUST be width (x2 cannot be < x1).
                # If 4th val < 2nd val, it MUST be height.
                if vals[2] < vals[0] or vals[3] < vals[1]:
                    fmt = 'xywh'
                else:
                    # Default to xyxy if ambiguous, or xywh? 
                    # Most models output [x1, y1, x2, y2].
                    fmt = 'xyxy'

            # Pass edge_padding through to renderer (needs image size)
            if fmt == 'edge_padding':
                return StandardizedItem('bbox', vals, mode, label, format='edge_padding')

            x1, y1, x2, y2 = vals
            if fmt == 'xywh':
                x2 = x1 + vals[2]
                y2 = y1 + vals[3]
            elif fmt == 'ltrb':
                pass # Already x1, y1, x2, y2
            elif fmt == 'xyxy':
                pass

            return StandardizedItem('bbox', [x1, y1, x2, y2], mode, label, format='xyxy')

        elif itype == 'polygon':
            return StandardizedItem('polygon', vals, mode, label)

        elif itype == 'point':
            if len(vals) < 2: return None
            return StandardizedItem('point', vals[:2], mode, label)

        elif itype == 'mask':
            return StandardizedItem('mask', vals, 'absolute', label)

        return None

    @staticmethod
    def _flatten(lst):
        if isinstance(lst, (list, tuple)):
            for item in lst:
                yield from DataParserLogic._flatten(item)
        else:
            yield lst

    @staticmethod
    def _text_to_structure(text: Any) -> Any:
        if isinstance(text, (dict, list)): return text
        if not isinstance(text, str): return None
        raw = text.strip()
        
        # Strip code fences
        match = re.search(r"```(?:json|python|yaml)?\s*(.*?)```", raw, re.DOTALL | re.IGNORECASE)
        if match: raw = match.group(1).strip()
        
        # Try JSON Lines
        lines = [line.strip() for line in raw.splitlines() if line.strip()]
        if len(lines) > 1:
            try: return [json.loads(line) for line in lines]
            except: pass
            
        # Try finding JSON bracket subset
        start, end = ('{', '}') if '{' in raw else ('[', ']') if '[' in raw else (None, None)
        if start:
            s_idx = raw.find(start)
            stack = 0
            for i in range(s_idx, len(raw)):
                if raw[i] == start: stack += 1
                elif raw[i] == end: stack -= 1
                if stack == 0:
                    raw = raw[s_idx : i+1]
                    break
        
        try: return json.loads(raw)
        except:
            try: return ast.literal_eval(raw)
            except: return None

    @staticmethod
    def _extract_label_map(data: Any) -> Dict[int, str]:
        mapping = {}
        containers = [data] if isinstance(data, dict) else (data if isinstance(data, list) else [])
        for c in containers:
            if not isinstance(c, dict): continue
            cats = c.get("categories") or c.get("category") or c.get("label_map")
            if not cats: continue
            if isinstance(cats, dict):
                # Check if it's id->label dict or dict of dicts
                if all(isinstance(v, str) for v in cats.values()):
                    for k, v in cats.items():
                        try: mapping[int(k)] = v
                        except: pass
                else:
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
    def _find_renderables(data: Any, items: List[Dict], label_map: Dict, parent_label: Optional[str] = None):
        if not data: return
        
        if isinstance(data, dict):
            # Parallel arrays check
            list_keys = [k for k in data.keys() if isinstance(data[k], list)]
            l_key = next((k for k in list_keys if k in LABEL_KEYS), None)
            b_key = next((k for k in list_keys if k in BBOX_KEYS), None)
            
            if l_key and b_key and len(data[l_key]) == len(data[b_key]):
                for i, box in enumerate(data[b_key]):
                    if DataParserLogic._is_bbox_like(box):
                        items.append({'type': 'bbox', 'values': box, 'label': str(data[l_key][i])})
                return

            single = DataParserLogic._dict_to_item(data, label_map, parent_label)
            if single:
                if isinstance(single, list):
                    items.extend(single)
                else:
                    items.append(single)
                return

            curr_lbl = DataParserLogic._resolve_label(data, label_map, parent_label)
            for v in data.values():
                DataParserLogic._find_renderables(v, items, label_map, curr_lbl)
        
        elif isinstance(data, list):
            # Check if list is [x,y,w,h] itself
            single = DataParserLogic._list_to_item(data)
            if single:
                if parent_label: single['label'] = parent_label
                items.append(single)
                return
            
            # Else recurse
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
    def _dict_to_item(
        data: Dict,
        label_map: Dict,
        parent_label: Optional[str]
    ) -> Optional[Union[Dict, List[Dict]]]:
        lbl = DataParserLogic._resolve_label(data, label_map, parent_label)
        keys = set(k.lower() for k in data.keys())
        
        if {"x", "y", "w", "h"} <= keys:
            return {'type': 'bbox', 'values': [data[k] for k in "xywh"], 'label': lbl, 'source_format': 'xywh'}
        if {"x1", "y1", "x2", "y2"} <= keys:
            return {'type': 'bbox', 'values': [data[k] for k in ["x1","y1","x2","y2"]], 'label': lbl, 'source_format': 'xyxy'}
        if {"left", "top", "right", "bottom"} <= keys:
            return {'type': 'bbox', 'values': [data[k] for k in ["left","top","right","bottom"]], 'label': lbl, 'source_format': 'ltrb'}
        if {"x", "y"} <= keys:
            return {'type': 'point', 'values': [data["x"], data["y"]], 'label': lbl}

        for k in BBOX_KEYS:
            if k in data and DataParserLogic._is_bbox_like(data[k]):
                return {'type': 'bbox', 'values': data[k], 'label': lbl}
        for k in POINT_KEYS:
            if k in data:
                value = data[k]
                if DataParserLogic._is_point_like(value):
                    return {'type': 'point', 'values': value, 'label': lbl}
                if isinstance(value, list) and value and all(DataParserLogic._is_point_like(p) for p in value):
                    return [{'type': 'point', 'values': p, 'label': lbl} for p in value]
        for k in POLYGON_KEYS:
            if k in data and DataParserLogic._is_polygon_like(data[k]):
                return {'type': 'polygon', 'values': data[k], 'label': lbl}
        for k in MASK_KEYS:
            if k in data and DataParserLogic._is_mask_like(data[k]):
                return {'type': 'mask', 'values': data[k], 'label': lbl}
        return None

    @staticmethod
    def _list_to_item(data: List) -> Optional[Dict]:
        if DataParserLogic._is_bbox_like(data): return {'type': 'bbox', 'values': data}
        if DataParserLogic._is_point_like(data): return {'type': 'point', 'values': data}
        if DataParserLogic._is_polygon_like(data): return {'type': 'polygon', 'values': data}
        if DataParserLogic._is_mask_like(data): return {'type': 'mask', 'values': data}
        return None

    @staticmethod
    def _is_numeric(x):
        # Robust check using float conversion
        try:
            float(x)
            return True
        except (ValueError, TypeError):
            return False

    @staticmethod
    def _is_bbox_like(d):
        return isinstance(d, list) and len(d) == 4 and all(DataParserLogic._is_numeric(x) for x in d)

    @staticmethod
    def _is_point_like(d):
        return isinstance(d, list) and len(d) == 2 and all(DataParserLogic._is_numeric(x) for x in d)

    @staticmethod
    def _is_polygon_like(d):
        if not isinstance(d, list) or not d: return False
        # Flat list
        if all(DataParserLogic._is_numeric(x) for x in d):
            return len(d) >= 6 and len(d) % 2 == 0
        # List of points
        if all(DataParserLogic._is_point_like(x) for x in d):
            return len(d) >= 3
        # Nested flat list (COCO)
        if len(d) == 1 and isinstance(d[0], list):
            return DataParserLogic._is_polygon_like(d[0])
        return False

    @staticmethod
    def _is_mask_like(d):
        if not isinstance(d, list) or not d: return False
        if not isinstance(d[0], list): return False
        return len(d[0]) > 0 


# --- Logic: Rendering (Node 2) ---

class RendererLogic:
    """Core logic for drawing standardized data onto images and generating masks."""
    
    COLORS = [
        (255, 99, 71), (30, 144, 255), (50, 205, 50), (255, 215, 0), (238, 130, 238),
        (255, 165, 0), (0, 255, 255), (255, 105, 180)
    ]

    @staticmethod
    def render(image: Image.Image, items: List[Dict]) -> Tuple[Image.Image, Image.Image, List[Dict]]:
        w, h = image.size
        
        draw = ImageDraw.Draw(image, "RGBA")
        try: font = ImageFont.load_default()
        except: font = None
        
        mask_image = Image.new("L", (w, h), 0)
        mask_draw = ImageDraw.Draw(mask_image)
        
        processed_meta = []
        
        for i, item_dict in enumerate(items):
            itype = item_dict.get('type')
            points = item_dict.get('points')
            mode = item_dict.get('mode', 'absolute')
            label = item_dict.get('label')
            fmt = item_dict.get('format', 'xyxy')

            color = RendererLogic.COLORS[i % len(RendererLogic.COLORS)]
            outline = color + (255,)
            fill = color + (60,)
            
            # Helper to draw
            if itype == 'bbox':
                pts = RendererLogic._scale_points(points, w, h, mode)
                if len(pts) == 4:
                    x1, y1, x2, y2 = pts
                    
                    if fmt == 'edge_padding':
                        # x1=left, y1=top, x2=right_pad, y2=bottom_pad
                        # Convert to absolute coords
                        x2 = w - x2
                        y2 = h - y2
                    
                    draw.rectangle((x1, y1, x2, y2), outline=outline, fill=fill, width=3)
                    if label: RendererLogic._draw_label(draw, x1, y1, label, font, color)
                    mask_draw.rectangle((x1, y1, x2, y2), fill=255)
                    processed_meta.append({"type": "bbox", "coords": [x1, y1, x2, y2], "label": label})

            elif itype == 'polygon':
                pts = RendererLogic._scale_points(points, w, h, mode)
                poly_pts = [(pts[j], pts[j+1]) for j in range(0, len(pts), 2)]
                if len(poly_pts) >= 3:
                    draw.polygon(poly_pts, outline=outline, fill=fill)
                    if label: RendererLogic._draw_label(draw, poly_pts[0][0], poly_pts[0][1], label, font, color)
                    mask_draw.polygon(poly_pts, fill=255)
                    processed_meta.append({"type": "polygon", "coords": poly_pts, "label": label})

            elif itype == 'point':
                pts = RendererLogic._scale_points(points, w, h, mode)
                if len(pts) == 2:
                    cx, cy = pts
                    r = 5
                    draw.ellipse((cx-r, cy-r, cx+r, cy+r), outline=outline, fill=fill)
                    if label: RendererLogic._draw_label(draw, cx, cy, label, font, color)
                    mask_draw.ellipse((cx-r, cy-r, cx+r, cy+r), fill=255)
                    processed_meta.append({"type": "point", "coords": pts, "label": label})
            
            elif itype == 'mask':
                m_img = RendererLogic._proc_mask(points, w, h)
                if m_img:
                    overlay = Image.new('RGBA', image.size, color + (0,))
                    ov_draw = ImageDraw.Draw(overlay)
                    ov_draw.bitmap((0,0), m_img, fill=fill)
                    image = Image.alpha_composite(image.convert('RGBA'), overlay).convert('RGB')
                    draw = ImageDraw.Draw(image, "RGBA") # Refresh draw ctx
                    mask_image.paste(255, (0,0), m_img)
                    if label: RendererLogic._draw_label(draw, 10, 10+(i*25), label, font, color)
                    processed_meta.append({"type": "mask", "label": label})

        return image, mask_image, processed_meta

    @staticmethod
    def _scale_points(raw_pts: List[float], w: int, h: int, mode: str) -> List[float]:
        if not raw_pts: return []
        if mode == 'absolute':
            return [float(x) for x in raw_pts]
        # Normalized
        scaled = []
        for i, val in enumerate(raw_pts):
            scale = w if (i % 2 == 0) else h
            scaled.append(float(val) * scale)
        return scaled

    @staticmethod
    def _proc_mask(data, w, h):
        try:
            arr = (np.array(data) > 0).astype(np.uint8) * 255
            img = Image.fromarray(arr, mode='L')
            if img.size != (w, h):
                img = img.resize((w, h), Image.NEAREST)
            return img
        except: return None

    @staticmethod
    def _draw_label(draw, x, y, text, font, color):
        text = str(text)
        if hasattr(draw, "textbbox"):
            bb = draw.textbbox((x,y), text, font=font)
            tw, th = bb[2]-bb[0], bb[3]-bb[1]
        else:
            tw, th = draw.textsize(text, font=font)
        y_pos = y - th - 6 if y - th - 6 > 0 else y + 4
        draw.rectangle((x, y_pos, x+tw+8, y_pos+th+4), fill=(0,0,0,180))
        draw.text((x+4, y_pos+2), text, fill=(255,255,255), font=font)


# --- ComfyUI Nodes ---

class ParseAnnotationText(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="AutoCaptionParseAnnotationText",
            display_name="Parse Annotation Text",
            category="autocaption",
            description="Parses text into standardized annotation data (xyxy/normalized/absolute).",
            inputs=[
                io.String.Input("text_input", display_name="text", multiline=True),
                io.Combo.Input("bbox_format", options=BBOX_FORMATS, default="auto", tooltip="Hint for interpreting bbox coordinates from text"),
                io.Combo.Input("coord_mode", options=COORD_MODES, default="auto", tooltip="Hint for interpreting coordinate values (0-1 vs pixels)")
            ],
            outputs=[
                io.Custom("DATA").Output("annotations", tooltip="Standardized annotation data")
            ],
            is_input_list=True
        )

    @classmethod
    def execute(cls, text_input, bbox_format, coord_mode) -> io.NodeOutput:
        fmt_list = bbox_format if isinstance(bbox_format, list) else [bbox_format]
        mode_list = coord_mode if isinstance(coord_mode, list) else [coord_mode]
        txt_list = text_input if isinstance(text_input, list) else [text_input]
        
        results = []
        count = len(txt_list)
        
        for i in range(count):
            t = txt_list[i]
            f = fmt_list[i] if i < len(fmt_list) else fmt_list[-1]
            m = mode_list[i] if i < len(mode_list) else mode_list[-1]
            results.append(DataParserLogic.parse(t, f, m))
            
        return io.NodeOutput(results)

class RenderAnnotations(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="AutoCaptionRenderAnnotations",
            display_name="Render Annotations",
            category="autocaption",
            description="Draws annotations onto images and generates masks.",
            inputs=[
                io.Image.Input("image_in", display_name="IMAGE"),
                io.Custom("DATA").Input("annotations", tooltip="Standardized data from Parser"),
            ],
            outputs=[
                io.Image.Output("image_out", display_name="IMAGE"),
                io.Mask.Output("mask_out", display_name="MASK"),
                io.Custom("DATA").Output("processed_data")
            ],
            is_input_list=True
        )

    @classmethod
    def execute(cls, image_in, annotations) -> io.NodeOutput:
        all_tensors = []
        if isinstance(image_in, list):
            for item in image_in:
                if item.ndim == 4: all_tensors.extend([item[i] for i in range(item.shape[0])])
                else: all_tensors.append(item)
        elif isinstance(image_in, torch.Tensor):
            if image_in.ndim == 4: all_tensors = [image_in[i] for i in range(image_in.shape[0])]
            else: all_tensors = [image_in]
        
        data_batch = annotations if isinstance(annotations, list) else [annotations]
        
        out_imgs = []
        out_masks = []
        out_meta = []
        
        if not all_tensors:
             return io.NodeOutput(torch.empty(0), torch.empty(0), [])

        for i in range(len(all_tensors)):
            items = []
            raw_items = data_batch[i % len(data_batch)] if data_batch else []
            
            if isinstance(raw_items, list):
                for x in raw_items:
                    if isinstance(x, dict): items.append(x)
                    elif isinstance(x, list):
                        for sub in x:
                            if isinstance(sub, dict): items.append(sub)

            tensor = all_tensors[i]
            arr = (tensor.cpu().numpy() * 255).astype(np.uint8)
            pil_img = Image.fromarray(arr).convert("RGB")
            
            res_img, res_mask, meta = RendererLogic.render(pil_img, items)
            
            res_arr = np.array(res_img).astype(np.float32) / 255.0
            out_imgs.append(torch.from_numpy(res_arr))
            
            mask_arr = np.array(res_mask).astype(np.float32) / 255.0
            out_masks.append(torch.from_numpy(mask_arr))
            
            out_meta.append(meta)
            
        final_img = torch.stack(out_imgs) if out_imgs else torch.empty(0)
        final_mask = torch.stack(out_masks) if out_masks else torch.empty(0)
        
        return io.NodeOutput(final_img, final_mask, out_meta)
