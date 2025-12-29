import json
import ast
import logging
import re
import random
from typing import Any, List, Dict, Tuple, Optional, Union
from dataclasses import dataclass, field

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from comfy_api.latest import io

logger = logging.getLogger(__name__)

# --- Constants ---
BBOX_FORMATS = ["auto", "xyxy", "xywh", "ltrb"] # ltrb = left, top, right, bottom
COORD_MODES = ["auto", "absolute", "normalized"]

# --- Dataclasses for Intermediate Representation ---
@dataclass
class RenderItem:
    """A single renderable entity (box, polygon, etc.) extracted from text."""
    type: str  # 'bbox', 'polygon', 'point', 'mask'
    values: List[float] # Raw numeric values
    label: Optional[str] = None
    confidence: Optional[float] = None
    
    # Metadata used to override global settings if data is specific (e.g., dict keys)
    source_format: Optional[str] = None 
    source_mode: Optional[str] = None 

# --- Core Logic: Parsing ---

class DataParser:
    """
    Responsible for turning arbitrary text/JSON/Dict/List into a flat list of RenderItems.
    It does NOT do coordinate normalization (math). It just finds the numbers.
    """
    
    @staticmethod
    def parse(raw_input: Any) -> List[RenderItem]:
        data = DataParser._ensure_structure(raw_input)
        if data is None:
            return []
            
        items: List[RenderItem] = []
        
        # 1. Build a Label Map if categories exist (COCO style)
        label_map = DataParser._extract_categories(data)
        
        # 2. Flatten the structure into potential candidates
        # We handle: Dict (COCO), List of Lists, List of Dicts, Single List
        
        candidates = []
        
        if isinstance(data, dict):
            # Priority: Look for 'annotations' key (COCO standard)
            if "annotations" in data and isinstance(data["annotations"], list):
                candidates.extend([(item, data) for item in data["annotations"]])
            # Priority: Look for specific keys in the root dict
            elif any(k in data for k in ["bbox", "boxes", "box_2d", "rects", "points", "polygons"]):
                candidates.append((data, data))
            else:
                # Fallback: maybe the dict *is* the annotation
                candidates.append((data, data))
                
        elif isinstance(data, list):
            for item in data:
                candidates.append((item, data))
        
        # 3. Process candidates into RenderItems
        for item, context in candidates:
            parsed_item = DataParser._interpret_item(item, label_map)
            if parsed_item:
                items.append(parsed_item)
                
        return items

    @staticmethod
    def _ensure_structure(text: Any) -> Any:
        """Converts string input to Python objects (Dict/List)."""
        if isinstance(text, (dict, list)):
            return text
        if not isinstance(text, str):
            return None
        
        text = text.strip()
        # Remove code blocks if present
        if text.startswith("```") and text.endswith("```"):
            text = re.sub(r"^```\w*\s*", "", text)
            text = re.sub(r"\s*```$", "", text)
            
        # Try JSON then AST
        try:
            return json.loads(text)
        except Exception:
            try:
                return ast.literal_eval(text)
            except Exception:
                return None

    @staticmethod
    def _extract_categories(data: Any) -> Dict[int, str]:
        """Builds a map of id -> label from COCO-like 'categories' field."""
        mapping = {}
        source = None
        
        if isinstance(data, dict):
            source = data.get("categories") or data.get("category")
        elif isinstance(data, list) and len(data) > 0 and isinstance(data[0], dict):
            # Sometimes the root is a list of dicts, one might contain categories
            for item in data:
                if "categories" in item:
                    source = item["categories"]
                    break
        
        if not source:
            return mapping
            
        # Standardize source to list of dicts
        if isinstance(source, dict):
            source = list(source.values())
            
        if isinstance(source, list):
            for cat in source:
                if isinstance(cat, dict):
                    cid = cat.get("id")
                    name = cat.get("name") or cat.get("label")
                    if cid is not None and name:
                        try:
                            mapping[int(cid)] = str(name)
                        except:
                            pass
        return mapping

    @staticmethod
    def _interpret_item(item: Any, label_map: Dict[int, str]) -> Optional[RenderItem]:
        """Examines a single sub-object to see if it looks like a box/poly/point."""
        
        # --- CASE A: Item is a List [x, y, ...] ---
        if isinstance(item, list):
            # Filter non-numbers
            nums = [x for x in item if isinstance(x, (int, float))]
            if len(nums) < 2:
                return None
            
            # Heuristic based on length
            if len(nums) == 4:
                return RenderItem(type="bbox", values=nums)
            elif len(nums) == 2:
                return RenderItem(type="point", values=nums)
            elif len(nums) > 4 and len(nums) % 2 == 0:
                return RenderItem(type="polygon", values=nums)
            return None

        # --- CASE B: Item is a Dict ---
        if isinstance(item, dict):
            # 1. Resolve Label
            label = None
            if "label" in item: label = item["label"]
            elif "name" in item: label = item["name"]
            elif "text" in item: label = item["text"]
            elif "category_id" in item:
                try:
                    cid = int(item["category_id"])
                    label = label_map.get(cid, str(cid))
                except:
                    pass
            elif "category" in item:
                 label = item["category"]

            # 2. Look for Bounding Box Keys
            # Handle explicit x,y,w,h keys (overrides global formats)
            keys = set(k.lower() for k in item.keys())
            if {"x", "y", "w", "h"}.issubset(keys):
                return RenderItem(
                    type="bbox", 
                    values=[item[k] for k in ["x", "y", "w", "h"]], 
                    label=label, 
                    source_format="xywh"
                )
            if {"x1", "y1", "x2", "y2"}.issubset(keys):
                return RenderItem(
                    type="bbox", 
                    values=[item[k] for k in ["x1", "y1", "x2", "y2"]], 
                    label=label, 
                    source_format="xyxy"
                )

            # Handle common container keys
            for key in ["bbox", "bbox_2d", "box", "box_2d", "rect"]:
                if key in item:
                    val = item[key]
                    if isinstance(val, list) and len(val) == 4:
                        return RenderItem(type="bbox", values=val, label=label)
            
            # Handle polygons
            for key in ["segmentation", "polygon", "poly", "points"]:
                if key in item:
                    val = item[key]
                    # COCO segmentations are often [[x,y,x,y...]] (nested list)
                    if isinstance(val, list):
                        flat = []
                        if len(val) > 0 and isinstance(val[0], list):
                            flat = val[0] # Take first poly
                        else:
                            flat = val
                        
                        if len(flat) >= 6:
                            return RenderItem(type="polygon", values=flat, label=label)

        return None

# --- Core Logic: Normalization ---

class CoordNormalizer:
    """Applies math to convert raw RenderItems into absolute pixel coordinates."""
    
    @staticmethod
    def process(item: RenderItem, img_w: int, img_h: int, global_format: str, global_mode: str) -> Optional[Tuple[List[float], str]]:
        """Returns (normalized_values, type_str) or None if invalid."""
        
        vals = [float(x) for x in item.values]
        
        # 1. Determine Mode (Absolute vs Normalized)
        mode = item.source_mode or global_mode
        if mode == "auto":
            # Heuristic: if all values are <= 1.0, assume normalized.
            # Exception: if all values are 0 (unlikely valid box) or very small pixels.
            if all(0.0 <= v <= 1.0 for v in vals):
                mode = "normalized"
            else:
                mode = "absolute"
        
        # 2. Convert to Absolute Pixels
        if mode == "normalized":
            # Scale x by Width, y by Height
            # For bboxes [a, b, c, d], it's x, y, x, y pattern usually
            scaled = []
            for i, v in enumerate(vals):
                scale = img_w if (i % 2 == 0) else img_h
                scaled.append(v * scale)
            vals = scaled
            
        # 3. Format Transformation (BBox only)
        if item.type == "bbox":
            fmt = item.source_format or global_format
            vals = CoordNormalizer._convert_bbox(vals, fmt, img_w, img_h)
            
            # Validate BBox
            x1, y1, x2, y2 = vals
            if x2 <= x1 or y2 <= y1:
                return None # Invalid box
            
            return [x1, y1, x2, y2], "bbox"
            
        elif item.type == "polygon":
            return vals, "polygon"
            
        elif item.type == "point":
            return vals, "point"
            
        return None

    @staticmethod
    def _convert_bbox(vals: List[float], fmt: str, w: int, h: int) -> List[float]:
        """Converts any format to [x1, y1, x2, y2]."""
        v1, v2, v3, v4 = vals
        
        if fmt == "auto":
            # Heuristic for format
            # If v3 (width/x2) > v1 (x1) and v3 is massive, it's likely x2.
            # If v3 is small relative to image width while v1 is large, likely width.
            # But standard safest auto assumption: 
            # If v3 > v1 and v4 > v2 -> XYXY is plausible.
            # XYWH is always plausible mathematically. 
            # We default to XYWH if ambiguous unless it looks explicitly like coordinates (v3 close to v1 not logical for width usually)
            
            # Simple check: if v3 < v1, it HAS to be width (negative coordinate x2 is rare).
            # If v3 > v1, it could be x2 or width.
            
            # Preference: treat as XYXY if values look like coords, XYWH otherwise.
            # Let's trust standard conventions: [x_min, y_min, x_max, y_max]
            if v3 > v1 and v4 > v2:
                fmt = "xyxy"
            else:
                fmt = "xywh"

        if fmt == "xywh":
            return [v1, v2, v1 + v3, v2 + v4]
        elif fmt == "xyxy":
            return [v1, v2, v3, v4]
        elif fmt == "ltrb":
            return [v1, v2, v3, v4]
        
        return [v1, v2, v3, v4] # Fallback

# --- Core Logic: Rendering ---

class Renderer:
    """Draws on PIL images."""
    
    COLORS = [
        (255, 99, 71),   # Tomato
        (30, 144, 255),  # DodgerBlue
        (50, 205, 50),   # LimeGreen
        (255, 215, 0),   # Gold
        (238, 130, 238), # Violet
        (255, 105, 180), # HotPink
        (0, 255, 255),   # Aqua
    ]

    @staticmethod
    def draw(img: Image.Image, items: List[RenderItem], global_fmt: str, global_mode: str) -> Tuple[Image.Image, List[Dict]]:
        draw = ImageDraw.Draw(img, "RGBA")
        try:
            font = ImageFont.load_default()
        except:
            font = None
            
        w, h = img.size
        output_data = []

        for i, item in enumerate(items):
            # Normalize
            res = CoordNormalizer.process(item, w, h, global_fmt, global_mode)
            if not res:
                continue
                
            coords, kind = res
            
            # Prepare Color
            color_rgb = Renderer.COLORS[i % len(Renderer.COLORS)]
            fill_rgba = color_rgb + (60,) # Transparent fill
            outline_rgba = color_rgb + (255,) # Solid outline
            
            # Prepare Metadata output
            meta = {"type": kind, "coords": coords, "label": item.label}
            output_data.append(meta)

            # Draw
            if kind == "bbox":
                x1, y1, x2, y2 = coords
                draw.rectangle((x1, y1, x2, y2), outline=outline_rgba, fill=fill_rgba, width=3)
                if item.label:
                    Renderer._draw_label(draw, x1, y1, item.label, font, color_rgb)
                    
            elif kind == "polygon":
                draw.polygon(coords, outline=outline_rgba, fill=fill_rgba)
                if item.label and len(coords) >= 2:
                    Renderer._draw_label(draw, coords[0], coords[1], item.label, font, color_rgb)
            
            elif kind == "point":
                x, y = coords
                r = 5
                draw.ellipse((x-r, y-r, x+r, y+r), outline=outline_rgba, fill=fill_rgba)
                if item.label:
                    Renderer._draw_label(draw, x, y, item.label, font, color_rgb)
                    
        return img, output_data

    @staticmethod
    def _draw_label(draw, x, y, text, font, color):
        text = str(text)
        # Bounding box for text
        if hasattr(draw, "textbbox"):
            left, top, right, bottom = draw.textbbox((x, y), text, font=font)
            tw, th = right - left, bottom - top
        else:
            tw, th = draw.textsize(text, font=font)
            
        # Draw background
        pad = 4
        # Move label up if space allows, else down (basic bounds check)
        if y - th - pad*2 > 0:
            y_origin = y - th - pad*2
        else:
            y_origin = y
            
        draw.rectangle(
            (x, y_origin, x + tw + pad*2, y_origin + th + pad*2), 
            fill=(0, 0, 0, 180)
        )
        draw.text((x + pad, y_origin + pad), text, fill=(255, 255, 255), font=font)

# --- ComfyUI Node Definition ---

class StructuredOutputRenderer(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="AutoCaptionStructuredOutputRenderer",
            display_name="Render Structured Output (Rewrite)",
            category="autocaption",
            description="Robustly renders bounding boxes, polygons, and points from structured text (JSON/Lists). Supports COCO dicts.",
            inputs=[
                io.Image.Input("IMAGE", tooltip="Image batch"),
                io.String.Input("text", multiline=True, tooltip="JSON string, List of Lists, or Dict"),
                io.Combo.Input("bbox_format", options=BBOX_FORMATS, default="auto", tooltip="Format of bbox coordinates if not specified in keys"),
                io.Combo.Input("coord_mode", options=COORD_MODES, default="auto", tooltip="normalized (0-1) vs absolute (pixels)"),
            ],
            outputs=[
                io.Image.Output("image_out"),
                io.Custom("DATA").Output("data_out")
            ],
            is_input_list=True 
        )

    @classmethod
    def execute(cls, IMAGE, text, bbox_format, coord_mode) -> io.NodeOutput:
        # 1. Standardize Inputs
        # IMAGE comes as list of tensors or single tensor [B,H,W,C]
        # We need a flat list of [H,W,C] tensors to loop over.
        
        # Handle Widget inputs being lists (Comfy behavior)
        bbox_fmt = bbox_format[0] if isinstance(bbox_format, list) else bbox_format
        c_mode = coord_mode[0] if isinstance(coord_mode, list) else coord_mode
        
        # Flatten Images
        # Input 'IMAGE' can be a list of tensors (batch size 1) or a single tensor with batch dim
        all_tensors = []
        if isinstance(IMAGE, list):
            for t in IMAGE:
                all_tensors.extend([t[i] for i in range(t.shape[0])])
        elif hasattr(IMAGE, "shape"):
            all_tensors = [IMAGE[i] for i in range(IMAGE.shape[0])]
        
        # Flatten Texts
        # 'text' can be a list of strings. 
        # We need to broadcast text to images.
        raw_texts = text if isinstance(text, list) else [text]
        
        # Clean Output Containers
        out_tensors = []
        out_data = []

        total_imgs = len(all_tensors)
        if total_imgs == 0:
            return io.NodeOutput([], [])
            
        for idx in range(total_imgs):
            # Broadcast text: use idx, or last available if mismatch
            txt_val = raw_texts[idx] if idx < len(raw_texts) else raw_texts[-1]
            src_tensor = all_tensors[idx]
            
            # A. Parse Data
            items = DataParser.parse(txt_val)
            
            # B. Prepare Image (Tensor -> PIL)
            # Tensor is [H, W, C] float32 0-1
            arr = src_tensor.cpu().numpy()
            arr = np.clip(arr * 255, 0, 255).astype(np.uint8)
            pil_img = Image.fromarray(arr).convert("RGB")
            
            # C. Render
            res_img, meta_data = Renderer.draw(pil_img, items, bbox_fmt, c_mode)
            
            # D. Save Results
            out_data.append(meta_data)
            
            # PIL -> Tensor
            res_arr = np.array(res_img).astype(np.float32) / 255.0
            out_tensors.append(torch.from_numpy(res_arr))

        # Stack outputs back to [B, H, W, C]
        if not out_tensors:
            final_tensor = torch.empty((0, 0, 0, 0))
        else:
            final_tensor = torch.stack(out_tensors)
            
        return io.NodeOutput(final_tensor, out_data)
