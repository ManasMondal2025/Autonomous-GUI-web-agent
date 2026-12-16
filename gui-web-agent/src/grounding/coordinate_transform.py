"""Coordinate transformation and visual grounding pipeline.

Implements the complete transformation pipeline:
Original Screenshot
       ↓
Resize / Letterbox Preprocessing
       ↓
LFM3-VL-2B
       ↓
Predicted Coordinates
       ↓
Remove Letterbox Padding
       ↓
Reverse Resize / Scaling
       ↓
Convert to Playwright Viewport Coordinates
       ↓
Validate Coordinate Bounds
       ↓
Execute Interaction
       ↓
Verify Expected Target Interaction
"""

from __future__ import annotations

import math
import re
import json
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union
from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class PreprocessMetadata:
    """Stores full geometric parameters of the image transformation pipeline."""
    original_size: Tuple[int, int]          # (W_ss, H_ss) in screenshot pixels
    viewport_size: Tuple[int, int]          # (W_vp, H_vp) in Playwright CSS pixels
    device_pixel_ratio: float = 1.0         # DPR = W_ss / W_vp
    target_model_size: Tuple[int, int] = (1280, 1280) # Model canvas size
    scaled_size: Tuple[int, int] = (1280, 720) # Resized image before padding
    scale_x: float = 1.0                    # W_scaled / W_ss
    scale_y: float = 1.0                    # H_scaled / H_ss
    pad_left: int = 0                       # Horizontal letterbox padding
    pad_top: int = 0                        # Vertical letterbox padding
    pad_right: int = 0
    pad_bottom: int = 0
    is_letterboxed: bool = False            # True if letterbox padding was applied
    mode: str = "letterbox"                 # "letterbox" | "direct_resize" | "none"


class CoordinateTransformer:
    """Handles end-to-end transformation between Playwright viewports, screenshots,

    letterboxed model inputs, and model coordinate spaces.
    """

    @staticmethod
    def preprocess_image(
        image: Image.Image,
        viewport_size: Optional[Tuple[int, int]] = None,
        device_pixel_ratio: float = 1.0,
        target_size: Optional[Tuple[int, int]] = None,
        mode: str = "letterbox",
        background_color: Tuple[int, int, int] = (0, 0, 0),
    ) -> Tuple[Image.Image, PreprocessMetadata]:
        """Preprocesses a screenshot for model inference.

        Supports:
          - mode="letterbox": Scale image uniformly to fit inside target_size and pad.
          - mode="direct_resize": Scale image uniformly preserving aspect ratio, no padding.
          - mode="none": Passthrough without modification.
        """
        orig_w, orig_h = image.size
        dpr = float(device_pixel_ratio) if device_pixel_ratio > 0 else 1.0

        if viewport_size is None:
            vp_w = max(1, int(round(orig_w / dpr)))
            vp_h = max(1, int(round(orig_h / dpr)))
            viewport_size = (vp_w, vp_h)
        else:
            vp_w, vp_h = viewport_size

        if mode == "none" or target_size is None:
            meta = PreprocessMetadata(
                original_size=(orig_w, orig_h),
                viewport_size=(vp_w, vp_h),
                device_pixel_ratio=dpr,
                target_model_size=(orig_w, orig_h),
                scaled_size=(orig_w, orig_h),
                scale_x=1.0,
                scale_y=1.0,
                pad_left=0,
                pad_top=0,
                pad_right=0,
                pad_bottom=0,
                is_letterboxed=False,
                mode="none",
            )
            return image.copy(), meta

        tgt_w, tgt_h = target_size

        if mode == "letterbox":
            # Uniform scale to fit strictly inside target box
            scale = min(tgt_w / orig_w, tgt_h / orig_h)
            scaled_w = max(1, int(round(orig_w * scale)))
            scaled_h = max(1, int(round(orig_h * scale)))

            resized_img = image.resize((scaled_w, scaled_h), Image.Resampling.LANCZOS)

            pad_left = (tgt_w - scaled_w) // 2
            pad_top = (tgt_h - scaled_h) // 2
            pad_right = tgt_w - scaled_w - pad_left
            pad_bottom = tgt_h - scaled_h - pad_top

            canvas = Image.new("RGB", (tgt_w, tgt_h), background_color)
            canvas.paste(resized_img, (pad_left, pad_top))

            meta = PreprocessMetadata(
                original_size=(orig_w, orig_h),
                viewport_size=(vp_w, vp_h),
                device_pixel_ratio=dpr,
                target_model_size=(tgt_w, tgt_h),
                scaled_size=(scaled_w, scaled_h),
                scale_x=scale,
                scale_y=scale,
                pad_left=pad_left,
                pad_top=pad_top,
                pad_right=pad_right,
                pad_bottom=pad_bottom,
                is_letterboxed=(pad_left > 0 or pad_top > 0 or pad_right > 0 or pad_bottom > 0),
                mode="letterbox",
            )
            return canvas, meta

        elif mode == "direct_resize":
            # Scale preserving aspect ratio up to max dimension tgt_w
            max_side = max(tgt_w, tgt_h)
            if max(orig_w, orig_h) > max_side:
                scale = max_side / max(orig_w, orig_h)
                scaled_w = max(1, int(round(orig_w * scale)))
                scaled_h = max(1, int(round(orig_h * scale)))
                resized_img = image.resize((scaled_w, scaled_h), Image.Resampling.LANCZOS)
            else:
                scale = 1.0
                scaled_w, scaled_h = orig_w, orig_h
                resized_img = image.copy()

            meta = PreprocessMetadata(
                original_size=(orig_w, orig_h),
                viewport_size=(vp_w, vp_h),
                device_pixel_ratio=dpr,
                target_model_size=(scaled_w, scaled_h),
                scaled_size=(scaled_w, scaled_h),
                scale_x=scale,
                scale_y=scale,
                pad_left=0,
                pad_top=0,
                pad_right=0,
                pad_bottom=0,
                is_letterboxed=False,
                mode="direct_resize",
            )
            return resized_img, meta

        else:
            raise ValueError(f"Unknown preprocessing mode: {mode}")

    @staticmethod
    def parse_prediction(
        raw_output: Union[str, Dict[str, Any]],
        fed_image_size: Tuple[int, int],
    ) -> Dict[str, Any]:
        """Extracts coordinate predictions from raw model output text or dictionary.

        Detects:
          - Points: {"point": [x, y]} or {"x": x, "y": y}
          - Bounding boxes: {"box": [x1, y1, x2, y2]} or {"x": [x1, y1, x2, y2]}
          - Qwen tags: <points x1=... y1=...>
          - Text fallbacks: [x, y] or {"x": ...}
        Normalizes coordinate space to fed_image_size pixels.
        """
        fed_w, fed_h = fed_image_size

        parsed_dict: Optional[Dict[str, Any]] = None
        if isinstance(raw_output, dict):
            parsed_dict = raw_output
        elif isinstance(raw_output, str):
            text = raw_output.strip()

            # 1. Try JSON block
            json_match = re.search(r"\{[^{}]*\}", text)
            if json_match:
                try:
                    parsed_dict = json.loads(json_match.group(0))
                except Exception:
                    pass

            # 2. Try fenced JSON
            if parsed_dict is None:
                fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
                if fence_match:
                    try:
                        parsed_dict = json.loads(fence_match.group(1))
                    except Exception:
                        pass

            # 3. Try Qwen <points> format
            if parsed_dict is None:
                qwen_match = re.search(
                    r"<points[^>]*x1?\s*=\s*\"?(\d+(?:\.\d+)?)\"?[^>]*y1?\s*=\s*\"?(\d+(?:\.\d+)?)\"?",
                    text,
                    re.IGNORECASE,
                )
                if qwen_match:
                    nx = float(qwen_match.group(1))
                    ny = float(qwen_match.group(2))
                    parsed_dict = {"point": [nx, ny], "space": "qwen_points"}

            # 4. Fallback: look for 4 numbers (box) or 2 numbers (point)
            if parsed_dict is None:
                all_nums = [float(n) for n in re.findall(r"\b\d+(?:\.\d+)?\b", text)]
                if len(all_nums) >= 4:
                    parsed_dict = {"box": all_nums[:4]}
                elif len(all_nums) >= 2:
                    parsed_dict = {"point": all_nums[:2]}

        if parsed_dict is None:
            return {
                "success": False,
                "error": f"Failed to parse coordinates from raw output: {str(raw_output)[:150]}",
                "raw": raw_output,
            }

        # Analyze parsed structure to extract raw coordinates
        raw_x1: Optional[float] = None
        raw_y1: Optional[float] = None
        raw_x2: Optional[float] = None
        raw_y2: Optional[float] = None
        is_box = False

        # Case A: Bounding box in 'box', 'bbox', 'box_2d', or 4-element 'x' / 'coordinates'
        box_candidates = [
            parsed_dict.get("box"),
            parsed_dict.get("bbox"),
            parsed_dict.get("box_2d"),
            parsed_dict.get("coordinates"),
            parsed_dict.get("x") if isinstance(parsed_dict.get("x"), (list, tuple)) and len(parsed_dict["x"]) == 4 else None,
        ]
        for cand in box_candidates:
            if isinstance(cand, (list, tuple)) and len(cand) >= 4:
                try:
                    raw_x1, raw_y1, raw_x2, raw_y2 = [float(v) for v in cand[:4]]
                    is_box = True
                    break
                except (ValueError, TypeError):
                    pass

        # Case B: Top-left with width and height
        if not is_box and "x" in parsed_dict and "y" in parsed_dict and ("width" in parsed_dict or "height" in parsed_dict):
            try:
                rx = float(parsed_dict["x"] if not isinstance(parsed_dict["x"], list) else parsed_dict["x"][0])
                ry = float(parsed_dict["y"] if not isinstance(parsed_dict["y"], list) else parsed_dict["y"][0])
                rw = float(parsed_dict.get("width", 0))
                rh = float(parsed_dict.get("height", 0))
                raw_x1, raw_y1 = rx, ry
                raw_x2, raw_y2 = rx + rw, ry + rh
                is_box = True
            except (ValueError, TypeError):
                pass

        # Case C: Single Point
        if not is_box:
            point_candidates = [
                parsed_dict.get("point"),
                parsed_dict.get("center"),
                parsed_dict.get("coords"),
            ]
            for cand in point_candidates:
                if isinstance(cand, (list, tuple)) and len(cand) >= 2:
                    try:
                        raw_x1, raw_y1 = float(cand[0]), float(cand[1])
                        break
                    except (ValueError, TypeError):
                        pass

            if raw_x1 is None:
                # Direct 'x' and 'y' fields
                px = parsed_dict.get("x")
                py = parsed_dict.get("y")
                if isinstance(px, (list, tuple)) and len(px) == 1:
                    px = px[0]
                if isinstance(py, (list, tuple)) and len(py) == 1:
                    py = py[0]
                try:
                    if px is not None and py is not None:
                        raw_x1 = float(px)
                        raw_y1 = float(py)
                except (ValueError, TypeError):
                    pass

        if raw_x1 is None or raw_y1 is None:
            return {
                "success": False,
                "error": f"No valid point or box found in parsed dictionary: {parsed_dict}",
                "raw_parsed": parsed_dict,
            }

        # Determine coordinate space:
        # LFM3-VL standard output is normalized to [0, 1000] space.
        # Alternatively, if maximum coordinate is <= 1.0 (and > 0), it is [0, 1] normalized.
        # Otherwise, if coordinates exceed 1000 or fed_image size was already in pixel scale, determine mapping.
        all_coords = [raw_x1, raw_y1] + ([raw_x2, raw_y2] if is_box else [])
        max_coord = max(all_coords)

        # Check if output is in [0, 1] space
        if max_coord <= 1.0 and max_coord > 0:
            scale_space = "normalized_1"
            x1_fed = raw_x1 * fed_w
            y1_fed = raw_y1 * fed_h
            if is_box and raw_x2 is not None and raw_y2 is not None:
                x2_fed = raw_x2 * fed_w
                y2_fed = raw_y2 * fed_h
            else:
                x2_fed, y2_fed = x1_fed, y1_fed
        # Check if output is in [0, 1000] space
        # LFM3-VL uses 0..1000 normalization for grounding
        elif max_coord <= 1000.0:
            scale_space = "normalized_1000"
            x1_fed = (raw_x1 / 1000.0) * fed_w
            y1_fed = (raw_y1 / 1000.0) * fed_h
            if is_box and raw_x2 is not None and raw_y2 is not None:
                x2_fed = (raw_x2 / 1000.0) * fed_w
                y2_fed = (raw_y2 / 1000.0) * fed_h
            else:
                x2_fed, y2_fed = x1_fed, y1_fed
        else:
            # Already in fed image pixel space
            scale_space = "pixel"
            x1_fed = raw_x1
            y1_fed = raw_y1
            x2_fed = raw_x2 if raw_x2 is not None else x1_fed
            y2_fed = raw_y2 if raw_y2 is not None else y1_fed

        if is_box:
            center_x_fed = (x1_fed + x2_fed) / 2.0
            center_y_fed = (y1_fed + y2_fed) / 2.0
        else:
            center_x_fed = x1_fed
            center_y_fed = y1_fed

        return {
            "success": True,
            "is_box": is_box,
            "scale_space": scale_space,
            "raw_coords": {
                "x1": raw_x1,
                "y1": raw_y1,
                "x2": raw_x2,
                "y2": raw_y2,
            },
            "fed_coords": {
                "center_x": center_x_fed,
                "center_y": center_y_fed,
                "x1": x1_fed,
                "y1": y1_fed,
                "x2": x2_fed,
                "y2": y2_fed,
            },
            "raw_output": raw_output,
        }

    @staticmethod
    def reverse_transform(
        pred_dict: Dict[str, Any],
        meta: PreprocessMetadata,
    ) -> Dict[str, Any]:
        """Applies the reverse geometric transformation from fed model coordinates

        back to Playwright viewport CSS coordinates:
          1. Remove Letterbox Padding
          2. Reverse Resize / Scaling
          3. Convert Screenshot Pixels to Playwright Viewport Coordinates (DPR)
        """
        if not pred_dict.get("success"):
            return {
                "success": False,
                "error": pred_dict.get("error", "Prediction failed before transform"),
            }

        fed = pred_dict["fed_coords"]
        x_fed = fed["center_x"]
        y_fed = fed["center_y"]

        # Step 1: Remove letterbox padding
        x_unpad = x_fed - meta.pad_left
        y_unpad = y_fed - meta.pad_top

        # Step 2: Reverse resize / scaling to screenshot pixels
        scale_x = meta.scale_x if meta.scale_x > 0 else 1.0
        scale_y = meta.scale_y if meta.scale_y > 0 else 1.0
        x_ss = x_unpad / scale_x
        y_ss = y_unpad / scale_y

        # Step 3: Convert screenshot pixels to Playwright viewport coordinates
        dpr = meta.device_pixel_ratio if meta.device_pixel_ratio > 0 else 1.0
        x_vp = x_ss / dpr
        y_vp = y_ss / dpr

        # Handle bounding box corners if available
        bbox_vp = None
        if pred_dict.get("is_box"):
            x1_unpad = fed["x1"] - meta.pad_left
            y1_unpad = fed["y1"] - meta.pad_top
            x2_unpad = fed["x2"] - meta.pad_left
            y2_unpad = fed["y2"] - meta.pad_top

            x1_vp = (x1_unpad / scale_x) / dpr
            y1_vp = (y1_unpad / scale_y) / dpr
            x2_vp = (x2_unpad / scale_x) / dpr
            y2_vp = (y2_unpad / scale_y) / dpr

            min_x, max_x = min(x1_vp, x2_vp), max(x1_vp, x2_vp)
            min_y, max_y = min(y1_vp, y2_vp), max(y1_vp, y2_vp)
            bbox_vp = {
                "x": min_x,
                "y": min_y,
                "width": max_x - min_x,
                "height": max_y - min_y,
            }

        # Step 4: Validate bounds against Playwright viewport
        vp_w, vp_h = meta.viewport_size
        within_bounds = (0.0 <= x_vp < vp_w) and (0.0 <= y_vp < vp_h)

        # Clamping for safe browser execution (Note: Clamping is flagged!)
        x_clamped = max(0.0, min(float(vp_w - 1), x_vp))
        y_clamped = max(0.0, min(float(vp_h - 1), y_vp))
        was_clamped = (x_clamped != x_vp) or (y_clamped != y_vp)

        return {
            "success": True,
            "raw_prediction": pred_dict,
            "unclamped_viewport": (round(x_vp, 2), round(y_vp, 2)),
            "viewport_point": (round(x_clamped, 2), round(y_clamped, 2)),
            "viewport_bbox": bbox_vp,
            "within_bounds": within_bounds,
            "was_clamped": was_clamped,
            "screenshot_point": (round(x_ss, 2), round(y_ss, 2)),
            "metadata": meta,
        }

    @staticmethod
    def forward_transform(
        x_vp: float,
        y_vp: float,
        meta: PreprocessMetadata,
    ) -> Tuple[float, float]:
        """Maps a Playwright viewport coordinate forward into the fed image space.

        Used for project ground truth points into model space for validation.
        """
        # Viewport -> Screenshot
        x_ss = x_vp * meta.device_pixel_ratio
        y_ss = y_vp * meta.device_pixel_ratio

        # Screenshot -> Scaled
        x_scaled = x_ss * meta.scale_x
        y_scaled = y_ss * meta.scale_y

        # Scaled -> Fed (Letterbox pad)
        x_fed = x_scaled + meta.pad_left
        y_fed = y_scaled + meta.pad_top

        return (x_fed, y_fed)

    @staticmethod
    def compute_accuracy_metrics(
        pred_vp: Tuple[float, float],
        gt_vp: Tuple[float, float],
        viewport_size: Tuple[int, int],
        target_bbox: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """Calculates distance errors, threshold achievements, and target hit validation."""
        px, py = pred_vp
        gx, gy = gt_vp
        vw, vh = viewport_size

        euclidean_err = math.sqrt((px - gx) ** 2 + (py - gy) ** 2)
        diag = math.sqrt(vw ** 2 + vh ** 2)
        normalized_err = euclidean_err / diag if diag > 0 else 0.0

        hit_target = False
        if target_bbox is not None:
            bx = target_bbox.get("x", 0)
            by = target_bbox.get("y", 0)
            bw = target_bbox.get("width", 0)
            bh = target_bbox.get("height", 0)
            hit_target = (bx <= px <= bx + bw) and (by <= py <= by + bh)

        return {
            "euclidean_error_px": round(euclidean_err, 2),
            "normalized_error": round(normalized_err, 4),
            "within_10px": euclidean_err <= 10.0,
            "within_20px": euclidean_err <= 20.0,
            "within_30px": euclidean_err <= 30.0,
            "within_50px": euclidean_err <= 50.0,
            "hit_target_box": hit_target,
        }

