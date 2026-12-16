"""Coordinate grounder: predicts raw (x, y) pixel coordinates.

This is the BASELINE. The VLM receives the raw screenshot and a natural
language instruction, and must predict pixel coordinates for the target.
"""

from __future__ import annotations

import logging
from typing import Dict, Any, Optional, List, Tuple
from PIL import Image

from .base_grounder import BaseGrounder
from .coordinate_transform import CoordinateTransformer, PreprocessMetadata

logger = logging.getLogger(__name__)


class CoordinateGrounder(BaseGrounder):
    """Grounder that asks the VLM for pixel coordinates or normalized bounding boxes.

    Prediction format:
        {
            "action": "click" | "type" | "press" | "scroll" | "wait" | "ask_user" | "done" | "fail",
            "x": int, "y": int,
            "value": str (for type),
            "question": str (for ask_user only),
            "reason": str,
        }
    """

    SUPPORTED_ACTIONS = {
        "click", "type", "press", "scroll", "wait",
        "hover", "drag_drop", "upload_file",
        "select_option", "ask_user", "done", "fail"
    }

    def __init__(
        self,
        vlm: Optional[Any] = None,
        viewport_width: int = 1280,
        viewport_height: int = 720,
        max_retries: int = 2,
        preprocess_mode: str = "auto",
        target_model_size: Optional[Tuple[int, int]] = (1280, 1280),
        coord_space: str = "auto",
        device_pixel_ratio: Optional[float] = None,
    ):
        super().__init__(name="coordinate")
        self.vlm = vlm
        self.viewport_width = viewport_width
        self.viewport_height = viewport_height
        self.max_retries = max_retries
        self.target_model_size = target_model_size
        self.device_pixel_ratio = device_pixel_ratio

        # Determine defaults based on attached VLM:
        vlm_name = getattr(self.vlm, "name", "")
        is_lfm = vlm_name in ("lfm3-vl", "lfm3_vl") or "lfm" in str(type(self.vlm)).lower()

        if preprocess_mode == "auto":
            self.preprocess_mode = "letterbox" if is_lfm else "none"
        else:
            self.preprocess_mode = preprocess_mode

        if coord_space == "auto":
            self.coord_space = "normalized_1000" if is_lfm else "pixel"
        else:
            self.coord_space = coord_space

    def ground(
        self,
        screenshot: Image.Image,
        instruction: str,
        dom_elements: Optional[List[Dict[str, Any]]] = None,
        history: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Predict an action and pixel coordinates from a screenshot.

        Executes the full transformation pipeline:
          1. Resize / Letterbox Preprocessing
          2. VLM Inference
          3. Remove Letterbox Padding
          4. Reverse Scaling to Screenshot
          5. Convert to Playwright Viewport Coordinates (DPR)
          6. Boundary Validation
        """
        if self.vlm is None:
            logger.warning("No VLM attached to CoordinateGrounder; returning fail")
            return {
                "action": "fail",
                "reason": "No VLM configured",
                "method": self.name,
            }

        dpr = self.device_pixel_ratio if self.device_pixel_ratio is not None else 1.0
        vp_w = self.viewport_width if self.viewport_width > 0 else screenshot.width
        vp_h = self.viewport_height if self.viewport_height > 0 else screenshot.height
        if self.preprocess_mode == "none":
            vp_w = int(round(screenshot.width / dpr))
            vp_h = int(round(screenshot.height / dpr))

        # Step 1: Preprocessing (Letterbox or Direct Resize)
        fed_image, meta = CoordinateTransformer.preprocess_image(
            screenshot,
            viewport_size=(vp_w, vp_h),
            device_pixel_ratio=dpr,
            target_size=self.target_model_size,
            mode=self.preprocess_mode,
        )

        prompt = self._build_prompt(instruction, history)
        for attempt in range(self.max_retries + 1):
            try:
                raw_response = self.vlm.generate(fed_image, prompt)
                fed_size = getattr(self.vlm, "last_input_size", None) or fed_image.size
                prediction = self._parse_response(raw_response, fed_size)

                if self._validate_prediction(prediction, fed_size):
                    # Step 2: Reverse transformation for spatial actions
                    if prediction.get("action") in ("click", "type", "hover", "drag_drop"):
                        pred_dict = {
                            "success": True,
                            "is_box": "bbox" in prediction,
                            "fed_coords": {
                                "center_x": float(prediction.get("x", 0.0)),
                                "center_y": float(prediction.get("y", 0.0)),
                                "x1": float(prediction.get("bbox", [prediction.get("x", 0.0)] * 4)[0]) if "bbox" in prediction else float(prediction.get("x", 0.0)),
                                "y1": float(prediction.get("bbox", [0, prediction.get("y", 0.0)])[1]) if "bbox" in prediction else float(prediction.get("y", 0.0)),
                                "x2": float(prediction.get("bbox", [0, 0, prediction.get("x", 0.0)])[2]) if "bbox" in prediction else float(prediction.get("x", 0.0)),
                                "y2": float(prediction.get("bbox", [0, 0, 0, prediction.get("y", 0.0)])[3]) if "bbox" in prediction else float(prediction.get("y", 0.0)),
                            }
                        }
                        rev = CoordinateTransformer.reverse_transform(pred_dict, meta)
                        if rev.get("success"):
                            vp_pt = rev["viewport_point"]
                            unclamped = rev["unclamped_viewport"]
                            prediction["x"] = vp_pt[0]
                            prediction["y"] = vp_pt[1]
                            prediction["unclamped_x"] = unclamped[0]
                            prediction["unclamped_y"] = unclamped[1]
                            prediction["within_bounds"] = rev["within_bounds"]
                            prediction["was_clamped"] = rev["was_clamped"]
                            if rev.get("viewport_bbox"):
                                prediction["viewport_bbox"] = rev["viewport_bbox"]

                    prediction["method"] = self.name
                    prediction["meta"] = meta
                    return prediction

                logger.warning(
                    f"Invalid prediction on attempt {attempt + 1}: {prediction}"
                )
            except Exception as e:
                logger.error(f"VLM call failed on attempt {attempt + 1}: {e}")

        return {
            "action": "fail",
            "reason": "Failed to get a valid coordinate prediction after retries",
            "method": self.name,
        }

    def to_action(self, prediction: Dict[str, Any]) -> Dict[str, Any]:
        """Convert a coordinate prediction to an executable action dict."""
        action = {
            "action_type": prediction.get("action", "fail"),
            "x": prediction.get("x"),
            "y": prediction.get("y"),
            "unclamped_x": prediction.get("unclamped_x", prediction.get("x")),
            "unclamped_y": prediction.get("unclamped_y", prediction.get("y")),
            "within_bounds": prediction.get("within_bounds", True),
            "was_clamped": prediction.get("was_clamped", False),
            "viewport_bbox": prediction.get("viewport_bbox"),
            "value": prediction.get("value"),
            "key": prediction.get("key"),
            "target_id": None,
            "target_x": prediction.get("target_x"),
            "target_y": prediction.get("target_y"),
            "selector": prediction.get("selector"),
            "frame_url": prediction.get("frame_url"),
            "frame_name": prediction.get("frame_name"),
            "file_path": prediction.get("file_path"),
            "option": prediction.get("option"),
            "dialog_response": prediction.get("dialog_response"),
            "dialog_text": prediction.get("dialog_text"),
            "question": prediction.get("question"),
            "reason": prediction.get("reason", ""),
            "confidence": prediction.get("confidence"),
            "method": self.name,
            "raw_prediction": prediction,
        }
        return action

    def _build_prompt(
        self, instruction: str, history: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        """Construct the prompt for the VLM."""
        history_text = ""
        if history:
            qa_lines = []
            for h in history:
                ans = h.get("human_answer") or ""
                if not ans and "Answer:" in str(h.get("reason", "")):
                    ans = str(h.get("reason", "")).split("Answer:", 1)[-1].strip()
                if ans:
                    q = h.get("question") or ""
                    qa_lines.append(f"  - User provided: \"{ans}\"" + (f" (for question: \"{q}\")" if q else ""))

            recent = history[-5:]
            recent_lines = []
            for h in recent:
                act = h.get("action", "?")
                step_num = h.get("step", "?")
                if act == "ask_user":
                    ans = h.get("human_answer") or ""
                    if not ans and "Answer:" in str(h.get("reason", "")):
                        ans = str(h.get("reason", "")).split("Answer:", 1)[-1].strip()
                    recent_lines.append(f"  Step {step_num}: ask_user → User answered: \"{ans}\"")
                elif act == "type":
                    recent_lines.append(f"  Step {step_num}: action=type at {h.get('coordinates')} value={h.get('value', '')!r} → {h.get('result', '?')}")
                else:
                    coords = h.get("coordinates")
                    coord_str = f" at {coords}" if coords else ""
                    recent_lines.append(f"  Step {step_num}: action={act}{coord_str} → {h.get('result', '?')}")

            if qa_lines:
                history_text += "\n\nInformation provided by user:\n" + "\n".join(qa_lines)
            if recent_lines:
                history_text += "\n\nRecent actions:\n" + "\n".join(recent_lines)

        coord_guide = (
            "Coordinates: Provide coordinates in normalized [0, 1000] space as [x, y] or bounding box [x1, y1, x2, y2]."
            if self.coord_space == "normalized_1000"
            else f"Coordinates: Provide pixel coordinates (0..{self.viewport_width}, 0..{self.viewport_height})."
        )

        return f"""You are a highly capable web automation agent. Your objective is to achieve the user's goal by navigating and interacting with web pages. You will be given the current URL, the user's goal, and a screenshot of the web page.

Task: {instruction}
Viewport: {self.viewport_width} x {self.viewport_height} pixels.
{coord_guide}{history_text}

        AVAILABLE ACTIONS:
- `{{"action": "click", "x": <int>, "y": <int>}}` or `{{"action": "click", "point": [<int>, <int>]}}` or `{{"action": "click", "box": [<int>, <int>, <int>, <int>]}}`: Click at coordinates.
- `{{"action": "type", "x": <int>, "y": <int>, "value": "<string>"}}`: Type text at coordinates.
- `{{"action": "press", "key": "Enter"}}`: Press a key on the focused element (key is Enter, Tab, or Escape; default Enter). Use this to submit a search/form AFTER typing.
- `{{"action": "scroll"}}`: Scroll the page.
- `{{"action": "hover", "x": <x>, "y": <y>}}`: Reveal a hover menu or tooltip.
- `{{"action": "drag_drop", "x": <source_x>, "y": <source_y>, "target_x": <destination_x>, "target_y": <destination_y>}}`: Drag an item to a destination.
- `{{"action": "upload_file", "selector": "<file input selector>", "file_path": "<authorized path>"}}`: Upload a file. The runtime rejects paths outside --upload-root.
- `{{"action": "select_option", "selector": "<select selector>", "option": "<value or label>"}}`: Choose a native select option.
- `{{"action": "done"}}`: The user's overall goal is successfully completed.
- `{{"action": "ask_user", "question": "<string>"}}`: Stop and ask the human for missing information (no coordinates needed).

SUBMIT RULE: after typing a query into a search box, your next action MUST be `press` (Enter) or a click on a suggestion/search button. NEVER type the same text twice: if the text is already in the box, submit it instead of re-typing.
NAVIGATION RULE: if you click a navigation link, menu item, or tab and the page does not change, it is already active. NEVER click the same menu item or tab again; proceed directly to the next step or content area of your task.
TYPE RULE: type only into a visibly editable input or textarea. Never type a heading, status message, button label, instruction, or text that is already displayed. If the task says start/open/run/download/submit and a matching button is visible, click it.

CRITICAL RULE (FATAL ERROR):
Guessing passwords, user preferences, or making up fake personal data is a FATAL ERROR. If you are on a login screen, checkout page, or face an ambiguous choice and do not have explicit data for a required field in your history, you MUST output the `ask_user` action immediately. NEVER invent data or use placeholders.

PRE-ACTION GROUNDING CHECK (CRITICAL):
Before you output a `click` or `type` action, you must internally verify:
1. Did the user explicitly provide the exact value/option I am about to select?
2. Is there only one logical path forward?
If the answer to either is NO (e.g., there are multiple sizes/colors and the user didn't specify, or a required search field lacks parameters), you are FORBIDDEN from guessing. You MUST output `ask_user`.

### EXAMPLES OF WHEN TO ASK THE USER

Example 1 (Missing Credentials):
- Goal: "Log in to the portal"
- Current State: Username and Password fields are visible.
- Action: `{{"action": "ask_user", "question": "I am at the login screen. Please provide the username and password."}}`

Example 2 (Ambiguous Task):
- Goal: "Choose an item configuration"
- Current State: Several required options are visible and none was supplied.
- Action: `{{"action": "ask_user", "question": "Which required option should I select?"}}`

Example 3 (Ambiguous Search/Form):
- Goal: "Complete the requested search."
- Current State: The form requires a value not supplied by the user.
- Action: `{{"action": "ask_user", "question": "What value should I use for the required field?"}}`

Output ONLY a single JSON object representing your next action."""

    def _parse_response(
        self, response: str, image_size: Optional[Tuple[int, int]] = None
    ) -> Dict[str, Any]:
        """Parse VLM response: JSON first, Qwen <points> fallback, and CoordinateTransformer."""
        from .grounding_utils import parse_vlm_json, parse_qwen_points

        pred: Optional[Dict[str, Any]] = None
        try:
            pred = parse_vlm_json(response)
        except Exception:
            pass

        if pred is None and image_size is not None:
            pred = parse_qwen_points(response, image_size)
            if pred is not None:
                logger.info("Parsed Qwen-native <points> format")

        if pred is None:
            # Fallback to transformer parsing
            ct_res = CoordinateTransformer.parse_prediction(response, image_size or (1000, 1000))
            if ct_res.get("success"):
                fc = ct_res["fed_coords"]
                pred = {
                    "action": "click",
                    "x": fc["center_x"],
                    "y": fc["center_y"],
                    "is_box": ct_res.get("is_box", False),
                    "bbox": [fc["x1"], fc["y1"], fc["x2"], fc["y2"]],
                    "scale_space": ct_res.get("scale_space"),
                }

        if pred is None:
            raise ValueError(f"Could not parse VLM response: {response[:200]}")

        # Check if coordinates in pred need normalized [0, 1000] to image_size scaling
        if image_size is not None and ("x" in pred or "y" in pred):
            px, py = pred.get("x"), pred.get("y")
            img_w, img_h = image_size
            if isinstance(px, (int, float)) and isinstance(py, (int, float)):
                # Decide if coordinate scaling is required
                scale_needed = False
                if pred.get("scale_space") == "normalized_1000":
                    scale_needed = True
                elif self.coord_space == "normalized_1000" and not pred.get("_scaled"):
                    scale_needed = True

                if scale_needed:
                    pred["x"] = (px / 1000.0) * img_w
                    pred["y"] = (py / 1000.0) * img_h
                    pred["_scaled"] = True
                    if "bbox" in pred and isinstance(pred["bbox"], list) and len(pred["bbox"]) == 4:
                        b = pred["bbox"]
                        pred["bbox"] = [
                            (b[0] / 1000.0) * img_w,
                            (b[1] / 1000.0) * img_h,
                            (b[2] / 1000.0) * img_w,
                            (b[3] / 1000.0) * img_h,
                        ]

        return pred

    def _validate_prediction(
        self, prediction: Dict[str, Any], image_size: Tuple[int, int],
    ) -> bool:
        """Validate that a prediction has the right structure and coordinates in range."""
        action = prediction.get("action")
        if action not in self.SUPPORTED_ACTIONS:
            return False
        if action == "ask_user":
            q = prediction.get("question")
            return isinstance(q, str) and bool(q.strip())
        if action in ("click", "type", "hover", "drag_drop"):
            x = prediction.get("x")
            y = prediction.get("y")
            if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
                return False
            img_w, img_h = image_size
            if not (0 <= x <= img_w and 0 <= y <= img_h):
                return False
        if action == "type" and "value" not in prediction:
            return False
        if action == "drag_drop":
            tx, ty = prediction.get("target_x"), prediction.get("target_y")
            if not isinstance(tx, (int, float)) or not isinstance(ty, (int, float)):
                return False
        if action == "upload_file" and not prediction.get("file_path"):
            return False
        if action == "select_option" and not prediction.get("option"):
            return False
        return True
