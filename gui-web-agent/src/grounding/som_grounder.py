"""SoM grounder: predicts a marker_id referencing a pre-annotated DOM element.

This is the PROPOSED method. The VLM receives a screenshot with numbered
markers overlaid on each interactive element, and only has to output a
discrete marker ID — not continuous coordinates.

The grounder also receives the structured DOM list, so it can:
    - Resolve marker_id → element_id → bbox
    - Compute click coordinates from the bbox center
    - (Optional) Pass DOM text/role hints to the VLM in the prompt
"""

import logging
import re
from typing import Dict, Any, Optional, List
from PIL import Image

from .base_grounder import BaseGrounder
from .som_overlay import SoMOverlay, get_click_coordinates

logger = logging.getLogger(__name__)


class SoMGrounder(BaseGrounder):
    """Grounder using Set-of-Mark visual prompting.

    Prediction format:
        {
            "action": "click" | "type" | "press" | "scroll" | "wait" | "ask_user" | "done" | "fail",
            "target_id": int,
            "value": str (for type),
            "question": str (for ask_user only),
            "reason": str,
        }

    The grounder is responsible:
        1. Drawing the SoM overlay on the screenshot
        2. Asking the VLM for a marker_id
        3. Looking up the DOM element and computing click coordinates
    """

    SUPPORTED_ACTIONS = {"click", "type", "press", "scroll", "wait",
                         "hover", "upload_file", "select_option",
                         "ask_user", "done", "fail"}

    def __init__(
        self,
        vlm: Optional[Any] = None,
        viewport_width: int = 1280,
        viewport_height: int = 720,
        max_retries: int = 2,
        include_dom_in_prompt: bool = True,
        marker_size: int = 18,
    ):
        super().__init__(name="som")
        self.vlm = vlm
        self.viewport_width = viewport_width
        self.viewport_height = viewport_height
        self.max_retries = max_retries
        self.include_dom_in_prompt = include_dom_in_prompt
        self.overlay_module = SoMOverlay(marker_size=marker_size)
        self._last_mapping: Optional[Dict[str, Dict[str, Any]]] = None
        self._last_annotated: Optional[Image.Image] = None

    @property
    def last_mapping(self) -> Optional[Dict[str, Dict[str, Any]]]:
        return self._last_mapping

    @property
    def last_annotated_screenshot(self) -> Optional[Image.Image]:
        return self._last_annotated

    def ground(
        self,
        screenshot: Image.Image,
        instruction: str,
        dom_elements: Optional[List[Dict[str, Any]]] = None,
        history: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Overlay markers, ask the VLM for an ID, resolve to coordinates."""
        if dom_elements is None:
            dom_elements = []

        annotated, mapping = self.overlay_module.overlay(screenshot, dom_elements)
        self._last_mapping = mapping
        self._last_annotated = annotated

        if not mapping:
            return {
                "action": "fail",
                "reason": "No interactive elements available to ground on",
                "method": self.name,
            }

        if self.vlm is None:
            return {
                "action": "fail",
                "reason": "No VLM configured",
                "method": self.name,
                "available_markers": list(mapping.keys()),
            }

        stale = self._stale_markers(mapping, history)
        dropdown_triggers = self._dropdown_trigger_markers(mapping, history)
        if stale:
            logger.info("[SOM] stale markers (clicked, no effect): %s",
                        sorted(stale, key=int))
        if dropdown_triggers:
            logger.info("[SOM] dropdown open trigger markers (do not re-click): %s",
                        sorted(dropdown_triggers, key=int))
        prompt = self._build_prompt(
            instruction, mapping, history,
            stale=stale, dropdown_triggers=dropdown_triggers,
        )
        desired_words = self._desired_target_words(instruction)
        any_target_match = any(
            self._marker_target_overlap(info, desired_words) > 0
            for info in mapping.values()) if desired_words else True
        if desired_words and not any_target_match:
            # The planner named a concrete control that is not in the current
            # viewport. Clicking an unrelated marker is worse than making a
            # bounded search move; let the controller execute/verify a scroll
            # and re-observe before grounding the intended action again.
            return {"action": "scroll", "reason":
                    "planned target is not visible in current markers",
                    "method": self.name, "mapping": mapping}

        # Ambiguous Target Resolution: Check for contextual/ordinal disambiguation
        if dom_elements:
            try:
                from .ambiguous_target_resolver import AmbiguousTargetResolver
                resolver = AmbiguousTargetResolver(vlm=self.vlm)
                res = resolver.resolve(instruction, dom_elements, screenshot=screenshot)
                if res.status in ("UNIQUE_MATCH", "RESOLVED_DOM", "RESOLVED_VISUAL") and res.selected_candidate:
                    target_mid = None
                    for mid, minfo in mapping.items():
                        if str(minfo.get("element_id")) == str(res.selected_candidate.element_id):
                            target_mid = mid
                            break
                        c = minfo.get("center")
                        sc = res.selected_candidate.center
                        if c and sc and abs(c[0] - sc[0]) < 5.0 and abs(c[1] - sc[1]) < 5.0:
                            target_mid = mid
                            break
                    if target_mid is not None and str(target_mid) not in stale and str(target_mid) not in dropdown_triggers:
                        logger.info("[SOM] AmbiguousTargetResolver resolved to marker [%s] (%s): %s",
                                    target_mid, res.evidence_type, res.reasoning)
                        act_type = "click"
                        if re.search(r"\b(type|enter|fill)\b", instruction.lower()):
                            act_type = "type"
                        val = None
                        val_m = re.search(r"['\"]([^'\"]+)['\"]", instruction)
                        if val_m:
                            val = val_m.group(1)
                        return {
                            "action": act_type,
                            "target_id": int(target_mid),
                            "value": val,
                            "reason": res.reasoning,
                            "confidence": res.confidence,
                            "method": self.name,
                            "annotated_screenshot": annotated,
                            "mapping": mapping,
                        }
                elif res.status == "NEEDS_CLARIFICATION":
                    logger.info("[SOM] AmbiguousTargetResolver requested clarification: %s", res.reasoning)
                    return {
                        "action": "ask_user",
                        "question": res.clarification_question,
                        "reason": res.reasoning,
                        "confidence": res.confidence,
                        "method": self.name,
                        "mapping": mapping,
                    }
            except Exception as e:
                logger.debug("[SOM] AmbiguousTargetResolver skipped: %s", e)

        fallback = None
        for attempt in range(self.max_retries + 1):
            try:
                raw_response = self.vlm.generate(annotated, prompt)
                prediction = self._parse_response(raw_response)
                tid = prediction.get("target_id")
                selected = mapping.get(str(tid), {}) if tid is not None else {}
                if (prediction.get("action") == "click"
                        and str(selected.get("tag") or "").lower() == "canvas"
                        and (not isinstance(prediction.get("x"), (int, float))
                             or not isinstance(prediction.get("y"),
                                               (int, float)))):
                    # Marker selection correctly identified the canvas, but
                    # a marker cannot identify an object drawn *inside* it.
                    # Escalate this one action to the raw coordinate visual
                    # grounder using the same real VLM and screenshot.
                    from .coordinate_grounder import CoordinateGrounder
                    coordinate = CoordinateGrounder(
                        vlm=self.vlm,
                        viewport_width=screenshot.width,
                        viewport_height=screenshot.height,
                        max_retries=self.max_retries,
                    ).ground(screenshot, instruction, dom_elements, history)
                    if coordinate.get("action") != "fail":
                        coordinate["method"] = "som_canvas_coordinate"
                        coordinate["canvas_target_id"] = tid
                        # The coordinate action must click the visual point,
                        # not the DOM canvas selector (Playwright's selector
                        # click would silently replace it with the element
                        # centre). Some small models echo the prior marker ID
                        # even though the coordinate prompt does not request
                        # one, so remove all DOM-anchor fields here.
                        coordinate.pop("target_id", None)
                        coordinate.pop("selector", None)
                        return coordinate
                if self._validate_prediction(prediction, mapping):
                    if (desired_words and any_target_match and
                            prediction.get("action") == "scroll"):
                        prompt += (
                            "\n\nThe requested control is already visible "
                            "among the markers. Do not scroll. Select the "
                            "visible marker whose label best matches every "
                            "requested target word.")
                        continue
                    if desired_words and tid is not None and \
                            prediction.get("action") in ("click", "type") and \
                            self._marker_target_overlap(
                                mapping.get(str(tid), {}), desired_words) <= 0:
                        prompt += ("\n\nThe selected marker does not match the "
                                   "requested target words. Choose the marker "
                                   "whose label/role matches the target, or "
                                   "scroll if it is not visible.")
                        continue
                    prediction["method"] = self.name
                    prediction["annotated_screenshot"] = annotated
                    prediction["mapping"] = mapping
                    if (prediction.get("action") == "click"
                            and tid is not None and str(tid) in stale):
                        # Already-active element: reject and re-ask once more.
                        fallback = fallback or prediction
                        logger.warning(
                            "[SOM] rejected stale marker %s on attempt %d",
                            tid, attempt + 1)
                        prompt += (
                            f"\n\nYour previous answer clicked marker [{tid}], "
                            "which was ALREADY clicked and had NO effect (it is "
                            "already active/open). That is FORBIDDEN. Pick a "
                            "DIFFERENT marker for the NEXT step of the task.")
                        continue
                    if (prediction.get("action") == "click"
                            and tid is not None and str(tid) in dropdown_triggers):
                        # Trigger button that just opened the dropdown: re-clicking closes it.
                        fallback = fallback or prediction
                        logger.warning(
                            "[SOM] rejected clicking dropdown trigger %s (would close open menu) on attempt %d",
                            tid, attempt + 1)
                        prompt += (
                            f"\n\nYour previous answer clicked marker [{tid}], "
                            "which is the TRIGGER BUTTON that just opened the dropdown menu. "
                            "Clicking it again will CLOSE the menu! That is FORBIDDEN. "
                            "Pick one of the NEW items INSIDE the open dropdown menu instead.")
                        continue
                    return prediction
                logger.warning(
                    f"Invalid SoM prediction on attempt {attempt + 1}: {prediction}"
                )
            except Exception as e:
                logger.error(f"VLM call failed on attempt {attempt + 1}: {e}")
        if fallback is not None:
            return fallback

        return {
            "action": "fail",
            "reason": "Failed to get a valid SoM prediction after retries",
            "method": self.name,
            "available_markers": list(mapping.keys()),
        }

    @staticmethod
    def _desired_target_words(instruction: str) -> set:
        raw = str(instruction).strip().lower()
        if not re.match(r"^(click|type)\b", raw):
            return set()
        words = set(re.findall(r"[a-z0-9]+", raw))
        return words - {"click", "type", "in", "into", "on", "the", "a",
                        "an", "button", "field", "input", "select", "open",
                        "please", "visible", "first", "element", "test"}

    @staticmethod
    def _marker_target_overlap(info: Dict[str, Any], desired: set) -> int:
        if not desired:
            return 0
        text = " ".join(str(info.get(k, "") or "") for k in
                        ("text", "aria_label", "placeholder", "tag", "role",
                         "type"))
        words = set(re.findall(r"[a-z0-9]+", text.lower()))
        return len(desired & words)

    def to_action(self, prediction: Dict[str, Any]) -> Dict[str, Any]:
        """Resolve a marker_id prediction to click coordinates + action dict."""
        action_type = prediction.get("action", "fail")
        target_id = prediction.get("target_id")
        if prediction.get("method") == "som_canvas_coordinate":
            target_id = None

        x, y = prediction.get("x"), prediction.get("y")
        resolved_element = None

        if action_type in ("click", "type", "hover", "upload_file",
                           "select_option") and target_id is not None:
            mapping = prediction.get("mapping") or self._last_mapping
            if mapping and str(target_id) in mapping:
                info = mapping[str(target_id)]
                x, y = info["center"]
                if str(info.get("tag") or "").lower() == "canvas":
                    # A canvas is one DOM node but can contain many visual
                    # controls.  For it alone, accept a VLM-selected point
                    # inside the canvas instead of blindly clicking its
                    # centre.
                    px, py = prediction.get("x"), prediction.get("y")
                    if isinstance(px, (int, float)) and \
                            isinstance(py, (int, float)):
                        x, y = float(px), float(py)
                resolved_element = {
                    "element_id": info.get("element_id"),
                    "tag": info.get("tag"),
                    "text": info.get("text"),
                    "bbox": info.get("bbox"),
                    "selector": info.get("selector"),
                    "frame_url": info.get("frame_url"),
                    "frame_name": info.get("frame_name"),
                    "page_id": info.get("page_id"),
                }
            else:
                logger.error(
                    f"target_id {target_id} not found in mapping (available: "
                    f"{list((prediction.get('mapping') or {}).keys())[:5]}...)"
                )
                return {
                    "action_type": "fail",
                    "x": None, "y": None,
                    "value": prediction.get("value"),
                    "target_id": target_id,
                    "reason": f"Marker ID {target_id} not in current mapping",
                    "confidence": prediction.get("confidence"),
                    "method": self.name,
                    "raw_prediction": prediction,
                }

        return {
            "action_type": action_type,
            "x": x,
            "y": y,
            "value": prediction.get("value"),
            "key": prediction.get("key"),
            "target_id": target_id,
            "selector": (resolved_element or {}).get("selector"),
            "frame_url": (resolved_element or {}).get("frame_url"),
            "frame_name": (resolved_element or {}).get("frame_name"),
            "page_id": (resolved_element or {}).get("page_id"),
            "file_path": prediction.get("file_path"),
            "option": prediction.get("option"),
            "dialog_response": prediction.get("dialog_response"),
            "dialog_text": prediction.get("dialog_text"),
            "question": prediction.get("question"),
            "resolved_element": resolved_element,
            "reason": prediction.get("reason", ""),
            "confidence": prediction.get("confidence"),
            "method": prediction.get("method", self.name),
            "raw_prediction": prediction,
        }

    @staticmethod
    def _stale_markers(
        mapping: Dict[str, Dict[str, Any]],
        history: Optional[List[Dict[str, Any]]],
        tol: float = 6.0,
    ) -> Dict[str, str]:
        """Markers whose previous click produced no page change.

        Matched by click coordinates (robust to marker renumbering).
        Any later successful click clears ALL dead markers because the
        page state has changed — elements shift positions, so stale
        coordinates from a prior state must not pollute the new overlay.
        """
        if not history or not mapping:
            return {}
        dead: List[tuple] = []
        for h in history:
            res = str(h.get("result", ""))
            if res == "success":
                # A successful action means the page changed: ALL prior
                # dead markers are invalidated (elements may have moved
                # or been replaced), not just the one at these coords.
                dead.clear()
            elif h.get("action") == "click" and h.get("coordinates"):
                if "No visual/URL/DOM change" in res:
                    try:
                        cx, cy = (float(v) for v in h["coordinates"])
                        dead.append((cx, cy))
                    except (TypeError, ValueError):
                        pass
        out: Dict[str, str] = {}
        for mid, info in mapping.items():
            c = info.get("center")
            if not c:
                continue
            for dx, dy in dead:
                if abs(c[0] - dx) <= tol and abs(c[1] - dy) <= tol:
                    out[str(mid)] = "clicked, no effect"
                    break
        return out

    @staticmethod
    def _dropdown_trigger_markers(
        mapping: Dict[str, Dict[str, Any]],
        history: Optional[List[Dict[str, Any]]],
        tol: float = 6.0,
    ) -> Dict[str, str]:
        """Detect if the last action was a click that opened a dropdown/menu.

        Returns {mid: "dropdown trigger"} for markers matching the trigger
        button coordinates so re-clicking is forbidden.
        """
        if not history or not mapping:
            return {}
        last = history[-1]
        if (last.get("action") == "click"
                and last.get("result") == "success"
                and last.get("verification") is not False
                and last.get("coordinates")):
            prev_count = last.get("_dom_count_before")
            cur_count = len(mapping)
            if prev_count is not None and cur_count > prev_count:
                try:
                    lx, ly = (float(v) for v in last["coordinates"])
                    out: Dict[str, str] = {}
                    for mid, info in mapping.items():
                        c = info.get("center")
                        if c and abs(c[0] - lx) <= tol and abs(c[1] - ly) <= tol:
                            out[str(mid)] = "dropdown trigger button (menu already open; do not re-click)"
                    return out
                except (TypeError, ValueError):
                    return {}
        return {}

    def _build_prompt(
        self,
        instruction: str,
        mapping: Dict[str, Dict[str, Any]],
        history: Optional[List[Dict[str, Any]]] = None,
        stale: Optional[Dict[str, str]] = None,
        dropdown_triggers: Optional[Dict[str, str]] = None,
    ) -> str:
        """Construct the SoM prompt, optionally with DOM text hints."""
        stale = stale or {}
        dropdown_triggers = dropdown_triggers or {}
        marker_list = sorted(mapping.keys(), key=int)
        if self.include_dom_in_prompt:
            lines = []
            for mid in marker_list[:50]:
                info = mapping[mid]
                text = (info.get("text") or info.get("aria_label") or "").strip()
                text = text[:40] + ("..." if len(text) > 40 else "")
                tag = info.get("tag", "")
                flag = ""
                if str(mid) in stale:
                    flag = ("  <-- ALREADY CLICKED, NO EFFECT (already active); "
                            "DO NOT CLICK")
                elif str(mid) in dropdown_triggers:
                    flag = ("  <-- DROPDOWN TRIGGER BUTTON (MENU ALREADY OPEN); "
                            "DO NOT CLICK (will close menu)")
                lines.append(f"  [{mid}] <{tag}> {text}{flag}".rstrip())
            elements_text = "\n".join(lines)
        else:
            elements_text = f"Available markers: {', '.join(marker_list)}"
        if stale:
            elements_text += (
                "\n\nALREADY DONE: markers "
                + ", ".join(f"[{m}]" for m in sorted(stale, key=int))
                + " were clicked and the page did not change, meaning that "
                "step is already complete. Move on to the NEXT step of the task "
                "using a different marker.")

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
                    recent_lines.append(f"  Step {step_num}: target={h.get('target_id', '?')} action=type value={h.get('value', '')!r} → {h.get('result', '?')}")
                else:
                    target_id = h.get("target_id")
                    target_str = f" target={target_id}" if target_id is not None else ""
                    elem_desc = ""
                    elem_text = (h.get("element_text") or "").strip()
                    elem_tag = h.get("element_tag") or ""
                    if elem_text:
                        elem_desc = f' ("{elem_text[:35]}")'
                    elif elem_tag:
                        elem_desc = f" <{elem_tag}>"
                    recent_lines.append(f"  Step {step_num}:{target_str}{elem_desc} action={act} → {h.get('result', '?')}")

            if qa_lines:
                history_text += "\n\nInformation provided by user:\n" + "\n".join(qa_lines)
            if recent_lines:
                history_text += "\n\nRecent actions:\n" + "\n".join(recent_lines)

            # Detect dropdown/menu just opened: if the last action was a
            # successful click and the current mapping has MORE elements
            # than before, a menu/dropdown appeared. Tell the VLM.
            if dropdown_triggers:
                trig_str = ", ".join(f"[{m}]" for m in sorted(dropdown_triggers, key=int))
                last = history[-1] if history else {}
                btn_name = last.get("element_text") or f"marker {trig_str}"
                history_text += (
                    f"\n\n⚠️ DROPDOWN/MENU IS NOW OPEN: the last click on \"{btn_name}\" "
                    f"opened a dropdown with new options. Button {trig_str} is the open trigger. "
                    "You MUST click one of the NEW items inside the menu (e.g. 'Download Receipt'). "
                    f"Do NOT click {trig_str} again (that would CLOSE the menu).")

        return f"""You are a highly capable web automation agent. Your objective is to achieve the user's goal by navigating and interacting with web pages. You will be given the current URL, the user's goal, and a visual representation of the web page with numbered bounding boxes (Set-of-Mark) over interactive elements.

Task: {instruction}

Interactive elements (by marker ID):
{elements_text}{history_text}

        AVAILABLE ACTIONS:
- `{{"action": "click", "target_id": <int>}}`: Click an element by its ID.
  For a `<canvas>` marker only, visually locate the requested object inside
  the canvas and also return viewport coordinates: `"x": <number>, "y":
  <number>`. Never use the canvas centre unless the target is actually there.
- `{{"action": "type", "target_id": <int>, "value": "<string>"}}`: Type text into an element.
- `{{"action": "press", "key": "Enter"}}`: Press a key on the focused element (key is Enter, Tab, or Escape; default Enter). Use this to submit a search/form AFTER typing. No `target_id` needed.
- `{{"action": "scroll"}}`: Scroll the page.
- `{{"action": "hover", "target_id": <int>}}`: Reveal a hover menu.
- `{{"action": "upload_file", "target_id": <file-input id>, "file_path": "<authorized path>"}}`: Upload from an allowed --upload-root.
- `{{"action": "select_option", "target_id": <select id>, "option": "<value or label>"}}`: Choose a native select option.
- `{{"action": "done"}}`: The user's overall goal is successfully completed.
- `{{"action": "ask_user", "question": "<string>"}}`: Stop and ask the human for missing information (no `target_id` needed).

SUBMIT RULE: after typing a query into a search box, your next action MUST be `press` (Enter) or a click on a suggestion/search button. NEVER type the same text twice: if the text is already in the box, submit it instead of re-typing.
NAVIGATION RULE: if you click a navigation link, menu item, or tab and the page does not change, it is already active. NEVER click the same menu item or tab again; proceed directly to the next step or content area of your task.
DROPDOWN RULE: if you click a button and a dropdown menu appears with new options, your NEXT action must click one of the NEW items INSIDE the dropdown menu (not the trigger button again). Re-clicking the trigger will CLOSE the menu.
TYPE RULE: `type` is valid only for an editable input/textarea/contenteditable marker. Never type a heading, status message, button label, or other text already visible on the page. If the task says start/open/run/download/submit and a matching button is visible, click it.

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
- Current State: Page shows multiple required options and none was supplied.
- Action: `{{"action": "ask_user", "question": "Which required option should I select?"}}`

Example 3 (Ambiguous Search/Form):
- Goal: "Complete the requested search."
- Current State: The form requires a value the user did not provide.
- Action: `{{"action": "ask_user", "question": "What value should I use for the required field?"}}`

Output ONLY a single JSON object representing your next action."""

    def _parse_response(self, response: str) -> Dict[str, Any]:
        """Parse VLM response, coercing int-like target_ids ('10', [10])."""
        from .grounding_utils import parse_vlm_json

        return parse_vlm_json(response)

    def _validate_prediction(
        self, prediction: Dict[str, Any], mapping: Dict[str, Dict[str, Any]],
    ) -> bool:
        """Validate structure and that the target_id exists in current mapping."""
        action = prediction.get("action")
        if action not in self.SUPPORTED_ACTIONS:
            return False
        if action == "ask_user":
            q = prediction.get("question")
            return isinstance(q, str) and bool(q.strip())
        if action in ("click", "type", "hover", "upload_file",
                      "select_option"):
            target_id = prediction.get("target_id")
            if not isinstance(target_id, int):
                return False
            if str(target_id) not in mapping:
                return False
            if action == "click":
                info = mapping.get(str(target_id), {})
                if str(info.get("tag") or "").lower() == "canvas":
                    x, y = prediction.get("x"), prediction.get("y")
                    if not isinstance(x, (int, float)) or not isinstance(
                            y, (int, float)):
                        return False
                    bbox = info.get("bbox") or {}
                    bx, by = float(bbox.get("x", 0)), float(bbox.get("y", 0))
                    bw = float(bbox.get("width", 0))
                    bh = float(bbox.get("height", 0))
                    if not (bx <= float(x) <= bx + bw and
                            by <= float(y) <= by + bh):
                        return False
        if action == "type":
            info = mapping.get(str(prediction.get("target_id")), {})
            tag = str(info.get("tag") or "").lower()
            role = str(info.get("role") or "").lower()
            editable = bool(info.get("contenteditable"))
            if tag not in ("input", "textarea") and role != "textbox" \
                    and not editable:
                return False
        if action == "type" and "value" not in prediction:
            return False
        if action == "upload_file" and not prediction.get("file_path"):
            return False
        if action == "select_option" and not prediction.get("option"):
            return False
        return True
