"""Screenshot driven UI-Venus-2 browser loop using the existing browser boundary."""

from __future__ import annotations

import ast
import base64
import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import urlsplit

import httpx
from playwright.sync_api import TimeoutError as PlaywrightTimeout

from agent.execution_loop import UnifiedExecutionLoop
from agent.human_challenge import detect_human_challenge
from agent.runtime_control import RuntimeControl
from agent.content_policy import PageContentPolicy
from agent.hitl import is_credential_ask
from agent.venus_missing_info import (
    check_missing_information, field_answer, missing_submission_fields, question_before_focus,
    task_specifies_field,
)
from browser.venus_controls import locate_control, read_control

logger = logging.getLogger(__name__)

IRCTC_TRAIN_LIST = "/nget/booking/train-list"
IRCTC_PASSENGERS = "/nget/booking/psgninput"
IRCTC_REVIEW = "/nget/booking/reviewbooking"
IRCTC_ERROR = "/nget/error"
IRCTC_BOARDING_DATE = re.compile(r"\bBoarding\s+Date\s*:\s*(\d{1,2}\s+[A-Za-z]{3}\s+\d{4})\b", re.I)
IRCTC_MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()


def irctc_path(url: str) -> str:
    parts = urlsplit(url)
    if parts.scheme == "https" and parts.netloc in ("www.irctc.co.in", "irctc.co.in"):
        return parts.path.rstrip("/").lower()
    return ""

ACTION_NAMES = {
    "click", "doubleclick", "drag", "scroll", "type", "launch", "wait",
    "geturl", "finished", "takenote", "calluser", "longpress", "pressback",
    "presshome", "pressenter", "hover", "hotkey", "selectoption",
}
ACTION_ARGUMENTS = {
    "click": ({"point", "mark"}, set()),
    "doubleclick": ({"point"}, {"point"}),
    "hover": ({"point"}, {"point"}),
    "longpress": ({"point", "duration"}, {"point"}),
    "drag": ({"start", "end"}, {"start", "end"}),
    "scroll": ({"point", "direction"}, set()),
    "type": ({"content"}, {"content"}),
    "launch": ({"url"}, {"url"}),
    "hotkey": ({"keys"}, {"keys"}),
    "selectoption": ({"index"}, {"index"}),
    "takenote": ({"content"}, {"content"}),
    "calluser": ({"content"}, {"content"}),
    "finished": ({"content"}, {"content"}),
    "wait": (set(), set()),
    "geturl": (set(), set()),
    "pressback": (set(), set()),
    "presshome": (set(), set()),
    "pressenter": (set(), set()),
}

PROMPT = """You are a GUI Browser Agent. Read the user's original task, inspect the current screenshot and previous actions, and choose one next action.
Reply with <think>your reasoning about the current screen</think> followed by exactly one <action>...</action> block.
Available actions:
Click(point=(x,y)){som_action}, DoubleClick(point=(x,y)), Hover(point=(x,y)),
LongPress(point=(x,y),duration=20), Drag(start=(x,y),end=(x,y)),
Scroll(point=(x,y),direction='up/down/left/right'), Type(content='text'),
Hotkey(keys=('ctrl','a')), PressEnter(), PressBack(), PressHome(),
SelectOption(index=0), Launch(url='https://...'), GetUrl(), Wait(),
TakeNote(content='fact'), CallUser(content='question'), Finished(content='answer').
Choose the next action using these rules:
- If the task depends on a visible required field and its value is missing from the task, user answers, and page, call CallUser immediately with one specific question. Focusing an empty field, opening its menu, and going back cannot supply a missing personal choice. A list of available options is not a user preference.
- Treat informal fragments such as "date? haven't picked one" as explicit missing values. If the required field is visible and still empty, ask for its value as the next action, even when the field is not focused. A user answer or an existing value on the page can resolve the omission.
- When the current browser state includes Native select options, choose a known enabled option with SelectOption(index=...) using its listed index. Do not click a popup row. If the requested value is missing, ask the user instead of selecting a default or pressing Back.
- Use the current focus information for keyboard actions. When asked to select all text in an already focused field, emit Hotkey(keys=('ctrl','a')) immediately. Click to focus only if the target field is not focused.
Point coordinates are normalized from 0 to 1000 on each axis. Type inserts text into the currently focused field.
Review the current screenshot and previous action feedback. Do not trust an earlier claimed result over the live screen. Avoid repeating an action that left the page unchanged or calling Wait repeatedly.
When the current screen confirms the task is complete and shows the requested result, use Finished immediately and include the result in content. A pending or processing status is not confirmation. Use TakeNote for facts needed in later steps.
Prefer precise filters when available. Ask the user when information is missing or multiple choices match.
Today's date is {today}.
User task: {task}
"""


@dataclass(frozen=True)
class VenusAction:
    name: str
    arguments: Dict[str, Any]


class FormatRepairError(ValueError):
    """Venus failed to return a valid action after one repair attempt."""


class VenusRunStopped(RuntimeError):
    """A turn was stopped before it could change the browser."""


def parse_venus_action(reply: str) -> VenusAction:
    blocks = re.findall(r"<action>\s*(.*?)\s*</action>", reply, re.I | re.S)
    if not blocks:
        # Some model replies omit the wrapper but contain exactly one action
        # call. Accept only that strict form; prose still needs repair.
        candidate = re.sub(r"^\s*<think>.*?</think>\s*", "", reply, flags=re.I | re.S).strip()
        fence = re.fullmatch(r"```(?:python)?\s*\n(.*?)\n```", candidate, re.I | re.S)
        if fence:
            candidate = fence.group(1).strip()
        if re.fullmatch(r"[A-Za-z]\w*\s*\([\s\S]*\)", candidate):
            blocks = [candidate]
    if len(blocks) != 1:
        raise ValueError("expected one Venus <action> block")
    call = ast.parse(blocks[0], mode="eval").body
    if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or call.args:
        raise ValueError("expected a named Venus action with keyword arguments")
    name = call.func.id.lower()
    if name not in ACTION_NAMES:
        raise ValueError(f"unsupported Venus action {name!r}")
    arguments: Dict[str, Any] = {}
    for keyword in call.keywords:
        if keyword.arg is None or keyword.arg in arguments:
            raise ValueError("invalid Venus action arguments")
        arguments[keyword.arg] = ast.literal_eval(keyword.value)
    allowed, required = ACTION_ARGUMENTS[name]
    if not required.issubset(arguments) or not set(arguments).issubset(allowed):
        raise ValueError(f"invalid arguments for {name}")
    if name == "click" and len(arguments) != 1:
        raise ValueError("Click requires exactly one of point or mark")
    if "mark" in arguments and (type(arguments["mark"]) is not int or arguments["mark"] < 0):
        raise ValueError("Click mark must be a nonnegative integer")
    for key in ("content", "url", "direction"):
        if key in arguments and not isinstance(arguments[key], str):
            raise ValueError(f"{key} must be text")
    if "index" in arguments and (type(arguments["index"]) is not int or arguments["index"] < 0):
        raise ValueError("SelectOption index must be a nonnegative integer")
    if "duration" in arguments and (
            isinstance(arguments["duration"], bool) or
            not isinstance(arguments["duration"], (int, float)) or
            arguments["duration"] <= 0):
        raise ValueError("LongPress duration must be positive")
    return VenusAction(name, arguments)


def viewport_point(value: Any, viewport: Dict[str, int]) -> tuple[int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError("point must contain two coordinates")
    x, y = map(float, value)
    if not (0 <= x <= 1000 and 0 <= y <= 1000):
        raise ValueError("normalized point must be within 0..1000")
    return (min(viewport["width"] - 1, round(x * viewport["width"] / 1000)),
            min(viewport["height"] - 1, round(y * viewport["height"] / 1000)))


def action_target(action: VenusAction, observation: Dict[str, Any]) -> Dict[str, Any]:
    target = {"action": action.name, "method": "venus_native",
              "page_id": observation.get("page_id")}
    target["action_type"] = {
        "doubleclick": "click", "longpress": "click", "drag": "drag_drop",
    }.get(action.name, action.name)
    if "point" in action.arguments:
        target["x"], target["y"] = viewport_point(
            action.arguments["point"], observation["viewport"])
    if "mark" in action.arguments:
        mark = action.arguments["mark"]
        candidate = (observation.get("som_marks") or {}).get(str(mark))
        if candidate is None:
            raise ValueError(f"Click mark {mark} is absent from the current screenshot")
        x, y = candidate["center"]
        viewport = observation["viewport"]
        target.update(x=min(viewport["width"] - 1, int(x)),
                      y=min(viewport["height"] - 1, int(y)), som_mark=mark,
                      target=str(candidate.get("text") or "")[:160])
    if action.name == "drag":
        target["x"], target["y"] = viewport_point(
            action.arguments.get("start"), observation["viewport"])
        target["target_x"], target["target_y"] = viewport_point(
            action.arguments.get("end"), observation["viewport"])
    if action.name == "scroll" and "point" not in action.arguments:
        target["x"], target["y"] = viewport_point((500, 500), observation["viewport"])
    if action.name in ("click", "doubleclick", "longpress", "hover"):
        matches = []
        for element in observation.get("dom_elements", []) or []:
            box = element.get("bbox") or {}
            try:
                x, y = target["x"], target["y"]
                left, top = float(box["x"]), float(box["y"])
                width, height = float(box["width"]), float(box["height"])
                if width > 0 and height > 0 and left <= x < left + width and top <= y < top + height:
                    matches.append((width * height, element))
            except (KeyError, TypeError, ValueError):
                continue
        if matches:
            element = min(matches, key=lambda item: item[0])[1]
            target["target"] = str(element.get("ariaLabel") or element.get("text") or
                                   element.get("title") or element.get("htmlId") or "")[:160]
    return target


def generate_action_with_repair(client: Any, messages: List[Dict[str, Any]],
                                observation: Dict[str, Any], *, generate=None,
                                repair_generate=None,
                                on_reply=None) -> tuple[str, VenusAction, Dict[str, Any], Optional[str]]:
    """Give Venus one chance to repair syntax/arguments on the same screen."""
    generate = generate or client.generate
    first_reply = generate(messages)
    if on_reply:
        on_reply("initial", first_reply)
    try:
        first_action = parse_venus_action(first_reply)
        return first_reply, first_action, action_target(first_action, observation), None
    except (ValueError, SyntaxError, TypeError) as first_error:
        screenshot = base64.b64encode(observation.get("som_screenshot_bytes") or
                                      observation["screenshot_bytes"]).decode("ascii")
        repair_user = {"role": "user", "content": [
            {"type": "text", "text": (
                "Your previous action was invalid: " + str(first_error) +
                ". On this same screen, return only one valid <action>...</action> block. "
                "Keep the intended decision and do not invent missing task values. "
                "Use double quotes for text arguments and escape embedded double quotes. "
                'For CallUser, ask a short question. Example syntax: '
                '<action>CallUser(content="What value should I use?")</action>.')},
            {"type": "image_url", "image_url": {
                "url": "data:image/png;base64," + screenshot}},
        ]}
        repaired_reply = (repair_generate or generate)(messages + [
            {"role": "assistant", "content": first_reply}, repair_user])
        if on_reply:
            on_reply("repair", repaired_reply)
        try:
            repaired_action = parse_venus_action(repaired_reply)
            target = action_target(repaired_action, observation)
        except (ValueError, SyntaxError, TypeError) as repair_error:
            raise FormatRepairError("format repair failed: " + str(repair_error)) from repair_error
        return repaired_reply, repaired_action, target, first_reply


class VenusClient:
    def __init__(self, url: str, model: str, api_key: str, temperature: float,
                 max_tokens: int = 4096, thinking: bool = False, *,
                 enable_thinking: Optional[bool] = None):
        self.url = url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.thinking = thinking
        self.enable_thinking = enable_thinking

    def generate(self, messages: List[Dict[str, Any]], *, timeout: float = 300,
                 direct_grounding: bool = False) -> str:
        request = {"model": self.model, "messages": messages,
                   "temperature": self.temperature,
                   "max_tokens": self.max_tokens}
        if direct_grounding:
            request.update(temperature=0, max_tokens=min(self.max_tokens, 128),
                           chat_template_kwargs={"enable_thinking": False})
        elif self.enable_thinking is not None:
            request["chat_template_kwargs"] = {"enable_thinking": self.enable_thinking}
        elif self.thinking:
            request["chat_template_kwargs"] = {"thinking": True}
        response = httpx.post(
            self.url, json=request,
            headers={"Authorization": f"Bearer {self.api_key}"}, timeout=timeout)
        response.raise_for_status()
        message = response.json()["choices"][0]["message"]
        content = str(message.get("content") or "")
        reasoning = str(message.get("reasoning_content") or "")
        if self.enable_thinking is not None:
            reasoning = reasoning or str(message.get("reasoning") or "")
        if not content:
            return reasoning
        if reasoning and "<think>" not in content and (
                self.enable_thinking is None or "</think>" not in content):
            return f"<think>{reasoning}</think>{content}"
        return content


def add_venus_som_marks(observation: Dict[str, Any], image: Any, candidates: Any) -> None:
    """Draw model-only marks and keep their mapping in CSS viewport coordinates."""
    import io
    from math import isfinite
    from grounding.som_overlay import SoMOverlay

    width, height = observation["viewport"]["width"], observation["viewport"]["height"]
    elements = []
    for candidate in candidates:
        box = candidate.get("bbox") or {}
        try:
            x, y, w, h = (float(box[key]) for key in ("x", "y", "width", "height"))
        except (KeyError, TypeError, ValueError):
            continue
        if not all(isfinite(value) for value in (x, y, w, h)):
            continue
        left, top = max(0, round(x)), max(0, round(y))
        right, bottom = min(width, round(x + w)), min(height, round(y + h))
        if right <= left or bottom <= top:
            continue
        elements.append({**candidate, "id": len(elements), "bbox": {
            "x": left, "y": top, "width": right - left, "height": bottom - top}})
    if elements:
        marked, mapping = SoMOverlay(show_text_label=False).overlay(image, elements)
        with io.BytesIO() as buffer:
            marked.save(buffer, format="PNG")
            observation["som_screenshot_bytes"] = buffer.getvalue()
        observation["som_marks"] = mapping


class VenusNativeActions:
    """Playwright execution and native select state shared by both browser loops."""

    def __init__(self, browser):
        self.browser = browser
        self.download_cursor = (browser.download_cursor()
                                if hasattr(browser, "download_cursor") else 0)
        self._clear_select()

    def _clear_select(self) -> None:
        self.selected_options = None
        self.selected_page_id = None
        self.selected_select_id = None
        self.selected_select_label = None
        self.selected_frame = None

    def execute_native(self, action: VenusAction, target: Dict[str, Any]) -> Dict[str, Any]:
        if (target.get("page_id") is not None and
                self.browser.active_page_id() != target["page_id"]):
            raise RuntimeError("active tab changed before browser dispatch")
        page = self.browser.get_page(target.get("page_id"))
        args = action.arguments
        name = action.name
        feedback = ""
        selection_observed = False
        if name == "click":
            frame, element, _ = locate_control(page, (target["x"], target["y"]))
            select = None
            try:
                if element is not None:
                    select = element.evaluate("""el => {
                const s = el && el.closest('select');
                if (!s) return null;
                if (!s.dataset.venusAgentSelectId) {
                    s.dataset.venusAgentSelectId = `s${Date.now()}${Math.random().toString(36).slice(2)}`;
                }
                const label = (s.labels && Array.from(s.labels).map(x => x.innerText).join(' ')) ||
                    s.getAttribute('aria-label') || s.getAttribute('name') || '';
                return {id: s.dataset.venusAgentSelectId, label,
                        options: Array.from(s.options).map((o,i) =>
                            ({index:i,text:o.text,value:o.value,disabled:o.matches(':disabled')}))};
            }""")
            finally:
                if element is not None:
                    element.dispose()
            page.mouse.click(target["x"], target["y"])
            self.selected_options = select["options"] if select is not None else None
            self.selected_page_id = target.get("page_id") if select is not None else None
            self.selected_select_id = select["id"] if select is not None else None
            self.selected_select_label = select["label"] if select is not None else None
            self.selected_frame = frame if select is not None else None
            if select is not None:
                feedback = "Native select activated. Use the current option list to choose by index."
        elif name == "doubleclick":
            page.mouse.dblclick(target["x"], target["y"])
        elif name == "hover":
            page.mouse.move(target["x"], target["y"])
        elif name == "longpress":
            duration = float(args.get("duration", 20))
            if duration <= 0:
                raise ValueError("LongPress duration must be positive")
            page.mouse.move(target["x"], target["y"])
            page.mouse.down()
            try:
                page.wait_for_timeout(round(duration * 1000))
            finally:
                page.mouse.up()
        elif name == "drag":
            page.mouse.move(target["x"], target["y"])
            page.mouse.down()
            try:
                page.mouse.move(target["target_x"], target["target_y"], steps=10)
            finally:
                page.mouse.up()
        elif name == "scroll":
            direction = str(args.get("direction", "down")).lower()
            if direction not in ("up", "down", "left", "right"):
                raise ValueError("invalid scroll direction")
            viewport = self.browser.get_viewport_size()
            width, height = viewport["width"], viewport["height"]
            page.mouse.move(target["x"], target["y"])
            dx = (width * 2 // 3) * ((direction == "right") - (direction == "left"))
            dy = (height * 2 // 3) * ((direction == "down") - (direction == "up"))
            page.mouse.wheel(dx, dy)
        elif name == "type":
            page.keyboard.insert_text(str(args.get("content", "")))
        elif name == "hotkey":
            keys = args.get("keys", ())
            if not isinstance(keys, (tuple, list)) or not 1 <= len(keys) <= 3:
                raise ValueError("hotkey requires one to three keys")
            allowed = {"ctrl": "ControlOrMeta", "cmd": "Meta", "meta": "Meta", "alt": "Alt",
                       "shift": "Shift", "enter": "Enter", "tab": "Tab", "escape": "Escape",
                       "backspace": "Backspace", "delete": "Delete", "home": "Home", "end": "End",
                       "arrowup": "ArrowUp", "arrowdown": "ArrowDown", "arrowleft": "ArrowLeft",
                       "arrowright": "ArrowRight"}
            normalized = [str(key).lower() for key in keys]
            for key in normalized:
                if key not in allowed:
                    if len(key) == 1 and key.isascii() and key.isalnum():
                        allowed[key] = key.upper()
                    else:
                        raise ValueError("hotkey contains unsupported key")
            if len(normalized) == 2 and set(normalized) == {"ctrl", "tab"}:
                self.browser.switch_tab(1)
            elif len(normalized) == 3 and set(normalized) == {"ctrl", "shift", "tab"}:
                self.browser.switch_tab(-1)
            else:
                page.keyboard.press("+".join(allowed[key] for key in normalized))
        elif name == "pressenter":
            page.keyboard.press("Enter")
        elif name == "presshome":
            page.keyboard.press("Home")
        elif name == "pressback":
            page.go_back(wait_until="domcontentloaded")
        elif name == "wait":
            self.browser.wait_until_stable(quiet_ms=300, timeout_ms=5000)
        elif name == "launch":
            url = str(args.get("url", ""))
            if not url.startswith(("http://", "https://")):
                raise ValueError("Launch requires an HTTP(S) URL")
            self.browser.open_tab(url)
        elif name == "selectoption":
            index = args.get("index")
            if not isinstance(index, int) or index < 0 or index >= len(self.selected_options or []):
                raise ValueError("invalid native select option index")
            if self.selected_options[index]["disabled"]:
                raise ValueError("native select option is disabled")
            locator = (self.selected_frame or page).locator(
                f'select[data-venus-agent-select-id="{self.selected_select_id}"]')
            if locator.count() != 1:
                raise RuntimeError("previously clicked native select changed")
            current = locator.evaluate("""(el, index) => {
                const option = el.options[index];
                return option ? {text: option.text, value: option.value,
                                 disabled: option.matches(':disabled'), selected: option.selected} : null;
            }""", index)
            saved = self.selected_options[index]
            if current is None or any(current.get(key) != saved.get(key)
                                      for key in ("text", "value", "disabled")):
                raise RuntimeError("native select options changed since the click")
            chosen = locator.select_option(index=index)
            selection_observed = not current["selected"] and saved["value"] in chosen
            self._clear_select()
        else:
            raise ValueError(f"unsupported action {name}")
        downloads = []
        if hasattr(self.browser, "save_downloads"):
            self.browser.save_downloads()
            downloads = self.browser.download_records_since(self.download_cursor)
        return {"success": True, "feedback": feedback, "downloads": downloads,
                "selection_observed": selection_observed}


class VenusBrowserAgent(VenusNativeActions):
    def __init__(self, browser: Any, observer: Any, client: VenusClient,
                 max_steps: int = 50, time_budget: Optional[float] = None,
                 history_images: int = 2, ask_handler: Any = None,
                 trajectory_logger: Any = None,
                 success_selector: Optional[str] = None,
                 success_text: Optional[str] = None,
                 success_download: Optional[str] = None,
                 cancel_file: Optional[str] = None,
                 som_proposer: Any = None,
                 irctc_review_only: bool = False,
                 irctc_date: Optional[date] = None,
                 log_actions: bool = True,
                 action_reporter: Optional[Callable[[str], None]] = None,
                 irctc_manual_continue: bool = False):
        super().__init__(browser)
        self.observer = observer
        self.client = client
        self.max_steps = max_steps
        self.time_budget = time_budget
        self.history_images = history_images
        self.ask_handler = ask_handler
        self.trajectory_logger = trajectory_logger
        self.success_selector = success_selector
        self.success_text = success_text
        self.success_download = success_download
        self.som_proposer = som_proposer
        self.irctc_review_only = irctc_review_only
        self.irctc_date = irctc_date
        self.irctc_manual_continue = irctc_manual_continue
        self.log_actions = log_actions
        self.action_reporter = action_reporter
        self._irctc_attempts: set[tuple] = set()
        self._irctc_handoffs: set[tuple] = set()
        self.runtime = RuntimeControl(time_budget, cancel_file)
        self.execution_loop = UnifiedExecutionLoop(observer, self)
        self.notes: List[str] = []
        self.user_facts: List[Dict[str, str]] = []
        self.history: List[tuple[Dict[str, Any], str]] = []
        self.submissions: Dict[tuple, Any] = {}
        self.pending_submission: Optional[tuple] = None

    @staticmethod
    def _stopped(reason: str, steps: int) -> Dict[str, Any]:
        return {"success": False, "termination": "time_budget" if reason == "time budget exceeded"
                else "cancelled", "reason": reason, "steps": steps}

    def _generate(self, messages):
        reason = self.runtime.poll()
        if reason:
            raise VenusRunStopped(reason)
        try:
            if isinstance(self.client, VenusClient) and self.runtime.deadline is not None:
                timeout = max(0.001, min(300, self.runtime.deadline - time.monotonic()))
                reply = self.client.generate(messages, timeout=timeout)
            else:
                reply = self.client.generate(messages)
        except Exception as exc:
            if reason := self.runtime.poll():
                raise VenusRunStopped(reason) from exc
            raise
        if reason := self.runtime.poll():
            raise VenusRunStopped(reason)
        return reply

    def _action_description(self, action, target, observation):
        def quote(value):
            return json.dumps(str(value)[:160], ensure_ascii=False)

        name = action.name
        if name == "type":
            field = observation.get("active_element") or {}
            attrs = [field.get(key) for key in ("label", "name", "placeholder", "id")]
            label = next((value for value in attrs if value), "")
            field_info = " ".join(str(value) for value in attrs if value)
            sensitive = (not label or field.get("type") in ("password", "hidden") or
                         is_credential_ask(field_info) or re.search(
                             r"\b(?:pin|cvv|cvc|aadhaar|aadhar|card[\W_]*(?:number|no)|"
                             r"verification[\W_]*code|security[\W_]*code)\b", field_info, re.I))
            content = "[REDACTED]" if sensitive else action.arguments["content"]
            return f"Type {quote(content)}" + (f" into {quote(label)}" if label else "")
        if name in ("click", "doubleclick", "longpress", "hover"):
            label = target.get("target")
            point = f"({target['x']}, {target['y']})"
            verb = {"click": "Click", "doubleclick": "Double-click",
                    "longpress": "Long press", "hover": "Hover"}[name]
            return f"{verb} {quote(label)} at {point}" if label else f"{verb} at {point}"
        if name == "scroll":
            return f"Scroll {action.arguments.get('direction', 'down')}"
        if name == "selectoption":
            index = action.arguments["index"]
            return f"Select option {index}" + (
                f" in {quote(self.selected_select_label)}" if self.selected_select_label else "")
        if name == "hotkey":
            keys = action.arguments["keys"]
            if isinstance(keys, (tuple, list)) and all(isinstance(key, str) for key in keys):
                return f"Press {quote('+'.join(keys))}"
            return "Press keyboard shortcut"
        return {"calluser": "Ask user", "geturl": "Read current URL", "launch": "Open page",
                "pressenter": "Press Enter", "pressback": "Go back", "presshome": "Press Home",
                "takenote": "Take note"}.get(name, name.capitalize())

    def _log_action(self, step, status, action, target, observation, reason=""):
        if not self.log_actions:
            return
        description = self._action_description(action, target, observation)
        if action.name == "type" and action.arguments["content"]:
            reason = str(reason).replace(action.arguments["content"], "[REDACTED]")
        detail = " ".join(str(reason).split())[:240]
        message = f"Step {step} | {status} | {description}"
        if detail:
            message += f" | {detail}"
        self._report_action(message)

    def _report_action(self, message):
        if self.log_actions:
            logger.info("[VENUS] %s", message)
            if self.action_reporter is not None:
                try:
                    self.action_reporter(message)
                except Exception:
                    logger.debug("Could not publish the Venus action update", exc_info=True)

    def _add_som_marks(self, observation: Dict[str, Any]) -> None:
        """Prepare model-only marks in the same coordinate space as browser clicks."""
        import io
        from PIL import Image

        viewport = observation["viewport"]
        width, height = viewport["width"], viewport["height"]
        with Image.open(io.BytesIO(observation["screenshot_bytes"])) as screenshot:
            image = screenshot.convert("RGB")
        if image.size != (width, height):
            image = image.resize((width, height), Image.Resampling.LANCZOS)

        if self.som_proposer.name == "dom":
            candidates = observation.get("dom_elements") or []
        else:
            candidates = self.som_proposer.propose(
                self.browser.get_page(observation.get("page_id")), image,
                observation["url"], observation.get("scroll_position") or {}) or []

        add_venus_som_marks(observation, image, candidates)

    def _messages(self, prompt: str, observation: Dict[str, Any],
                  feedback: str) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
        image = base64.b64encode(observation.get("som_screenshot_bytes") or
                                 observation["screenshot_bytes"]).decode("ascii")
        browser_state = []
        if self.irctc_review_only and irctc_path(observation["url"]) == IRCTC_TRAIN_LIST:
            browser_state.append(
                "IRCTC train list: select the requested class on the chosen train, then click "
                "the exact requested date tile in that train's availability panel. Inspect the "
                "new screenshot. If that tile is already selected and Book Now is enabled, "
                "click Book Now within that same train card next. This opens login or Passenger Details.")
            viewport = observation["viewport"]
            enabled_points = []
            for element in observation.get("dom_elements", ()):
                label = element.get("ariaLabel") or element.get("text") or ""
                if (label.strip().casefold() != "book now" or element.get("tag") != "button"
                        or not all(element.get(key) for key in ("visible", "enabled", "interactable"))):
                    continue
                box = element["bbox"]
                x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
                if 0 <= x < viewport["width"] and 0 <= y < viewport["height"]:
                    enabled_points.append((round(1000 * x / viewport["width"]),
                                           round(1000 * y / viewport["height"])))
            if enabled_points:
                browser_state.append(f"Visible enabled Book Now button centers: {enabled_points}. "
                                     "Use the point inside the chosen train card after confirming its selected date.")
        if self.som_proposer is not None:
            browser_state.append(
                "Use Click(mark=N) for a numbered target on the current screenshot. "
                "Use Click(point=(x,y)) for targets without a mark. Marks from earlier screenshots are obsolete."
                if observation.get("som_marks") else "No marks on this screenshot. Use coordinates.")
        active = observation.get("active_element") or {}
        if active.get("editable"):
            field = active.get("name") or active.get("id") or active.get("placeholder")
            browser_state.append("Browser focus: an editable field is focused." if not field else
                                 "Browser focus: editable field " + json.dumps(field) + " is focused.")
        if self.selected_options is not None and self.selected_page_id == observation.get("page_id"):
            browser_state.append("Native select options: " + json.dumps({
                "label": self.selected_select_label, "options": self.selected_options},
                ensure_ascii=False))
        state_text = "".join(line + "\n" for line in browser_state)
        user = {"role": "user", "content": [
            {"type": "text", "text": (
                f"Current URL: {observation['url']}\n{feedback}\n"
                f"{state_text}"
                f"Notes: {self.notes[-10:]}\n"
                "User-provided task details: " +
                json.dumps(self.user_facts, ensure_ascii=False))},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image}"}},
        ]}
        messages: List[Dict[str, Any]] = [{"role": "system", "content": prompt}]
        for index, (old_user, old_reply) in enumerate(self.history):
            keep_image = len(self.history) - index <= self.history_images
            content = [part for part in old_user["content"]
                       if part.get("type") == "text" or
                       (keep_image and part.get("type") == "image_url")]
            messages.extend(({"role": "user", "content": content},
                             {"role": "assistant", "content": old_reply}))
        messages.append(user)
        return messages, user

    def run(self, task: str) -> Dict[str, Any]:
        feedback = ""
        for step in range(1, self.max_steps + 1):
            stop_reason = self.runtime.poll()
            if stop_reason:
                return self._stopped(stop_reason, step - 1)
            prompt = PROMPT.format(today=date.today().isoformat(), task=task,
                                   som_action=", Click(mark=N)" if self.som_proposer is not None else "")
            if self.irctc_review_only:
                prompt += ("\nOn IRCTC, train-list Book Now and Passenger Details Continue are "
                           "allowed steps toward Review Journey. Keep booking in the same tab. "
                           "While IRCTC is processing Continue, wait. Stop at Review Journey before payment.")
                if self.irctc_date:
                    prompt += f"\nThe requested IRCTC boarding date is {self.irctc_date.isoformat()}."
            before = self.observer.observe(save_screenshot=True)
            if result := self._irctc_review_outcome(before, step - 1):
                return result
            self._reconcile_submission()
            challenge = detect_human_challenge(before)
            if challenge["detected"]:
                if self.ask_handler is None:
                    return {"success": False, "termination": "human_challenge",
                            "challenge": challenge, "steps": step - 1}
                answer = self._request_user(challenge["question"], kind="captcha")
                if answer["status"] != "answered":
                    return {"success": False,
                            "termination": "human_challenge_timeout"
                            if answer["status"] == "timeout" else "human_challenge_unavailable",
                            "challenge": challenge, "steps": step - 1}
                feedback = "The user handled the browser challenge. Inspect the current screen."
                continue
            if self.som_proposer is not None:
                try:
                    self._add_som_marks(before)
                except Exception as exc:
                    logger.exception("Venus SoM proposal generation failed")
                    return {"success": False, "termination": "som_error",
                            "reason": str(exc), "steps": step - 1}
            messages, user = self._messages(prompt, before, feedback)
            inference_started = time.perf_counter()
            try:
                reply, action, target, first_reply = generate_action_with_repair(
                    self.client, messages, before, generate=self._generate)
            except VenusRunStopped as exc:
                return self._stopped(str(exc), step - 1)
            except FormatRepairError as exc:
                logger.warning("Venus format repair failed: %s", exc)
                return {"success": False, "termination": "invalid_model_action",
                        "reason": str(exc), "steps": step}
            except Exception as exc:
                logger.error("Venus model request failed: %s", exc)
                return {"success": False, "termination": "model_error",
                        "reason": str(exc), "steps": step - 1}
            inference_ms = round((time.perf_counter() - inference_started) * 1000, 1)
            self.history.append((user, reply))
            if first_reply is not None:
                logger.info("Venus action repaired after one malformed reply")
            policy = PageContentPolicy().inspect_action(task, action, target, before)
            if not policy["allowed"]:
                feedback = f"Action blocked: {policy['reason']}. Inspect the screen again."
                self._log_action(step, "Blocked", action, target, before, policy["reason"])
                continue
            if action.name == "type" and not (before.get("active_element") or {}).get("editable"):
                feedback = "No editable field is focused. Click the intended input and inspect the screen."
                self._log_action(step, "Blocked", action, target, before, feedback)
                continue
            if action.name == "finished":
                if self.irctc_review_only:
                    feedback = "Review Journey has not been reached. Inspect the current page or ask for help."
                    self._log_action(step, "Blocked", action, target, before, feedback)
                    continue
                self._reconcile_submission()
                verified = self._completion_verified()
                result = {"success": verified, "finished": True,
                          "completion_status": "verified" if verified else "unverified",
                          "answer": str(action.arguments.get("content", "")),
                          "steps": step, "termination": "model_finished"}
                if self.trajectory_logger:
                    (self.trajectory_logger.path / "terminal.png").write_bytes(
                        before["screenshot_bytes"])
                    result["final_url"] = before["url"]
                    self.trajectory_logger.log_result(result)
                self._log_action(step, "Finished", action, target, before, result["completion_status"])
                return result
            if action.name == "takenote":
                self._log_action(step, "Recorded", action, target, before)
                self.notes.append(str(action.arguments.get("content", "")))
                feedback = "Note saved for later steps. If the task is complete, use Finished to report the result to the user."
                continue
            if action.name == "calluser":
                self._log_action(step, "Waiting", action, target, before)
                question = str(action.arguments.get("content", ""))
                response = self._resolve_question(question, step)
                if response.get("termination"):
                    return response
                feedback = response["feedback"]
                continue
            if action.name == "geturl":
                self._log_action(step, "Observed", action, target, before)
                feedback = f"Current URL: {self.browser.get_url()}"
                continue
            if action.name == "selectoption" and (
                    self.selected_options is None or
                    self.selected_page_id != before.get("page_id")):
                feedback = "No native select option list is active. Click the select first."
                self._log_action(step, "Blocked", action, target, before, feedback)
                continue
            prepared = type("PreparedAction", (), target)()
            dispatch: Dict[str, Any] = {}

            def execute():
                def native_dispatch():
                    if reason := self.runtime.poll():
                        return {"success": False, "dispatch_skipped": True, "error": reason}
                    if key := dispatch.get("submission_key"):
                        self.submissions[key] = dispatch["completion_before"]
                        self.pending_submission = key
                    if attempt := dispatch.get("irctc_attempt"):
                        self._irctc_attempts.add(attempt)
                    if dispatch.get("irctc_next_path") == IRCTC_REVIEW:
                        dispatch["passenger_page"] = self.browser.get_page(target.get("page_id"))
                    self._log_action(step, "Executing", action, target, before)
                    return self.execute_native(action, target)

                result = native_dispatch()
                if result.get("success") and dispatch.get("irctc_next_path") == IRCTC_REVIEW:
                    self._report_action(f"Step {step} | Waiting for IRCTC Review Journey")
                    self._wait_for_irctc_review(dispatch["passenger_page"], target.get("page_id"))
                dispatch["selection_observed"] = result.get("selection_observed", False)
                return result

            execution_started = time.perf_counter()
            outcome = self.execution_loop.execute(
                prepared, before, action_dict=target,
                preflight_fn=lambda fresh: self._preflight(task, action, target, fresh, dispatch),
                execute_fn=execute,
                verify_fn=lambda fresh, _action, after, _expected, _target:
                    self._verify_effect(action, fresh, after, dispatch),
                journal=action.name != "wait",
            )
            if not outcome.executed:
                status = "Blocked"
            else:
                status = "Dispatched" if outcome.exec_result.get("success") else "Dispatch failed"
            self._log_action(step, status, action, target, before, outcome.reason)
            if outcome.verification.get("irctc_manual_continue"):
                return self._manual_irctc_continue(outcome.before["page_id"], step)
            if outcome.verification.get("stopped") or outcome.exec_result.get("dispatch_skipped"):
                return self._stopped(outcome.reason, step - 1)
            if outcome.verification.get("decision") == "ASK":
                feedback = outcome.reason + ". Wait or inspect the result; do not retry the submission."
                continue
            if question := outcome.verification.get("question"):
                response = self._resolve_question(question, step)
                if response.get("termination"):
                    return response
                feedback = response["feedback"] + " Inspect the current screen before acting."
                continue
            if outcome.executed and action.name not in ("click", "selectoption", "wait"):
                self._clear_select()
            execution_ms = round((time.perf_counter() - execution_started) * 1000, 1)
            feedback = outcome.reason or ("Action executed." if outcome.executed else "Action was not executed.")
            if outcome.stale:
                feedback = f"Page changed before the action: {outcome.reason}. Inspect the new screenshot."
            elif outcome.exec_result:
                feedback += " " + str(outcome.exec_result.get("feedback", ""))
                downloads = outcome.exec_result.get("downloads") or []
                if downloads:
                    feedback += " Downloads: " + json.dumps(downloads)
            if self.trajectory_logger:
                sensitive = action.name == "type" and (before.get("active_element") or {}).get("type") == "password"
                logged_arguments = {"content": "[REDACTED]"} if sensitive else action.arguments
                self.trajectory_logger.log_step(
                    step, before["screenshot_bytes"], target, outcome.verification,
                    extra={"model_response": "" if sensitive else reply,
                           "initial_model_response": None if sensitive else first_reply,
                           "format_repaired": first_reply is not None,
                           "feedback": feedback,
                           "url": before["url"],
                           "native_action": {"name": action.name,
                                             "arguments": logged_arguments},
                           "inference_ms": inference_ms,
                           "execution_and_verification_ms": execution_ms,
                           "proposed_action": target,
                           "dispatched": outcome.executed})
            if result := self._irctc_review_outcome(outcome.after, step):
                return result
        return {"success": False, "termination": "budget_exhausted", "steps": self.max_steps}

    def _wait_for_irctc_review(self, page, page_id):
        deadline = time.monotonic() + 45
        if self.runtime.deadline is not None:
            deadline = min(deadline, self.runtime.deadline)
        while self.browser.active_page_id() == page_id and not self.runtime.poll():
            remaining_ms = int((deadline - time.monotonic()) * 1000)
            if remaining_ms <= 0 or page.is_closed():
                return
            try:
                page.wait_for_url(lambda url: irctc_path(url) != IRCTC_PASSENGERS,
                                  wait_until="commit", timeout=min(1000, remaining_ms))
                return
            except PlaywrightTimeout:
                continue

    def _manual_irctc_continue(self, page_id, step):
        question = ("Passenger Details is ready in the original IRCTC tab. Check the form, "
                    "click Continue there once, then reply when Review Journey or an error appears. "
                    "Leave the browser on that page.")
        self._report_action(f"Step {step} | Waiting for your Passenger Details Continue click")
        if self.ask_handler is None:
            return {"success": False, "termination": "user_input_needed",
                    "question": question, "steps": step}
        answer = self._request_user(question)
        if answer["status"] != "answered":
            return {"success": False, "steps": step,
                    "termination": ("user_input_timeout" if answer["status"] == "timeout"
                                    else "user_input_unavailable"),
                    "reason": "The Passenger Details handoff ended before you replied."}
        if self.browser.active_page_id() == page_id and irctc_path(self.browser.get_url()) == IRCTC_PASSENGERS:
            self._wait_for_irctc_review(self.browser.get_page(), page_id)
        observation = self.observer.observe(save_screenshot=True)
        if observation["page_id"] == page_id:
            if result := self._irctc_review_outcome(observation, step):
                return result
        return {"success": False, "termination": "irctc_manual_continue_unverified",
                "steps": step, "final_url": observation["url"],
                "reason": "Review Journey or an IRCTC error was not observed in the original tab."}

    def _irctc_review_outcome(self, observation, steps):
        if not self.irctc_review_only:
            return None
        path = irctc_path(observation["url"])
        if path not in (IRCTC_REVIEW, IRCTC_ERROR) and not path.startswith("/nget/payment/"):
            return None
        reached_review = path == IRCTC_REVIEW
        if reached_review:
            termination, reason = "review_reached", "Reached IRCTC Review Journey before payment."
        elif path == IRCTC_ERROR:
            termination, reason = "irctc_error", "IRCTC redirected to its error page before review."
        else:
            termination, reason = "irctc_payment_boundary", "IRCTC opened payment unexpectedly. Agent stopped."
        boarding_date = None
        if reached_review and self.irctc_date is not None:
            match = IRCTC_BOARDING_DATE.search(observation.get("visible_text", ""))
            if not match:
                page = self.browser.get_page()
                try:
                    page.get_by_text(IRCTC_BOARDING_DATE).first.wait_for(timeout=3000)
                    text = page.locator("body").inner_text(timeout=3000)
                    match = IRCTC_BOARDING_DATE.search(text)
                except PlaywrightTimeout:
                    pass
            if match:
                day, month, year = match[1].split()
                try:
                    boarding_date = date(int(year), IRCTC_MONTHS.index(month.lower()) + 1, int(day))
                except ValueError:
                    pass
            if boarding_date is None:
                termination = "review_date_unverified"
                reason = "Reached Review Journey, but could not verify the boarding date."
            elif boarding_date != self.irctc_date:
                termination = "review_date_mismatch"
                reason = f"Review Journey shows {boarding_date}, but the requested date is {self.irctc_date}."
        result = {"success": termination == "review_reached", "steps": steps, "final_url": observation["url"],
                  "termination": termination, "reason": reason}
        if reached_review and self.irctc_date is not None:
            result["requested_date"] = self.irctc_date.isoformat()
            result["boarding_date"] = boarding_date.isoformat() if boarding_date else None
        if self.trajectory_logger:
            (self.trajectory_logger.path / "terminal.png").write_bytes(observation["screenshot_bytes"])
            self.trajectory_logger.log_result(result)
        self._report_action(reason)
        return result

    def _request_user(self, question: str, kind: str = "hitl") -> Dict[str, Any]:
        handler = self.ask_handler
        try:
            if hasattr(handler, "ask_result"):
                return handler.ask_result(question, kind=kind)
            if kind == "captcha" and hasattr(handler, "for_action"):
                handler = handler.for_action({"reason": "captcha_detected"})
            answer = handler(question)
        except (EOFError, KeyboardInterrupt):
            return {"status": "unavailable", "answer": None}
        return ({"status": "answered", "answer": str(answer)}
                if answer is not None else
                {"status": "unavailable", "answer": None})

    def _resolve_question(self, question: str, step: int) -> Dict[str, Any]:
        if self.ask_handler is None:
            return {"success": False, "termination": "user_input_needed",
                    "question": question, "steps": step}
        answer = self._request_user(question)
        if answer["status"] != "answered":
            return {"success": False,
                    "termination": "user_input_timeout" if answer["status"] == "timeout"
                    else "user_input_unavailable", "question": question, "steps": step}
        value = answer["answer"]
        if not value:
            return {"feedback": "The user submitted an empty answer. Ask again if required."}
        if not is_credential_ask(question):
            persistence = self.execution_loop.persistence
            if persistence is not None:
                try:
                    persistence.record_user_fact(question, value)
                except Exception as exc:
                    return {"success": False, "termination": "user_fact_persistence_error",
                            "question": question, "reason": str(exc), "steps": step}
            self.user_facts.append({"question": question, "answer": value})
        return {"feedback": f"User response: {value}"}

    def _preflight(self, task, action, target, fresh, dispatch):
        if reason := self.runtime.poll():
            return {"reason": reason, "stopped": True}
        path = irctc_path(fresh["url"]) if self.irctc_review_only else ""
        if path in (IRCTC_REVIEW, IRCTC_ERROR) or path.startswith("/nget/payment/"):
            return {"reason": "IRCTC reached the stopping page before dispatch."}
        if path in (IRCTC_TRAIN_LIST, IRCTC_PASSENGERS) and action.name == "launch":
            return {"reason": "Keep the current IRCTC booking in its original tab."}
        question = check_missing_information(
            task, action, fresh, self.user_facts,
            self.selected_options, self.selected_select_label)
        if question:
            return {"reason": "user-supplied field value needed", "question": question}
        click = action.name in ("click", "doubleclick", "longpress")
        keys = action.arguments.get("keys", ())
        enter = action.name == "pressenter" or (
            action.name == "hotkey" and isinstance(keys, (tuple, list)) and
            tuple(str(key).lower() for key in keys) == ("enter",))
        if not (click or enter):
            return None
        page = self.browser.get_page(target.get("page_id"))
        point = (target["x"], target["y"]) if click else None
        control = read_control(page, point, include_form_state=path == IRCTC_PASSENGERS,
                               include_availability_state=path == IRCTC_TRAIN_LIST) or {}
        if self.log_actions and click and control.get("activationLabel"):
            target["target"] = control["activationLabel"]
        form_state = control.pop("formState", None)
        availability_state = control.pop("availabilityState", None)
        dispatch.update(control=control, point=point)
        if click and (question := question_before_focus(task, control, self.user_facts)):
            return {"reason": "Required field explicitly left unspecified.", "question": question}
        target["consequential"] = bool(control.get("consequential"))
        label = " ".join(control.get("activationLabel", "").split()).casefold()
        main_document = control.get("framePath") == () and irctc_path(control.get("frameUrl") or "") == path
        if main_document and path == IRCTC_TRAIN_LIST and label == "book now":
            if action.name != "click":
                return {"reason": "Use a single click on the chosen train's Book Now button."}
            if control.get("activationDisabled"):
                return {"reason": "Book Now is disabled. Click the requested date tile within the "
                        "chosen train and class, then inspect the enabled Book Now button."}
            availability = json.dumps(availability_state, ensure_ascii=False)
            attempt = (fresh.get("page_id"), path, control.get("activationKey"), availability)
            return self._irctc_transition(attempt, target, dispatch, "Book Now", IRCTC_PASSENGERS,
                                          "Check the selected date and look for a login dialog or site message.")
        passenger_continue = main_document and path == IRCTC_PASSENGERS and label == "continue"
        if passenger_continue:
            target["consequential"] = True
        if not target["consequential"]:
            return None
        for field in missing_submission_fields(control):
            if field_answer(field, self.user_facts) or task_specifies_field(field, task):
                return {"reason": f"Fill the required {field} with the supplied value before submitting."}
            return {"reason": f"Required {field} is empty.",
                    "question": f"What {field} should I use?"}
        if action.name == "doubleclick":
            return {"reason": "Use a single click for a submission or other consequential control."}
        if passenger_continue:
            if self.irctc_manual_continue and not control.get("activationDisabled"):
                return {"reason": "Passenger Details Continue is assigned to the user.",
                        "irctc_manual_continue": True}
            if action.name != "click" or control.get("activationDisabled"):
                return {"reason": "Fill the required fields and use the enabled Passenger Details Continue button."}
            digest = hashlib.sha256(json.dumps(form_state, ensure_ascii=False).encode()).digest()
            attempt = (fresh.get("page_id"), path, digest)
            return self._irctc_transition(attempt, target, dispatch, "Passenger Details Continue", IRCTC_REVIEW,
                                          "Check the visible form for a validation message and correct the affected field.")
        key = (fresh.get("page_id"), fresh["url"], control.get("framePath"),
               control.get("frameUrl"), control.get("formKey") if control.get("submit")
               else control.get("activationKey"))
        if key in self.submissions:
            return {"reason": "Duplicate submission blocked. Inspect the existing outcome or wait for confirmation."}
        if control.get("activationLabel"):
            target["target"] = control["activationLabel"]
        dispatch.update(submission_key=key, completion_before=self._completion_evidence())
        return None

    def _irctc_transition(self, attempt, target, dispatch, label, next_path, guidance):
        if attempt in self._irctc_attempts:
            reason = f"{label} was already clicked in this state. {guidance}"
            if self.ask_handler is not None and attempt not in self._irctc_handoffs:
                self._irctc_handoffs.add(attempt)
                return {"reason": reason, "question": f"{reason} Please inspect the visible browser "
                        "and tell me when to resume."}
            return {"reason": reason}
        target.update(consequential=False, target=label)
        dispatch.update(irctc_attempt=attempt, irctc_transition_label=label,
                        irctc_next_path=next_path, irctc_guidance=guidance)
        return None

    def _verify_effect(self, action, before, after, dispatch):
        if not after.get("exec_success"):
            return {"decision": "RETRY", "success": False, "effect": "failed",
                    "reason": str(after.get("exec_error") or "browser dispatch failed")}
        name = action.name
        focus_before = before.get("active_element") or {}
        focus_after = after.get("active_element") or {}
        same_focus = (focus_before.get("key"), focus_before.get("framePath")) == (
            focus_after.get("key"), focus_after.get("framePath"))
        navigated = any(before.get(key) != after.get(key) for key in ("url", "page_id"))
        if dispatch.get("irctc_attempt"):
            reached = irctc_path(after["url"]) == dispatch["irctc_next_path"]
            return {"decision": "PASS" if reached else "UNVERIFIED", "success": reached,
                    "effect": "observed" if reached else "unknown",
                    "reason": ("IRCTC advanced to the next booking screen" if reached else
                               f"{dispatch['irctc_transition_label']} clicked. {dispatch['irctc_guidance']}")}
        if dispatch.get("submission_key"):
            confirmed = self._new_completion(dispatch["completion_before"])
            if confirmed:
                self.pending_submission = None
            return {"decision": "PASS" if confirmed else "UNVERIFIED", "success": confirmed,
                    "effect": "observed" if confirmed or navigated else "unknown",
                    "reason": ("submission receipt observed" if confirmed else
                               "submission dispatched; outcome unconfirmed")}
        elif name == "type":
            old, new = focus_before.get("value"), focus_after.get("value")
            value = action.arguments["content"]
            observed = (same_focus and bool(value) and isinstance(old, str) and
                        isinstance(new, str) and new != old and value in new)
        elif name == "scroll":
            observed = before.get("scroll_position") != after.get("scroll_position")
        elif name == "selectoption":
            observed = dispatch.get("selection_observed", False)
        elif name in ("click", "doubleclick", "longpress"):
            observed = navigated or (not same_focus and focus_after.get("editable"))
            if not observed and dispatch.get("control"):
                page = self.browser.get_page(after.get("page_id"))
                state = read_control(page, dispatch.get("point")) or {}
                old = dispatch["control"]
                observed = (old.get("key") == state.get("key") and
                            old.get("framePath") == state.get("framePath") and
                            any(old.get(key) != state.get(key) for key in ("checked", "ariaState")))
        else:
            observed = navigated
        return {"decision": "PASS" if observed else "UNVERIFIED", "success": bool(observed),
                "effect": "observed" if observed else "unknown",
                "reason": ("browser effect observed" if observed else
                           "browser action dispatched; effect unconfirmed")}

    def _new_completion(self, earlier) -> bool:
        current = self._completion_evidence()
        return current is not None and current != earlier

    def _reconcile_submission(self) -> None:
        key = self.pending_submission
        if key is not None and self._new_completion(self.submissions[key]):
            persistence = self.execution_loop.persistence
            if persistence is not None and persistence.unresolved_consequential_action():
                pending = persistence.current_state.pending_action
                persistence.record_action_verified(pending.get("subgoal_id", ""), pending["action"],
                                                   {"decision": "PASS", "reason": "completion evidence appeared"})
            self.pending_submission = None

    def _completion_verified(self) -> bool:
        return self.pending_submission is None and self._completion_evidence() is not None

    def _completion_evidence(self):
        if not (self.success_selector or self.success_download):
            return None
        evidence = []
        try:
            if self.success_selector:
                element = self.browser.get_page().locator(self.success_selector)
                if element.count() != 1 or not element.is_visible():
                    return None
                tag = element.evaluate("el => el.tagName.toLowerCase()")
                observed = (element.input_value() if tag in ("input", "textarea", "select")
                            else element.inner_text())
                if self.success_text and self.success_text.casefold() not in observed.casefold():
                    return None
                evidence.append(observed)
            if self.success_download:
                records = self.browser.download_records_since(self.download_cursor)
                expected = Path(self.success_download).name
                files = tuple(record["path"] for record in records
                              if record.get("filename") == expected and record.get("path") and
                              Path(record["path"]).is_file() and not record.get("error"))
                if not files:
                    return None
                evidence.append(files)
            return tuple(evidence)
        except Exception:
            return None

