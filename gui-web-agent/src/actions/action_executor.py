"""Action executor: translates validated Actions into Playwright calls.

Only supports the whitelisted action types (click/type/press/scroll/wait
plus terminal ask/done/fail routing). No eval/exec of model output.
Each execute() returns a result dict and captures a post-action screenshot.
"""

import logging
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Any, Optional
from PIL import Image
import io
import time

from .action_schema import Action, ActionType

logger = logging.getLogger(__name__)


def _show_x_cursor(x, y, pause=1.0):
    """Move the real X11 cursor so VNC viewers see the click position.

    Playwright's mouse.click is synthetic (CDP) and never moves the X
    pointer, so x11vnc shows page changes but no cursor glide. Best effort:
    no DISPLAY or no xdotool -> silently skip (headless safe).
    """
    if not os.environ.get("DISPLAY"):
        return
    if shutil.which("xdotool") is None:
        return
    try:
        subprocess.run(
            ["xdotool", "mousemove", "--sync", str(int(x)), str(int(y))],
            timeout=2, check=False,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        time.sleep(pause)
    except Exception:
        pass


class ActionExecutor:
    def __init__(
        self,
        browser,
        viewport_width: int = 1280,
        viewport_height: int = 720,
        default_wait_ms: int = 1000,
        type_delay_ms: int = 100,
        move_steps: int = 50,
        cursor_pause: float = 1.0,
        upload_roots=None,
    ):
        self.browser = browser
        self.viewport_width = viewport_width
        self.viewport_height = viewport_height
        self.default_wait_ms = default_wait_ms
        self.type_delay_ms = type_delay_ms
        self.move_steps = move_steps
        self.cursor_pause = cursor_pause
        self.upload_roots = [Path(p).expanduser().resolve()
                             for p in (upload_roots or [])]

    def execute(self, action: Action) -> Dict[str, Any]:
        """Execute a validated action. Returns result dict."""
        started = time.monotonic()
        at = getattr(action, "action_type", "")
        if at == "ask_user" or str(at) == "ask_user":
            raise ValueError(
                "ask_user must be handled by the controller (HITL prompt), "
                "never sent to the browser executor")
        page_id = getattr(action, "page_id", None)
        page = self.browser.get_page(page_id) if page_id else self.browser.get_page()
        if page_id and hasattr(self.browser, "select_page"):
            self.browser.select_page(page_id)
        before_url = (self.browser.get_url(page_id)
                      if page_id else self.browser.get_url())
        network_cursor = (self.browser.network_cursor()
                          if hasattr(self.browser, "network_cursor") else 0)
        download_cursor = (self.browser.download_cursor()
                           if hasattr(self.browser, "download_cursor") else 0)
        result: Dict[str, Any] = {
            "action_type": action.action_type,
            "success": False,
            "before_url": before_url,
            "after_url": before_url,
            "error": None,
        }
        if hasattr(self.browser, "correlation_id"):
            result["correlation_id"] = self.browser.correlation_id

        try:
            if action.action_type == "click":
                self._click(page, action)
            elif action.action_type == "type":
                self._type(page, action)
            elif action.action_type == "press":
                self._press(page, action)
            elif action.action_type == "scroll":
                self._scroll(page, action)
            elif action.action_type == "wait":
                self._wait(page, action)
            elif action.action_type == "hover":
                self._hover(page, action)
            elif action.action_type == "drag_drop":
                self._drag_drop(page, action)
            elif action.action_type == "upload_file":
                self._upload_file(page, action)
            elif action.action_type == "select_option":
                self._select_option(page, action)
            elif action.action_type in ("done", "fail"):
                result["success"] = True
                result["terminal"] = True
                result["after_url"] = self.browser.get_url()
                return result
            else:
                raise ValueError(f"Unsupported action: {action.action_type}")

            # SPAs and WebSocket pages may never reach networkidle. Use the
            # shared bounded DOM/network quiet-window tracker instead.
            try:
                target = ({"selector": action.selector}
                          if getattr(action, "selector", None) else None)
                # Clicks commonly start delayed React/API/WebSocket update
                # chains. A 300 ms quiet gap falsely declared stability
                # between 0.5-1 s updates; require a longer click quiet window
                # while keeping typing/scroll interactions responsive.
                quiet_ms = 300
                if action.action_type == "click":
                    target_text = str(getattr(action, "target", "") or "")
                    # Keep a quiet window longer than typical 0.5-1.1 s live
                    # update intervals.  Consequential controls get a larger
                    # window so optimistic UI cannot immediately masquerade
                    # as a committed backend outcome when no explicit network
                    # expectation was supplied.
                    quiet_ms = 1500
                    if re.search(
                        r"\b(submit|book|purchase|place order|upload|download)\b",
                        target_text, re.IGNORECASE,
                    ):
                        quiet_ms = 3500
                result["stability"] = self.browser.wait_until_stable(
                    target=target, quiet_ms=quiet_ms,
                    timeout_ms=min(getattr(self.browser, "timeout_ms", 10000),
                                   10000))
            except Exception as exc:
                logger.debug("Stability wait unavailable: %s", exc)
            result["success"] = True
            result["after_url"] = self.browser.get_url()
            result["url_changed"] = result["after_url"] != before_url
            if hasattr(self.browser, "save_downloads"):
                try:
                    self.browser.save_downloads()
                    result["downloads"] = self.browser.download_records_since(
                        download_cursor)
                except Exception as exc:
                    result["downloads"] = [{"error": str(exc)}]
            if getattr(action, "server_expectation", None):
                from verification.server_outcome import verify_server_outcome
                events = (lambda: self.browser.network_events_since(network_cursor)
                          if hasattr(self.browser, "network_events_since") else [])
                result["server_verification"] = verify_server_outcome(
                    page, events, action.server_expectation,
                    timeout_ms=int(action.server_expectation.get("timeout_ms", 0)))
            try:
                result["screenshot_bytes"] = page.screenshot()
            except Exception as e:
                logger.warning(f"Post-action screenshot failed: {e}")
        except Exception as e:
            logger.error(f"Action {action.action_type} failed: {e}")
            result["success"] = False
            result["error"] = str(e)

        result["duration_ms"] = round((time.monotonic() - started) * 1000, 2)
        return result

    def _validate_point(self, x: float, y: float) -> None:
        if x is None or y is None:
            raise ValueError("click/type requires x and y coordinates")
        if not (0 <= x < self.viewport_width and 0 <= y < self.viewport_height):
            raise ValueError(
                f"Coordinates ({x},{y}) outside viewport "
                f"{self.viewport_width}x{self.viewport_height}"
            )

    def _click(self, page, action: Action) -> None:
        self._arm_dialog(page, action)
        locator = self._locator(page, action)
        if locator is not None:
            logger.info("Click locator target")
            locator.click()
            return
        self._validate_point(action.x, action.y)
        _show_x_cursor(action.x, action.y, pause=self.cursor_pause)
        logger.info(f"Click at ({action.x:.0f}, {action.y:.0f})")
        try:
            page.mouse.move(float(action.x), float(action.y), steps=self.move_steps)
        except TypeError:
            page.mouse.move(float(action.x), float(action.y))
        page.wait_for_timeout(600)
        page.mouse.click(float(action.x), float(action.y))
        page.wait_for_timeout(500)

    def _type(self, page, action: Action) -> None:
        if not action.value:
            raise ValueError("type action requires 'value' text")
        locator = self._locator(page, action)
        if locator is not None:
            logger.info("Type %d character(s) into locator target",
                        len(action.value))
            if locator.evaluate("(el) => el.tagName === 'SELECT'"):
                locator.select_option(label=action.value)
            else:
                locator.fill(action.value)
            return
        self._validate_point(action.x, action.y)
        _show_x_cursor(action.x, action.y, pause=self.cursor_pause)
        logger.info("Type %d character(s) at (%.0f, %.0f)",
                    len(action.value), action.x, action.y)
        page.mouse.click(float(action.x), float(action.y))
        page.wait_for_timeout(300)
        # select existing text then type ("ControlOrMeta" only exists in
        # Playwright>=1.42, so pick the modifier per platform for compat)
        select_all = "Meta+a" if sys.platform == "darwin" else "Control+a"
        page.keyboard.press(select_all)
        page.keyboard.type(action.value, delay=self.type_delay_ms)
        page.wait_for_timeout(300)

    def _press(self, page, action: Action) -> None:
        from .action_schema import normalize_press_key
        key = normalize_press_key(getattr(action, "key", None))
        # Acts on the focused element (e.g. the just-typed search box);
        # any x/y on the action are intentionally ignored and the mouse
        # is never moved, so noVNC viewers see no spurious cursor jumps.
        logger.info(f"Press '{key}' on focused element")
        page.keyboard.press(key)
        page.wait_for_timeout(500)

    def _scroll(self, page, action: Action) -> None:
        dx = float(action.dx or 0.0)
        dy = float(action.dy if action.dy is not None else 500.0)
        # Grounded coordinates allow nested/virtualized panels to receive
        # the wheel event. Preserve viewport-center scrolling as fallback.
        cx = float(action.x) if action.x is not None else self.viewport_width / 2
        cy = float(action.y) if action.y is not None else self.viewport_height / 2
        logger.info(f"Scroll dx={dx} dy={dy} at ({cx:.0f},{cy:.0f})")
        _show_x_cursor(cx, cy, pause=self.cursor_pause)
        page.mouse.move(cx, cy)
        page.mouse.wheel(dx, dy)
        page.wait_for_timeout(500)

    def _wait(self, page, action: Action) -> None:
        ms = self.default_wait_ms
        if action.value:
            try:
                ms = int(float(action.value) * 1000) if float(action.value) < 100 else int(float(action.value))
            except ValueError:
                pass
        logger.info(f"Wait {ms}ms")
        page.wait_for_timeout(ms)

    def _frame(self, page, action: Action):
        if action.frame_url:
            for frame in page.frames:
                if frame.url == action.frame_url:
                    return frame
        if action.frame_name:
            for frame in page.frames:
                if frame.name == action.frame_name:
                    return frame
        return page

    def _locator(self, page, action: Action):
        if not action.selector:
            return None
        try:
            raw_loc = self._frame(page, action).locator(action.selector)
            cnt = raw_loc.count()
            if cnt == 1 and raw_loc.first.is_visible():
                return raw_loc.first
            elif cnt > 1:
                # Ambiguous selector matches multiple elements!
                # If coordinates are provided, do not arbitrarily pick .first;
                # let exact coordinate click target the specific disambiguated element.
                if getattr(action, "x", None) is not None and getattr(action, "y", None) is not None:
                    logger.info("Ambiguous selector matched %d elements; preferring exact coordinates (%.0f, %.0f)",
                                cnt, float(action.x), float(action.y))
                    return None
                logger.warning("Ambiguous selector matched %d elements without coordinates; falling back to first visible", cnt)
                return raw_loc.first
        except Exception as exc:
            logger.debug("Locator hint unavailable; using coordinates: %s", exc)
        return None

    @staticmethod
    def _arm_dialog(page, action: Action) -> None:
        response = getattr(action, "dialog_response", None)
        if not response:
            return
        def handle(dialog):
            if response == "accept":
                dialog.accept(getattr(action, "dialog_text", None))
            else:
                dialog.dismiss()
        page.once("dialog", handle)

    def _hover(self, page, action: Action) -> None:
        locator = self._locator(page, action)
        if locator is not None:
            locator.hover()
            return
        self._validate_point(action.x, action.y)
        page.mouse.move(float(action.x), float(action.y), steps=self.move_steps)
        page.wait_for_timeout(300)

    def _drag_drop(self, page, action: Action) -> None:
        self._validate_point(action.x, action.y)
        self._validate_point(action.target_x, action.target_y)
        page.mouse.move(float(action.x), float(action.y), steps=self.move_steps)
        page.mouse.down()
        page.mouse.move(float(action.target_x), float(action.target_y),
                        steps=max(10, self.move_steps))
        page.mouse.up()
        page.wait_for_timeout(500)

    def _validated_upload_path(self, raw: str) -> Path:
        candidate = Path(raw).expanduser().resolve()
        if not candidate.is_file():
            raise ValueError(f"Upload file does not exist: {candidate}")
        if not self.upload_roots:
            raise PermissionError(
                "File upload is disabled; configure --upload-root")
        if not any(candidate == root or root in candidate.parents
                   for root in self.upload_roots):
            raise PermissionError(
                f"Upload path is outside configured roots: {candidate}")
        return candidate

    def _upload_file(self, page, action: Action) -> None:
        candidate = self._validated_upload_path(action.file_path)
        locator = self._locator(page, action)
        if locator is None:
            raise ValueError("upload_file requires a resolvable file-input selector")
        if str(locator.get_attribute("type") or "").lower() != "file":
            raise ValueError("upload_file target is not input[type=file]")
        locator.set_input_files(str(candidate))

    def _select_option(self, page, action: Action) -> None:
        locator = self._locator(page, action)
        if locator is None:
            raise ValueError("select_option requires a resolvable selector")
        try:
            locator.select_option(value=action.option)
        except Exception:
            locator.select_option(label=action.option)
