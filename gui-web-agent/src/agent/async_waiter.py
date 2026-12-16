"""Asynchronous UI and State-Aware Condition Waiting Manager.

Implements a state-aware waiting strategy distinguishing 6 distinct stages:
1. Element Exists (attached to DOM)
2. Element is Visible (rendered, styled, dimensions > 0 or non-empty content)
3. Element is Enabled and Interactable (not disabled, pointer-events active, not obscured)
4. Network Activity Settled (in-flight fetch/XHR == 0 within bounded quiet window)
5. Expected DOM or Content Change Occurred (text, attribute, or count transition)
6. Application-Level Operation Completed (loading indicators and spinners cleared)

Features:
- Configurable bounded timeouts (no infinite hangs)
- Avoids relying exclusively on networkidle (prevents WebSocket/analytics hangs)
- Avoids fixed sleeps; uses tight non-blocking predicate polling
- Prevents duplicate clicks during unresolved operations
- Detailed diagnostic capture on timeout (selector, state reached, active spinners, URL)
"""

import logging
import time
import re
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

logger = logging.getLogger(__name__)


class WaitStage(str, Enum):
    EXISTS = "exists"
    VISIBLE = "visible"
    INTERACTABLE = "interactable"
    NETWORK_SETTLED = "network_settled"
    DOM_CHANGED = "dom_changed"
    APP_COMPLETED = "app_completed"


DEFAULT_LOADING_SELECTORS = (
    "[aria-busy='true'], [role='progressbar'], [data-loading='true'], "
    ".loading, .loader, .spinner, .spinning, [data-testid='spinner']"
)

TRANSIENT_STATUS_PATTERNS = re.compile(
    r"\b(loading|updating|processing|saving|submitting|please\s+wait|in\s+progress)\b",
    re.IGNORECASE
)


class AsyncWaiter:
    """State-aware waiting manager supporting multi-stage synchronization."""

    def __init__(self, default_timeout_ms: int = 5000, poll_interval_ms: int = 50):
        self.default_timeout_ms = default_timeout_ms
        self.poll_interval_ms = poll_interval_ms

    # ------------------------------------------------------------------
    # Stage 1, 2, 3: Element State (Exists, Visible, Interactable)
    # ------------------------------------------------------------------
    def wait_for_element_state(
        self,
        page: Any,
        selector: str,
        target_state: Union[str, WaitStage] = "visible",
        timeout_ms: Optional[int] = None,
        poll_interval_ms: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Wait for an element to reach the requested stage:

        - 'exists' / 'attached': Present in DOM.
        - 'visible': Rendered, display != none, visibility != hidden, dimensions > 0 or has content.
        - 'interactable': Visible, not disabled, pointer-events != none, not obscured by overlay.
        """
        if isinstance(target_state, WaitStage):
            target_state = target_state.value
        target_state = target_state.lower()
        if target_state in ("attached", "present"):
            target_state = "exists"

        timeout = timeout_ms if timeout_ms is not None else self.default_timeout_ms
        poll_ms = poll_interval_ms if poll_interval_ms is not None else self.poll_interval_ms
        t0 = time.monotonic()
        deadline = t0 + (timeout / 1000.0)

        diagnostics: Dict[str, Any] = {"selector": selector, "target_state": target_state}
        last_eval: Dict[str, Any] = {}

        eval_script = """(sel) => {
            let el = null;
            try {
                el = document.querySelector(sel);
            } catch (e) {
                return { exists: false, error: e.message };
            }
            if (!el) {
                return { exists: false, visible: false, interactable: false };
            }

            const exists = true;
            const rect = el.getBoundingClientRect();
            const style = window.getComputedStyle(el);
            const isDisplayed = style.display !== 'none';
            const isVisibleStyle = style.visibility !== 'hidden' && style.opacity !== '0';
            const hasDimensions = rect.width > 0 && rect.height > 0;
            const hasText = (el.innerText || el.textContent || '').trim().length > 0;
            const visible = isDisplayed && isVisibleStyle && (hasDimensions || hasText);

            const isDisabled = el.disabled === true ||
                               el.getAttribute('aria-disabled') === 'true' ||
                               el.classList.contains('disabled');
            const pointerEventsOk = style.pointerEvents !== 'none';

            let notObscured = true;
            if (visible && hasDimensions) {
                const cx = rect.left + rect.width / 2;
                const cy = rect.top + rect.height / 2;
                if (cx >= 0 && cy >= 0 && cx <= window.innerWidth && cy <= window.innerHeight) {
                    const topEl = document.elementFromPoint(cx, cy);
                    if (topEl && topEl !== el && !el.contains(topEl) && !topEl.contains(el)) {
                        notObscured = false;
                    }
                }
            }

            const interactable = visible && !isDisabled && pointerEventsOk && notObscured;

            return {
                exists: true,
                visible: visible,
                interactable: interactable,
                is_disabled: isDisabled,
                pointer_events_ok: pointerEventsOk,
                not_obscured: notObscured,
                rect: { x: rect.x, y: rect.y, width: rect.width, height: rect.height },
                tag: el.tagName.toLowerCase()
            };
        }"""

        while time.monotonic() < deadline:
            try:
                res = page.evaluate(eval_script, selector)
                last_eval = res or {}
                if last_eval.get("error"):
                    elapsed = int((time.monotonic() - t0) * 1000)
                    return {
                        "status": "error",
                        "success": False,
                        "elapsed_ms": elapsed,
                        "stage_requested": target_state,
                        "stage_reached": "none",
                        "failure_reason": f"Selector query error: {last_eval['error']}",
                        "diagnostics": {**diagnostics, **last_eval}
                    }

                stage_reached = "none"
                if last_eval.get("interactable"):
                    stage_reached = "interactable"
                elif last_eval.get("visible"):
                    stage_reached = "visible"
                elif last_eval.get("exists"):
                    stage_reached = "exists"

                # Check if target state satisfied
                satisfied = False
                if target_state == "exists" and last_eval.get("exists"):
                    satisfied = True
                elif target_state == "visible" and last_eval.get("visible"):
                    satisfied = True
                elif target_state == "interactable" and last_eval.get("interactable"):
                    satisfied = True

                if satisfied:
                    elapsed = int((time.monotonic() - t0) * 1000)
                    return {
                        "status": "completed",
                        "success": True,
                        "elapsed_ms": elapsed,
                        "stage_requested": target_state,
                        "stage_reached": stage_reached,
                        "failure_reason": None,
                        "diagnostics": {**diagnostics, **last_eval}
                    }
            except Exception as e:
                diagnostics["last_error"] = str(e)

            page.wait_for_timeout(poll_ms)

        elapsed = int((time.monotonic() - t0) * 1000)
        try:
            diagnostics["url"] = page.url
        except Exception:
            pass

        stage_reached = "none"
        if last_eval.get("interactable"):
            stage_reached = "interactable"
        elif last_eval.get("visible"):
            stage_reached = "visible"
        elif last_eval.get("exists"):
            stage_reached = "exists"

        reason = (
            f"Timed out after {timeout}ms waiting for '{selector}' to reach '{target_state}' "
            f"(highest stage reached: '{stage_reached}')"
        )
        return {
            "status": "timeout",
            "success": False,
            "elapsed_ms": elapsed,
            "stage_requested": target_state,
            "stage_reached": stage_reached,
            "failure_reason": reason,
            "diagnostics": {**diagnostics, **last_eval}
        }

    # ------------------------------------------------------------------
    # Stage 4: Network Activity Settled
    # ------------------------------------------------------------------
    def wait_for_network_settled(
        self,
        page: Any,
        quiet_ms: int = 150,
        timeout_ms: Optional[int] = None,
        poll_interval_ms: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Wait for in-flight requests (fetch/XHR) to clear within a bounded quiet window.

        Never hangs indefinitely on WebSockets or periodic analytics.
        """
        timeout = timeout_ms if timeout_ms is not None else self.default_timeout_ms
        poll_ms = poll_interval_ms if poll_interval_ms is not None else self.poll_interval_ms
        t0 = time.monotonic()
        deadline = t0 + (timeout / 1000.0)

        eval_script = """() => {
            const s = window.__guiAgentStability || {};
            const inFlight = Number(s.inFlight || 0);
            const lastNet = Number(s.lastNetwork || 0);
            const now = performance.now();
            return {
                in_flight: inFlight,
                quiet_ms: Math.max(0, now - lastNet),
                now: now
            };
        }"""

        last_info: Dict[str, Any] = {}
        while time.monotonic() < deadline:
            try:
                info = page.evaluate(eval_script)
                last_info = info or {}
                in_flight = last_info.get("in_flight", 0)
                elapsed_quiet = last_info.get("quiet_ms", 0.0)

                if in_flight == 0 and elapsed_quiet >= quiet_ms:
                    elapsed = int((time.monotonic() - t0) * 1000)
                    return {
                        "status": "completed",
                        "success": True,
                        "elapsed_ms": elapsed,
                        "stage_requested": "network_settled",
                        "stage_reached": "network_settled",
                        "failure_reason": None,
                        "diagnostics": last_info
                    }
            except Exception as e:
                last_info["error"] = str(e)

            page.wait_for_timeout(poll_ms)

        elapsed = int((time.monotonic() - t0) * 1000)
        return {
            "status": "timeout",
            "success": False,
            "elapsed_ms": elapsed,
            "stage_requested": "network_settled",
            "stage_reached": "none",
            "failure_reason": f"Network activity did not settle within {timeout}ms (in_flight={last_info.get('in_flight', 0)})",
            "diagnostics": last_info
        }

    # ------------------------------------------------------------------
    # Stage 5: Expected DOM or Content Change Occurred
    # ------------------------------------------------------------------
    def wait_for_dom_change(
        self,
        page: Any,
        expected_text: Optional[str] = None,
        selector: Optional[str] = None,
        expected_attr: Optional[Tuple[str, str]] = None,
        expected_min_count: Optional[int] = None,
        timeout_ms: Optional[int] = None,
        poll_interval_ms: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Wait for expected observable DOM or content change to manifest."""
        timeout = timeout_ms if timeout_ms is not None else self.default_timeout_ms
        poll_ms = poll_interval_ms if poll_interval_ms is not None else self.poll_interval_ms
        t0 = time.monotonic()
        deadline = t0 + (timeout / 1000.0)

        diagnostics: Dict[str, Any] = {
            "expected_text": expected_text,
            "selector": selector,
            "expected_attr": expected_attr,
            "expected_min_count": expected_min_count
        }

        while time.monotonic() < deadline:
            try:
                # Text change check
                if expected_text:
                    if selector:
                        txt = page.locator(selector).first.inner_text() if page.locator(selector).count() > 0 else ""
                    else:
                        txt = page.inner_text("body")
                    if expected_text.lower() in txt.lower():
                        elapsed = int((time.monotonic() - t0) * 1000)
                        return {
                            "status": "completed",
                            "success": True,
                            "elapsed_ms": elapsed,
                            "stage_requested": "dom_changed",
                            "stage_reached": "dom_changed",
                            "failure_reason": None,
                            "diagnostics": {**diagnostics, "matched_text": expected_text}
                        }

                # Attribute change check
                if expected_attr and selector:
                    attr_name, expected_val = expected_attr
                    loc = page.locator(selector)
                    if loc.count() > 0:
                        actual_val = loc.first.get_attribute(attr_name) or ""
                        if expected_val.lower() in actual_val.lower():
                            elapsed = int((time.monotonic() - t0) * 1000)
                            return {
                                "status": "completed",
                                "success": True,
                                "elapsed_ms": elapsed,
                                "stage_requested": "dom_changed",
                                "stage_reached": "dom_changed",
                                "failure_reason": None,
                                "diagnostics": {**diagnostics, "actual_attr": actual_val}
                            }

                # Count check
                if expected_min_count is not None and selector:
                    cnt = page.locator(selector).count()
                    if cnt >= expected_min_count:
                        elapsed = int((time.monotonic() - t0) * 1000)
                        return {
                            "status": "completed",
                            "success": True,
                            "elapsed_ms": elapsed,
                            "stage_requested": "dom_changed",
                            "stage_reached": "dom_changed",
                            "failure_reason": None,
                            "diagnostics": {**diagnostics, "count": cnt}
                        }
            except Exception as e:
                diagnostics["last_error"] = str(e)

            page.wait_for_timeout(poll_ms)

        elapsed = int((time.monotonic() - t0) * 1000)
        return {
            "status": "timeout",
            "success": False,
            "elapsed_ms": elapsed,
            "stage_requested": "dom_changed",
            "stage_reached": "none",
            "failure_reason": f"Expected DOM change did not occur within {timeout}ms",
            "diagnostics": diagnostics
        }

    # ------------------------------------------------------------------
    # Stage 6: Application-Level Operation Completed
    # ------------------------------------------------------------------
    def wait_for_app_completion(
        self,
        page: Any,
        busy_selectors: str = DEFAULT_LOADING_SELECTORS,
        status_selector: Optional[str] = None,
        timeout_ms: Optional[int] = None,
        poll_interval_ms: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Wait for application loading indicators to clear and status to resolve."""
        timeout = timeout_ms if timeout_ms is not None else self.default_timeout_ms
        poll_ms = poll_interval_ms if poll_interval_ms is not None else self.poll_interval_ms
        t0 = time.monotonic()
        deadline = t0 + (timeout / 1000.0)

        eval_script = """(selectors) => {
            const els = Array.from(document.querySelectorAll(selectors));
            const activeBusy = els.some(el => {
                const r = el.getBoundingClientRect();
                const st = window.getComputedStyle(el);
                return r.width > 0 && r.height > 0 && st.visibility !== 'hidden' && st.display !== 'none';
            });
            return { has_busy: activeBusy, count: els.length };
        }"""

        diagnostics: Dict[str, Any] = {"busy_selectors": busy_selectors}
        while time.monotonic() < deadline:
            try:
                busy_res = page.evaluate(eval_script, busy_selectors)
                has_busy = busy_res.get("has_busy", False)

                transient_active = False
                if status_selector:
                    loc = page.locator(status_selector)
                    if loc.count() > 0:
                        txt = loc.first.inner_text() or ""
                        if TRANSIENT_STATUS_PATTERNS.search(txt):
                            transient_active = True

                if not has_busy and not transient_active:
                    elapsed = int((time.monotonic() - t0) * 1000)
                    return {
                        "status": "completed",
                        "success": True,
                        "elapsed_ms": elapsed,
                        "stage_requested": "app_completed",
                        "stage_reached": "app_completed",
                        "failure_reason": None,
                        "diagnostics": diagnostics
                    }
            except Exception as e:
                diagnostics["last_error"] = str(e)

            page.wait_for_timeout(poll_ms)

        elapsed = int((time.monotonic() - t0) * 1000)
        return {
            "status": "timeout",
            "success": False,
            "elapsed_ms": elapsed,
            "stage_requested": "app_completed",
            "stage_reached": "none",
            "failure_reason": f"Application operation remained busy after {timeout}ms",
            "diagnostics": diagnostics
        }

    # ------------------------------------------------------------------
    # Duplicate Click Prevention
    # ------------------------------------------------------------------
    def safe_click(
        self,
        page: Any,
        selector: str,
        expected_state: Optional[str] = "visible",
        timeout_ms: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Safely click an element while preventing duplicate clicks during unresolved operations.

        Refuses click if element is already disabled, in-flight, or processing.
        """
        # 1. First ensure element is interactable
        interact_res = self.wait_for_element_state(
            page, selector, target_state="interactable", timeout_ms=min(timeout_ms or self.default_timeout_ms, 3000)
        )
        if not interact_res.get("success"):
            return {
                "status": "failed",
                "success": False,
                "click_executed": False,
                "failure_reason": f"Cannot click: element '{selector}' is not interactable ({interact_res.get('failure_reason')})",
                "diagnostics": interact_res.get("diagnostics")
            }

        # 2. Check for active in-flight or disabled guards
        guard_check = """(sel) => {
            const el = document.querySelector(sel);
            if (!el) return { found: false };
            const isPending = el.getAttribute('data-agent-pending') === 'true';
            const isBusy = el.getAttribute('aria-busy') === 'true';
            const txt = (el.innerText || el.textContent || '').toLowerCase();
            const isProcessing = /processing|submitting|saving|please wait/.test(txt);
            return {
                found: true,
                is_pending: isPending,
                is_busy: isBusy,
                is_processing: isProcessing
            };
        }"""
        guard = page.evaluate(guard_check, selector)
        if guard.get("is_pending") or guard.get("is_busy") or guard.get("is_processing"):
            logger.warning(f"Duplicate click prevented on '{selector}': operation already in-flight")
            return {
                "status": "duplicate_prevented",
                "success": False,
                "click_executed": False,
                "failure_reason": f"Duplicate click prevented: operation on '{selector}' is already unresolved/in-flight",
                "diagnostics": guard
            }

        # 3. Mark in-flight guard, execute click, and clear guard
        try:
            page.evaluate("(sel) => { const el = document.querySelector(sel); if (el) el.setAttribute('data-agent-pending', 'true'); }", selector)
            page.click(selector)
            click_executed = True
        except Exception as e:
            return {
                "status": "error",
                "success": False,
                "click_executed": False,
                "failure_reason": f"Click failed: {e}",
                "diagnostics": {"error": str(e)}
            }
        finally:
            page.wait_for_timeout(50)
            try:
                page.evaluate("(sel) => { const el = document.querySelector(sel); if (el) el.removeAttribute('data-agent-pending'); }", selector)
            except Exception:
                pass

        return {
            "status": "completed",
            "success": True,
            "click_executed": click_executed,
            "failure_reason": None,
            "diagnostics": {"selector": selector}
        }

    # ------------------------------------------------------------------
    # Legacy & Specialized Waiting Preserved
    # ------------------------------------------------------------------
    def wait_for_predicate(
        self,
        page: Any,
        predicate: Callable[[Any], Tuple[bool, Optional[str]]],
        timeout_ms: Optional[int] = None,
        description: str = "condition"
    ) -> Dict[str, Any]:
        """Poll a Python predicate function against the page until True or timeout."""
        timeout = timeout_ms if timeout_ms is not None else self.default_timeout_ms
        poll_ms = self.poll_interval_ms
        t0 = time.monotonic()
        deadline = t0 + (timeout / 1000.0)

        diagnostics: Dict[str, Any] = {}
        while time.monotonic() < deadline:
            try:
                done, fail_reason = predicate(page)
                if fail_reason:
                    elapsed = int((time.monotonic() - t0) * 1000)
                    return {
                        "status": "failed",
                        "success": False,
                        "elapsed_ms": elapsed,
                        "failure_reason": fail_reason,
                        "diagnostics": diagnostics
                    }
                if done:
                    elapsed = int((time.monotonic() - t0) * 1000)
                    return {
                        "status": "completed",
                        "success": True,
                        "elapsed_ms": elapsed,
                        "failure_reason": None,
                        "diagnostics": diagnostics
                    }
            except Exception as e:
                diagnostics["last_error"] = str(e)

            page.wait_for_timeout(poll_ms)

        elapsed = int((time.monotonic() - t0) * 1000)
        try:
            diagnostics["url"] = page.url
            diagnostics["visible_text_snippet"] = page.inner_text("body")[:300]
        except Exception:
            pass

        return {
            "status": "timeout",
            "success": False,
            "elapsed_ms": elapsed,
            "failure_reason": f"Timed out waiting for {description} after {timeout}ms",
            "diagnostics": diagnostics
        }

    def wait_for_search_results(
        self,
        page: Any,
        query: str,
        results_selector: str = "#searchResults",
        status_selector: str = "#searchStatus",
        timeout_ms: int = 8000
    ) -> Dict[str, Any]:
        """Wait for delayed search results to load and populate."""
        def check_search(p):
            res_loc = p.locator(results_selector)
            stat_loc = p.locator(status_selector)

            stat_text = stat_loc.inner_text() if stat_loc.count() > 0 else ""
            if "error" in stat_text.lower() or "failed" in stat_text.lower():
                return False, f"Search error observed: {stat_text}"

            if res_loc.count() > 0:
                is_visible = res_loc.first.is_visible()
                cls = res_loc.first.get_attribute("class") or ""
                txt = res_loc.first.inner_text() or ""
                if is_visible and "hidden" not in cls.split() and len(txt.strip()) > 0:
                    return True, None

            if "completed" in stat_text.lower():
                return True, None

            return False, None

        return self.wait_for_predicate(page, check_search, timeout_ms=timeout_ms, description="search results")

    def wait_for_ui_update(
        self,
        page: Any,
        status_selector: str = "#updateStatus",
        target_state: str = "State: UPDATED",
        transient_state: str = "UPDATING",
        timeout_ms: int = 6000
    ) -> Dict[str, Any]:
        """Wait for asynchronous UI state to reach target (not transient state)."""
        def check_update(p):
            stat_loc = p.locator(status_selector)
            if stat_loc.count() == 0:
                return False, None
            txt = (stat_loc.first.inner_text() or "").strip()
            if target_state.lower() in txt.lower():
                return True, None
            if transient_state.lower() in txt.lower():
                return False, None
            return False, None

        return self.wait_for_predicate(page, check_update, timeout_ms=timeout_ms, description=f"UI state {target_state}")

    def safe_submit_and_wait(
        self,
        page: Any,
        submit_button_selector: str,
        status_selector: str,
        expected_success_marker: str,
        failure_marker: str = "failed",
        timeout_ms: int = 10000
    ) -> Dict[str, Any]:
        """Prevent duplicate submission: submit once, wait for completion, check status."""
        def check_submission_result(p):
            stat_loc = p.locator(status_selector)
            if stat_loc.count() == 0:
                return False, None
            txt = (stat_loc.first.inner_text() or "").strip()

            if failure_marker.lower() in txt.lower() or "error" in txt.lower():
                return False, f"Submission failed: {txt}"

            if expected_success_marker.lower() in txt.lower():
                return True, None

            return False, None

        # A disabled or processing submit button can indicate that an earlier
        # request is already in flight. Check its outcome before any click.
        done, failure = check_submission_result(page)
        if done or failure:
            return {"status": "completed" if done else "failed",
                    "success": bool(done), "submission_executed": False,
                    "failure_reason": failure}
        button = page.locator(submit_button_selector)
        if button.count() and (button.first.is_disabled() or
                               TRANSIENT_STATUS_PATTERNS.search(
                                   button.first.inner_text() or "")):
            outcome = self.wait_for_predicate(
                page, check_submission_result, timeout_ms=timeout_ms,
                description=f"submission status '{expected_success_marker}'")
            outcome["submission_executed"] = False
            return outcome

        click_res = self.safe_click(page, submit_button_selector, timeout_ms=timeout_ms)
        if not click_res.get("success"):
            return {
                "status": "failed",
                "success": False,
                "submission_executed": False,
                "failure_reason": click_res.get("failure_reason")
            }

        outcome = self.wait_for_predicate(
            page,
            check_submission_result,
            timeout_ms=timeout_ms,
            description=f"submission status '{expected_success_marker}'"
        )
        outcome["submission_executed"] = True
        return outcome
