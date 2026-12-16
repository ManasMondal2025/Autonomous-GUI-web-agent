"""Shared mutation boundary for the autonomous browser agent.

Every browser-changing feature enters through :class:`UnifiedExecutionLoop`.
The controller still owns planning and recovery policy; this class owns the
invariant part of a turn:

    fresh target check -> durable proposal -> execute -> observe -> verify
    -> durable verified/failed outcome

It also supports ``execute_fn`` for deterministic helpers (popup handlers,
date widgets, and reusable skills) so those helpers cannot silently bypass
the same journal and observation boundary used by model-proposed actions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger(__name__)


VerifyFn = Callable[[Dict[str, Any], Any, Dict[str, Any], Dict[str, Any], str], Dict[str, Any]]
ExecuteFn = Callable[[], Dict[str, Any]]


@dataclass
class ExecutionOutcome:
    executed: bool
    before: Dict[str, Any]
    after: Dict[str, Any]
    exec_result: Dict[str, Any] = field(default_factory=dict)
    verification: Dict[str, Any] = field(default_factory=dict)
    stale: bool = False
    reason: str = ""

    @property
    def success(self) -> bool:
        if not self.executed or self.stale:
            return False
        if self.exec_result.get("success") is False:
            return False
        decision = str(self.verification.get("decision", "")).upper()
        if decision:
            return decision == "PASS"
        return bool(self.verification.get("success", True))


class UnifiedExecutionLoop:
    """One auditable execution path for normal actions and helper features."""

    def __init__(self, observer: Any, executor: Any,
                 persistence: Any = None):
        self.observer = observer
        self.executor = executor
        self.persistence = persistence

    def set_persistence(self, persistence: Any) -> None:
        self.persistence = persistence

    def execute(
        self,
        action: Any,
        before: Dict[str, Any],
        *,
        subgoal_id: str = "",
        target: str = "",
        expected: Optional[Dict[str, Any]] = None,
        verify_fn: Optional[VerifyFn] = None,
        execute_fn: Optional[ExecuteFn] = None,
        action_dict: Optional[Dict[str, Any]] = None,
        require_fresh_target: bool = True,
        preflight_fn: Optional[Callable[[Dict[str, Any]], Optional[Dict[str, Any]]]] = None,
        journal: bool = True,
    ) -> ExecutionOutcome:
        expected = expected or {}
        action_dict = action_dict or self._action_dict(action, target)
        unresolved = self._unresolved_consequential_action() if journal else None
        if unresolved is not None:
            previous = unresolved.get("action") or {}
            previous_target = (previous.get("target") or
                               previous.get("selector") or
                               previous.get("action") or "action")
            reason = (
                "human reconciliation required for unresolved "
                f"consequential action: {previous_target}")
            logger.warning("[UNIFIED-LOOP] %s", reason)
            return ExecutionOutcome(
                executed=False, before=before, after=before,
                reason=reason,
                verification={"decision": "ASK", "success": False,
                              "reason": reason})

        # Re-observe immediately before mutation. A plan may have spent many
        # seconds in model inference; coordinates from its original screenshot
        # are not trusted after navigation or target identity changes.
        fresh = before
        # Legacy/fake observers used by component tests do not expose an
        # observation_id. They are already atomic snapshots, so preserve
        # their one-observation-per-action contract.
        if require_fresh_target and before.get("observation_id") is not None:
            try:
                fresh = self.observer.observe(save_screenshot=False)
            except Exception as exc:
                recovered = self._recover_browser()
                if recovered.get("recovered"):
                    try:
                        fresh = self.observer.observe(save_screenshot=False)
                    except Exception as retry_exc:
                        return ExecutionOutcome(
                            executed=False, before=before, after=before,
                            reason=f"fresh observation failed after browser "
                                   f"recovery: {retry_exc}")
                else:
                    return ExecutionOutcome(
                        executed=False, before=before, after=before,
                        reason=f"fresh observation failed: {exc}; "
                               f"{recovered.get('reason', 'recovery failed')}")
            stale_reason = ("page URL changed after planning"
                            if str(before.get("url", "")) != str(fresh.get("url", ""))
                            else "")
            if not stale_reason and before.get("page_id") != fresh.get("page_id"):
                stale_reason = "active browser tab changed after planning"
            if not stale_reason and before.get("viewport") != fresh.get("viewport"):
                stale_reason = "viewport changed after planning"
            if not stale_reason and before.get("scroll_position") != fresh.get("scroll_position"):
                stale_reason = "scroll position changed after planning"
            if not stale_reason:
                stale_reason = self._stale_reason(before, fresh, action, action_dict)
            if stale_reason and not self._rebind_target(before, fresh, action, action_dict):
                logger.info("[UNIFIED-LOOP] stale action rejected: %s", stale_reason)
                return ExecutionOutcome(
                    executed=False, before=fresh, after=fresh, stale=True,
                    reason=stale_reason)

        if preflight_fn is not None:
            try:
                blocked = preflight_fn(fresh)
            except Exception as exc:
                blocked = {"reason": f"preflight failed: {exc}"}
            if blocked:
                return ExecutionOutcome(
                    executed=False, before=fresh, after=fresh, reason=blocked["reason"],
                    verification={"decision": "BLOCKED", "success": False, **blocked})

        journal_action = self._journal_action(action_dict, target)
        try:
            if journal:
                self._persist("record_action_proposed", subgoal_id, journal_action)
                self._persist("record_action_dispatching", subgoal_id, journal_action)
        except Exception as exc:
            return ExecutionOutcome(
                executed=False, before=fresh, after=fresh,
                reason=str(exc),
                exec_result={"success": False, "error": str(exc)},
                verification={"decision": "RETRY", "success": False,
                              "reason": str(exc)})

        try:
            result = execute_fn() if execute_fn is not None \
                else self.executor.execute(action)
            if not isinstance(result, dict):
                result = {"success": bool(result)}
        except Exception as exc:
            result = {"success": False, "error": str(exc)}

        if result.get("dispatch_skipped"):
            if journal:
                self._persist("record_action_not_dispatched", result.get("error", ""))
            return ExecutionOutcome(
                executed=False, before=fresh, after=fresh, exec_result=result,
                verification={"decision": "BLOCKED", "success": False},
                reason=str(result.get("error") or "dispatch skipped"))

        if isinstance(result, dict) and result.get("success") is False:
            if not result.get("terminal"):
                recovered = self._recover_browser()
                if recovered.get("recovered"):
                    result["browser_recovered"] = True
                    result["recovery"] = recovered

        # DISPATCHED is recorded even when the browser API reports an error:
        # for consequential actions the remote site may have accepted the
        # request before the local connection failed.
        if journal:
            self._persist(
                "record_action_executed", subgoal_id, journal_action,
                browser_url=self._url(),
                state_summary={"executor_success": result.get("success"),
                               "executor_error": result.get("error")})

        try:
            after = self.observer.observe(save_screenshot=False)
        except Exception as exc:
            return ExecutionOutcome(
                executed=True, before=fresh, after=fresh,
                exec_result=result,
                verification={"decision": "RETRY", "success": False,
                              "reason": f"post-action observation failed: {exc}"},
                reason=f"post-action observation failed: {exc}")
        after["exec_success"] = bool(result.get("success", False))
        after["exec_error"] = result.get("error")

        if verify_fn is None:
            verification = {
                "decision": "PASS" if result.get("success") else "RETRY",
                "success": bool(result.get("success")),
                "confidence": 0.5,
                "reason": "executor status only",
            }
        else:
            try:
                verification = verify_fn(
                    fresh, action, after, expected, target)
            except Exception as exc:
                verification = {
                    "decision": "RETRY", "success": False,
                    "confidence": 0.0,
                    "reason": f"verification failed: {exc}",
                }

        server = result.get("server_verification")
        if isinstance(server, dict):
            verification = dict(verification or {})
            verification["server_verification"] = server
            if server.get("success") is not True:
                verification.update(
                    decision="RETRY", success=False,
                    reason=str(server.get("reason") or
                               "server outcome was not confirmed"))

        decision = str(verification.get("decision", "")).upper()
        verified = decision == "PASS" or (
            not decision and verification.get("success") is True)
        if verified and journal:
            self._persist(
                "record_action_verified", subgoal_id, journal_action,
                verification, verified_facts={})

        return ExecutionOutcome(
            executed=True, before=fresh, after=after,
            exec_result=result, verification=verification,
            reason=str(verification.get("reason") or result.get("error") or ""))

    def execute_custom(self, *, name: str, before: Dict[str, Any],
                       execute_fn: ExecuteFn, verify_fn: VerifyFn,
                       subgoal_id: str = "", target: str = "",
                       expected: Optional[Dict[str, Any]] = None,
                       value: Any = None) -> ExecutionOutcome:
        action = _HelperAction(name=name, target=target, value=value)
        return self.execute(
            action, before, subgoal_id=subgoal_id, target=target,
            expected=expected, verify_fn=verify_fn, execute_fn=execute_fn,
            action_dict={"action": "helper", "helper": name,
                         "target": target, "value": value},
            # Helpers resolve their locators inside execute_fn. Re-observe is
            # still required, but coordinate identity validation is not.
            require_fresh_target=True)

    def _persist(self, method: str, *args: Any, **kwargs: Any) -> None:
        if self.persistence is None:
            return
        fn = getattr(self.persistence, method, None)
        if not callable(fn):
            return
        try:
            fn(*args, **kwargs)
        except Exception as exc:
            # Persistence is an audit/safety layer. A failed journal write
            # must stop a mutation before dispatch, but after dispatch we can
            # only report it. Proposed records happen before execution.
            if method in ("record_action_proposed", "record_action_dispatching"):
                raise RuntimeError(f"cannot journal proposed action: {exc}") from exc
            logger.error("[UNIFIED-LOOP] persistence %s failed: %s",
                         method, exc)

    def _unresolved_consequential_action(self) -> Optional[Dict[str, Any]]:
        if self.persistence is None:
            return None
        check = getattr(self.persistence,
                        "unresolved_consequential_action", None)
        if not callable(check):
            return None
        try:
            return check()
        except Exception as exc:
            # A broken safety check must fail closed before a mutation.
            return {"action": {"target":
                    f"persistence safety check failed ({exc})"}}

    def _url(self) -> str:
        try:
            return str(self.observer.browser.get_url())
        except Exception:
            return ""

    def _recover_browser(self) -> Dict[str, Any]:
        recover = getattr(self.observer, "browser", None)
        recover = getattr(recover, "recover", None)
        if not callable(recover):
            return {"recovered": False, "reason": "browser has no recovery API"}
        try:
            return dict(recover())
        except Exception as exc:
            return {"recovered": False, "reason": str(exc)}

    @staticmethod
    def _action_dict(action: Any, target: str) -> Dict[str, Any]:
        if isinstance(action, dict):
            d = dict(action)
        elif hasattr(action, "model_dump"):
            d = action.model_dump(exclude_none=True)
        else:
            d = {k: getattr(action, k, None) for k in
                 ("action_type", "x", "y", "target_id", "value", "key")}
            d = {k: v for k, v in d.items() if v is not None}
        d.setdefault("target", target)
        return d

    @staticmethod
    def _journal_action(action_dict: Dict[str, Any],
                        target: str) -> Dict[str, Any]:
        """Reduce grounder output to a stable, JSON-safe action contract.

        SoM predictions may carry PIL images, full marker maps, or other
        inference artifacts. They are useful to trajectory logging but must
        never enter the durable action journal.
        """
        allowed = (
            "action", "action_type", "helper", "target", "target_id",
            "x", "y", "target_x", "target_y", "value", "key",
            "selector", "frame_url", "frame_name", "file_path", "option",
            "page_id", "consequential",
            "dialog_response", "dialog_text", "question", "reason",
            "confidence", "method", "server_expectation",
        )
        result: Dict[str, Any] = {}
        for key in allowed:
            value = action_dict.get(key)
            if value is None:
                continue
            if isinstance(value, (str, int, float, bool)):
                result[key] = value
            elif isinstance(value, (list, tuple)) and all(
                    isinstance(item, (str, int, float, bool, type(None)))
                    for item in value):
                result[key] = list(value)
        result.setdefault("target", target)
        return result

    @classmethod
    def _stale_reason(cls, old: Dict[str, Any], new: Dict[str, Any],
                      action: Any, action_dict: Dict[str, Any]) -> str:
        if str(old.get("url", "")) != str(new.get("url", "")):
            return "page URL changed after planning"
        at = str(getattr(action, "action_type", "") or
                 action_dict.get("action_type") or
                 action_dict.get("action") or "").lower()
        if at in ("type", "hotkey", "pressenter") and (
                old.get("active_element") != new.get("active_element")):
            return "focused element changed after planning"
        if at not in ("click", "type", "hover", "drag_drop",
                      "upload_file", "select_option", "scroll"):
            return ""
        old_sig = cls._target_signature(old, action, action_dict)
        new_sig = cls._target_signature(new, action, action_dict)
        if old_sig is not None and new_sig is None:
            return "element at the planned target disappeared"
        if (str(action_dict.get("method", "")) == "venus_native" and
                at in ("click", "hover", "drag_drop", "scroll")):
            try:
                import io
                from PIL import Image, ImageChops
                old_image = Image.open(io.BytesIO(old["screenshot_bytes"])).convert("RGB")
                new_image = Image.open(io.BytesIO(new["screenshot_bytes"])).convert("RGB")
                viewport = old.get("viewport") or {}
                sx = old_image.width / (viewport.get("width") or old_image.width)
                sy = old_image.height / (viewport.get("height") or old_image.height)
                x = int(action_dict["x"] * sx)
                y = int(action_dict["y"] * sy)
                rx, ry = round(16 * sx), round(16 * sy)
                box = (max(0, x - rx), max(0, y - ry), x + rx + 1, y + ry + 1)
                if old_image.size != new_image.size or ImageChops.difference(
                        old_image.crop(box), new_image.crop(box)).getbbox():
                    return "visual target changed after planning"
            except (KeyError, TypeError, ValueError, OSError):
                pass
        target_id = getattr(action, "target_id", None)
        if target_id is None:
            target_id = action_dict.get("target_id")
        if target_id is not None and new_sig is None:
            return "target marker is absent from the fresh page"
        if old_sig is not None and new_sig is not None and old_sig != new_sig:
            return "element at the planned target changed"
        return ""

    @classmethod
    def _rebind_target(cls, old: Dict[str, Any], new: Dict[str, Any],
                       action: Any, action_dict: Dict[str, Any]) -> bool:
        """Rebind a rerendered/virtualized target by a unique semantic key."""
        method = str(getattr(action, "method", "") or
                     action_dict.get("method", ""))
        if method == "venus_native":
            return False
        if (old.get("url") != new.get("url") or
                old.get("page_id") != new.get("page_id") or
                old.get("viewport") != new.get("viewport") or
                old.get("scroll_position") != new.get("scroll_position")):
            return False
        if method == "som_canvas_coordinate":
            # The coordinate identifies a visual object inside one canvas
            # DOM node. Rebinding to that node's semantic centre destroys the
            # intra-canvas point and clicks the wrong drawn control.
            return False
        old_sig = cls._target_signature(old, action, action_dict)
        if old_sig is None or not any(old_sig):
            return False
        if old_sig == cls._target_signature(new, action, action_dict):
            return False
        matches = []
        for el in new.get("dom_elements", []) or []:
            sig = tuple(str(el.get(k, "")).strip().lower() for k in
                        ("htmlId", "name", "role", "tag", "ariaLabel",
                         "placeholder", "text"))
            if sig == old_sig:
                matches.append(el)
        if len(matches) != 1:
            return False
        el = matches[0]
        box = el.get("bbox", {}) or {}
        try:
            x = float(box.get("x", 0)) + float(box.get("width", 0)) / 2
            y = float(box.get("y", 0)) + float(box.get("height", 0)) / 2
        except (TypeError, ValueError):
            return False
        for key, value in (
                ("target_id", el.get("id")), ("x", x), ("y", y),
                ("selector", el.get("selector")),
                ("frame_url", el.get("frameUrl")),
                ("frame_name", el.get("frameName"))):
            if value is None:
                continue
            action_dict[key] = value
            try:
                setattr(action, key, value)
            except Exception:
                pass
        logger.info("[UNIFIED-LOOP] rebound rerendered target semantically")
        return True

    @staticmethod
    def _target_signature(obs: Dict[str, Any], action: Any,
                          action_dict: Dict[str, Any]) -> Optional[tuple]:
        dom = obs.get("dom_elements", []) or []
        target_id = getattr(action, "target_id", None)
        if target_id is None:
            target_id = action_dict.get("target_id")
        candidate = None
        if target_id is not None:
            candidate = next((e for e in dom
                              if str(e.get("id")) == str(target_id)), None)
        else:
            x = getattr(action, "x", None)
            y = getattr(action, "y", None)
            if x is None:
                x, y = action_dict.get("x"), action_dict.get("y")
            try:
                hits = []
                for el in dom:
                    box = el.get("bbox", {}) or {}
                    bx, by = float(box.get("x", 0)), float(box.get("y", 0))
                    bw, bh = float(box.get("width", 0)), float(box.get("height", 0))
                    if bw > 0 and bh > 0 and bx <= float(x) < bx + bw \
                            and by <= float(y) < by + bh:
                        hits.append((bw * bh, el))
                candidate = min(hits, key=lambda item: item[0])[1] if hits else None
            except (TypeError, ValueError):
                candidate = None
        if not isinstance(candidate, dict):
            return None
        return tuple(str(candidate.get(k, "")).strip().lower() for k in
                     ("htmlId", "name", "role", "tag", "ariaLabel",
                      "placeholder", "text"))


@dataclass
class _HelperAction:
    name: str
    target: str = ""
    value: Any = None
    action_type: str = "helper"
    x: Any = None
    y: Any = None
    target_id: Any = None

