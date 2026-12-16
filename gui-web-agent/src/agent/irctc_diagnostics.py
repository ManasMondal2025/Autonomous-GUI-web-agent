"""Small, shareable network summary for an IRCTC Venus run."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlsplit


_RELEVANT_TYPES = {"document", "xhr", "fetch"}
_OPAQUE_SEGMENT = re.compile(r"(?<=/)[A-Za-z0-9_-]{20,}(?=/|$)")
_LONG_NUMBER = re.compile(r"\d{8,}")
_ERROR_SIGNALS = (
    ("captcha_or_challenge", re.compile(r"captcha|challenge", re.I)),
    ("access_denied", re.compile(r"access denied|forbidden|blocked", re.I)),
    ("session_or_token", re.compile(r"session|token|unauthori[sz]ed|login", re.I)),
    ("request_validation", re.compile(r"invalid request|bad request|not acceptable", re.I)),
)


def _error_signal(body: Any) -> str:
    """Return a broad category without exporting the server's raw response."""
    if not isinstance(body, str):
        return "unknown"
    for name, pattern in _ERROR_SIGNALS:
        if pattern.search(body):
            return name
    return "unknown"


def _safe_path(url: Any) -> str | None:
    try:
        parts = urlsplit(str(url or ""))
    except ValueError:
        return None
    host = (parts.hostname or "").lower()
    if host != "irctc.co.in" and not host.endswith(".irctc.co.in"):
        return None
    if parts.path not in ("", "/") and not parts.path.startswith(
            ("/nget/", "/eticketing/", "/authprovider/")):
        return "/[other-irctc-path]"
    path = _OPAQUE_SEGMENT.sub("[id]", parts.path)
    path = _LONG_NUMBER.sub("[id]", path)
    return path[:160] or "/"


def summarize_irctc_run(browser: Any, outcome: dict[str, Any]) -> dict[str, Any]:
    """Omit query strings, bodies, headers and form values from a replay."""
    events = []
    for event in getattr(browser, "network_events", ()):
        if event.get("resource_type") not in _RELEVANT_TYPES:
            continue
        path = _safe_path(event.get("url"))
        if path is None:
            continue
        record = {"seq": event.get("seq"), "time": event.get("timestamp"),
                  "kind": event.get("kind"), "path": path,
                  "resource_type": event.get("resource_type")}
        if event.get("method") is not None:
            record["method"] = event["method"]
        if event.get("status") is not None:
            record["status"] = event["status"]
            if event.get("kind") == "response" and 400 <= int(event["status"]) < 600:
                record["error_signal"] = _error_signal(event.get("body"))
        events.append(record)
    try:
        final_path = _safe_path(browser.get_url())
    except Exception:
        final_path = None
    try:
        active_page_id = browser.active_page_id()
    except Exception:
        active_page_id = None
    return {"termination": outcome.get("termination"),
            "final_path": final_path,
            "active_page_id": active_page_id,
            "pages_created": max(0, int(getattr(browser, "_next_page_number", 1)) - 1),
            "network_events": events[-300:]}
