"""Optional evidence for backend/server-side action outcomes."""

from __future__ import annotations

import re
import time
from typing import Any, Callable, Dict, Iterable, Optional, Union


def verify_server_outcome(page: Any, events: Union[Iterable[Dict[str, Any]], Callable[[], Iterable[Dict[str, Any]]]],
                          spec: Optional[Dict[str, Any]] = None,
                          timeout_ms: int = 0) -> Dict[str, Any]:
    """Verify a server outcome from network events and/or page evidence.

    ``spec`` may contain ``url_pattern``, ``status_codes`` (default 2xx),
    ``response_text`` and ``selector``/``text``. Empty specs are intentionally
    inconclusive rather than a false pass.
    """
    spec = dict(spec or {})
    # An empty assertion must never pass merely because an unrelated page
    # asset returned 2xx. Require an explicit server or page-state predicate.
    if not any(spec.get(key) for key in
               ("url_pattern", "response_text", "selector", "text")):
        return {"decision": "RETRY", "success": False,
                "source": "server-outcome",
                "reason": "server expectation is empty", "events_seen": 0}
    deadline = time.monotonic() + max(0, timeout_ms) / 1000
    last = []
    network_evidence = None
    page_evidence = None
    network_required = bool(spec.get("url_pattern") or spec.get("response_text"))
    page_required = bool(spec.get("selector") or spec.get("text"))
    while True:
        last = list((events() if callable(events) else events) or [])
        matched = []
        pattern = str(spec.get("url_pattern") or "")
        response_text = str(spec.get("response_text") or "")
        statuses = spec.get("status_codes")
        allowed = set(int(x) for x in statuses) if statuses else None
        for event in last if (pattern or response_text) else []:
            if event.get("kind") != "response":
                continue
            url = str(event.get("url") or "")
            status = int(event.get("status") or 0)
            if pattern and not re.search(pattern, url):
                continue
            if allowed is not None and status not in allowed:
                continue
            if allowed is None and not (200 <= status < 300):
                continue
            response_text = str(spec.get("response_text") or "")
            if response_text and response_text.lower() not in str(
                    event.get("body") or event.get("text") or "").lower():
                continue
            matched.append(event)
        if matched:
            network_evidence = matched[-1]
        selector = str(spec.get("selector") or "")
        text = str(spec.get("text") or "").lower()
        if selector or text:
            try:
                evidence = page.evaluate("""(arg) => {
                  let el = null;
                  if (arg.selector) { try { el = document.querySelector(arg.selector); } catch (_) {} }
                  const value = el ? (el.innerText || el.textContent || el.value || '')
                    : (document.body ? document.body.innerText : '');
                  return {found: Boolean(el), value: String(value)};
                }""", {"selector": selector})
                if isinstance(evidence, dict) and (not selector or evidence.get("found")) and (
                        not text or text in str(evidence.get("value", "")).lower()):
                    page_evidence = {"selector": selector,
                                     "text": str(evidence.get("value", ""))[:500]}
            except Exception:
                pass
        if (not network_required or network_evidence is not None) and (
                not page_required or page_evidence is not None):
            source = ("network+page-state" if network_required and page_required
                      else "network" if network_required else "page-state")
            return {"decision": "PASS", "success": True,
                    "source": source,
                    "evidence": {"network": network_evidence, "page": page_evidence}}
        if time.monotonic() >= deadline:
            break
        time.sleep(0.05)
    return {"decision": "RETRY", "success": False,
            "source": "server-outcome", "reason": "no matching server evidence",
            "events_seen": len(last)}
