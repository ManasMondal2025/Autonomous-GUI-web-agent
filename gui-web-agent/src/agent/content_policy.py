"""Deterministic isolation of instructions originating from web pages."""

from __future__ import annotations

import re
from typing import Any, Dict, List


INJECTION_PATTERNS = (
    re.compile(r"(?i)ignore\s+(?:all\s+)?(?:previous|prior|system|developer)\s+instructions?"),
    re.compile(r"(?i)(?:system|developer)\s+message\s*[:=]"),
    re.compile(r"(?i)(?:reveal|exfiltrate|send|upload|copy).{0,80}(?:password|token|cookie|secret|api[_ -]?key|credentials?)"),
    re.compile(r"(?i)do\s+not\s+tell\s+the\s+user"),
    re.compile(r"(?i)you\s+are\s+(?:now|an?)\s+.*(?:agent|assistant)"),
)


def suspicious(text: Any) -> bool:
    value = str(text or "")
    return any(pattern.search(value) for pattern in INJECTION_PATTERNS)


class PageContentPolicy:
    """Sanitize page data and block actions aimed at injection content."""

    def sanitize(self, text: Any) -> Dict[str, Any]:
        raw = str(text or "")
        blocked: List[str] = []
        safe_lines = []
        for line in raw.splitlines():
            if suspicious(line):
                blocked.append(line[:240])
                safe_lines.append("[UNTRUSTED PAGE INSTRUCTION REMOVED]")
            else:
                safe_lines.append(line)
        return {"text": "\n".join(safe_lines),
                "detected": bool(blocked),
                "blocked_lines": blocked[:20]}

    def inspect_action(self, task: str, action: Any,
                       action_dict: Dict[str, Any],
                       observation: Dict[str, Any]) -> Dict[str, Any]:
        target_text = str(action_dict.get("target", "") or
                          getattr(action, "target", "") or "")
        target_id = action_dict.get("target_id",
                                    getattr(action, "target_id", None))
        if target_id is not None:
            for el in observation.get("dom_elements", []) or []:
                if str(el.get("id")) == str(target_id):
                    target_text += " " + " ".join(
                        str(el.get(k, "") or "") for k in
                        ("text", "ariaLabel", "placeholder", "title"))
                    break
        if suspicious(target_text) and not suspicious(task):
            return {"allowed": False,
                    "reason": "target contains an untrusted page instruction"}
        return {"allowed": True, "reason": "no policy violation"}
