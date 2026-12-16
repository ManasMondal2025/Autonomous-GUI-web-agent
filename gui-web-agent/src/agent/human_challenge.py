"""Detect challenges that must be completed by a human, never bypassed."""

from __future__ import annotations

import re
from typing import Any, Dict


PATTERNS = (
    ("mfa", re.compile(r"(?i)(enter|type).{0,30}(verification|security|one[- ]time).{0,15}(code|otp)")),
    ("mfa", re.compile(r"(?i)(authenticator app|security key|passkey|approve.{0,20}(sign[- ]?in|login))")),
    ("identity", re.compile(r"(?i)verify (?:your )?identity")),
    ("anti_bot", re.compile(r"(?i)(checking your browser|unusual traffic|verify you are human|access denied.{0,50}bot)")),
)


def detect_human_challenge(observation: Dict[str, Any]) -> Dict[str, Any]:
    text = str(observation.get("visible_text_raw") or
               observation.get("visible_text") or "")[:8000]
    # Verification controls can live in an iframe and be absent from body.innerText.
    for element in observation.get("dom_elements") or []:
        if isinstance(element, dict):
            text += "\n" + " ".join(str(element.get(key) or "") for key in
                                     ("text", "ariaLabel", "title", "label"))
    for kind, pattern in PATTERNS:
        match = pattern.search(text)
        if match:
            return {"detected": True, "kind": kind,
                    "evidence": match.group(0)[:160],
                    "question": ("Please complete the security challenge "
                                 "in the browser, then resume the agent.")}
    return {"detected": False}
