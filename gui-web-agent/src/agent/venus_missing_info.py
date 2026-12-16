"""Evidence gate for personal values proposed by Venus on live forms."""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, Optional


PERSONAL_FIELDS = {
    "billing city": "billing city", "shipping city": "shipping city",
    "city": "shipping city", "size": "shoe size", "shoe size": "shoe size",
    "delivery date": "delivery date", "travel date": "travel date",
    "departure date": "departure date", "return date": "return date",
    "payment method": "payment method", "shipping method": "shipping method",
}

_FIELD_LABELS = "|".join(re.escape(label) for label in PERSONAL_FIELDS)
_MISSING_VALUE = re.compile(
    rf"\b(?P<label>{_FIELD_LABELS})\b\s*[:?=–—-]?\s*"
    r"(?:is\s+)?(?:missing|unknown|not (?:given|provided|specified|decided))\b"
    rf"|\b(?P<topic>{_FIELD_LABELS})\b\s*[:?–—-]\s*"
    r"(?:(?:I|we)\s+)?(?:didn['’]t|haven['’]t)\s+"
    r"(?:say|give|provide|pick|choose|specify|said|given|provided|picked|chosen|specified)\s+"
    r"(?:one|it|that)\b",
    re.I,
)


def _words(value: Any) -> str:
    value = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(value or "").replace("_", " "))
    value = re.sub(r"(?<=\d)\.(?=\d)", "_decimal_", value)
    return re.sub(r"\s+", " ", re.sub(r"[^\w]+", " ", value.casefold())).strip()


def _field(label: Any) -> Optional[str]:
    words = _words(label)
    for key, name in PERSONAL_FIELDS.items():
        if re.search(r"(?<!\w)" + re.escape(key) + r"(?!\w)", words):
            return name
    return None


def field_answer(field: str, user_facts: Iterable[Dict[str, str]]) -> Optional[str]:
    return next((fact.get("answer", "") for fact in reversed(list(user_facts))
                 if _field(fact.get("question", "")) == field), None)


def _supported(value: Any, field: str, task: str,
               user_facts: Iterable[Dict[str, str]]) -> bool:
    needle = _words(value)
    if not needle or needle in {"select", "choose", "none", "other"}:
        return False
    value_pattern = r"(?<!\w)" + re.escape(needle) + r"(?!\w)"
    answer = field_answer(field, user_facts)
    source = _words(answer if answer is not None else task)
    if answer is None and field == "shoe size" and re.search(r"\d", needle):
        value_pattern = r"\bsize\s+(?:(?:is|us|uk|eu)\s+)*" + value_pattern
    if answer is None and field.endswith("city"):
        prefix = (r"(?:billing city|billing address)\s+(?:(?:is|in)\s+)?"
                  if field == "billing city" else
                  r"(?:(?:shipping city|(?<!billing )city)\s+(?:(?:is|of)\s+)?|(?:ship|shipping|send|deliver)\b.{0,50}?\bto\s+|\bin\s+)")
        value_pattern = prefix + value_pattern
    return any(not re.search(r"\b(?:not|never|except|instead of)\s*$", source[:match.start()])
               for match in re.finditer(value_pattern, source))


def missing_submission_fields(control: Dict[str, Any]) -> list[str]:
    fields = (_field(item.get("label")) for item in control.get("requiredFields", [])
              if item.get("empty"))
    return list(dict.fromkeys(field for field in fields if field))


def task_specifies_field(field: str, task: str) -> bool:
    """Recognize explicit assignments when a known field is still blank."""
    aliases = [label for label, canonical in PERSONAL_FIELDS.items() if canonical == field]
    labels = "|".join(re.escape(label) for label in aliases)
    if re.search(r"\b(?:" + labels + r")\s*(?::|=|\bis\b)\s*[\w\d]", task, re.I):
        return True
    return field == "shoe size" and bool(re.search(r"\bsize\s+(?:(?:us|uk|eu)\s+)?\d", task, re.I))


def question_before_focus(task: str, control: Dict[str, Any],
                          user_facts: Iterable[Dict[str, str]]) -> Optional[str]:
    """Ask before focusing an empty required field the user explicitly left open."""
    if not control.get("requiredEmpty") or control.get("search"):
        return None
    field = _field(control.get("label"))
    if not field or field_answer(field, user_facts):
        return None
    omissions = [match for match in _MISSING_VALUE.finditer(task)
                 if _field(match.group("label") or match.group("topic")) == field]
    if not omissions:
        return None
    for match in reversed(omissions):
        task = task[:match.start()] + " " + task[match.end():]
    if task_specifies_field(field, task):
        return None
    return f"What {field} should I use?"


def check_missing_information(task: str, action: Any,
                              observation: Dict[str, Any],
                              user_facts: Iterable[Dict[str, str]],
                              selected_options: Optional[list] = None,
                              selected_select_label: Optional[str] = None) -> Optional[str]:
    """Return a question when a personal value has no user-supplied evidence.

    Ambiguous or unidentified controls pass through; the gate only acts on
    identified fields so ordinary browsing is not interrupted.
    """
    elements = observation.get("dom_elements") or []
    if action.name == "type":
        active = observation.get("active_element") or {}
        candidates = [element for element in elements if
                      (active.get("id") and element.get("htmlId") == active["id"]) or
                      (active.get("name") and element.get("name") == active["name"])]
        if not active.get("label") and len(candidates) != 1:
            return None
        element = candidates[0] if len(candidates) == 1 else {}
        label = active.get("label") or " ".join(str(element.get(key) or "") for key in
                                                ("label", "ariaLabel", "placeholder", "name"))
        field = _field(label)
        value = action.arguments.get("content", "")
        if field and not _supported(value, field, task, user_facts):
            return f"What {field} should I use?"
    if action.name == "selectoption" and selected_options is not None:
        field = _field(selected_select_label)
        index = action.arguments.get("index")
        option = next((item for item in selected_options
                       if item.get("index") == index), None)
        if field and option and not any(_supported(option.get(key), field, task, user_facts)
                                        for key in ("text", "value")):
            return f"What {field} should I use?"
    return None
