"""GoalVerifier: has the user's goal already been achieved?

General-purpose (no task-specific hard-coding). Two modes:

- heuristic (default, free): grounds lexical entities from the goal
  (quoted strings, capitalized phrases, content keywords) in the page's
  visible text / input values / URL, and requires evidence of progress
  (URL change toward the goal, input change, or DOM change) so pages that
  merely mention the entities don't trigger premature termination.
- vlm: asks an attached VLM judge with the current screenshot.
- both: achieved if either mode says so.

Known limitation: the heuristic is lexical. Goals whose success is not
visible as text/URL change (e.g. "book the cheapest flight", file
downloads) need mode="vlm".
"""

import logging
import re
from typing import Dict, Any, Optional, List
from PIL import Image
import io

logger = logging.getLogger(__name__)

STOPWORDS = {
    "the", "a", "an", "and", "or", "for", "with", "into", "from", "that",
    "this", "then", "than", "click", "type", "open", "close", "press",
    "enter", "select", "choose", "find", "search", "look", "add", "go",
    "navigate", "visit", "view", "show", "confirm", "verify", "check",
    "complete", "finish", "submit", "fill", "page", "screen",
    "site", "website", "tab", "button", "link", "field", "box", "form",
    "please", "using", "use", "your", "you", "its", "item", "task",
    "has", "been", "have", "had", "was", "were", "is", "are", "be",
}

PAGE_WORDS = {"page", "screen", "site", "website", "view", "tab"}

_QUOTED_RE = re.compile(r'"([^"]+)"|\'([^\']+)\'')
_CAP_PHRASE_RE = re.compile(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b")
_WORD_RE = re.compile(r"[a-zA-Z0-9]+")

NEGATIVE_ERROR_PATTERNS = [
    re.compile(r"\b(error|errors)\b", re.IGNORECASE),
    re.compile(r"\b(failed|failure|failing)\b", re.IGNORECASE),
    re.compile(r"\b(invalid|expired)\b", re.IGNORECASE),
    re.compile(r"\balready\s+taken\b", re.IGNORECASE),
    re.compile(r"\binsufficient\s+funds\b", re.IGNORECASE),
    re.compile(r"\bpayment\s+failed\b", re.IGNORECASE),
    re.compile(r"\btransaction\s+failed\b", re.IGNORECASE),
    re.compile(r"\b(declined|rejected)\b", re.IGNORECASE),
    re.compile(r"\bnot\s+found\b", re.IGNORECASE),
    re.compile(r"\bunable\s+to\b", re.IGNORECASE),
    re.compile(r"\bcannot\s+be\s+completed\b", re.IGNORECASE),
    re.compile(r"\baccess\s+denied\b", re.IGNORECASE),
    re.compile(r"\bunauthorized\b", re.IGNORECASE),
]


def extract_entities(goal: str) -> List[str]:
    """Quoted spans + capitalized phrases (minus leading word, stopwords & duplicates)."""
    raw_entities: List[str] = []
    for m in _QUOTED_RE.finditer(goal):
        span = m.group(1) or m.group(2)
        if span and span.strip():
            raw_entities.append(span.strip())
    first_word = (goal.strip().split() or [""])[0].strip(",.':\"")
    for m in _CAP_PHRASE_RE.finditer(goal):
        phrase = m.group(1)
        words = phrase.split()
        # Strip a leading action verb glued to the phrase ("Add Laptop Pro").
        if words and words[0].lower() in STOPWORDS:
            words = words[1:]
        if not words:
            continue
        phrase = " ".join(words)
        if phrase.lower() == first_word.lower():
            continue
        if all(w.lower() in STOPWORDS for w in words):
            continue
        if phrase not in raw_entities:
            raw_entities.append(phrase)

    # Filter out entities wholly contained within longer extracted entities
    entities: List[str] = []
    for ent in raw_entities:
        ent_lower = ent.lower().strip()
        # If this entity is a strict sub-phrase of another longer entity, skip it
        is_sub = False
        for other in raw_entities:
            other_lower = other.lower().strip()
            if ent_lower != other_lower and ent_lower in other_lower:
                is_sub = True
                break
        if not is_sub and ent not in entities:
            entities.append(ent)
    return entities


def extract_keywords(goal: str) -> List[str]:
    """Lowercase content words (len>2, not stopwords)."""
    words = [w.lower() for w in _WORD_RE.findall(goal)]
    seen, out = set(), []
    for w in words:
        if len(w) > 2 and w not in STOPWORDS and w not in seen:
            seen.add(w)
            out.append(w)
    return out


def page_text(observation: Any) -> str:
    """Searchable text: visible text, content, DOM fields, input values, and URL."""
    parts = []
    if hasattr(observation, "url") and getattr(observation, "url"):
        parts.append(str(getattr(observation, "url")))
    elif isinstance(observation, dict) and observation.get("url"):
        parts.append(str(observation["url"]))

    for key in ("visible_text", "text", "content", "page_text"):
        if hasattr(observation, key) and getattr(observation, key):
            parts.append(str(getattr(observation, key)))
        elif isinstance(observation, dict) and observation.get(key):
            parts.append(str(observation[key]))

    dom_elements = []
    if isinstance(observation, dict):
        dom_elements = observation.get("dom_elements", []) or []
    elif hasattr(observation, "dom_elements"):
        dom_elements = getattr(observation, "dom_elements") or []

    for el in dom_elements:
        if isinstance(el, dict):
            for key in ("text", "inner_text", "innerText", "textContent", "ariaLabel", "placeholder", "title", "value", "name", "alt"):
                v = el.get(key, "")
                if v:
                    parts.append(str(v))
    return "\n".join(p for p in parts if p)


def entity_hit(entity: str, text: str) -> bool:
    """Exact phrase match, falling back to all-words-present (whitespace/currency proof)."""
    e = entity.lower().strip()
    t = text.lower()
    if e in t:
        return True
    clean_e = re.sub(r'[\$,€£\s]', '', e)
    clean_t = re.sub(r'[\$,€£\s]', '', t)
    if clean_e and clean_e in clean_t:
        return True
    words = [w for w in _WORD_RE.findall(e) if len(w) > 1]
    return bool(words) and all(w in t for w in words)


def input_values(observation: Any) -> str:
    vals = []
    dom_elements = []
    if isinstance(observation, dict):
        dom_elements = observation.get("dom_elements", []) or []
    elif hasattr(observation, "dom_elements"):
        dom_elements = getattr(observation, "dom_elements") or []

    for el in dom_elements:
        if isinstance(el, dict) and el.get("tag") in ("input", "textarea", "select") and el.get("value"):
            vals.append(str(el["value"]))
    return "\n".join(vals)


class GoalVerifier:
    def __init__(self, mode: str = "heuristic", vlm: Optional[Any] = None,
                 keyword_threshold: float = 0.5):
        if mode not in ("heuristic", "vlm", "both"):
            raise ValueError(f"Unknown GoalVerifier mode: {mode}")
        self.mode = mode
        self.vlm = vlm
        self.keyword_threshold = keyword_threshold

    def check(
        self,
        goal: str,
        observation: Any,
        start_url: str = "",
        prev_observation: Optional[Any] = None,
        verification: Optional[Dict[str, Any]] = None,
        is_terminal: bool = False,
        **kwargs,
    ) -> Dict[str, Any]:
        """Return {"success", "achieved", "done", "reason", "signals"}."""
        result: Dict[str, Any] = {
            "success": True, "achieved": False, "done": False,
            "reason": "", "signals": {},
        }
        heuristic_hit = False
        if self.mode in ("heuristic", "both"):
            heuristic_hit = self._heuristic_check(
                goal, observation, start_url, prev_observation,
                verification, result["signals"], is_terminal=is_terminal)
        vlm_hit = False
        if self.mode in ("vlm", "both") and self.vlm is not None:
            vlm_hit = self._vlm_check(goal, observation, result["signals"])

        achieved = heuristic_hit or vlm_hit
        result["achieved"] = achieved
        result["done"] = achieved
        if achieved:
            result["reason"] = "Goal already achieved"
        else:
            result["reason"] = result["signals"].get("heuristic_reason",
                                                     "Goal not yet achieved")
        return result

    # -- heuristic ------------------------------------------------------
    def _heuristic_check(self, goal: str, obs: Any, start_url: str, prev_obs: Optional[Any],
                         verification: Optional[Dict[str, Any]], signals: Dict[str, Any],
                         is_terminal: bool = False) -> bool:
        entities = extract_entities(goal)
        keywords = extract_keywords(goal)
        text = page_text(obs).lower()
        url = ""
        if hasattr(obs, "url") and getattr(obs, "url"):
            url = str(getattr(obs, "url")).lower()
        elif isinstance(obs, dict) and obs.get("url"):
            url = str(obs["url"]).lower()

        # 1. Negative error detection. Inspect visible lines individually:
        # fixture instructions and help text can mention hypothetical failures
        # next to a real success receipt.
        visible = obs.get("visible_text", "") if isinstance(obs, dict) else \
            getattr(obs, "visible_text", "")
        for line in str(visible or "").splitlines():
            line = line.strip().lower()
            if not line or any(word in line for word in
                               ("simulate", "simulation", "example", "e.g.")):
                continue
            if "0 errors" in line or "no errors" in line:
                continue
            if "successfully cancelled" in line and \
                    ("cancel" in goal.lower() or "cancellation" in goal.lower()):
                continue
            for pat in NEGATIVE_ERROR_PATTERNS:
                m = pat.search(line)
                if m:
                    matched_str = m.group(0).lower()
                    signals["negative_error"] = f"Detected error pattern '{matched_str}' in page"
                    signals["heuristic_reason"] = f"Page contains active error indicator: '{matched_str}'"
                    return False

        # 2. Entity and keyword grounding
        entity_hits = [e for e in entities if entity_hit(e, text)]
        signals["entities"] = entities
        signals["entity_hits"] = entity_hits
        kw_hits = [k for k in keywords if k in text]
        signals["keyword_coverage"] = (
            round(len(kw_hits) / len(keywords), 3) if keywords else 1.0)

        entities_ok = len(entity_hits) == len(entities)
        keywords_ok = signals["keyword_coverage"] >= self.keyword_threshold
        present = entities_ok and keywords_ok
        signals["present"] = present
        if not present:
            signals["heuristic_reason"] = (
                f"missing entities {[e for e in entities if e not in entity_hits]}, "
                f"keyword coverage {signals['keyword_coverage']}")
            return False

        # 3. URL slug validation
        url_changed = bool(start_url) and url != start_url.lower()
        signals["url_changed"] = url_changed
        goal_mentions_page = any(re.search(rf"\b{re.escape(pw)}\b", goal.lower()) for pw in PAGE_WORDS)
        slug_ok = True
        if goal_mentions_page and not url.startswith("file://"):
            url_path = url.split("?")[0]
            content_terms = [k for k in keywords if k not in PAGE_WORDS] + \
                [w.lower() for e in entities for w in _WORD_RE.findall(e)]
            slug_ok = any(t in url_path for t in content_terms if len(t) > 2)
            signals["url_slug_ok"] = slug_ok

        if not slug_ok:
            signals["heuristic_reason"] = \
                "entities present but URL does not reflect the goal page"
            return False

        # 4. Input & DOM change detection
        inputs_now = input_values(obs).lower()
        goal_terms = keywords + [e.lower() for e in entities]
        input_changed = any(t in inputs_now for t in goal_terms if t)
        signals["input_match"] = bool(input_changed)

        dom_changed = False
        if prev_obs is not None:
            prev_elements = prev_obs.get("dom_elements", []) if isinstance(prev_obs, dict) else (getattr(prev_obs, "dom_elements", []) or [])
            curr_elements = obs.get("dom_elements", []) if isinstance(obs, dict) else (getattr(obs, "dom_elements", []) or [])
            before = {(e.get("tag"), (e.get("text") or "")[:80], e.get("value") or "")
                      for e in prev_elements if isinstance(e, dict)}
            after = {(e.get("tag"), (e.get("text") or "")[:80], e.get("value") or "")
                     for e in curr_elements if isinstance(e, dict)}
            prev_txt = page_text(prev_obs).strip().lower()
            curr_txt = text.strip().lower()
            dom_changed = (before != after) or (prev_txt != curr_txt)
        elif verification is not None:
            dom_changed = bool(verification.get("checks", {}).get("dom_changed", False))
        signals["dom_changed"] = dom_changed

        # 5. Progress or terminal check
        if url_changed or input_changed or dom_changed:
            return True
        if verification and verification.get("success"):
            return True
        # Standalone terminal check / confirmation page (e.g. receipt, confirmation notice)
        if is_terminal or (prev_obs is None and not start_url):
            return True

        signals["heuristic_reason"] = "entities present but no state progress detected"
        return False

    # -- vlm judge --------------------------------------------------------
    def _vlm_check(self, goal: str, obs: Any, signals: Dict[str, Any]) -> bool:
        import json as _json
        try:
            raw_bytes = obs.get("screenshot_bytes") if isinstance(obs, dict) else getattr(obs, "screenshot_bytes", None)
            img = Image.open(io.BytesIO(raw_bytes))
        except Exception as e:
            signals["vlm_error"] = f"no screenshot: {e}"
            return False
        prompt = (
            f"Task goal: {goal}\n"
            "Look at this screenshot of the current browser state. "
            "Has the goal ALREADY been fully achieved? "
            'Reply ONLY with JSON: {"success": true/false, "reason": "..."}')
        try:
            resp = self.vlm.generate(img, prompt)
            m = re.search(r"\{.*\}", resp, re.DOTALL)
            data = _json.loads(m.group(0) if m else resp)
            signals["vlm_success"] = bool(data.get("success"))
            signals["vlm_reason"] = str(data.get("reason", ""))[:200]
            return bool(data.get("success"))
        except Exception as e:
            signals["vlm_error"] = str(e)[:200]
            return False


def classify_termination(step_goal_checks: List[Dict[str, Any]],
                         run_succeeded: bool) -> str:
    """Post-hoc label from per-step goal_check records.

    achieved_and_terminated: first achieved step is the final step (and success)
    achieved_but_continued: achieved at an earlier step, agent kept going
    not_achieved: never achieved
    """
    achieved_steps = [i + 1 for i, gc in enumerate(step_goal_checks)
                      if isinstance(gc, dict) and gc.get("achieved")]
    if not achieved_steps:
        return "not_achieved"
    if achieved_steps[0] == len(step_goal_checks) and run_succeeded:
        return "achieved_and_terminated"
    return "achieved_but_continued"
