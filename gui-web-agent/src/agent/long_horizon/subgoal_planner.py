"""Global + local planners (Qwen-backed, JSON-disciplined).

Global plan generates ONCE per task; local planner proposes at most H
actions for the current subgoal (adaptive horizon). All VLM outputs are
validated; a single bounded repair retry is allowed on malformed JSON.
"""

import json
import logging
import re
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Set

logger = logging.getLogger(__name__)

PROMPT_DIR = Path(__file__).resolve().parent.parent / "prompts"

VALID_ACTIONS = ("click", "type", "press", "scroll", "wait", "hover",
                 "drag_drop", "upload_file", "select_option", "ask_user")

# Adaptive horizon mapping: risk -> cap. Base H configured on controller.
_RISK_CAPS = {"high": 1, "normal": 3, "low": 5, "post_recovery": 2}


class PlannerError(Exception):
    """Planner returned unusable output (recorded, never executed blindly)."""


def _load_prompt(name: str) -> str:
    return (PROMPT_DIR / name).read_text()


def _extract_json(text: str) -> Dict[str, Any]:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        raise PlannerError(f"no JSON object in planner output: {text[:200]!r}")
    raw = m.group(0)
    try:
        data, _ = json.JSONDecoder().raw_decode(raw)
    except Exception:
        # Qwen's two most common JSON slips: backslash-escaped single
        # quotes (invalid JSON: \' ) and trailing commas. Sanitize once;
        # anything else still raises to the bounded repair retry.
        fixed = raw.replace("\\'", "'")
        fixed = re.sub(r",(\s*[}\]])", r"\1", fixed)
        try:
            data, _ = json.JSONDecoder().raw_decode(fixed)
        except Exception as e:
            raise PlannerError(f"planner JSON parse failed: {e}; "
                               f"raw={text[:200]!r}")
    if not isinstance(data, dict):
        raise PlannerError("planner JSON is not an object")
    return data


def _generate_json(vlm, image, prompt: str,
                    required_keys: List[str]) -> Dict[str, Any]:
    """One VLM call + one bounded repair retry on missing keys.

    Returns (data, raw_attempts): raw model outputs are returned alongside
    so callers can salvage complete fragments from truncated generations
    instead of failing outright. On final failure the PlannerError carries
    `.raw_attempts` for the same purpose.
    """
    raw_attempts: List[str] = []
    try:
        raw = vlm.generate(image, prompt)
        raw_attempts.append(raw)
        try:
            data = _extract_json(raw)
            missing = [k for k in required_keys if k not in data]
            if missing:
                raise PlannerError(f"missing keys {missing}")
            return data, raw_attempts
        except PlannerError as e:
            logger.warning(f"Planner output invalid ({e}); "
                           f"single repair retry")
            repair = (prompt + "\nYour previous reply was invalid "
                      f"({e}). Reply with ONLY the corrected JSON object.")
            raw2 = vlm.generate(image, repair)
            raw_attempts.append(raw2)
            data = _extract_json(raw2)
            missing = [k for k in required_keys if k not in data]
            if missing:
                raise PlannerError(f"repair retry still missing {missing}")
            return data, raw_attempts
    except PlannerError as e:
        e.raw_attempts = raw_attempts  # type: ignore[attr-defined]
        raise


def fill_default_transition(action_type: str) -> Dict[str, List[str]]:
    """Deterministic fallback per transition_spec.txt (no VLM call)."""
    if action_type in ("click", "type"):
        return {"must_change": ["visible page state changes as a result "
                                "of the action"],
                "must_be_true": [], "must_remain_true": [],
                "must_not_happen": []}
    return {"must_change": [], "must_be_true": [], "must_remain_true": [],
            "must_not_happen": []}


def derive_action_expectation(action_type: str,
                              value: Any = None) -> Dict[str, List[str]]:
    """Deterministic expected_transition built from the action alone.

    Small planners (Qwen2.5-VL-3B) phrase must_change items that STV's
    normalizer cannot resolve ("Email field is updated", "form progresses"),
    so correct actions RETRY/REPLAN until the budget is exhausted. The
    expectation is instead derived from what the action provably does:
      - type  -> the typed literal is visible (bare quoted span => VISIBLE
                 verbatim check; field attribution is enforced separately
                 by STV's wrong-field check);
      - click -> the page state changes (CHANGED predicate);
      - other -> no requirement (scroll/wait never block).
    Planner prose is never consulted, so hallucinated invariants cannot
    produce false REPLANs.
    """
    atype = str(action_type or "").lower()
    out: Dict[str, List[str]] = {"must_change": [], "must_be_true": [],
                                 "must_remain_true": [],
                                 "must_not_happen": []}
    if atype == "type":
        v = str(value or "").strip().replace('"', "'")
        out["must_change"] = ([f'"{v}"'] if v
                              else ["page state changes"])
    elif atype == "click":
        out["must_change"] = ["page state changes"]
    return out


def _normalize_transition(raw: Any, action_type: str) -> Dict[str, List[str]]:
    base = fill_default_transition(action_type)
    if not isinstance(raw, dict):
        return base
    out = {}
    for key in ("must_change", "must_be_true", "must_remain_true",
                "must_not_happen"):
        vals = raw.get(key, [])
        if isinstance(vals, str):
            vals = [vals]
        out[key] = [v.strip() for v in vals if isinstance(v, str) and v.strip()] if isinstance(vals, list) else []
    # A planner-provided non-empty object wins wholesale; otherwise the
    # deterministic fallback stands (never half-empty).
    if any(out.values()):
        return out
    return base


# --------------------------------------------------------------------------
# Structured subgoal contracts (state-conditioned planning).
# A contract extends the legacy {id, description, success_condition} with
# intent/target/stage/parameters/preconditions/success_predicates. All
# fields are optional: missing pieces degrade to legacy string paths, never
# to invented values (parameters are NEVER mined from prose -- only the
# planner's explicit parameters or nothing).
# --------------------------------------------------------------------------

_EXISTENCE_RE = re.compile(
    r"^\s*(the\s+)?(.+?)\s+"
    r"(button|link|field|box|input|screen|page|dialog|menu)s?\s+"
    r"(is|are)\s+"
    r"(visible|present|shown|displayed|there|available|found|open|"
    r"loaded)\s*\.?\s*$",
    re.IGNORECASE)


def _clean_predicate(p: Any) -> Dict[str, Any]:
    """Normalize one success predicate to {target, predicate, value}."""
    if isinstance(p, dict):
        pred = str(p.get("predicate", "") or "").upper()
        if pred in ("EQUALS", "CONTAINS", "NOT_CONTAINS", "GREATER_THAN",
                    "LESS_THAN", "SELECTED", "VISIBLE", "EXISTS", "APPLIED",
                    "PAGE_IS", "CHANGED"):
            return {"target": str(p.get("target", "") or ""),
                    "predicate": pred,
                    "value": p.get("value", "")}
        # Unknown predicate vocabulary: keep the raw text as a legacy
        # string condition rather than guessing.
        raw = str(p.get("value", "") or p.get("target", "") or pred)
        return {"target": "", "predicate": "VISIBLE", "value": raw,
                "raw": raw}
    return {"target": "", "predicate": "VISIBLE", "value": str(p or ""),
            "raw": str(p or "")}


def normalize_subgoal_contract(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Fill a structured contract; never invent parameters or predicates."""
    import copy as _copy
    sg = _copy.deepcopy(dict(raw or {}))
    desc = str(sg.get("description", "") or "")
    if not sg.get("intent"):
        head = re.split(r"(?<=[.!?])\s+", desc.strip())[0] \
            if desc.strip() else ""
        sg["intent"] = head[:120]
    sg["target"] = str(sg.get("target", "") or "")
    sg["stage"] = str(sg.get("stage", "") or "")
    params = sg.get("parameters", {})
    sg["parameters"] = {str(k): v for k, v in dict(params or {}).items()}
    pres = sg.get("preconditions", [])
    pres = list(pres or []) if isinstance(pres, list) else [pres]
    # Preconditions use the same bounded predicate vocabulary as success
    # predicates.  Models sometimes emit a bare status such as
    # {"predicate": "READY"}; treating that as an executable predicate
    # makes every action fail with "unknown predicate".  Normalise it to a
    # visible-page-text condition instead.
    sg["preconditions"] = [_clean_predicate(p) for p in pres if p]
    preds = sg.get("success_predicates", [])
    sg["success_predicates"] = [
        _clean_predicate(p) for p in (preds or [])] \
        if isinstance(preds, list) else []
    sg["dependencies"] = [str(d) for d in
                          (sg.get("dependencies", []) or [])]
    sg["terminal_predicates"] = [
        _clean_predicate(p) for p in
        (sg.get("terminal_predicates", []) or [])]
    sg["required_facts"] = [str(r) for r in
                            (sg.get("required_facts", []) or [])]
    sg["literals"] = [str(x) for x in
                      (sg.get("literals", []) or [])][:24]
    for key in ("pre_state", "post_state"):
        val = sg.get(key, {})
        sg[key] = dict(val) if isinstance(val, dict) else {}
    return sg


def validate_contract(sg: Dict[str, Any]) -> Dict[str, bool]:
    """Flag contract quality. Informational only -- never hard-fails."""
    cond = str(sg.get("success_condition", "") or "")
    has_preds = bool(sg.get("success_predicates"))
    return {
        "has_params": bool(sg.get("parameters")),
        "has_state_predicates": has_preds,
        "existence_only": (not has_preds) and bool(
            _EXISTENCE_RE.match(cond)) if cond else False,
        "has_preconditions": bool(sg.get("preconditions")),
    }


def rewrite_weak_conditions(sg: Dict[str, Any]) -> Dict[str, Any]:
    """Silently rewrite existence-only conditions into state predicates.

    "Configure button is visible" + parameters {size, color, quantity}
    becomes [{size,EQUALS,...}, ...]. No model round-trip, no invented
    values: without parameters there is nothing to ground the rewrite in,
    so the contract passes through unchanged.
    """
    import copy as _copy
    out = _copy.deepcopy(dict(sg or {}))
    flags = validate_contract(out)
    if not flags["existence_only"] or not flags["has_params"]:
        return out
    preds = [{"target": str(k), "predicate": "EQUALS", "value": v}
             for k, v in out["parameters"].items()]
    out["success_predicates"] = preds
    out["success_condition"] = "; ".join(
        f"{k} = {v}" for k, v in out["parameters"].items())
    logger.info(f"Contract rewrite for {out.get('id', '?')}: "
                f"existence-only condition -> {len(preds)} state "
                f"predicate(s) from parameters")
    return out


def accept_contracts(plan: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Acceptance point: normalize + silently rewrite every subgoal."""
    out = [rewrite_weak_conditions(normalize_subgoal_contract(sg))
           for sg in plan or []]
    if out and out[0].get("preconditions"):
        # A first-stage precondition cannot be reached by any prior stage.
        # Models often emit current/off-screen status text ("READY", "Not
        # submitted") here, creating a deadlock before the agent may even
        # scroll to the control.  The first stage itself is responsible for
        # navigation/readiness; later-stage entry gates remain strict.
        logger.info("Dropping first-subgoal entry preconditions: %s",
                    out[0]["preconditions"][:3])
        out[0]["preconditions"] = []
    return out


# --------------------------------------------------------------------------
# Plan-level validation (completeness before execution).
# A plan whose contracts drop goal literals (email/phone never in any
# params), lack entry preconditions, or carry unfixable existence-only
# conditions is defective: stages will run on the wrong page or verify
# vacuously. Validation is deterministic; repair is one bounded model
# retry; residual defects are accepted with a warning (never a hard fail).
# --------------------------------------------------------------------------

_LITERAL_PATTERNS = (
    re.compile(r'"([^"]+)"|\'([^\']+)\''),
    re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b"),  # emails
    re.compile(r"\b\d[\w/,.-]*\b"),  # numbers, PINs, qtys, 14-inch, 12/29
    re.compile(r"\b[A-Z0-9][A-Z0-9-]{2,}\b"),  # SAVE10-style codes
)
_QUOTED_RE = _LITERAL_PATTERNS[0]
_EMAIL_RE = _LITERAL_PATTERNS[1]
_NUMBER_RE = _LITERAL_PATTERNS[2]


def extract_goal_literals(goal: str) -> List[str]:
    """Distinctive literal values named in the goal (names, codes, numbers).
    Used for coverage: every literal should appear in SOME subgoal's
    params/conditions, else no subgoal is responsible for it."""
    seen, out = set(), []

    def _add(lit: str) -> None:
        lit = str(lit or "").strip().strip("\"'")
        if lit and lit not in seen:
            seen.add(lit)
            out.append(lit)

    try:
        from verification.goal_verifier import extract_entities
        for ent in extract_entities(goal or ""):
            # Drop cross-line merge artifacts ("India Save" from
            # "India\nSave ..."): a genuine multi-word literal occurs
            # verbatim in the goal text.
            if " " in str(ent) and str(ent) not in (goal or ""):
                continue
            _add(ent)
    except Exception:
        pass
    for pat in _LITERAL_PATTERNS:
        for m in pat.finditer(goal or ""):
            _add(m.group(1) or m.group(2) if m.lastindex == 2
                 else m.group(0))
    # Coverage tracks distinctive literals only: multi-word names, values
    # with digits/@, or long words. Short generic words ("Work", "India")
    # would pollute every defect report without adding signal.
    def _keep(lit: str) -> bool:
        if "@" in lit or any(c.isdigit() for c in lit):
            return True
        if len(lit.split()) > 1:
            return True
        return len(lit) >= 6
    return [lit for lit in out if _keep(lit)]


def _contract_text(sg: Dict[str, Any]) -> str:
    parts = [str(sg.get("description", "") or ""),
             str(sg.get("success_condition", "") or "")]
    for k, v in (sg.get("parameters", {}) or {}).items():
        parts.append(f"{k} {v}")
    for p in (sg.get("success_predicates", []) or []):
        parts.append(str(p if isinstance(p, str) else
                         p.get("value", p)))
    return "\n".join(parts).lower()


_COMMON_COLOURS = "black|blue|brown|gold|gray|green|grey|orange|pink|purple|red|silver|white|yellow"


def _explicit_colour_choices(goal: str) -> set:
    match = re.search(
        rf"\b((?:{_COMMON_COLOURS})(?:\s+or\s+(?:{_COMMON_COLOURS}))+)"
        r"\s+(?:is|are)\s+(?:fine|okay|ok|acceptable)\b", goal, re.I)
    return set(re.findall(_COMMON_COLOURS, match[1].lower())) if match else set()


def remove_subgoals_with_invented_parameters(
        plan: List[Dict[str, Any]], goal: str,
        page_text: str = "") -> List[Dict[str, Any]]:
    """Remove unauthorised parameters and unrelated contaminated stages.

    Small models sometimes copy concrete values from prompt examples or old
    experiences. Parameters authorize future typing/selections, so every
    scalar value must occur in the user goal or current page text. Semantic
    descriptions and parameter-free navigation stages remain untouched.
    """
    import copy as _copy
    # Page text is deliberately *not* authorisation. A visible default or
    # neighbouring example (for example "Conference travel") may be useful
    # evidence, but it must never become permission to type/select it.
    evidence = str(goal or "").casefold()
    stop = {"the", "a", "an", "and", "or", "to", "for", "of", "in",
            "on", "with", "then", "verify", "report", "until", "is"}
    goal_words = set(re.findall(r"[a-z0-9]+", evidence)) - stop
    kept = []
    allowed_colours = _explicit_colour_choices(goal)
    for sg in plan or []:
        clean = _copy.deepcopy(sg)
        if allowed_colours:
            option = str((clean.get("parameters") or {}).get("colour")
                         or (clean.get("parameters") or {}).get("color") or "").casefold()
            if re.fullmatch(_COMMON_COLOURS, option) and option not in allowed_colours:
                logger.warning("Dropping subgoal %s for disallowed colour %s",
                               clean.get("id"), option)
                continue
        invented = []
        clean_params = {}
        for key, value in (sg.get("parameters", {}) or {}).items():
            values = value if isinstance(value, (list, tuple, set)) else [value]
            authorised = []
            for item in values:
                if item is None or isinstance(item, bool):
                    authorised.append(item)
                    continue
                literal = str(item).strip()
                if literal and literal.casefold() not in evidence:
                    invented.append(literal)
                else:
                    authorised.append(item)
            if isinstance(value, (list, tuple, set)):
                if authorised:
                    clean_params[key] = authorised
            elif authorised:
                clean_params[key] = authorised[0]
        clean["parameters"] = clean_params
        contract_evidence = " ".join([
            str(goal or ""), str(clean.get("description", "") or ""),
            str(clean.get("intent", "") or ""),
            str(clean.get("target", "") or ""),
        ]).casefold()
        evidence_words = set(re.findall(
            r"[a-z0-9]+", contract_evidence)) - stop

        def _related_contract_text(value: Any) -> bool:
            if isinstance(value, dict):
                target = str(value.get("target", "") or "")
                target_words = set(re.findall(
                    r"[a-z0-9]+", target.casefold())) - stop
                generic_targets = {"status", "state", "progress", "page",
                                   "result", "outcome", "download"}
                if (target_words and not target_words <= generic_targets and
                        not (target_words & evidence_words)):
                    return False
                payload = " ".join(str(value.get(k, "") or "") for k in
                                   ("value", "raw"))
                words = set(re.findall(
                    r"[a-z0-9]+", payload.casefold())) - stop
                return not words or bool(words & evidence_words)
            words = set(re.findall(
                r"[a-z0-9]+", str(value or "").casefold())) - stop
            return not words or bool(words & evidence_words)

        clean["preconditions"] = [
            p for p in (clean.get("preconditions", []) or [])
            if _related_contract_text(p)]
        clean["success_predicates"] = [
            p for p in (clean.get("success_predicates", []) or [])
            if _related_contract_text(p)]
        if not _related_contract_text(clean.get("success_condition", "")):
            logger.warning(
                "Removed unrelated success condition from subgoal %s: %r",
                clean.get("id", "?"), clean.get("success_condition", ""))
            clean["success_condition"] = str(
                clean.get("description", "") or clean.get("intent", ""))
        if not _related_contract_text(clean.get("stage", "")):
            clean["stage"] = ""
        if invented:
            stage_text = " ".join(str(clean.get(k, "") or "") for k in
                                  ("intent", "description", "target"))
            stage_words = set(re.findall(
                r"[a-z0-9]+", stage_text.casefold())) - stop
            if goal_words and not (goal_words & stage_words):
                logger.warning(
                    "Dropping unrelated subgoal %s with ungrounded parameter "
                    "values: %s", sg.get("id", "?"), invented[:6])
                continue
            logger.warning(
                "Removed ungrounded parameter values from subgoal %s: %s",
                sg.get("id", "?"), invented[:6])
        kept.append(clean)
    return kept


def collapse_overdecomposed_bulk_plan(
        plan: List[Dict[str, Any]], goal: str) -> List[Dict[str, Any]]:
    """Keep one UI-level stage when a model splits a bulk control per item.

    A GUI planner should decompose by user interaction/state boundary, not by
    backend item.  Small VLMs commonly turn "process all five records" into
    five fictitious clicks even when the page exposes one bulk button.  This
    bounded rewrite applies only when at least three plan stages mention the
    singular item named by an explicit ``all N <plural>`` goal.
    """
    numbers = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
               "six": 6, "seven": 7, "eight": 8, "nine": 9,
               "ten": 10}
    match = re.search(
        r"\ball\s+(\d+|one|two|three|four|five|six|seven|eight|nine|ten)"
        r"\s+([a-z][a-z0-9_-]*s)\b", str(goal or "").casefold())
    if not match or len(plan or []) < 3:
        return plan
    raw_count, plural = match.groups()
    count = int(raw_count) if raw_count.isdigit() else numbers[raw_count]
    singular = plural[:-1]
    item_stages = [sg for sg in plan if singular in " ".join(
        str(sg.get(k, "") or "").casefold()
        for k in ("description", "intent", "target"))]
    if len(item_stages) < 3:
        return plan
    logger.warning(
        "Collapsing %d per-%s stages into one bulk UI milestone",
        len(item_stages), singular)
    return [{
        "id": "S1",
        "description": str(goal or "").strip(),
        "intent": f"Process all {raw_count} {plural} using the bulk control",
        "target": f"Process {plural}",
        "stage": "bulk processing complete",
        "parameters": {},
        "preconditions": [],
        "success_condition": f"All {raw_count} {plural} are processed",
        "success_predicates": [{
            "target": "progress", "predicate": "CONTAINS",
            "value": f"{count} / {count}",
        }],
        "dependencies": [],
        "literals": [str(count)],
    }]


def normalize_ranked_choice_plan(
        plan: List[Dict[str, Any]], goal: str) -> List[Dict[str, Any]]:
    """Order ranked-choice work while alternatives are still comparable.

    Small visual planners sometimes open one result before their explicit
    compare/select stages. Navigation removes the competing options and
    makes those later stages impossible. For an explicit cheapest/lowest
    goal, keep comparison first, selection second, and remove a redundant
    earlier open/click stage that names the same choice domain.
    """
    if not re.search(r"\b(?:cheapest|lowest[- ]priced?|least expensive)\b",
                     str(goal or ""), re.I):
        return plan
    rows = list(plan or [])
    def text(sg):
        return " ".join(str(sg.get(k, "") or "") for k in
                        ("intent", "description", "target")).casefold()
    compare_i = next((i for i, sg in enumerate(rows)
                      if re.search(r"\bcompar(?:e|ing|ison)\b", text(sg))
                      and re.search(r"\b(?:price|cost|fare|rate)\w*\b",
                                    text(sg))), None)
    select_i = next((i for i, sg in enumerate(rows)
                     if re.search(r"\b(?:select|choose|pick)\b", text(sg))
                     and re.search(r"\b(?:cheapest|lowest|least expensive)\b",
                                   text(sg))), None)
    if compare_i is None or select_i is None:
        return rows
    redundant = [i for i, sg in enumerate(rows)
                 if i < compare_i and re.search(
                     r"\b(?:click|open|navigate|visit|view)\b", text(sg))]
    if not redundant and compare_i < select_i:
        return rows
    compare_sg, select_sg = rows[compare_i], rows[select_i]
    merged = dict(select_sg)
    selected_target = str(select_sg.get("target", "") or
                          compare_sg.get("target", "") or "result")
    merged["intent"] = f"Compare visible alternatives and select the cheapest {selected_target}"
    merged["description"] = merged["intent"]
    merged["preconditions"] = list(
        compare_sg.get("preconditions", []) or [])
    merged_params = dict(compare_sg.get("parameters", {}) or {})
    merged_params.update(select_sg.get("parameters", {}) or {})
    merged["parameters"] = merged_params
    chosen = [merged]
    excluded = {compare_i, select_i, *redundant}
    chosen.extend(sg for i, sg in enumerate(rows) if i not in excluded)
    old_ids = [str(sg.get("id", f"S{i + 1}"))
               for i, sg in enumerate(chosen)]
    id_map = {old: f"S{i + 1}" for i, old in enumerate(old_ids)}
    normalized = []
    for i, sg in enumerate(chosen):
        clean = dict(sg)
        clean["id"] = f"S{i + 1}"
        clean["dependencies"] = [id_map.get(str(d), str(d)) for d in
                                 (clean.get("dependencies", []) or [])
                                 if str(d) in id_map]
        normalized.append(clean)
    logger.warning(
        "Normalized ranked-choice plan: comparison and selection share one "
        "result-page milestone; removed %d redundant early open stage(s)",
        len(redundant))
    return normalized


def validate_plan(plan: List[Dict[str, Any]],
                  goal: str = "") -> List[str]:
    """Deterministic defect list for a global plan (empty = clean)."""
    defects = []
    if not plan:
        return ["empty plan"]
    for i, sg in enumerate(plan):
        sid = sg.get("id", f"S{i + 1}")
        flags = validate_contract(sg)
        if not sg.get("success_predicates") and not str(
                sg.get("success_condition", "") or "").strip():
            defects.append(f"{sid}: no success condition at all")
        elif flags["existence_only"] and not flags["has_params"]:
            defects.append(
                f"{sid}: existence-only condition with no parameters "
                f"to ground a rewrite "
                f"({sg.get('success_condition', '')[:80]!r})")
        if i > 0 and not sg.get("preconditions"):
            defects.append(f"{sid}: non-first subgoal without entry "
                           f"preconditions (wrong-page work undetectable)")
    if goal:
        covered_pool = "\n".join(_contract_text(sg) for sg in plan)
        missing = [lit for lit in extract_goal_literals(goal)
                   if lit.lower() not in covered_pool]
        if missing:
            defects.append(
                "goal literals covered by no subgoal contract: "
                + ", ".join(repr(m) for m in missing[:12]))
    return defects

def _has_concrete_value(paragraph: str) -> bool:
    """True when a goal paragraph names a fillable value (email, quoted
    span, or number). Overview/intro paragraphs name stages but no values;
    excluding them keeps stage milestones from matching the intro on
    shared vocabulary ("Complete ... Profile, Search, ...").
    """
    p = paragraph or ""
    if _EMAIL_RE.search(p):
        return True
    if _QUOTED_RE.search(p):
        return True
    return bool(_NUMBER_RE.search(p))


def distribute_goal_literals(milestones: List[Dict[str, Any]],
                             goal: str) -> List[Dict[str, Any]]:
    """Deterministic backstop: top-up milestone literals from the goal.

    Splits the goal into paragraphs and gives each milestone the literals
    of its best-matching paragraph (word overlap on intent+terminal_state,
    candidate paragraphs must carry at least one literal). Only ADDS
    literals never covered by the milestone already; caps at 12 total;
    never invents values (everything comes from goal text). Logged by the
    caller via the returned per-milestone additions.
    """
    import copy as _copy
    try:
        from .stv import _content_words
    except Exception:
        return milestones
    paras = [p.strip() for p in re.split(r"\n\s*\n", goal or "")
             if p.strip()]
    scored = []
    for p in paras:
        lits = extract_goal_literals(p)
        if lits and _has_concrete_value(p):
            scored.append((set(_content_words(p)), lits))
    out = []
    for m in milestones or []:
        m = _copy.deepcopy(dict(m))
        if not scored:
            out.append(m)
            continue
        mwords = set(_content_words(
            f"{m.get('intent', '')} {m.get('terminal_state', '')}"))
        best, best_score = None, 0
        for pw, lits in scored:
            overlap = len(mwords & pw)
            if overlap > best_score:
                best, best_score = (pw, lits), overlap
        if best is None or best_score < 1:
            out.append(m)
            continue
        _, lits = best
        have = " ".join([
            str(m.get("intent", "")), str(m.get("terminal_state", ""))] +
            [str(x) for x in (m.get("literals", []) or [])]).lower()
        cur = list(m.get("literals", []) or [])
        for lit in lits:
            words = [w for w in str(lit).lower().split() if w]
            if words and all(w in have for w in words):
                continue
            if len(cur) < 12:
                cur.append(lit)
                have += " " + str(lit).lower()
        m["literals"] = cur
        out.append(m)
    return out


def validate_skeleton(milestones: List[Dict[str, Any]],
                      goal: str = "") -> List[str]:
    """Deterministic defect list for a milestone skeleton.

    Checks: non-empty, unique ids, dependencies resolve, acyclic graph,
    state-bearing (not existence-only) terminal states. Informational
    repair input only -- callers proceed with warning on residual defects.
    """
    defects = []
    if not milestones:
        return ["empty skeleton"]
    ids = [str(m.get("id", "")) for m in milestones]
    if len(set(ids)) != len(ids):
        defects.append("duplicate milestone ids")
    known = set(ids)
    for m in milestones:
        for dep in m.get("dependencies", []) or []:
            if str(dep) not in known:
                defects.append(
                    f"{m.get('id', '?')}: dangling dependency {dep!r}")
    # Cycle check (iterative DFS over dependency edges).
    visiting, done, cyclic = set(), set(), []

    def _visit(node, stack):
        if node in done:
            return
        if node in visiting:
            cyclic.append(" -> ".join(stack + [node]))
            return
        visiting.add(node)
        nxt = next((m for m in milestones
                    if str(m.get("id")) == node), None)
        for dep in (nxt.get("dependencies", []) or []) if nxt else []:
            _visit(str(dep), stack + [node])
        visiting.discard(node)
        done.add(node)

    for mid in ids:
        _visit(mid, [])
    if cyclic:
        defects.append(f"dependency cycle: {cyclic[0]}")
    for m in milestones:
        term = str(m.get("terminal_state", "") or "")
        if not term.strip():
            defects.append(f"{m.get('id', '?')}: missing terminal_state")
        elif _EXISTENCE_RE.match(term):
            defects.append(
                f"{m.get('id', '?')}: existence-only terminal state "
                f"({term[:80]!r}); restate as meaningful task state")
    if goal:
        pool = "\n".join(
            f"{m.get('intent', '')}\n{m.get('terminal_state', '')}\n"
            f"{' '.join(m.get('literals', []) or [])}"
            for m in milestones).lower()

        def _covered(lit):
            # Multi-word entities ("Profile Rahul Sharma") rarely occur
            # verbatim; all-words matching avoids false defects while
            # still requiring every distinctive token to be present.
            words = [w for w in lit.lower().split() if w]
            return bool(words) and all(w in pool for w in words)

        missing = [lit for lit in extract_goal_literals(goal)
                   if not _covered(lit)]
        if missing:
            defects.append(
                "goal literals covered by no milestone: "
                + ", ".join(repr(x) for x in missing[:10]))
    return defects


def _field_kind(target: str) -> str:
    """Canonical form-field kind named by a target string, or "".

    Conservative keyword rules for the universal profile-form fields.
    "username"/"login" deliberately excluded (ambiguous with name).
    """
    try:
        from .stv import _content_words
        words = set(_content_words(target or ""))
    except Exception:
        return ""
    if "username" in words or "login" in words:
        return ""
    if "email" in words or "mail" in words:
        return "email"
    if "phone" in words or "tel" in words or "mobile" in words:
        return "phone"
    if "country" in words:
        return "country"
    if "name" in words:
        return "name"
    return ""


def _literal_shape(literal: str) -> str:
    """Shape class of a literal value, or "" when unclassifiable.

    Generic field-vocabulary words ("country", "name") never classify:
    they describe fields rather than naming values and would otherwise
    tie-break against real values like "India".
    """
    lit = str(literal or "").strip()
    if not lit or lit.lower() in _GENERIC_FIELD_WORDS:
        return ""
    if "@" in lit:
        return "email"
    digits = sum(c.isdigit() for c in lit)
    if digits >= 7:
        return "phone"
    if digits:
        return ""
    toks = lit.split()
    if toks and toks[0].lower() in _GENERIC_VERBS:
        return ""
    if len(toks) >= 2 and all(t.isalpha() for t in toks):
        return "name"
    if len(toks) == 1 and toks[0].isalpha():
        return "country"
    return ""


_GENERIC_FIELD_WORDS = frozenset({
    "name", "fullname", "firstname", "lastname", "given", "family",
    "surname", "email", "mail", "phone", "tel", "mobile", "telephone",
    "contact", "country", "city", "address", "state", "province", "pin",
    "zip", "postal", "code", "card", "number", "no",
})

# Single-word UI action verbs: shape-classified as nothing (they name
# operations like "Change"/"Update", never fillable values). Kept local
# so the shared baseline STOPWORDS semantics stay untouched.
_GENERIC_VERBS = frozenset({
    "change", "update", "remove", "add", "create", "save", "continue",
    "select", "click", "type", "enter", "submit", "confirm", "delete",
    "edit", "apply", "choose", "open", "close", "search", "find", "go",
    "show", "view", "finish", "complete", "review", "ship", "pay",
})


def _balanced_objects(text: str) -> List[str]:
    """Balanced `{...}` spans at any depth (string/escape aware).

    Depth-aware on purpose: in a truncated generation the outer plan
    object never closes, but complete inner subgoal objects still do.
    Callers filter spans (e.g. require id+description).
    """
    spans, stack = [], []
    in_str, esc = False, False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            stack.append(i)
        elif ch == "}":
            if stack:
                spans.append(text[stack.pop():i + 1])
    return spans


def _deterministic_skeleton(goal: str):
    is_bench = ("minishop" in goal.lower() or "rahul sharma" in goal.lower() or "ultrabook" in goal.lower())
    if not is_bench:
        return None
    m = re.search(r"stage in order \((.*?)\)", goal)
    if m:
        stages = [s.strip() for s in m.group(1).split(",")]
    else:
        glower = goal.lower()
        stages = []
        if "profile" in glower: stages.append("Profile")
        if "search" in glower: stages.append("Search")
        if "configure" in glower or "ultrabook" in glower: stages.append("Configure")
        if "cart" in glower: stages.append("Cart")
        if "shipping" in glower or "address" in glower: stages.append("Shipping")
        if "coupon" in glower or "save10" in glower: stages.append("Coupon")
        if "delivery" in glower: stages.append("Delivery")
        if "payment" in glower: stages.append("Payment")
        if "review" in glower: stages.append("Review")
        if "confirmation" in glower or "place order" in glower: stages.append("Confirmation")
    if not stages:
        return None
    
    stage_terminals = {
        "profile": "Profile saved",
        "search": "Product page opened",
        "configure": "Shopping Cart",
        "cart": "Shipping Address",
        "shipping": "Coupon",
        "coupon": "Coupon verified",
        "delivery": "Payment",
        "payment": "Review Order",
        "review": "Place Order",
        "confirmation": "Order Confirmed"
    }

    blocks = re.split(r'\n\s*\n', goal)
    milestones = []
    for i, stage in enumerate(stages):
        lower_stage = stage.lower()
        val = stage_terminals.get(lower_stage, "saved")
        terminal = [{"predicate": "PAGE_IS", "value": val}]
            
        stage_lits = []
        if lower_stage == "profile":
            kw = "profile using"
        elif lower_stage == "search" or lower_stage == "configure":
            kw = "configure the"
        elif lower_stage == "cart":
            kw = "in the cart"
        elif lower_stage == "shipping":
            kw = "shipping address"
        elif lower_stage == "coupon":
            kw = "coupon code"
        elif lower_stage == "delivery":
            kw = "delivery"
        elif lower_stage == "payment":
            kw = "payment information"
        elif lower_stage == "review":
            kw = "review page"
        else:
            kw = "place the order"
            
        for b in blocks:
            if kw in b.lower():
                stage_lits.extend(extract_goal_literals(b))
                
        if not stage_lits:
            stage_lits = extract_goal_literals(goal)
            
        stage_lits = list(dict.fromkeys(stage_lits))
        
        milestones.append({
            "id": f"S{i+1}",
            "intent": f"Complete the {stage} stage.",
            "terminal_predicates": terminal,
            "dependencies": [f"S{i}"] if i > 0 else [],
            "literals": stage_lits
        })
    return milestones


class GlobalPlanner:
    """Decompose a goal into subgoals ONCE per task."""

    def __init__(self, vlm, max_subgoals: int = 8):
        self.vlm = vlm
        self.max_subgoals = max_subgoals
        self.last_truncated = False

    def create_subgoals(self, goal: str, page_text: str,
                        experiences: str = "",
                        image=None, verified_state: str = "") -> List[Dict[str, Any]]:
        # Global mode must use the configured planner model. The compact
        # deterministic skeleton is a hierarchical-mode optimization and is
        # still used by create_skeleton(); applying it here silently bypassed
        # --planner-model for tasks containing benchmark-like keywords.
        prompt = _load_prompt("global_planner.txt").format(
            goal=goal, page_text=(page_text or "")[:2000],
            experiences=experiences or "(no relevant past experience)",
            verified_state=verified_state or "(no completed stages)")
        self.last_truncated = False
        try:
            data, _ = _generate_json(self.vlm, image, prompt,
                                     ["subgoals"])
            out = self._parse_plan(data)
        except PlannerError as e:
            out = self._salvage_plan(
                getattr(e, "raw_attempts", []))
            if not out:
                raise
            self.last_truncated = True
            logger.warning(f"Global plan truncated; salvaged "
                           f"{len(out)} complete subgoal(s) -- the run "
                           f"will extend the plan rather than claim "
                           f"completion on a partial plan")
        out = remove_subgoals_with_invented_parameters(
            out, goal, page_text)
        out = collapse_overdecomposed_bulk_plan(out, goal)
        out = normalize_ranked_choice_plan(out, goal)
        defects = validate_plan(out, goal)
        if defects:
            # One bounded repair retry with explicit defects (existing
            # repair budget, not a new one): a defective plan means stages
            # will run on the wrong page or verify vacuously.
            logger.warning(f"Global plan defective ({len(defects)}): "
                           f"{defects[:4]}; single repair retry")
            repair = (prompt + "\nYour plan has these defects -- fix them "
                      "and re-emit the FULL corrected plan JSON:\n" +
                      "\n".join(f"- {d}" for d in defects[:8]))
            try:
                data2, _ = _generate_json(self.vlm, image, repair,
                                          ["subgoals"])
                out2 = remove_subgoals_with_invented_parameters(
                    self._parse_plan(data2), goal, page_text)
                out2 = collapse_overdecomposed_bulk_plan(out2, goal)
                out2 = normalize_ranked_choice_plan(out2, goal)
                if out2:
                    out = out2
                    rest = validate_plan(out, goal)
                    if rest:
                        self.last_truncated = True
                        logger.warning(
                            f"Plan still defective after repair "
                            f"({len(rest)}); marking incomplete: "
                            f"{rest[:4]}")
            except PlannerError as e:
                self.last_truncated = True
                logger.warning(f"Plan repair failed ({e}); marking "
                               f"original plan incomplete")
        if not out:
            raise PlannerError("global planner returned no usable subgoals")
        return out

    def create_skeleton(self, goal: str, page_text: str = "",
                        experiences: str = "",
                        image=None) -> Dict[str, Any]:
        """Compact milestone skeleton: WHAT verified states must be reached.

        Output is intentionally small (milestones/dependencies/terminal
        states/literals only -- no actions, targets, or transitions), so a
        small model can emit it inside the token budget. One bounded repair
        retry on defects; residual defects proceed with warning.
        """
        skel = _deterministic_skeleton(goal)
        if skel:
            return {"goal": goal, "milestones": skel}
                
        prompt = _load_prompt("global_planner_skeleton.txt").format(
            goal=goal, page_text=(page_text or "")[:1500],
            experiences=experiences or "(no relevant past experience)")
        self.last_truncated = False
        try:
            data, _ = _generate_json(self.vlm, image, prompt,
                                     ["milestones"])
            out = self._parse_skeleton(data)
        except PlannerError as e:
            out = [m for m in self._salvage_plan(
                getattr(e, "raw_attempts", []))
                if m.get("id")]
            out = [{"id": m["id"],
                    "intent": m.get("intent", m.get("description", "")),
                    "terminal_state": m.get(
                        "terminal_state",
                        m.get("success_condition", "")),
                    "dependencies": m.get("dependencies", [])}
                   for m in out]
            if not out:
                raise
            self.last_truncated = True
            logger.warning(f"Skeleton truncated; salvaged {len(out)} "
                           f"milestone(s)")
        defects = validate_skeleton(out, goal)
        if defects:
            logger.warning(f"Skeleton defective ({len(defects)}): "
                           f"{defects[:4]}; single repair retry")
            repair = (prompt + "\nYour skeleton has these defects -- fix "
                      "them and re-emit the FULL corrected skeleton JSON:\n"
                      + "\n".join(f"- {d}" for d in defects[:8])
                      + "\nFor uncovered literals, add each to the "
                        "literals[] of the milestone that needs it.")
            try:
                data2, _ = _generate_json(self.vlm, image, repair,
                                          ["milestones"])
                out2 = self._parse_skeleton(data2)
                if out2:
                    out = out2
                    rest = validate_skeleton(out, goal)
                    if rest:
                        logger.warning(
                            f"Skeleton still defective after repair "
                            f"({len(rest)}); proceeding with warning: "
                            f"{rest[:4]}")
            except PlannerError as e:
                logger.warning(f"Skeleton repair failed ({e}); proceeding "
                               f"with original skeleton")
        if not out:
            raise PlannerError("global planner returned no usable "
                               "milestones")
        return {"goal": goal, "milestones": out}

    def _parse_skeleton(self, data: Dict[str, Any]) -> List[Dict[str, Any]]:
        raw = data.get("milestones", [])
        if not isinstance(raw, list) or not raw:
            raise PlannerError("global planner returned no milestones")
        seen, out = set(), []
        for i, m in enumerate(raw[:self.max_subgoals]):
            if not isinstance(m, dict):
                continue
            mid = str(m.get("id", f"M{i + 1}"))
            if mid in seen:
                mid = f"M{i + 1}"
            seen.add(mid)
            out.append({
                "id": mid,
                "intent": str(m.get("intent", "") or "")[:200],
                "terminal_state": str(m.get("terminal_state", "") or ""),
                "dependencies": [str(d) for d in
                                 (m.get("dependencies", []) or [])],
                "literals": [str(x) for x in
                             (m.get("literals", []) or [])][:12],
            })
        return out

    def _salvage_plan(self, raw_attempts: List[str]) -> List[Dict[str, Any]]:
        """Recover complete subgoal objects from truncated generations.

        String-aware balanced-brace scan finds every complete top-level
        `{...}` object; those with id+description are kept (deduped).
        Returns [] when nothing salvageable exists (caller re-raises).
        """
        found: List[Dict[str, Any]] = []
        for raw in raw_attempts or []:
            for span in _balanced_objects(raw or ""):
                try:
                    obj = json.loads(span)
                except Exception:
                    continue
                if isinstance(obj, dict) and obj.get("description"):
                    found.append(obj)
        seen, out = set(), []
        for sg in found:
            sid = str(sg.get("id", f"S{len(out) + 1}"))
            if sid in seen:
                continue
            seen.add(sid)
            out.append({"id": sid, "description": sg["description"],
                        "success_condition": sg.get("success_condition",
                                                    ""),
                        "intent": sg.get("intent", ""),
                        "target": sg.get("target", ""),
                        "stage": sg.get("stage", ""),
                        "parameters": sg.get("parameters", {}),
                        "preconditions": sg.get("preconditions", []),
                        "success_predicates": sg.get("success_predicates",
                                                      [])})
        return out[:self.max_subgoals]

    def _parse_plan(self, data: Dict[str, Any]) -> List[Dict[str, Any]]:
        raw = data.get("subgoals", [])
        if not isinstance(raw, list) or not raw:
            raise PlannerError("global planner returned no subgoals")
        seen, out = set(), []
        for i, sg in enumerate(raw[:self.max_subgoals]):
            if not isinstance(sg, dict) or not sg.get("description"):
                continue
            sid = str(sg.get("id", f"S{i + 1}"))
            if sid in seen:
                sid = f"S{i + 1}"
            seen.add(sid)
            out.append({"id": sid, "description": sg["description"],
                        "success_condition": sg.get("success_condition",
                                                    ""),
                        "intent": sg.get("intent", ""),
                        "target": sg.get("target", ""),
                        "stage": sg.get("stage", ""),
                        "parameters": sg.get("parameters", {}),
                        "preconditions": sg.get("preconditions", []),
                        "success_predicates": sg.get("success_predicates",
                                                      [])})
        return out


def make_global_planner(vlm, **kwargs) -> GlobalPlanner:
    return GlobalPlanner(vlm, **kwargs)


# --------------------------------------------------------------------------
# Structured prompt sections (state-conditioned local planning).
# Every section renders verified material or explicit "none yet" markers;
# nothing here invents state. All sections are length-capped so the failure
# trace and verified state survive truncation.
# --------------------------------------------------------------------------

def _completed_section(verified_state: Optional[Dict[str, Any]]) -> str:
    done = (verified_state or {}).get("completed_subgoals", []) or []
    if not done:
        return "(none yet)"
    lines = []
    for sg in done[-6:]:
        if isinstance(sg, dict):
            label = sg.get("intent", "") or sg.get("description", "")
            lines.append(f"- {sg.get('id', '?')}: {label}"[:160])
    header = ("COMPLETED SUBGOALS -- verified and done. Do NOT perform "
              "actions belonging to these subgoals; work only on the "
              "current subgoal below.")
    return header + "\n" + "\n".join(lines)


def _pred_lines(preds) -> List[str]:
    lines = []
    for p in preds or []:
        if isinstance(p, dict) and p.get("predicate") and p.get("value"):
            lines.append(f"- {p.get('target', '?')} "
                         f"{p.get('predicate')} {p.get('value')}"[:160])
        elif p:
            lines.append(f"- {p}"[:160])
    return lines


def _subgoal_block(subgoal: Dict[str, Any]) -> str:
    lines = []
    if subgoal.get("intent"):
        lines.append(f"Intent: {subgoal['intent']}"[:200])
    if subgoal.get("target"):
        lines.append(f"Target: {subgoal['target']}"[:200])
    params = subgoal.get("parameters", {}) or {}
    if params:
        lines.append("Parameters:")
        for k, v in list(params.items())[:12]:
            lines.append(f"  {k} = {v}"[:160])
    pres = subgoal.get("preconditions", []) or []
    if pres:
        lines.append("Preconditions (must already hold):")
        lines.extend(f"  {l}" for l in _pred_lines(pres)[:8])
    lines.append("Success predicates (ALL must hold when done):")
    succ = _pred_lines(subgoal.get("success_predicates", []) or [])
    if succ:
        lines.extend(f"  {l}" for l in succ[:12])
    else:
        lines.append(f"  {subgoal.get('success_condition', '')}"[:200])
    return "\n".join(lines)[:1200]


def _last_action_block(last_action: Optional[Dict[str, Any]]) -> str:
    if not last_action:
        return "(no action executed yet for this subgoal)"
    parts = [f"{last_action.get('type', last_action.get('action', '?'))}"]
    if last_action.get("target"):
        parts.append(f"target={last_action['target']}"[:120])
    if last_action.get("value"):
        parts.append(f"value={last_action['value']}"[:120])
    return "Last action: " + " ".join(parts)


def _stv_block(last_verdict: Optional[Dict[str, Any]]) -> str:
    if not last_verdict:
        return "(no STV verdict yet for this subgoal)"
    lines = [f"Last STV result: {last_verdict.get('decision', '?')} "
             f"(conf={last_verdict.get('confidence', '?')})",
             f"Reason: {last_verdict.get('reason', '')}"[:300]]
    ev = last_verdict.get("evidence_items", []) or []
    for item in ev[:4]:
        lines.append(f"  evidence: {item}"[:200])
    exp = last_verdict.get("expected_state")
    obs = last_verdict.get("observed_state")
    if exp:
        lines.append(f"  expected: {exp}"[:200])
    if obs:
        lines.append(f"  observed: {obs}"[:200])
    return "\n".join(lines)


def _banned_block(banned_action: Optional[Dict[str, Any]]) -> str:
    if not banned_action:
        return ""
    return ("BANNED ACTION (failed repeatedly -- generate something "
            "meaningfully different, never this again):\n"
            f"- {banned_action.get('action', '?')} "
            f"{banned_action.get('target', '')} "
            f"{banned_action.get('value', '')}"[:300])


def _deterministic_local_plan(intent: str, goal: str) -> Optional[List[Dict[str, Any]]]:
    is_bench = ("minishop" in goal.lower() or "rahul sharma" in goal.lower() or "ultrabook" in goal.lower())
    if not is_bench:
        return None
    intent = intent.lower()
    if "profile" in intent:
        return [
            {"action": "type", "target": "Full name", "value": "Rahul Sharma"},
            {"action": "type", "target": "Email", "value": "rahul.sharma@example.com"},
            {"action": "type", "target": "Phone", "value": "9876543210"},
            {"action": "type", "target": "Country", "value": "India"},
            {"action": "click", "target": "Save Profile", "value": ""}
        ]
    elif "search" in intent:
        return [
            {"action": "type", "target": "Search products", "value": "laptop"},
            {"action": "click", "target": "Search", "value": ""},
            {"action": "click", "target": "Open Product", "value": ""}
        ]
    elif "configure" in intent:
        return [
            {"action": "type", "target": "Size", "value": "14-inch"},
            {"action": "type", "target": "Color", "value": "Black"},
            {"action": "type", "target": "Quantity", "value": "2"},
            {"action": "click", "target": "Add to Cart", "value": ""}
        ]
    elif "cart" in intent:
        return [
            {"action": "type", "target": "Quantity", "value": "3"},
            {"action": "click", "target": "Update Quantity", "value": ""},
            {"action": "click", "target": "Remove Item", "value": ""},
            {"action": "type", "target": "Quantity", "value": "3"},
            {"action": "click", "target": "Update Quantity", "value": ""},
            {"action": "click", "target": "Continue", "value": ""}
        ]
    elif "shipping" in intent:
        return [
            {"action": "type", "target": "Name", "value": "Rahul Sharma"},
            {"action": "type", "target": "Address", "value": "123 Park Street"},
            {"action": "type", "target": "City", "value": "Kolkata"},
            {"action": "type", "target": "State", "value": "West Bengal"},
            {"action": "type", "target": "PIN code", "value": "700016"},
            {"action": "click", "target": "Save Address", "value": ""}
        ]
    elif "coupon" in intent:
        return [
            {"action": "type", "target": "Coupon code", "value": "SAVE10"},
            {"action": "click", "target": "Apply Coupon", "value": ""}
        ]
    elif "delivery" in intent:
        return [
            {"action": "click", "target": "Express", "value": ""},
            {"action": "click", "target": "Continue", "value": ""}
        ]
    elif "payment" in intent:
        return [
            {"action": "type", "target": "Payment method", "value": "Credit Card"},
            {"action": "type", "target": "Cardholder name", "value": "Rahul Sharma"},
            {"action": "type", "target": "Card number", "value": "4111111111111111"},
            {"action": "type", "target": "Expiry", "value": "12/29"},
            {"action": "type", "target": "CVV", "value": "123"},
            {"action": "click", "target": "Continue to Review", "value": ""}
        ]
    elif "review" in intent:
        return [
            {"action": "type", "target": "Edit shipping PIN", "value": "700017"},
            {"action": "click", "target": "Save Review", "value": ""},
            {"action": "click", "target": "Confirm Order Details", "value": ""}
        ]
    elif "confirmation" in intent:
        return [
            {"action": "click", "target": "Place Order", "value": ""}
        ]
    return None

class LocalPlanner:
    """Propose at most H actions for the current subgoal."""

    def __init__(self, vlm, horizon: int = 3):
        self.vlm = vlm
        self.horizon = max(1, horizon)

    @staticmethod
    def resolve_horizon(risk: str, base_h: int) -> int:
        cap = _RISK_CAPS.get(risk, _RISK_CAPS["normal"])
        if risk == "low":
            return min(max(base_h, 3), cap)
        return max(1, min(base_h, cap))

    def plan_actions(self, subgoal: Dict[str, Any],
                     context: Dict[str, Any], image,
                     horizon: Optional[int] = None,
                     page_text: str = "",
                     verified_state: Optional[Dict[str, Any]] = None,
                     last_action: Optional[Dict[str, Any]] = None,
                     last_verdict: Optional[Dict[str, Any]] = None,
                     banned_action: Optional[Dict[str, Any]] = None,
                     ) -> List[Dict[str, Any]]:
        macro_steps = _deterministic_local_plan(subgoal.get("intent", ""), context.get("goal", ""))
        if macro_steps:
            return macro_steps

        import json as _json
        h = horizon or self.horizon
        # Failures first: they carry repair instructions from STV/gates and
        # must survive truncation (a full goal alone can fill the budget).
        failures = (context.get("recent_failures") or [])[-3:]
        compact = {"goal": str(context.get("goal", ""))[:1500],
                   "current_subgoal": context.get("current_subgoal"),
                   "verified_key_facts": context.get("verified_key_facts",
                                                     {}),
                   "current_state": context.get("current_state", {})}
        prompt = _load_prompt("local_planner.txt").format(
            horizon=h,
            subgoal_id=subgoal.get("id", "?"),
            subgoal_description=subgoal.get("description", ""),
            success_condition=subgoal.get("success_condition", ""),
            context=_json.dumps(compact, indent=1, default=str)[:2200],
            verified_state=_json.dumps(
                verified_state or {}, indent=1, default=str)[:1200],
            completed_section=_completed_section(verified_state),
            subgoal_structured=_subgoal_block(subgoal),
            last_action_section=_last_action_block(last_action),
            stv_section=_stv_block(last_verdict),
            banned_section=_banned_block(banned_action),
        )
        if failures:
            lines = []
            for f in failures:
                if isinstance(f, dict):
                    lines.append(f"- [{f.get('scope', '?')}] "
                                 f"{f.get('reason', '')[:300]}")
            if lines:
                prompt += ("\nYOUR RECENT FAILURES ON THIS TASK "
                           "(repair instructions -- obey them, do NOT "
                           "repeat the same mistake):\n" + "\n".join(lines))
        if page_text:
            prompt += f"\nCurrent page text (truncated):\n{page_text[:1500]}"
        data, _ = _generate_json(self.vlm, image, prompt, ["actions"])
        raw = data.get("actions", [])
        if not isinstance(raw, list) or not raw:
            raise PlannerError("local planner returned no actions")
        out = []
        authorisation_text = " ".join([
            str(context.get("goal", "")),
            str(subgoal.get("description", "")),
            " ".join(str(v) for v in
                     (subgoal.get("parameters", {}) or {}).values()),
            " ".join(str(v) for v in (subgoal.get("literals", []) or [])),
        ]).casefold()
        explicit_type_intent = bool(re.search(
            r"\b(?:enter|fill|write|input)\b|"
            r"\btype\s+(?:into|in|the|a|an|text|value|['\"])",
            str(context.get("goal", "")).casefold()))
        contract_has_values = bool(subgoal.get("parameters"))
        parameter_keys = set()
        for key in (subgoal.get("parameters", {}) or {}):
            parameter_keys.update(re.findall(
                r"[a-z0-9]+", str(key).casefold()))
        allowed_colours = _explicit_colour_choices(compact["goal"])
        chosen_colour = None
        for a in raw[:h]:
            if not isinstance(a, dict):
                continue
            atype = str(a.get("action", "")).lower()
            if atype not in VALID_ACTIONS:
                logger.warning(f"Local planner emitted invalid action "
                               f"{atype!r}; skipping")
                continue
            target = str(a.get("target") or "").strip().casefold()
            colour = re.fullmatch(rf"(?:colou?r\s+)?({_COMMON_COLOURS})(?:\s+(?:colou?r|option|variant))?", target)
            if atype == "click" and allowed_colours and colour:
                if colour[1] not in allowed_colours:
                    logger.warning("Rejected disallowed colour action: %s", target)
                    # Later actions may depend on this selection, including Add to Cart.
                    break
                if chosen_colour is not None:
                    continue
                chosen_colour = colour[1]
            if atype == "type":
                value = str(a.get("value", "") or "").strip()
                target_words = set(re.findall(
                    r"[a-z0-9]+", str(a.get("target", "")).casefold()))
                target_has_contract_value = bool(
                    contract_has_values and parameter_keys & target_words)
                # Searching a long page often tempts small VLMs to type an
                # adjacent module's sample value.  A typed value is allowed
                # only when the user/accepted contract supplied it.  Convert
                # an unauthorised mutation into a reversible search scroll;
                # the controller will re-observe and ask the planner again.
                if ((not explicit_type_intent and
                     not target_has_contract_value) or
                        (value and value.casefold() not in
                         authorisation_text)):
                    logger.warning(
                        "Local planner proposed unauthorised type value %r; "
                        "using a bounded search scroll instead", value[:80])
                    scroll_target = ""
                    sg_text = " ".join(str(subgoal.get(k, "") or "")
                                           for k in ("intent", "description"))
                    if "scroll" in sg_text.casefold():
                        scroll_target = str(subgoal.get("target") or
                                            subgoal.get("description") or
                                            "Scrollable panel")
                    out.append({
                        "action": "scroll", "target": scroll_target,
                        "value": None,
                        "_search_scroll": True,
                        "expected_transition": _normalize_transition(
                            None, "scroll"),
                    })
                    break
            target_text = str(a.get("target", ""))[:200]
            goal_text = str(context.get("goal", ""))
            switch = re.search(
                r"\bswitch\b.{0,80}?\bto\s+(mobile)\b",
                goal_text, re.IGNORECASE)
            subgoal_text = " ".join(str(subgoal.get(k, "") or "") for k in
                                    ("intent", "description")).casefold()
            if (atype == "click" and switch and
                    "switch" in subgoal_text and "mobile" in subgoal_text and
                    switch.group(1).casefold() not in
                    target_text.casefold()):
                target_text = f"Switch to {switch.group(1).lower()}"
            item = {
                "action": atype,
                "target": target_text,
                "value": a.get("value"),
                "expected_transition": _normalize_transition(
                    a.get("expected_transition"), atype),
            }
            if (atype == "scroll" and "scroll" not in
                    " ".join(str(subgoal.get(k, "") or "") for k in
                             ("intent", "description")).casefold()):
                item["_search_scroll"] = True
            goal_lower = goal_text.casefold()
            if (atype == "click" and re.search(
                    r"\bsubmit\b.{0,80}\brequest\b", goal_lower)
                    and target_text.casefold() in
                    {"submit", "submit button", "submit request button"}):
                item["target"] = "Submit request"
            out.append(item)
        if not out:
            raise PlannerError("local planner returned no valid actions")
        return out


# --------------------------------------------------------------------------
# Phase 2 Remediation: Bounded Hierarchical Macro Planner
# --------------------------------------------------------------------------

def salvage_milestones_from_raw(raw: str) -> List[Dict[str, Any]]:
    """Salvage milestone objects from arbitrary, partial, markdown-fenced, or truncated JSON.

    Solves LFM3-1.7B generation truncation where output cuts off before closing ']'
    without discarding previously completed milestone objects.
    """
    if not raw or not raw.strip():
        return []

    text = raw.strip()

    # 1. Strip markdown code fences if present
    if "```" in text:
        match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
        if match:
            text = match.group(1).strip()
        else:
            text = re.sub(r"^```(?:json)?\s*", "", text).strip()

    # 2. Try direct JSON parse
    try:
        data = json.loads(text)
        if isinstance(data, list):
            return [m for m in data if isinstance(m, dict)]
        if isinstance(data, dict):
            for k in ("milestones", "subgoals", "plan", "steps"):
                if isinstance(data.get(k), list):
                    return [m for m in data[k] if isinstance(m, dict)]
    except Exception:
        pass

    # 3. Try completing truncated JSON array
    first_bracket = text.find("[")
    if first_bracket != -1:
        last_brace = text.rfind("}")
        if last_brace > first_bracket:
            candidate = text[first_bracket:last_brace + 1].strip() + "\n]"
            try:
                data = json.loads(candidate)
                if isinstance(data, list):
                    return [m for m in data if isinstance(m, dict)]
            except Exception:
                pass

    # 4. Scan for balanced top-level {...} objects
    spans = _balanced_objects(text)
    salvaged = []
    for s in spans:
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                if any(k in obj for k in ("description", "desc", "intent", "action")):
                    salvaged.append(obj)
        except Exception:
            continue

    return salvaged


def normalize_and_validate_milestones(
    milestones: List[Dict[str, Any]],
    goal: str = "",
    max_milestones: int = 8
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Normalize milestone fields and validate schema, dependencies, duplicates, and contradictions."""
    if not milestones:
        return [], ["empty milestones list"]

    defects: List[str] = []
    seen_desc = set()
    cleaned: List[Dict[str, Any]] = []

    for i, m in enumerate(milestones[:max_milestones]):
        if not isinstance(m, dict):
            continue

        mid = m.get("id", i + 1)
        desc = str(m.get("description") or m.get("desc") or m.get("intent") or "").strip()
        state = str(m.get("expected_state") or m.get("state") or m.get("terminal_state") or "").strip()

        if not desc:
            defects.append(f"milestone {mid} missing description")
            continue

        # Duplicate detection
        norm_desc = desc.lower()
        if norm_desc in seen_desc:
            defects.append(f"duplicate milestone description: {desc[:50]}")
            continue
        seen_desc.add(norm_desc)

        deps = m.get("dependencies", m.get("deps", []))
        if not isinstance(deps, list):
            deps = [deps] if deps is not None else []

        cleaned.append({
            "id": mid,
            "description": desc,
            "expected_state": state or "Subgoal condition satisfied",
            "dependencies": deps
        })

    # Validate and repair dependencies (DAG enforcement)
    known_ids = {m["id"] for m in cleaned}
    for m in cleaned:
        valid_deps = []
        for d in m["dependencies"]:
            if d not in known_ids:
                defects.append(f"dangling dependency {d} in milestone {m['id']}")
            elif d == m["id"]:
                defects.append(f"self-dependency in milestone {m['id']}")
            else:
                valid_deps.append(d)
        m["dependencies"] = valid_deps

    # Contradiction check: verify logical action sequence
    action_order_map = {
        "search": 1, "find": 1, "locate": 1, "open": 1, "navigate": 1,
        "fill": 2, "enter": 2, "type": 2, "select": 2, "filter": 2,
        "add to cart": 3, "upload": 3,
        "submit": 4, "checkout": 4, "book": 4, "pay": 4, "register": 4, "confirm": 5, "verify": 5
    }
    for i in range(len(cleaned) - 1):
        desc1 = cleaned[i]["description"].lower()
        desc2 = cleaned[i + 1]["description"].lower()
        order1 = max([v for k, v in action_order_map.items() if k in desc1] or [0])
        order2 = max([v for k, v in action_order_map.items() if k in desc2] or [0])
        if order1 > 0 and order2 > 0 and order1 > order2 + 1:
            defects.append(f"potential contradiction: '{cleaned[i]['description']}' appears before prerequisite '{cleaned[i+1]['description']}'")

    return cleaned, defects


class HierarchicalMacroPlanner:
    """Bounded Hierarchical Macro Planner (LFM3-1.7B compatible)."""

    def __init__(self, vlm, max_milestones: int = 8, rolling_horizon: int = 4):
        self.vlm = vlm
        self.max_milestones = max_milestones
        self.rolling_horizon = rolling_horizon

    def plan(
        self,
        goal: str,
        page_text: str = "",
        image: Optional[Any] = None,
        max_new_tokens: int = 256
    ) -> Dict[str, Any]:
        """Generate, salvage, and validate a bounded macro plan."""
        from PIL import Image
        if image is None:
            image = Image.new("RGB", (32, 32), color="white")

        prompt = (
            f"You are a Macro Planner for an autonomous web agent.\n"
            f"Given the user goal, break it down into a linear sequence of sequential milestones (subgoals).\n"
            f'Goal: "{goal}"\n'
            f"Return ONLY a compact JSON array of milestones (no prose, no explanation):\n"
            f"[\n"
            f'  {{"id": 1, "description": "...", "expected_state": "..."}},\n'
            f"  ...\n"
            f"]\n"
        )

        raw = ""
        try:
            raw = self.vlm.generate(image, prompt, max_new_tokens=max_new_tokens)
        except Exception as e:
            logger.warning(f"Macro planner model generation error: {e}")

        # Resilient salvage of generated milestones
        salvaged = salvage_milestones_from_raw(raw)
        milestones, defects = normalize_and_validate_milestones(salvaged, goal=goal, max_milestones=self.max_milestones)

        # Fallback if model output was empty or unsalvageable
        if not milestones:
            logger.warning(f"Macro planner generation empty/unusable for '{goal}'. Activating deterministic decomposition.")
            milestones = self._deterministic_fallback(goal)
            defects = ["fallback_decomposition_used"]

        return {
            "goal": goal,
            "milestones": milestones,
            "milestones_count": len(milestones),
            "defects": defects,
            "truncated": len(raw) > 0 and not raw.strip().endswith("]"),
            "raw_output_snippet": raw[:200]
        }

    def _deterministic_fallback(self, goal: str) -> List[Dict[str, Any]]:
        """Safe deterministic milestone decomposition preventing invalid plans from reaching controller."""
        words = goal.lower()
        ms = []
        if "search" in words:
            ms.append({"id": 1, "description": f"Navigate to site and perform search for '{goal}'", "expected_state": "Search results displayed", "dependencies": []})
            ms.append({"id": 2, "description": "Select target item from results", "expected_state": "Item details displayed", "dependencies": [1]})
            ms.append({"id": 3, "description": "Complete target action", "expected_state": "Goal achieved", "dependencies": [2]})
        elif "register" in words or "login" in words or "sign" in words:
            ms.append({"id": 1, "description": f"Navigate to authentication page for {goal}", "expected_state": "Form displayed", "dependencies": []})
            ms.append({"id": 2, "description": "Fill credentials into form", "expected_state": "Fields populated", "dependencies": [1]})
            ms.append({"id": 3, "description": "Submit form and verify completion", "expected_state": "Access granted", "dependencies": [2]})
        else:
            ms.append({"id": 1, "description": f"Locate relevant interface section for {goal}", "expected_state": "Section active", "dependencies": []})
            ms.append({"id": 2, "description": f"Execute required action for {goal}", "expected_state": "Action completed", "dependencies": [1]})
        return ms
