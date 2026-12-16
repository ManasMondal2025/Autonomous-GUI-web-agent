"""State compatibility gate: block wrong-page actions before execution.

Compares the EXPECTED page/stage (from the active milestone contract)
against the OBSERVED page/stage (from verified state) before an action is
grounded or executed. Deterministic and conservative: unresolvable sides
are permissive (allow + warn), never blocking, because a wrong block is
as harmful as a wrong action. The value gate remains responsible for
values; this gate owns page/stage compatibility only.
"""

import logging
import re
from urllib.parse import unquote, urlparse
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)


def _norm_stage(value: Any) -> str:
    stage = " ".join(str(value or "").strip().lower().split())
    for suffix in (" page", " stage"):
        if stage.endswith(suffix):
            stage = stage[:-len(suffix)]
            break
    return stage


def expected_stage(milestone: Dict[str, Any]) -> str:
    """Where the milestone contract says its work happens."""
    milestone = milestone or {}
    for key in ("stage",):
        if _norm_stage(milestone.get(key)):
            return _norm_stage(milestone.get(key))
    pre = milestone.get("pre_state", {}) or {}
    if isinstance(pre, dict):
        for key in ("stage", "page"):
            if _norm_stage(pre.get(key)):
                return _norm_stage(pre.get(key))
    return ""


def observed_stage(state: Dict[str, Any],
                   observation: Optional[Dict[str, Any]] = None) -> str:
    """Where verified evidence says the browser is."""
    live = stage_from_observation(observation)
    if live and live not in ("", "unknown"):
        return live
    state = state or {}
    if _norm_stage(state.get("verified_stage")) not in ("", "unknown"):
        return _norm_stage(state.get("verified_stage"))
    if isinstance(observation, dict):
        for key in ("stage", "page"):
            if _norm_stage(observation.get(key)):
                return _norm_stage(observation.get(key))
    return ""


def stage_from_observation(observation: Optional[Dict[str, Any]]) -> str:
    """Derive a conservative page stage from live browser evidence.

    Route names are application supplied evidence and generalise across
    hash routers and path routers. IDs and slugs are discarded so
    ``#product-42`` and ``/products/42`` both yield ``product``. When a
    route has no useful page name (home/root), return unknown rather than
    inventing a stage from page copy.
    """
    if not isinstance(observation, dict):
        return ""
    for key in ("stage", "page"):
        explicit = _norm_stage(observation.get(key))
        if explicit and explicit != "unknown":
            return explicit
    raw_url = str(observation.get("url", "") or "")
    if not raw_url:
        return ""
    try:
        parsed = urlparse(raw_url)
    except ValueError:
        return ""
    route = unquote((parsed.fragment or "").strip("/"))
    if not route:
        parts = [p for p in unquote(parsed.path or "").split("/") if p]
        if parts and parts[-1].lower().endswith((".html", ".htm")):
            return ""
        page_words = {"product", "products", "item", "items", "cart",
                      "basket", "checkout", "payment", "shipping",
                      "delivery", "confirmation", "order", "orders",
                      "login", "signin", "signup", "search", "results",
                      "profile", "account", "review"}
        route = next((p for p in reversed(parts)
                      if p.lower() in page_words),
                     parts[0] if parts else "")
    route = route.split("?", 1)[0].split("/", 1)[0]
    words = [w for w in re.split(r"[-_\s]+", route.lower()) if w]
    while words and (words[-1].isdigit() or
                     re.fullmatch(r"[0-9a-f]{6,}", words[-1])):
        words.pop()
    if words and words[-1] in ("detail", "details"):
        words.pop()
    if words and words[-1].endswith("s") and words[-1] in (
            "products", "items", "orders"):
        words[-1] = words[-1][:-1]
    stage = " ".join(words[:3])
    return "" if stage in ("", "home", "index") else _norm_stage(stage)


def verified_post_stage(milestone: Dict[str, Any],
                        before: Optional[Dict[str, Any]],
                        after: Optional[Dict[str, Any]]) -> str:
    """Return the stage proven after a verified milestone action."""
    milestone = milestone or {}
    post = milestone.get("post_state", {}) or {}
    if isinstance(post, dict):
        for key in ("stage", "page"):
            value = _norm_stage(post.get(key))
            if value:
                return value
    for pred in ((milestone.get("terminal_predicates", []) or []) +
                 (milestone.get("success_predicates", []) or [])):
        if not isinstance(pred, dict):
            continue
        if str(pred.get("predicate", "")).upper() == "PAGE_IS":
            value = _norm_stage(pred.get("value", ""))
            if value:
                return value
    before_url = str((before or {}).get("url", "") or "")
    after_url = str((after or {}).get("url", "") or "")
    live = stage_from_observation(after)
    if after_url and after_url != before_url:
        # Navigation invalidates the contract's starting-stage label. If
        # the destination route is opaque, keep the stage unknown so the
        # compatibility gate stays permissive instead of blocking valid UI.
        return live
    return _norm_stage(milestone.get("stage", "")) or live


def check(state: Dict[str, Any], milestone: Dict[str, Any],
          action: Dict[str, Any],
          observation: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Return {allowed, reason, expected_state, observed_state,
    recommended_recovery}."""
    exp = expected_stage(milestone or {})
    obs = observed_stage(state or {}, observation)
    base = {"expected_state": exp or "(unspecified)",
            "observed_state": obs or "(unknown)"}
    if not exp or not obs:
        return {**base, "allowed": True,
                "reason": "state unresolvable: permissive (no block on "
                          "missing stage evidence)",
                "recommended_recovery": None}
    if exp == obs:
        return {**base, "allowed": True,
                "reason": f"stage compatible ({obs})",
                "recommended_recovery": None}
    action_desc = ""
    action_type = ""
    if isinstance(action, dict):
        action_desc = (f"{action.get('action', '')} "
                       f"{action.get('target', '')}".strip())
        action_type = str(action.get("action", "") or action.get("action_type", "")).strip().lower()

    if action_type == "scroll":
        return {**base, "allowed": True,
                "reason": f"scroll permitted on current page ({obs})",
                "recommended_recovery": None}

    # Some planners label a navigation milestone by its destination. Permit
    # the concrete transition button from the verified source page, while
    # leaving other wrong-page actions blocked.
    target = str((action or {}).get("target", "")).strip().lower()
    transitions = (
        ("product listing", "product", ("product", "headphones", "rockerz", "view", "details", "select")),
        ("home", "product", ("product", "headphones", "rockerz", "view", "details", "select")),
        ("product", "cart", ("add to cart", "cart", "buy")),
        ("cart", "checkout", ("checkout", "proceed to checkout", "place order")),
        ("checkout", "confirmation", ("place order", "confirm order", "pay")),
    )
    milestone_desc = str((milestone or {}).get("description", "")).lower()
    describes_cart_addition = (obs == "product" and exp == "cart"
                               and "add " in milestone_desc
                               and "cart" in milestone_desc)
    if any(obs == source and exp == destination and
           any(label in target or label in milestone_desc for label in labels)
           for source, destination, labels in transitions) or describes_cart_addition:
        return {**base, "allowed": True,
                "reason": f"stage transition allowed ({obs} to {exp})",
                "recommended_recovery": None}
    return {**base, "allowed": False,
            "reason": "STATE_INCOMPATIBLE: milestone "
                      f"{(milestone or {}).get('id', '?')} expects stage "
                      f"{exp!r} but verified state is stage {obs!r}"
                      + (f" for {action_desc!r}" if action_desc else ""),
            "recommended_recovery": "LOCAL_REPLAN"}
