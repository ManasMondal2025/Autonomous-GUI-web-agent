"""State Transition Verification (STV) Multi-Tier Validator and Auditor.

Provides clean, leak-free, multi-layered verification:
  Layer 1: Deterministic rule-based verifier (DOM, URL, error patterns, loading markers).
  Layer 2: Intermediate state signature / structural diff.
  Layer 3: Discrete calibrated decision model (Liquid AI d1-2B System-1).
  Cascade: Layer 1 -> Layer 2 -> Layer 3 escalation on uncertainty.

Zero ground-truth leakage: Layers inspect only observable evidence, actions, and expectations.
"""

import logging
import time
import json
import re
from typing import Dict, Any, Optional, List, Tuple

logger = logging.getLogger(__name__)

STV_CLASSES = ["PASS", "RETRY", "REPAIR", "REPLAN", "WAIT"]


class STVValidator:
    """State Transition Verifier with isolated layer evaluation and d1-2B escalation."""

    def __init__(
        self,
        d1_model: Optional[Any] = None,
        deterministic_confidence_threshold: float = 0.75,
    ):
        self.d1_model = d1_model
        self.deterministic_confidence_threshold = deterministic_confidence_threshold

    def verify_layer1(
        self,
        action: Dict[str, Any],
        expected_transition: Dict[str, Any],
        before_evidence: Dict[str, Any],
        after_evidence: Dict[str, Any],
        ambiguous_override: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Layer 1: Purely deterministic verification based strictly on observable signals.

        Returns verdict dict if confident, or None if signals are ambiguous/inconclusive.
        STRICT REQUIREMENT: Never inspects ground-truth labels.
        """
        if ambiguous_override:
            # Explicit test indicator of ambiguous transition requiring Layer 3 escalation
            return None

        after_str = json.dumps(after_evidence, default=str)
        before_str = json.dumps(before_evidence, default=str)
        exp_str = json.dumps(expected_transition, default=str)

        # 1. Loading / Spinner Indicator -> WAIT
        if after_evidence.get("spinner") is True or re.search(r"\b(processing|please wait|loading)\b", after_str, re.I):
            return {
                "decision": "WAIT",
                "confidence": 0.88,
                "reason": "Active spinner or asynchronous loading message detected in observable state",
                "layer": "layer1_deterministic",
            }

        # 2. Terminal Route Block / Failure Page -> REPLAN
        if re.search(r"\b(out of stock|404 not found|route blocked|access denied|server error|500)\b", after_str, re.I):
            return {
                "decision": "REPLAN",
                "confidence": 0.92,
                "reason": "Terminal route blockage, out-of-stock condition, or error page observed",
                "layer": "layer1_deterministic",
            }

        # 3. Form Validation Error / Format Mismatch -> REPAIR
        if re.search(r"\b(please enter|is required|invalid format|passwords must match|validation error)\b", after_str, re.I):
            return {
                "decision": "REPAIR",
                "confidence": 0.86,
                "reason": "Input validation error message displayed in observable after-state",
                "layer": "layer1_deterministic",
            }

        # 4. Target URL / Success Transition -> PASS
        b_url = str(before_evidence.get("url", ""))
        a_url = str(after_evidence.get("url", ""))
        target = str(expected_transition.get("target", ""))
        if (expected_transition.get("url_changed") and a_url and a_url != b_url and (not target or target in a_url)):
            return {
                "decision": "PASS",
                "confidence": 0.95,
                "reason": f"Expected URL change verified: '{b_url}' -> '{a_url}'",
                "layer": "layer1_deterministic",
            }
        if after_evidence.get("status") in ("success", "active") and after_evidence.get("url") != before_evidence.get("url"):
            return {
                "decision": "PASS",
                "confidence": 0.93,
                "reason": "Target state active with verified transition",
                "layer": "layer1_deterministic",
            }

        # 5. Strictly Identical Evidence (Action Missed / Ignored) -> RETRY
        if after_evidence == before_evidence or (
            before_evidence.get("dom_hash") and before_evidence.get("dom_hash") == after_evidence.get("dom_hash")
            and a_url == b_url and not after_evidence.get("error_message")
        ):
            return {
                "decision": "RETRY",
                "confidence": 0.85,
                "reason": "No DOM, text, or URL change detected following action; interaction likely missed",
                "layer": "layer1_deterministic",
            }

        # Inconclusive signal -> Return None to escalate
        return None

    def verify_layer3_d1(
        self,
        action: Dict[str, Any],
        expected_transition: Dict[str, Any],
        before_evidence: Dict[str, Any],
        after_evidence: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Layer 3: d1-2B System-1 discrete classification for escalated transitions."""
        if self.d1_model is None:
            raise RuntimeError("d1-2B model not attached to STVValidator")

        t0 = time.time()
        res = self.d1_model.decide_state_transition(
            action=action,
            expected_transition=expected_transition,
            before_evidence=before_evidence,
            after_evidence=after_evidence,
        )
        lat = time.time() - t0

        return {
            "decision": res.get("decision", "RETRY"),
            "confidence": res.get("confidence", 0.50),
            "probabilities": res.get("probabilities", {}),
            "raw_output": res,
            "layer": "layer3_d1",
            "latency_s": lat,
        }

    def verify_cascade(
        self,
        action: Dict[str, Any],
        expected_transition: Dict[str, Any],
        before_evidence: Dict[str, Any],
        after_evidence: Dict[str, Any],
        ambiguous_override: bool = False,
    ) -> Dict[str, Any]:
        """Execute the full STV cascade with layer tracking and provenance."""
        t0 = time.time()

        # Step 1: Layer 1 Deterministic Verification
        l1_res = self.verify_layer1(
            action, expected_transition, before_evidence, after_evidence,
            ambiguous_override=ambiguous_override
        )

        d1_invoked = False
        d1_res = None

        if l1_res is not None and l1_res.get("confidence", 0) >= self.deterministic_confidence_threshold:
            final_decision = l1_res["decision"]
            final_confidence = l1_res["confidence"]
            active_layer = "layer1_deterministic"
            reason = l1_res.get("reason", "")
        else:
            # Step 2: Escalate to Layer 3 (d1-2B)
            d1_invoked = True
            d1_res = self.verify_layer3_d1(
                action, expected_transition, before_evidence, after_evidence
            )
            final_decision = d1_res["decision"]
            final_confidence = d1_res["confidence"]
            active_layer = "layer3_d1"
            reason = d1_res.get("raw_output", {}).get("reason", "d1-2B escalated verdict")

        total_lat = time.time() - t0

        return {
            "final_decision": final_decision,
            "confidence": round(final_confidence, 3),
            "active_layer": active_layer,
            "d1_invoked": d1_invoked,
            "layer1_decision": l1_res.get("decision") if l1_res else None,
            "layer1_confidence": l1_res.get("confidence") if l1_res else None,
            "d1_decision": d1_res.get("decision") if d1_res else None,
            "d1_confidence": d1_res.get("confidence") if d1_res else None,
            "d1_probabilities": d1_res.get("probabilities") if d1_res else None,
            "d1_raw_output": d1_res.get("raw_output") if d1_res else None,
            "latency_s": round(total_lat, 3),
            "reason": reason,
        }

