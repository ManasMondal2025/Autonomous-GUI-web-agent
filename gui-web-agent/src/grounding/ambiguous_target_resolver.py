"""Confidence-aware Ambiguous Target Resolver.

Resolves ambiguous targets using a multi-tiered hierarchy:
1. Deterministic DOM & accessibility evidence (exact labels, roles, IDs).
2. Contextual evidence (parent container text, sibling values, prices, superlatives).
3. Ordinal / spatial layout reasoning (first, second, third, reading order, target numbers).
4. Visual Grounding Escalation via LFM3-VL-2B with Set-of-Marks overlay when DOM is tied/insufficient.
5. Conflict Detection when DOM and Visual evidence disagree.
6. Safe Human Clarification Escalation (ask_user / HITL) when ambiguity cannot be safely resolved.
7. Safe Missing Target Detection when no candidates match.
"""

import logging
import re
import math
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List, Tuple
from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)


@dataclass
class TargetCandidate:
    candidate_id: str
    element_id: Optional[int]
    tag: str
    role: str
    text: str
    label: str
    aria_label: str
    context: str
    selector: str
    bbox: Dict[str, float]
    center: Tuple[float, float]
    raw_element: Dict[str, Any]

    # Scores
    text_score: float = 0.0
    context_score: float = 0.0
    ordinal_score: float = 0.0
    visual_score: float = 0.0
    total_score: float = 0.0
    notes: List[str] = field(default_factory=list)


@dataclass
class ResolutionResult:
    status: str
    # "UNIQUE_MATCH" | "RESOLVED_DOM" | "RESOLVED_VISUAL" | "CONFLICTING_EVIDENCE" | "NEEDS_CLARIFICATION" | "MISSING_TARGET"
    selected_candidate: Optional[TargetCandidate]
    confidence: float
    evidence_type: str
    # "dom_unique" | "dom_context" | "dom_ordinal" | "visual_grounding" | "conflicting_evidence" | "human_clarification" | "none"
    candidates: List[TargetCandidate]
    reasoning: str
    raw_visual_output: Optional[str] = None
    clarification_question: Optional[str] = None
    annotated_image: Optional[Image.Image] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "selected_index": (
                self.candidates.index(self.selected_candidate) + 1
                if self.selected_candidate and self.selected_candidate in self.candidates
                else None
            ),
            "selected_candidate_id": self.selected_candidate.candidate_id if self.selected_candidate else None,
            "confidence": round(self.confidence, 3),
            "evidence_type": self.evidence_type,
            "candidates_count": len(self.candidates),
            "candidate_scores": [
                {
                    "id": c.candidate_id,
                    "tag": c.tag,
                    "text": c.text[:30],
                    "text_score": round(c.text_score, 2),
                    "context_score": round(c.context_score, 2),
                    "ordinal_score": round(c.ordinal_score, 2),
                    "visual_score": round(c.visual_score, 2),
                    "total_score": round(c.total_score, 2),
                    "notes": c.notes,
                }
                for c in self.candidates
            ],
            "reasoning": self.reasoning,
            "raw_visual_output": self.raw_visual_output,
            "clarification_question": self.clarification_question,
        }


class AmbiguousTargetResolver:
    """Disambiguates UI elements through deterministic DOM, spatial/context clues, and LFM3-VL visual escalation."""

    ORDINALS = {
        "first": 0, "1st": 0, "#1": 0,
        "second": 1, "2nd": 1, "#2": 1,
        "third": 2, "3rd": 2, "#3": 2,
        "fourth": 3, "4th": 3, "#4": 3,
        "fifth": 4, "5th": 4, "#5": 4,
        "sixth": 5, "6th": 5, "#6": 5,
        "seventh": 6, "7th": 6, "#7": 6,
        "eighth": 7, "8th": 7, "#8": 7,
        "ninth": 8, "9th": 8, "#9": 8,
        "tenth": 9, "10th": 9, "#10": 9,
    }

    def __init__(
        self,
        vlm: Optional[Any] = None,
        confidence_threshold: float = 0.65,
        margin_threshold: float = 0.20,
        enable_visual_escalation: bool = True,
    ):
        self.vlm = vlm
        self.confidence_threshold = confidence_threshold
        self.margin_threshold = margin_threshold
        self.enable_visual_escalation = enable_visual_escalation

    def resolve(
        self,
        instruction: str,
        dom_elements: List[Dict[str, Any]],
        screenshot: Optional[Image.Image] = None,
        target_hint: Optional[str] = None,
    ) -> ResolutionResult:
        """Resolve the target element for an instruction from dom_elements and optional screenshot."""
        inst = (instruction or "").strip()
        if not inst:
            return ResolutionResult(
                status="MISSING_TARGET",
                selected_candidate=None,
                confidence=0.0,
                evidence_type="none",
                candidates=[],
                reasoning="Instruction is empty.",
            )

        # 1. Filter viable candidate elements
        candidates = self._find_candidates(inst, dom_elements, target_hint)

        if not candidates:
            return ResolutionResult(
                status="MISSING_TARGET",
                selected_candidate=None,
                confidence=0.0,
                evidence_type="none",
                candidates=[],
                reasoning=f"No elements in DOM match the requested target in instruction: '{inst}'",
            )

        # 2. Check for unique unambiguous candidate
        if len(candidates) == 1:
            c = candidates[0]
            c.text_score = 1.0
            c.total_score = 1.0
            c.notes.append("Unique element match in DOM")
            return ResolutionResult(
                status="UNIQUE_MATCH",
                selected_candidate=c,
                confidence=1.0,
                evidence_type="dom_unique",
                candidates=candidates,
                reasoning=f"Unique DOM element matches target: <{c.tag}> '{c.text}' ({c.selector})",
            )

        # 3. Spatial sort of candidates: top-to-bottom, left-to-right (reading order)
        candidates.sort(key=lambda c: (c.center[1], c.center[0]))

        # 4. Multi-factor deterministic scoring
        self._score_candidates(inst, candidates)

        # Sort by total score descending
        ranked = sorted(candidates, key=lambda c: c.total_score, reverse=True)
        top1 = ranked[0]
        top2 = ranked[1]
        dom_margin = top1.total_score - top2.total_score
        dom_conf = min(1.0, top1.total_score)

        # Check if DOM evidence alone clearly resolves the target
        if dom_conf >= self.confidence_threshold and dom_margin >= self.margin_threshold:
            evidence_type = "dom_context"
            if top1.ordinal_score > 0:
                evidence_type = "dom_ordinal"
            return ResolutionResult(
                status="RESOLVED_DOM",
                selected_candidate=top1,
                confidence=dom_conf,
                evidence_type=evidence_type,
                candidates=candidates,
                reasoning=(
                    f"Resolved via DOM {evidence_type}: selected candidate #{candidates.index(top1)+1} "
                    f"<{top1.tag}> '{top1.text}' with score {top1.total_score:.2f} (margin: {dom_margin:.2f}). "
                    f"Notes: {'; '.join(top1.notes)}"
                ),
            )

        # 5. Check if instruction has any visual or distinguishing cues
        lower_inst = inst.lower()
        has_visual_cue = bool(re.search(r"\b(left|right|top|bottom|middle|center|blue|green|red|first|second|third)\b", lower_inst))

        # 6. Visual Escalation with LFM3-VL-2B (only when visual cue exists or candidates differ visually)
        if self.enable_visual_escalation and self.vlm is not None and screenshot is not None and (has_visual_cue or dom_margin > 0.05):
            visual_res = self._escalate_to_visual(inst, candidates, screenshot, ranked)
            if visual_res is not None:
                return visual_res

        # 7. Ambiguity cannot be safely resolved -> Escalate to Human Clarification (HITL / ask_user)
        # Never arbitrarily pick candidates[0]!
        clarification_msg = self._build_clarification_question(inst, candidates)
        return ResolutionResult(
            status="NEEDS_CLARIFICATION",
            selected_candidate=None,
            confidence=round(dom_conf, 2),
            evidence_type="human_clarification",
            candidates=candidates,
            reasoning=(
                f"Ambiguity cannot be safely resolved: {len(candidates)} matching candidates found "
                f"with top score {top1.total_score:.2f} and margin {dom_margin:.2f}. "
                f"Arbitrary selection rejected. Human clarification required."
            ),
            clarification_question=clarification_msg,
        )

    def _find_candidates(
        self,
        instruction: str,
        dom_elements: List[Dict[str, Any]],
        target_hint: Optional[str] = None,
    ) -> List[TargetCandidate]:
        """Extract matching interactive elements from DOM, filtering out unrelated controls."""
        lower_inst = instruction.lower()

        # Check for repeated button queries
        is_repeated_query = bool(re.search(r"\b(repeated button|duplicate button)\b", lower_inst))
        has_cart = bool(re.search(r"\b(cart|add to cart|product)\b", lower_inst))
        has_search = bool(re.search(r"\b(search)\b", lower_inst))

        # Words that indicate grammar / action rather than unique target identity
        filler_words = {
            "click", "the", "a", "an", "on", "in", "to", "at", "for", "please",
            "button", "link", "input", "element", "target", "disambiguate", "repeated"
        }
        inst_tokens = set(re.findall(r"[a-z0-9]+", lower_inst)) - filler_words

        pool: List[TargetCandidate] = []
        for idx, el in enumerate(dom_elements):
            if not el.get("visible", True) or el.get("interactable") is False:
                continue
            tag = str(el.get("tag", "")).lower()
            role = str(el.get("role", "")).lower()
            text = str(el.get("text", "")).strip()
            label = str(el.get("label", "")).strip()
            aria = str(el.get("ariaLabel", el.get("aria_label", ""))).strip()
            context = str(el.get("context", "")).strip()
            selector = str(el.get("selector", ""))

            bbox = el.get("bbox", {})
            w = float(bbox.get("width", 0))
            h = float(bbox.get("height", 0))
            if w <= 0 or h <= 0:
                continue
            x = float(bbox.get("x", 0))
            y = float(bbox.get("y", 0))
            center = (x + w / 2.0, y + h / 2.0)

            pool.append(
                TargetCandidate(
                    candidate_id=f"c_{idx+1}",
                    element_id=el.get("id"),
                    tag=tag,
                    role=role,
                    text=text,
                    label=label,
                    aria_label=aria,
                    context=context,
                    selector=selector,
                    bbox=bbox,
                    center=center,
                    raw_element=el,
                )
            )

        if is_repeated_query:
            # Match buttons that appear multiple times with identical text
            button_texts = [c.text for c in pool if c.tag == "button" or c.role == "button"]
            repeated_texts = {txt for txt in button_texts if button_texts.count(txt) > 1}
            return [c for c in pool if (c.tag == "button" or c.role == "button") and c.text in repeated_texts]

        if has_cart:
            # E-commerce cart buttons
            return [
                c for c in pool
                if (c.tag in ("button", "input") or c.role == "button")
                and ("cart" in c.text.lower() or "add" in c.text.lower() or "cart" in c.context.lower() or "product" in c.context.lower())
            ]

        if has_search:
            return [c for c in pool if "search" in (f"{c.text} {c.label} {c.selector}").lower()]

        if inst_tokens:
            # Candidate must match at least one distinguishing content token
            matched = []
            for c in pool:
                c_content = f"{c.text} {c.label} {c.aria_label} {c.selector} {c.context}".lower()
                c_tokens = set(re.findall(r"[a-z0-9]+", c_content))
                if inst_tokens & c_tokens:
                    matched.append(c)
            return matched

        return pool

    def _score_candidates(self, instruction: str, candidates: List[TargetCandidate]) -> None:
        """Score candidates using text similarity, container context, and ordinal ranking."""
        lower_inst = instruction.lower()
        num_candidates = len(candidates)

        # 1. Detect Ordinal Intent
        target_ordinal_idx = None
        for word, ord_idx in self.ORDINALS.items():
            if re.search(r"\b" + re.escape(word) + r"\b", lower_inst):
                target_ordinal_idx = ord_idx
                break

        target_num_match = re.search(r"target\s*#(\d+)", lower_inst)
        if target_num_match:
            t_num = int(target_num_match.group(1))
            target_ordinal_idx = t_num % num_candidates

        if re.search(r"\b(last|final)\b", lower_inst):
            target_ordinal_idx = num_candidates - 1

        # 2. Detect Contextual Price Intent
        inst_prices = re.findall(r"\$\d+(?:\.\d{2})?", lower_inst)
        is_cheapest = bool(re.search(r"\b(cheapest|lowest price|least expensive)\b", lower_inst))
        is_most_expensive = bool(re.search(r"\b(most expensive|highest price|priciest)\b", lower_inst))

        candidate_prices: List[Optional[float]] = []
        for c in candidates:
            all_c_text = f"{c.text} {c.label} {c.context}".lower()
            found = re.findall(r"\$(\d+(?:\.\d{2})?)", all_c_text)
            if found:
                candidate_prices.append(float(found[0]))
            else:
                candidate_prices.append(None)

        min_price = None
        max_price = None
        valid_prices = [p for p in candidate_prices if p is not None]
        if valid_prices:
            min_price = min(valid_prices)
            max_price = max(valid_prices)

        # 3. Detect Named Entities / Product Names / Descriptions in Instruction
        product_match = re.search(r"\b(product\s+[a-z0-9]+)\b", lower_inst)
        target_product = product_match.group(1) if product_match else None

        desc_matches = []
        for d in ["premium edition", "best seller", "high-quality", "high quality"]:
            if d in lower_inst:
                desc_matches.append(d)

        # 4. Score each candidate
        for i, c in enumerate(candidates):
            c.text_score = 0.0
            c.context_score = 0.0
            c.ordinal_score = 0.0
            c.notes = []

            all_text = f"{c.text} {c.label} {c.aria_label}".lower()
            context_text = c.context.lower()

            # --- Ordinal Score ---
            if target_ordinal_idx is not None:
                if i == target_ordinal_idx:
                    c.ordinal_score = 0.55
                    c.notes.append(f"Matches requested ordinal rank #{i+1}")
                else:
                    c.ordinal_score = 0.0

            # --- Context Score ---
            # Direct Price Match
            if inst_prices:
                for ip in inst_prices:
                    if ip in context_text or ip in all_text:
                        c.context_score += 0.60
                        c.notes.append(f"Contains exact price {ip}")
                        break

            # Superlative Price Match
            if is_cheapest and min_price is not None:
                if candidate_prices[i] == min_price:
                    c.context_score += 0.60
                    c.notes.append(f"Cheapest item (${min_price})")
            elif is_most_expensive and max_price is not None:
                if candidate_prices[i] == max_price:
                    c.context_score += 0.60
                    c.notes.append(f"Most expensive item (${max_price})")

            # Named Product Match
            if target_product and target_product in context_text:
                c.context_score += 0.50
                c.notes.append(f"Contains entity '{target_product}'")

            # Product Description Match (e.g. 'premium edition', 'best seller')
            for desc in desc_matches:
                if desc in context_text:
                    c.context_score += 0.50
                    c.notes.append(f"Contains description '{desc}'")

            # General Keyword Overlap in Context
            tokens = set(re.findall(r"[a-z0-9]+", lower_inst)) - {
                "click", "add", "to", "cart", "product", "the", "a", "an", "in", "button", "item"
            }
            context_tokens = set(re.findall(r"[a-z0-9]+", context_text))
            overlap = tokens & context_tokens
            if overlap:
                overlap_score = min(0.30, len(overlap) * 0.10)
                c.context_score += overlap_score
                c.notes.append(f"Context matches tokens: {', '.join(overlap)}")

            # --- Text Score ---
            if c.text:
                c.text_score += 0.20

            # Total DOM score
            c.total_score = c.text_score + c.context_score + c.ordinal_score

    def _escalate_to_visual(
        self,
        instruction: str,
        candidates: List[TargetCandidate],
        screenshot: Image.Image,
        ranked: List[TargetCandidate],
    ) -> Optional[ResolutionResult]:
        """Escalate ambiguous candidates to LFM3-VL-2B with Set-of-Marks overlay."""
        annotated = screenshot.copy()
        draw = ImageDraw.Draw(annotated)

        marker_descriptions = []
        for idx, c in enumerate(candidates, 1):
            cx, cy = c.center
            r = 14
            color = (220, 38, 38) if idx == 1 else (37, 99, 235) if idx == 2 else (16, 185, 129)
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color, outline=(255, 255, 255), width=2)
            draw.text((cx - 4, cy - 7), str(idx), fill=(255, 255, 255))
            desc = f"Marker [{idx}]: <{c.tag}> '{c.text}' at ({int(cx)}, {int(cy)})"
            if c.context:
                desc += f" (Context: '{c.context[:40]}')"
            marker_descriptions.append(desc)

        prompt = (
            f"You are disambiguating UI elements. There are {len(candidates)} candidate buttons on screen:\n"
            + "\n".join(marker_descriptions) + "\n\n"
            f"Instruction: '{instruction}'.\n"
            f"Which marker number (1 to {len(candidates)}) corresponds to the target? "
            f"Return ONLY the marker number."
        )

        try:
            raw_out = self.vlm.generate(annotated, prompt, max_new_tokens=32, thinking=False)
            nums = re.findall(r"\b([1-9]\d*)\b", raw_out)
            if not nums:
                return None
            chosen_marker = int(nums[0])
            if not (1 <= chosen_marker <= len(candidates)):
                return None

            selected_candidate = candidates[chosen_marker - 1]
            selected_candidate.visual_score = 0.50
            selected_candidate.notes.append(f"Selected by LFM3-VL-2B (marker [{chosen_marker}])")

            # Check for conflict: Did DOM strongly favor a DIFFERENT candidate?
            dom_best = ranked[0]
            if dom_best != selected_candidate and dom_best.total_score >= 0.60:
                logger.warning(
                    f"[AmbiguousResolver] Conflicting evidence detected! "
                    f"DOM favored candidate #{candidates.index(dom_best)+1} (score {dom_best.total_score:.2f}) "
                    f"but LFM3-VL selected #{chosen_marker}."
                )
                clarification_msg = self._build_clarification_question(
                    instruction, candidates,
                    conflict_note=(
                        f"Conflict detected: DOM evidence favors option #{candidates.index(dom_best)+1} "
                        f"while visual model indicates option #{chosen_marker}."
                    ),
                )
                return ResolutionResult(
                    status="CONFLICTING_EVIDENCE",
                    selected_candidate=None,
                    confidence=0.40,
                    evidence_type="conflicting_evidence",
                    candidates=candidates,
                    reasoning=(
                        f"Conflicting evidence: DOM points to candidate #{candidates.index(dom_best)+1} "
                        f"while LFM3-VL selected candidate #{chosen_marker}."
                    ),
                    raw_visual_output=raw_out,
                    clarification_question=clarification_msg,
                    annotated_image=annotated,
                )

            selected_candidate.total_score += selected_candidate.visual_score
            new_conf = min(1.0, selected_candidate.total_score)

            return ResolutionResult(
                status="RESOLVED_VISUAL",
                selected_candidate=selected_candidate,
                confidence=new_conf,
                evidence_type="visual_grounding",
                candidates=candidates,
                reasoning=(
                    f"Resolved via LFM3-VL-2B visual grounding: marker [{chosen_marker}] selected "
                    f"<{selected_candidate.tag}> '{selected_candidate.text}'. Confidence: {new_conf:.2f}"
                ),
                raw_visual_output=raw_out,
                annotated_image=annotated,
            )

        except Exception as e:
            logger.error(f"Visual escalation failed: {e}")
            return None

    def _build_clarification_question(
        self,
        instruction: str,
        candidates: List[TargetCandidate],
        conflict_note: Optional[str] = None,
    ) -> str:
        """Format an unambiguous human clarification question with options."""
        lines = [f"Cannot safely determine unique target for: '{instruction}'."]
        if conflict_note:
            lines.append(f"Note: {conflict_note}")
        lines.append(f"Found {len(candidates)} matching candidate elements:")
        for idx, c in enumerate(candidates, 1):
            ctx_summary = f" [Context: {c.context[:50]}]" if c.context else ""
            lines.append(f"  Option {idx}: <{c.tag}> '{c.text}' at ({int(c.center[0])}, {int(c.center[1])}){ctx_summary}")
        lines.append("Please specify which element to interact with.")
        return "\n".join(lines)
