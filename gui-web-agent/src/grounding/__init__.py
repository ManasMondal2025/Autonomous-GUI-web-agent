"""Grounding strategies package."""

from .base_grounder import BaseGrounder
from .som_overlay import SoMOverlay, overlay_screenshot, get_click_coordinates
from .ambiguous_target_resolver import AmbiguousTargetResolver, ResolutionResult, TargetCandidate

__all__ = [
    "BaseGrounder",
    "SoMOverlay",
    "overlay_screenshot",
    "get_click_coordinates",
    "AmbiguousTargetResolver",
    "ResolutionResult",
    "TargetCandidate",
]
