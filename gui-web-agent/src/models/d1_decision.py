"""Liquid AI d1-2B Decision Model wrapper for State Transition Verification (STV).

Integrates `LiquidAI/d1-2B` as a System-1 discrete classification model for STV Layer 3.
Avoids slow autoregressive decoding loops and formatting issues by returning calibrated
probability distributions over transitions.
"""

from __future__ import annotations

import gc
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
from PIL import Image

from .base_vlm import BaseVLM

logger = logging.getLogger(__name__)

DEFAULT_D1_MODEL = "LiquidAI/d1-2B"


class D1DecisionModel(BaseVLM):
    """Liquid AI d1-2B decision engine wrapper for STV Layer 3."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = "mps",
        dtype: str = "auto",
        **kwargs,
    ):
        super().__init__(name="d1-2b", **kwargs)
        self.model_path = model_path or DEFAULT_D1_MODEL
        self.device = device
        self.dtype = dtype

        self._model = None
        self._loaded = False
        self.load_count = 0
        self.last_inference_time_s: float = 0.0
        self.last_decision: Optional[Dict[str, Any]] = None

        logger.info(
            f"D1DecisionModel configured (path={self.model_path}, device={self.device})"
        )

    @property
    def is_loaded(self) -> bool:
        return self._loaded and self._model is not None

    def _resolve_device_and_dtype(self):
        import torch

        req_device = self.device
        if req_device == "mps":
            try:
                torch.ones(1).to("mps")
            except RuntimeError as exc:
                logger.warning("MPS probe failed (%s); falling back to CPU", exc)
                req_device = "cpu"
        elif req_device.startswith("cuda") and not torch.cuda.is_available():
            logger.warning("CUDA requested but not available; falling back to CPU")
            req_device = "cpu"

        dtype_name = self.dtype
        if dtype_name in (None, "auto"):
            dtype_name = (
                "bfloat16" if (req_device.startswith("cuda") or req_device == "mps")
                else "float32"
            )
        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        torch_dtype = dtype_map.get(dtype_name, torch.bfloat16)
        return req_device, torch_dtype

    def _load(self) -> None:
        """Lazy-load the d1-2B model."""
        if self._loaded and self._model is not None:
            return

        try:
            import torch
            from transformers import AutoModel
        except ImportError as exc:
            raise ImportError("d1-2B requires transformers and torch") from exc

        device, torch_dtype = self._resolve_device_and_dtype()
        self.device = device

        logger.info(f"Loading d1-2B from {self.model_path} on {device} ({torch_dtype})...")
        try:
            self._model = AutoModel.from_pretrained(
                self.model_path,
                trust_remote_code=True,
                torch_dtype=torch_dtype,
            )
            if device != "cpu":
                self._model = self._model.to(device)
            self._model.eval()
            self._loaded = True
            self.load_count += 1
            logger.info(f"d1-2B loaded successfully (load_count={self.load_count})")
        except Exception as exc:
            self._loaded = False
            self._model = None
            raise RuntimeError(f"Failed to load d1-2B model from {self.model_path}: {exc}") from exc

    def unload(self) -> None:
        """Unload model from memory and free caches."""
        if self._model is not None:
            try:
                self._model.to("cpu")
            except Exception:
                pass
            del self._model
            self._model = None
        self._loaded = False
        gc.collect()

        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()
        except Exception:
            pass
        logger.info("d1-2B model unloaded from memory")

    def system_one(
        self,
        state_text: str,
        questions: Dict[str, Any],
        media: Optional[List[Any]] = None,
    ) -> Dict[str, Any]:
        """Direct System-1 forward pass."""
        import time

        self._load()
        t0 = time.time()
        try:
            res = self._model.system_one(state_text, questions, media=media)
            return res
        finally:
            self.last_inference_time_s = time.time() - t0

    def decide_state_transition(
        self,
        action: Any,
        expected_transition: Any,
        before_evidence: Any,
        after_evidence: Any,
        image: Optional[Image.Image] = None,
    ) -> Dict[str, Any]:
        """Perform calibrated State Transition Verification (Layer 3 fallback)."""
        action_str = json.dumps(action if isinstance(action, dict) else getattr(action, "__dict__", {}), default=str)[:600]
        expected_str = json.dumps(expected_transition, default=str)[:600]
        before_str = json.dumps(before_evidence, default=str)[:600]
        after_str = json.dumps(after_evidence, default=str)[:600]

        state_prompt = (
            f"Action: {action_str}\n"
            f"Expected Transition: {expected_str}\n"
            f"Observed Before Evidence: {before_str}\n"
            f"Observed After Evidence: {after_str}"
        )

        questions = {
            "verdict": {
                "type": "choice",
                "instructions": "Did the expected state transition occur following the action?",
                "criteria": {
                    "PASS": "Expected state reached, transition succeeded, goal progress made",
                    "RETRY": "No change observed, action did not register, click missed or ignored",
                    "REPAIR": "Form validation error, incorrect input, or unexpected popup/modal",
                    "REPLAN": "Page state completely unexpected, route blocked, 404/500 or broken",
                    "WAIT": "Page is still loading, spinner active, or async AJAX pending"
                }
            }
        }

        media = [image] if image is not None else None
        res = self.system_one(state_prompt, questions, media=media)
        answers = res.get("answers", {})
        verdict_data = answers.get("verdict", {})
        choice = str(verdict_data.get("choice", "RETRY")).upper()
        confidence = float(verdict_data.get("confidence", 0.5))
        probs = verdict_data.get("probabilities", {})

        result = {
            "decision": choice,
            "confidence": max(0.05, min(0.99, confidence)),
            "probabilities": probs,
            "evidence": {"d1_system_one": True, "raw": verdict_data},
            "state_changes": {},
            "unexpected_changes": [],
            "memory_updates": [],
            "reason": f"d1-2B calibrated verdict: {choice} (conf={confidence:.3f})"
        }
        self.last_decision = result
        return result

    def generate(
        self,
        image: Optional[Image.Image],
        prompt: str,
        history: Optional[List[Dict[str, Any]]] = None,
        **kwargs,
    ) -> str:
        """BaseVLM compatibility interface returning JSON formatted decision."""
        questions = {
            "decision": {
                "type": "choice",
                "instructions": "State transition verdict",
                "criteria": {
                    "PASS": "Transition succeeded",
                    "RETRY": "No change occurred",
                    "REPAIR": "Validation error or blocked element",
                    "REPLAN": "Invalid page state",
                    "WAIT": "Still loading"
                }
            }
        }
        media = [image] if image is not None else None
        res = self.system_one(prompt, questions, media=media)
        answers = res.get("answers", {})
        dec_data = answers.get("decision", {})
        out = {
            "decision": dec_data.get("choice", "PASS"),
            "confidence": dec_data.get("confidence", 0.9),
            "reason": f"d1-2B System-1 decision: {dec_data.get('choice')}",
            "probabilities": dec_data.get("probabilities", {})
        }
        return json.dumps(out)

